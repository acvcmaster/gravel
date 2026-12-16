//! `gravel chat`: the terminal UI. The state is in [`app`], the drawing in [`view`], and the I/O here.

mod app;
mod command;
mod editor;
mod stats;
mod terminal;
mod transcript;
mod view;
mod wrap;

use std::io::IsTerminal as _;
use std::io::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use anyhow::{Context as _, bail};
use gravel_server::{BackendEvent, ChatRequest};
use gravel_sys::signals::{HANG_UP as SIGHUP, INTERRUPT as SIGINT, TERMINATE as SIGTERM};
use ratatui::crossterm::event::{self, Event};

use crate::cli::ChatArgs;
use crate::failure::Failure;
use crate::image;
use crate::interrupt::{self, Reaction};
use crate::source::{Selection, Source};
use app::{App, Effect, Update};
use terminal::Screen;

/// How long to wait for a key before looking at the answer, while one is coming.
const BUSY_WAIT: Duration = Duration::from_millis(25);

/// How long to wait for a key otherwise.
const IDLE_WAIT: Duration = Duration::from_millis(200);

/// How often to redraw while waiting for an answer, for the clock in the status line.
const CLOCK_TICK: Duration = Duration::from_millis(100);

/// How long to wait for a stopped request when leaving. It may have to tell the server, which would go on
/// generating otherwise.
const STOP_WAIT: Duration = Duration::from_secs(1);

/// Runs the command.
pub fn run(args: &ChatArgs) -> anyhow::Result<()> {
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        return Err(Failure::Usage(
            "gravel chat needs a terminal on stdin and stdout: use gravel complete in scripts and \
             pipes"
                .to_owned(),
        )
        .into());
    }

    writeln!(std::io::stdout().lock(), "{}", crate::cli::banner())?;
    let source = Selection::from_args(&args.server)?.open()?;
    let app = App::new(source.backend.model_info(), args.generation.clone());
    let signal = watch_signals().context("cannot handle signals")?;
    let screen = Screen::enter().context("cannot take over the terminal")?;
    let (sender, updates) = channel();
    Session {
        app,
        source,
        screen,
        signal,
        sender,
        updates,
    }
    .run()
}

/// Records the signals that would end the process without giving the terminal back.
fn watch_signals() -> std::io::Result<Arc<AtomicU8>> {
    let seen = Arc::new(AtomicU8::new(0));
    let flag = Arc::clone(&seen);
    let reaction = Reaction {
        ask: move |signal| flag.store(signal, Ordering::Relaxed),
        last: terminal::restore,
    };
    interrupt::watch(&[SIGHUP, SIGINT, SIGTERM], reaction)?;
    Ok(seen)
}

/// A running chat.
struct Session {
    /// The state.
    app: App,
    /// The model.
    source: Source,
    /// The terminal, given back when this is dropped.
    screen: Screen,
    /// The last signal, or 0.
    signal: Arc<AtomicU8>,
    /// Goes to each request's thread.
    sender: Sender<Update>,
    /// The news from the requests.
    updates: Receiver<Update>,
}

impl Session {
    /// Runs until the user leaves.
    fn run(mut self) -> anyhow::Result<()> {
        let result = self.run_loop();
        self.app.cancel();
        let Self {
            screen,
            sender,
            updates,
            ..
        } = self;
        drop(screen);
        drop(sender);
        wait_for_requests(&updates);
        result
    }

    /// Alternates between the user, the answer and the screen.
    fn run_loop(&mut self) -> anyhow::Result<()> {
        let mut dirty = true;
        let mut drawn = Instant::now();
        loop {
            if Screen::is_lost() {
                bail!("the chat ended because of an internal error");
            }

            match self.signal.load(Ordering::Relaxed) {
                0 => {}
                signal => return Err(Failure::Terminated(signal).into()),
            }

            self.app.reconnecting = self.source.link.is_reconnecting();
            if dirty || (self.app.is_running() && drawn.elapsed() >= CLOCK_TICK) {
                let app = &mut self.app;
                drawn = Instant::now();
                self.screen
                    .terminal
                    .draw(|frame| view::draw(frame, (app, drawn)))
                    .context("cannot draw on the terminal")?;
            }

            let wait = if self.app.is_running() {
                BUSY_WAIT
            } else {
                IDLE_WAIT
            };
            dirty = event::poll(wait).context("cannot read from the terminal")?;
            // All that is there, so that a paste into a terminal without bracketed paste is not
            // drawn key by key.
            while event::poll(Duration::ZERO).context("cannot read from the terminal")? {
                let event = event::read().context("cannot read from the terminal")?;
                if self.handle(event)? {
                    return Ok(());
                }
            }

            for update in self.updates.try_iter() {
                self.app.update(update);
                dirty = true;
            }
        }
    }

    /// Handles a terminal event. Returns whether the user leaves.
    fn handle(&mut self, event: Event) -> anyhow::Result<bool> {
        let effect = match event {
            Event::Key(key) => self.app.key((key, Instant::now())),
            Event::Paste(text) => {
                self.app.paste(&text);
                Effect::None
            }
            _ => Effect::None,
        };
        match effect {
            Effect::None => {}
            Effect::Quit => return Ok(true),
            Effect::Start(id, request) => self.start((id, *request))?,
            Effect::LoadImage(source) => {
                let image = image::load(&expand_home(&source));
                self.app.image_loaded((&source, image));
            }
        }
        Ok(false)
    }

    /// Runs a request on its own thread.
    fn start(&self, (id, request): (u64, ChatRequest)) -> anyhow::Result<()> {
        let source = self.source.clone();
        let sender = self.sender.clone();
        std::thread::Builder::new()
            .name("gravel-request".to_owned())
            .spawn(move || pump(&source, (id, request, &sender)))
            .context("cannot start a request")?;
        Ok(())
    }
}

/// Waits until every request's thread is done, which is when no sender is left, but not for long.
fn wait_for_requests(updates: &Receiver<Update>) {
    let deadline = Instant::now() + STOP_WAIT;
    while updates
        .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        .is_ok()
    {}
}

/// Runs a request and passes its events on, until there are no more or nobody listens.
fn pump(source: &Source, (id, request, sender): (u64, ChatRequest, &Sender<Update>)) {
    let send = |event| {
        let at = Instant::now();
        sender.send(Update { id, at, event }).is_ok()
    };
    match source.backend.chat(request) {
        Ok(mut events) => while events.next().is_some_and(|event| send(Some(event))) {},
        Err(error) => {
            send(Some(BackendEvent::Error(error)));
        }
    }
    send(None);
}

/// Expands a leading `~/`, as there is no shell to do it.
fn expand_home(path: &str) -> String {
    let home = std::env::var("HOME").ok();
    path.strip_prefix("~/")
        .zip(home)
        .map_or_else(|| path.to_owned(), |(rest, home)| format!("{home}/{rest}"))
}

#[cfg(test)]
mod tests;
