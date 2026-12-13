//! The state of the chat. It takes in keys and events and says what to do next; it does no I/O.

use std::time::Instant;

use gravel_server::{
    BackendError, BackendEvent, CancelToken, ChatRequest, FinishReason, ImageSource, ModelInfo,
};
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

use super::command::{Change, HELP, Input, SlashCommand, parse};
use super::editor::{Editor, Motion};
use super::stats::{Timing, seconds};
use super::transcript::{Entry, Outcome, Question, Transcript};
use crate::cli::{Effort, GenerationArgs};
use crate::request;
use crate::sanitize::sanitize_line;

/// Something for the caller to do.
#[derive(Debug)]
pub enum Effect {
    /// Nothing.
    None,
    /// Run this request and report its events under the id.
    Start(u64, Box<ChatRequest>),
    /// Load this image and report it with [`App::image_loaded`].
    LoadImage(String),
    /// End the chat.
    Quit,
}

/// A piece of news about a request.
#[derive(Debug)]
pub struct Update {
    /// The request's id.
    pub id: u64,
    /// When it arrived.
    pub at: Instant,
    /// The event. `None` is the end of the events.
    pub event: Option<BackendEvent>,
}

/// The request being answered.
#[derive(Debug)]
struct Run {
    /// Its id. News about any other request is old.
    id: u64,
    /// Stops it.
    cancel: CancelToken,
}

/// The chat.
#[derive(Debug)]
pub struct App {
    /// The model.
    model: ModelInfo,
    /// How to generate.
    generation: GenerationArgs,
    /// The conversation.
    pub transcript: Transcript,
    /// The message being written.
    pub editor: Editor,
    /// The images for it, with the names the user gave.
    images: Vec<(String, ImageSource)>,
    /// The request being answered.
    run: Option<Run>,
    /// The measurements of the last answer, or of the one that is coming.
    timing: Option<Timing>,
    /// The id of the next request.
    next_id: u64,
    /// Whether Ctrl+C was pressed with nothing to stop, so that the next one leaves.
    leaving: bool,
    /// Whether the connection broke and is being made again.
    pub reconnecting: bool,
}

impl App {
    /// Creates a chat.
    pub fn new(model: ModelInfo, generation: GenerationArgs) -> Self {
        let model = ModelInfo {
            id: sanitize_line(&model.id),
            ..model
        };
        let mut transcript = Transcript::default();
        transcript.push(Entry::Notice(format!(
            "Chatting with {}. Enter sends, /help lists the commands and keys.",
            model.id
        )));
        Self {
            model,
            generation,
            transcript,
            editor: Editor::default(),
            images: Vec::new(),
            run: None,
            timing: None,
            next_id: 0,
            leaving: false,
            reconnecting: false,
        }
    }

    /// Whether an answer is coming.
    pub fn is_running(&self) -> bool {
        self.run.is_some()
    }

    /// The names of the images for the next message.
    pub fn image_names(&self) -> impl ExactSizeIterator<Item = &str> {
        self.images.iter().map(|(name, _)| name.as_str())
    }

    /// Adds a notice.
    fn notice(&mut self, text: impl Into<String>) {
        self.transcript.push(Entry::Notice(text.into()));
        self.transcript.scroll_end(true);
    }

    /// Adds a notice about a mistake or failure.
    fn problem(&mut self, text: impl Into<String>) {
        self.transcript.push(Entry::Problem(text.into()));
        self.transcript.scroll_end(true);
    }

    /// Takes in pasted text.
    pub fn paste(&mut self, text: &str) {
        self.leaving = false;
        self.editor.insert(text);
    }

    /// Takes in a key.
    pub fn key(&mut self, (key, now): (KeyEvent, Instant)) -> Effect {
        if key.kind == KeyEventKind::Release {
            return Effect::None;
        }

        let was_leaving = std::mem::take(&mut self.leaving);
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Char('c') if control => return self.interrupt(was_leaving),
            KeyCode::Char('d') if control && self.editor.text().is_empty() => return Effect::Quit,
            KeyCode::Enter
                if !key
                    .modifiers
                    .intersects(KeyModifiers::ALT | KeyModifiers::SHIFT) =>
            {
                return self.submit(now);
            }
            KeyCode::Esc => self.cancel(),
            KeyCode::Char('r') if control => self.transcript.toggle_reasoning(),
            _ if self.scroll_key((key.code, control)) => {}
            _ => self.edit_key(key),
        }
        Effect::None
    }

    /// Handles Ctrl+C: stops the answer, else drops the draft, else leaves the second time.
    fn interrupt(&mut self, was_leaving: bool) -> Effect {
        if self.is_running() {
            self.cancel();
            return Effect::None;
        }

        if was_leaving {
            return Effect::Quit;
        }

        self.leaving = self.editor.take().is_empty();
        Effect::None
    }

    /// Handles a key that scrolls. Returns false for other keys.
    fn scroll_key(&mut self, (code, control): (KeyCode, bool)) -> bool {
        match code {
            KeyCode::PageUp => self.transcript.scroll_page(false),
            KeyCode::PageDown => self.transcript.scroll_page(true),
            KeyCode::Home if control => self.transcript.scroll_end(false),
            KeyCode::End if control => self.transcript.scroll_end(true),
            // At the edge of the message, the arrows scroll. Terminals also send them for the mouse
            // wheel, so that it scrolls without taking over the mouse and its text selection.
            KeyCode::Up if !self.editor.go_row(false) => self.transcript.scroll_by(-1),
            KeyCode::Down if !self.editor.go_row(true) => self.transcript.scroll_by(1),
            KeyCode::Up | KeyCode::Down => {}
            _ => return false,
        }
        true
    }

    /// Handles a key that edits the message.
    fn edit_key(&mut self, key: KeyEvent) {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let word = key
            .modifiers
            .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
        let editor = &mut self.editor;
        match key.code {
            KeyCode::Enter => editor.insert("\n"),
            KeyCode::Char('j') if control => editor.insert("\n"),
            KeyCode::Char('a') if control => editor.go(Motion::LineStart),
            KeyCode::Char('e') if control => editor.go(Motion::LineEnd),
            KeyCode::Char('u') if control => editor.delete(Motion::LineStart),
            KeyCode::Char('k') if control => editor.delete(Motion::LineEnd),
            KeyCode::Char('w') if control => editor.delete(Motion::WordLeft),
            KeyCode::Char('d') if control => editor.delete(Motion::Right),
            KeyCode::Char(c) if !word => editor.insert(c.encode_utf8(&mut [0; 4])),
            KeyCode::Backspace if word => editor.delete(Motion::WordLeft),
            KeyCode::Backspace => editor.delete(Motion::Left),
            KeyCode::Delete => editor.delete(Motion::Right),
            KeyCode::Left if word => editor.go(Motion::WordLeft),
            KeyCode::Left => editor.go(Motion::Left),
            KeyCode::Right if word => editor.go(Motion::WordRight),
            KeyCode::Right => editor.go(Motion::Right),
            KeyCode::Home => editor.go(Motion::LineStart),
            KeyCode::End => editor.go(Motion::LineEnd),
            _ => {}
        }
    }

    /// Stops the answer, keeping what there is of it.
    pub fn cancel(&mut self) {
        if let Some(run) = self.run.take() {
            run.cancel.cancel();
            self.transcript
                .update_answer(|answer| answer.outcome = Outcome::Cancelled);
        }
    }

    /// Acts on the typed text. A mistake leaves it in the editor, to be corrected.
    fn submit(&mut self, now: Instant) -> Effect {
        let text = self.editor.text();
        if text.trim().is_empty() && self.images.is_empty() {
            return Effect::None;
        }

        match parse(text) {
            Input::Invalid(why) => {
                self.problem(why);
                Effect::None
            }
            Input::Message(_) | Input::Command(SlashCommand::Clear | SlashCommand::Retry)
                if self.is_running() =>
            {
                self.problem("An answer is still coming: wait for it, or stop it with Esc.");
                Effect::None
            }
            Input::Message(text) => {
                self.editor.take();
                let images = std::mem::take(&mut self.images);
                self.transcript.ask(Question { text, images });
                self.start(now)
            }
            Input::Command(command) => {
                self.editor.take();
                self.command((command, now))
            }
        }
    }

    /// Starts the request for the conversation as it is.
    fn start(&mut self, now: Instant) -> Effect {
        let id = self.next_id;
        self.next_id += 1;
        let cancel = CancelToken::new();
        let settings = (self.transcript.messages(), true, cancel.clone());
        let request = request::chat(&self.generation, settings);
        self.run = Some(Run { id, cancel });
        self.timing = Some(Timing::start(now));
        Effect::Start(id, Box::new(request))
    }

    /// Carries out a command.
    fn command(&mut self, (command, now): (SlashCommand, Instant)) -> Effect {
        match command {
            SlashCommand::Help => self.notice(HELP),
            SlashCommand::Quit => return Effect::Quit,
            SlashCommand::Clear => {
                self.transcript.clear();
                self.timing = None;
                self.notice("The conversation is cleared. The settings stay.");
            }
            SlashCommand::Retry if self.transcript.ask_again() => return self.start(now),
            SlashCommand::Retry => self.problem("There is no message to ask again."),
            SlashCommand::System(change) => self.set_system(change),
            SlashCommand::Effort(change) => self.set_effort(change),
            SlashCommand::Image(Change::Set(source)) => return Effect::LoadImage(source),
            SlashCommand::Image(Change::Remove) => {
                self.images.clear();
                self.notice("No images are attached.");
            }
            SlashCommand::Image(Change::Show) => {
                let names: Vec<&str> = self.image_names().collect();
                let text = match names.as_slice() {
                    [] => "No images are attached.".to_owned(),
                    names => format!("Attached to the next message: {}", names.join(", ")),
                };
                self.notice(text);
            }
        }
        Effect::None
    }

    /// Shows or changes the system prompt.
    fn set_system(&mut self, change: Change<String>) {
        let verb = match change {
            Change::Show => "is",
            Change::Remove => {
                self.generation.system = None;
                "is now"
            }
            Change::Set(text) => {
                self.generation.system = Some(text);
                "is now"
            }
        };
        let text = match &self.generation.system {
            Some(system) => format!("The system prompt {verb}:\n{system}"),
            None => "There is no system prompt.".to_owned(),
        };
        self.notice(text);
    }

    /// Shows or changes the reasoning effort.
    fn set_effort(&mut self, change: Change<Effort>) {
        match change {
            Change::Show => {}
            Change::Remove => self.generation.effort = None,
            Change::Set(effort) => self.generation.effort = Some(effort),
        }
        let name = self.effort_name();
        self.notice(format!("The reasoning effort is {name}."));
    }

    /// The name of the reasoning effort.
    fn effort_name(&self) -> &'static str {
        self.generation
            .effort
            .map_or("the server's default", Effort::name)
    }

    /// Takes in an image that was asked for.
    pub fn image_loaded(&mut self, (name, image): (&str, anyhow::Result<ImageSource>)) {
        match image {
            Ok(image) => {
                self.notice(format!("Attached to the next message: {name}"));
                self.images.push((name.to_owned(), image));
            }
            Err(error) => self.problem(sanitize_line(&format!("{error:#}"))),
        }
    }

    /// Takes in news about a request.
    pub fn update(&mut self, update: Update) {
        if self.run.as_ref().is_none_or(|run| run.id != update.id) {
            return;
        }

        if let (Some(event), Some(timing)) = (&update.event, &mut self.timing) {
            timing.observe((event, update.at));
        }

        let failed = |why: &str| Some(Outcome::Failed(why.to_owned()));
        let mut outcome = None;
        self.transcript.update_answer(|answer| match update.event {
            Some(BackendEvent::ReasoningDelta(text)) => answer.reasoning.push(&text),
            Some(BackendEvent::TextDelta(text)) => answer.text.push(&text),
            Some(BackendEvent::Usage(_)) => {}
            Some(BackendEvent::Finish(reason)) => outcome = Some(Outcome::Finished(reason)),
            Some(BackendEvent::Error(
                error @ (BackendError::InvalidRequest { .. }
                | BackendError::ContextLengthExceeded(_)),
            )) if answer.text.is_empty() && answer.reasoning.is_empty() => {
                outcome = Some(Outcome::Refused(sanitize_line(&error.to_string())));
            }
            Some(BackendEvent::Error(error)) => {
                outcome = failed(&sanitize_line(&error.to_string()));
            }
            Some(_) => outcome = failed("the model called a tool, though none were offered"),
            None => outcome = failed("the answer ended without a finish reason"),
        });
        let Some(outcome) = outcome else {
            return;
        };
        if let Some(run) = self.run.take() {
            // Has an effect only if the backend is still at work, after an unexpected event.
            run.cancel.cancel();
        }

        self.transcript
            .update_answer(|answer| answer.outcome = outcome);
    }

    /// What the chat is doing.
    fn activity(&self, now: Instant) -> String {
        if self.leaving {
            return "Ctrl+C again leaves".to_owned();
        }

        let answer = self.transcript.last_answer();
        match (&self.run, &self.timing) {
            (Some(_), Some(timing)) => match timing.waiting(now) {
                Some(waited) => format!("waiting {}", seconds(waited)),
                None if answer.is_some_and(|answer| answer.text.is_empty()) => {
                    "reasoning".to_owned()
                }
                None => "answering".to_owned(),
            },
            _ => match answer.map(|answer| &answer.outcome) {
                Some(Outcome::Cancelled) => "stopped".to_owned(),
                Some(Outcome::Failed(_)) => "failed".to_owned(),
                Some(Outcome::Refused(_)) => "refused".to_owned(),
                Some(Outcome::Finished(FinishReason::Length)) => "token limit".to_owned(),
                _ => "ready".to_owned(),
            },
        }
    }

    /// The parts of the status line, the most important first.
    pub fn status(&self, now: Instant) -> Vec<String> {
        let activity = if self.reconnecting && self.is_running() {
            "reconnecting".to_owned()
        } else {
            self.activity(now)
        };
        let mut parts = vec![self.model.id.clone(), activity];
        if let Some(timing) = &self.timing {
            parts.extend(timing.segments(self.model.context_length));
        }

        if let Some(effort) = self.generation.effort {
            parts.push(format!("effort {}", effort.name()));
        }

        parts
    }
}
