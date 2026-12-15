//! The swap thread of one card: learns from finished windows, copies experts in, and prepares the next table.
//!
//! The window thread does not plan and makes no driver call for a copy. It sends the routes of a finished
//! window and, at a boundary, takes a finished table if one is ready. Everything else happens here.
//!
//! # Why no running window sees a slot change
//!
//! - A proposed table names only experts whose copies have landed.
//! - There is at most one proposal at a time. The next one is made only after the window thread has adopted
//!   the last, so a slot cannot leave a table that was never in force.
//! - Adopting a proposal stores how many windows had been launched by then. Those may still read the slots
//!   that left the table, so the slots become free only after as many windows have finished.
//! - Finished windows arrive in order through the channel, so this thread can only be late in learning that
//!   a slot is free, never early.

use super::ExpertId;
use super::card::CardError;
use super::policy::Heat;
use super::predict::TokenExperts;
use super::residency::{Load, Residency};
use super::store::{HostStore, Stager};
use gravel_cpu::topology::pin_current_thread;
use gravel_kernels::moe::SLOT_STRIDE;
use gravel_model::geometry::{EXPERTS_PER_TOKEN, EXPERTS_TOTAL, LAYERS};
use gravel_sys::cuda::{Context, DeviceBuffer, Event, Stream};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Within how many windows the next copy of an expert counts as going back and forth: about 2 seconds.
const BACK_SOON: u64 = 200;
/// How often the thread looks whether copies have landed or a table was adopted, while it waits for either.
/// A window takes milliseconds, so this delays no table by a window except at its very end.
const POLL: Duration = Duration::from_micros(200);

/// A finished window.
pub struct Finished {
    /// The experts of its routes, `[40][rows][8]`, all below 256.
    pub routes: Vec<u16>,
    /// The window's rows.
    pub rows: usize,
    /// Which experts the card above holds, by index, if there is one and that changed.
    pub above: Option<Vec<bool>>,
}

/// How the thread guesses the experts of a window before it runs, and copies them in early.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prediction {
    /// The least chance of being used in the window that is worth a copy.
    pub least: f64,
    /// How long one copy takes on the link.
    pub copy: Duration,
    /// The layers that a window runs, over which its time is divided.
    pub layers: usize,
}

/// What the window thread tells the swap thread.
pub enum Message {
    /// A window was launched with these tokens, one per row.
    Begin(Vec<u32>),
    /// The oldest running window finished.
    Finished(Finished),
    /// Predict from now on, or stop copying with `None`. What was learned stays, and learning goes on while stopped.
    Predict(Option<Prediction>),
}

/// A table ready for the next boundary.
pub struct Proposal {
    /// The table, `[40][256]`.
    pub table: Vec<u32>,
    /// Experts it names.
    pub resident: usize,
}

/// What both threads see.
#[derive(Default)]
struct Shared {
    /// The table that waits for a boundary.
    proposal: Mutex<Option<Proposal>>,
    /// Whether there is one, so that a boundary without one costs a single load.
    has_proposal: AtomicBool,
    /// One more than the windows launched when the last proposal was adopted, or 0 once that was noted.
    adopted: AtomicU64,
    /// The first failure, until the window thread takes it.
    failure: Mutex<Option<CardError>>,
    /// Whether there was one.
    has_failed: AtomicBool,
    /// Copies started.
    started: AtomicU64,
    /// Copies landed.
    landed: AtomicU64,
    /// Copies started of experts whose last copy was started at most [`BACK_SOON`] windows before.
    repeated: AtomicU64,
    /// Copies started because a window was predicted to use them.
    predicted: AtomicU64,
    /// Those of them that the window used.
    predicted_used: AtomicU64,
}

/// Locks a mutex whose content stays valid even if a holder panicked.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the thread starts from.
pub struct SwapSetup {
    /// The card.
    pub context: Context,
    /// The source of every copy.
    pub store: Arc<HostStore>,
    /// The slots.
    pub slots: Arc<DeviceBuffer>,
    /// The stream for copies, idle.
    pub stream: Stream,
    /// Which expert is where, as the card's table has it.
    pub residency: Residency,
    /// Which experts are wanted.
    pub heat: Heat,
    /// Copies started per window at most.
    pub copies_per_window: usize,
    /// The CPU to run on, or `None` to run wherever the system puts the thread.
    pub cpu: Option<usize>,
    /// The table that the card's kernels read, written for a predicted copy as soon as it landed.
    pub table: Arc<DeviceBuffer>,
    /// Pinned memory for copies of experts that are not pinned, or `None` if all are.
    pub stager: Option<Stager>,
}

/// The window thread's end of the swap thread.
pub struct Swapper {
    /// What both threads see.
    shared: Arc<Shared>,
    /// Sends what happens to windows. `None` only while dropping.
    windows: Option<Sender<Message>>,
    /// The thread. `None` only while dropping.
    thread: Option<JoinHandle<()>>,
}

impl Swapper {
    /// Starts the thread on its CPU.
    ///
    /// # Errors
    ///
    /// Fails if the thread cannot start.
    pub fn start(setup: SwapSetup) -> Result<Self, CardError> {
        let shared = Arc::new(Shared::default());
        let (windows, inbox) = channel();
        let ordinal = setup.context.device().ordinal();
        let cpu = setup.cpu;
        let mut worker = Worker {
            shared: Arc::clone(&shared),
            setup,
            in_flight: VecDeque::new(),
            idle_events: Vec::new(),
            missed: Vec::new(),
            displaced: Vec::new(),
            is_proposed: false,
            has_landed: false,
            windows: 0,
            copied_at: vec![None; EXPERTS_TOTAL],
            guess: None,
        };
        let thread = std::thread::Builder::new()
            .name(format!("gravel-swap-{ordinal}"))
            .spawn(move || {
                // If the kernel refuses, the thread runs wherever it is put: slower, but correct.
                if let Some(cpu) = cpu {
                    drop(pin_current_thread(cpu));
                }

                worker.run(&inbox);
            })
            .map_err(CardError::Thread)?;
        Ok(Self {
            shared,
            windows: Some(windows),
            thread: Some(thread),
        })
    }

    /// Copies started, landed and repeated soon so far.
    pub fn copies(&self) -> (u64, u64, u64) {
        (
            self.shared.started.load(Ordering::Relaxed),
            self.shared.landed.load(Ordering::Relaxed),
            self.shared.repeated.load(Ordering::Relaxed),
        )
    }

    /// Predicted copies started so far, and those of them that their window used.
    pub fn predicted(&self) -> (u64, u64) {
        (
            self.shared.predicted.load(Ordering::Relaxed),
            self.shared.predicted_used.load(Ordering::Relaxed),
        )
    }

    /// Reports the thread's failure, once. After one, nothing is copied any more.
    ///
    /// # Errors
    ///
    /// The failure.
    pub fn check(&self) -> Result<(), CardError> {
        if !self.shared.has_failed.load(Ordering::Acquire) {
            return Ok(());
        }

        Err(lock(&self.shared.failure)
            .take()
            .unwrap_or(CardError::Stopped))
    }

    /// Takes the table that waits for a boundary, if there is one. The caller must put it in force before it
    /// launches the next window, and `launched` is the number of windows launched before that.
    pub fn adopt(&self, launched: u64) -> Option<Proposal> {
        if !self.shared.has_proposal.load(Ordering::Acquire) {
            return None;
        }

        let proposal = lock(&self.shared.proposal).take();
        self.shared.has_proposal.store(false, Ordering::Relaxed);
        self.shared.adopted.store(launched + 1, Ordering::Release);
        proposal
    }

    /// Hands over the oldest running window, which has finished.
    ///
    /// # Errors
    ///
    /// Fails if the thread is gone.
    pub fn finish(&self, finished: Finished) -> Result<(), CardError> {
        self.send(Message::Finished(finished))
    }

    /// Sends a message to the thread.
    ///
    /// # Errors
    ///
    /// Fails if the thread is gone.
    pub fn send(&self, message: Message) -> Result<(), CardError> {
        self.windows
            .as_ref()
            .and_then(|windows| windows.send(message).ok())
            .ok_or(CardError::Stopped)
    }
}

impl Drop for Swapper {
    fn drop(&mut self) {
        // Closing the channel ends the thread, which first waits for its copies.
        self.windows = None;
        if let Some(thread) = self.thread.take() {
            drop(thread.join());
        }
    }
}

impl Guess {
    /// Learns from a finished window, and counts the predicted copies that it used.
    fn learn(&mut self, (window, shared): (&Finished, &Shared)) {
        let per_layer = window.rows * EXPERTS_PER_TOKEN;
        let used = self
            .copied
            .drain(..)
            .filter(|id| {
                window
                    .routes
                    .get(id.layer() * per_layer..(id.layer() + 1) * per_layer)
                    .is_some_and(|picks| {
                        picks
                            .iter()
                            .any(|expert| usize::from(*expert) == id.expert())
                    })
            })
            .count();
        shared
            .predicted_used
            .fetch_add(used as u64, Ordering::Relaxed);
        let Some((tokens, began)) = self.running.take() else {
            return;
        };
        if tokens.len() != window.rows {
            return;
        }

        self.table.learn((&tokens, &window.routes));
        let seconds = began.elapsed().as_secs_f64();
        self.window = if self.window > 0.0 {
            0.875 * self.window + 0.125 * seconds
        } else {
            seconds
        };
    }
}

/// The copies that one window started.
struct Batch {
    /// What they copy.
    loads: Vec<Load>,
    /// Passed once all of them are complete.
    event: Event,
}

/// The thread's own state.
struct Worker {
    /// What both threads see.
    shared: Arc<Shared>,
    /// The card and what is on it.
    setup: SwapSetup,
    /// Copies in flight, in order.
    in_flight: VecDeque<Batch>,
    /// Events to reuse.
    idle_events: Vec<Event>,
    /// The missed experts of a window, reused.
    missed: Vec<ExpertId>,
    /// Experts that left the card above and have not had their chance to be copied here.
    displaced: Vec<ExpertId>,
    /// Whether a proposal was made whose adoption has not been noted yet.
    is_proposed: bool,
    /// Whether copies have landed that no proposal holds yet.
    has_landed: bool,
    /// Windows taken in.
    windows: u64,
    /// The window after which the last copy of each expert was started.
    copied_at: Vec<Option<u64>>,
    /// The prediction, if it is on.
    guess: Option<Guess>,
}

/// What the thread needs to predict.
struct Guess {
    /// How.
    prediction: Prediction,
    /// Whether it copies. Without, it only learns.
    is_on: bool,
    /// What each token took before.
    table: TokenExperts,
    /// The tokens of the window that runs now, and when it began.
    running: Option<(Vec<u32>, Instant)>,
    /// The experts copied for the window that runs now.
    copied: Vec<ExpertId>,
    /// The time from a window's start to the end of its routes, as a running mean, in seconds.
    window: f64,
}

impl Worker {
    /// Works until the channel closes or something fails.
    fn run(&mut self, inbox: &Receiver<Message>) {
        if let Err(error) = self.serve(inbox) {
            *lock(&self.shared.failure) = Some(error);
            self.shared.has_failed.store(true, Ordering::Release);
        }

        // The slots may be freed once this thread is gone.
        drop(self.setup.stream.sync());
    }

    /// [`Self::run`], up to the first failure.
    fn serve(&mut self, inbox: &Receiver<Message>) -> Result<(), CardError> {
        loop {
            let is_waiting = self.is_proposed || !self.in_flight.is_empty();
            let received = if is_waiting {
                inbox.recv_timeout(POLL)
            } else {
                inbox.recv().map_err(RecvTimeoutError::from)
            };
            self.note_adoption();
            match received {
                Ok(Message::Finished(window)) => self.learn(window)?,
                Ok(Message::Begin(tokens)) => {
                    self.collect()?;
                    self.guess(tokens)?;
                }
                Ok(Message::Predict(prediction)) => self.set_prediction(prediction),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
            }

            self.collect()?;
            self.propose();
        }
    }

    /// Notes that the proposed table is in force, so that the slots that left it can become free.
    fn note_adoption(&mut self) {
        let adopted = self.shared.adopted.swap(0, Ordering::Acquire);
        if let Some(launched) = adopted.checked_sub(1) {
            self.setup.residency.adopt(launched);
            self.is_proposed = false;
        }
    }

    /// Takes in a finished window and starts the copies it makes worthwhile.
    fn learn(&mut self, window: Finished) -> Result<(), CardError> {
        if let Some(guess) = &mut self.guess {
            guess.learn((&window, &self.shared));
        }

        let SwapSetup {
            store,
            residency,
            heat,
            copies_per_window,
            ..
        } = &mut self.setup;
        self.windows += 1;
        residency.finish_window();
        heat.advance(window.rows);
        if let Some(above) = window.above {
            self.displaced.extend(heat.set_above(above));
        }

        self.missed.clear();
        let per_layer = window.rows * EXPERTS_PER_TOKEN;
        for (layer, picks) in (0..LAYERS).zip(window.routes.chunks_exact(per_layer)) {
            for id in picks
                .iter()
                .filter_map(|expert| ExpertId::new((layer, usize::from(*expert))))
            {
                heat.touch(id);
                if !residency.is_resident(id) && !heat.is_above(id) && store.holds(id) {
                    self.missed.push(id);
                }
            }
        }

        self.displaced
            .retain(|id| !residency.is_resident(*id) && !heat.is_above(*id) && store.holds(*id));
        self.missed.extend(&self.displaced);
        let loads = residency.plan((heat, &self.missed, *copies_per_window));
        // Those that were not worth a copy now are judged again when a window uses them.
        if loads.len() < *copies_per_window && residency.free_slots() > 0 {
            self.displaced.clear();
        }

        self.start((loads, false))
    }

    /// Starts or stops copying predicted experts.
    fn set_prediction(&mut self, prediction: Option<Prediction>) {
        match (&mut self.guess, prediction) {
            (Some(guess), Some(prediction)) => {
                guess.prediction = prediction;
                guess.is_on = true;
            }
            (Some(guess), None) => guess.is_on = false,
            (None, Some(prediction)) => {
                self.guess = Some(Guess {
                    prediction,
                    is_on: true,
                    table: TokenExperts::default(),
                    running: None,
                    copied: Vec::new(),
                    window: 0.0,
                });
            }
            (None, None) => {}
        }
    }

    /// Copies in the experts that a window that was just launched is likely to use, earliest layer first, as long as each can
    /// land before its layer plans. Each copy is followed on the stream by its entry in the card's table, so that the window
    /// runs the expert on the card from the first layer that plans after it landed. Nothing ever leaves the table here:
    /// that happens at boundaries only, as for every copy.
    fn guess(&mut self, tokens: Vec<u32>) -> Result<(), CardError> {
        let Some(guess) = &mut self.guess else {
            return Ok(());
        };
        let SwapSetup {
            store,
            residency,
            heat,
            ..
        } = &mut self.setup;
        guess.copied.clear();
        let wanted = if guess.is_on && guess.window > 0.0 {
            guess.table.predict((&tokens, guess.prediction.least))
        } else {
            Vec::new()
        };
        guess.running = Some((tokens, Instant::now()));
        if wanted.is_empty() {
            return Ok(());
        }

        let copy = guess.prediction.copy.as_secs_f64();
        // The copies already on the stream go first. Some may have landed: then the estimate is late, never early.
        let waiting: usize = self.in_flight.iter().map(|batch| batch.loads.len()).sum();
        #[allow(clippy::cast_precision_loss, reason = "a few hundred copies")]
        let mut free_at = waiting as f64 * copy;
        let mut loads = Vec::new();
        for (id, _) in wanted {
            #[allow(clippy::cast_precision_loss, reason = "40 layers")]
            let plans = guess.window * (id.layer() as f64 + 0.5) / guess.prediction.layers as f64;
            if free_at + copy > plans || heat.is_above(id) || !store.holds(id) {
                continue;
            }

            // A read from the SSD takes longer than a layer: such an expert is read into RAM for the CPU instead.
            if !store.in_ram(id) {
                store.prefetch(&[id]);
                continue;
            }

            let Some(load) = residency.start_load(id) else {
                continue;
            };
            free_at += copy;
            guess.copied.push(id);
            loads.push(load);
        }

        self.start((loads, true))
    }

    /// Queues copies, each followed by its entry in the table if it is predicted.
    fn start(&mut self, (loads, is_predicted): (Vec<Load>, bool)) -> Result<(), CardError> {
        if loads.is_empty() {
            return Ok(());
        }

        let SwapSetup {
            context,
            store,
            slots,
            stream,
            table,
            stager,
            ..
        } = &mut self.setup;
        let now = self.windows;
        for load in &loads {
            // `learn` only wants experts that the store holds, so every load is copied. One that is not in pinned RAM goes
            // through the stager, read from the SSD here if the cache does not have it.
            let target = (&*stream, &**slots, load.slot as usize * SLOT_STRIDE);
            store
                .copy_to(((load.expert, stager.as_mut()), target))
                .map_err(CardError::from)?;
            if is_predicted {
                // Ordered after the copy on the same stream: a window that reads this entry finds the expert whole.
                stream.write((table, load.expert.index() * size_of::<u32>(), &[load.slot]))?;
            }

            let last = self.copied_at[load.expert.index()].replace(now);
            if last.is_some_and(|last| now - last <= BACK_SOON) {
                self.shared.repeated.fetch_add(1, Ordering::Relaxed);
            }
        }

        let event = match self.idle_events.pop() {
            Some(event) => event,
            None => context.event()?,
        };
        event.record(stream)?;
        self.shared
            .started
            .fetch_add(loads.len() as u64, Ordering::Relaxed);
        if is_predicted {
            self.shared
                .predicted
                .fetch_add(loads.len() as u64, Ordering::Relaxed);
        }

        self.in_flight.push_back(Batch { loads, event });
        Ok(())
    }

    /// Takes in the copies that have landed.
    fn collect(&mut self) -> Result<(), CardError> {
        while let Some(batch) = self.in_flight.front() {
            if !batch.event.is_done()? {
                return Ok(());
            }

            if let Some(Batch { loads, event }) = self.in_flight.pop_front() {
                self.shared
                    .landed
                    .fetch_add(loads.len() as u64, Ordering::Relaxed);
                self.idle_events.push(event);
                self.has_landed = true;
                for load in loads {
                    self.setup.residency.finish_load(load);
                }
            }
        }

        Ok(())
    }

    /// Prepares the next table if copies have landed and the last table is in force.
    fn propose(&mut self) {
        if self.is_proposed || !self.has_landed {
            return;
        }

        self.setup.residency.propose(&self.setup.heat);
        *lock(&self.shared.proposal) = Some(Proposal {
            table: self.setup.residency.table().to_vec(),
            resident: self.setup.residency.resident(),
        });
        self.shared.has_proposal.store(true, Ordering::Release);
        self.is_proposed = true;
        self.has_landed = false;
    }
}
