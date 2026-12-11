//! The engine's thread: it takes requests into slots and generates their answers together. See "Scheduling" in
//! `docs/spec/batching.md`.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

use gravel_metrics::{Registry, WindowSize};
use gravel_server::{BackendError, BackendEvent, CancelToken};

use super::answer::{Answer, Next};
use crate::decode::{DecodeError, Finish, GenerationOptions, Step};
use crate::response::ResponseError;

/// What generates tokens, one sequence in each slot. The card does, and scripts do in tests.
pub trait Runner {
    /// How many sequences can run at once, at least 1.
    fn slots(&self) -> usize;

    /// Drops the last sequence of a slot and starts one, without running anything.
    ///
    /// # Errors
    ///
    /// Fails if the sequence cannot start.
    fn begin(&mut self, start: (usize, &[u32], GenerationOptions)) -> Result<(), DecodeError>;

    /// Whether the next part of the slot's prompt is long enough for a pass of its own.
    fn needs_pass(&self, slot: usize) -> bool;

    /// Runs a pass for a slot that needs one. If others wait for the card, which the flag says, it is a shorter one
    /// that gives the same result in the end.
    ///
    /// # Errors
    ///
    /// Reports a failed pass.
    fn pass(&mut self, pass: (usize, bool)) -> Result<Step, DecodeError>;

    /// Runs one window for these slots, none of which needs a pass, and returns what each got, in the same order. Every
    /// slot that generates gets a row. Prompts share the rest, the first ones first.
    fn step(&mut self, slots: &[usize]) -> Vec<Result<Step, DecodeError>>;

    /// Makes the slot's next token this one.
    fn force(&mut self, forced: (usize, u32));

    /// Why the slot's sequence ended, once it has.
    fn finish(&self, slot: usize) -> Option<Finish>;

    /// Gives up the slot's sequence. Nothing is run for it any more.
    fn end(&mut self, slot: usize);

    /// Publishes the engine's own counters.
    fn publish(&mut self, metrics: &Registry);
}

/// One request, ready to run.
pub struct Job {
    /// The prompt.
    pub prompt: Vec<u32>,
    /// How to generate.
    pub options: GenerationOptions,
    /// Puts the answer together.
    pub answer: Answer,
    /// Raised when the client goes away.
    pub cancel: CancelToken,
    /// Where the events go. Dropping it ends the client's stream.
    pub events: Sender<BackendEvent>,
    /// When the request was queued.
    pub queued: Instant,
}

/// What ends a generation early.
#[derive(Debug, thiserror::Error)]
enum JobError {
    /// Nobody waits for the answer any more.
    #[error("cancelled")]
    Cancelled,
    /// The engine failed.
    #[error(transparent)]
    Decode(#[from] DecodeError),
    /// The tokens could not be turned into text.
    #[error(transparent)]
    Response(#[from] ResponseError),
}

/// What the client gets to see of a failure. The details go to the log.
fn public_error(error: &DecodeError) -> BackendError {
    match error {
        DecodeError::ContextFull { .. } => BackendError::ContextLengthExceeded(error.to_string()),
        DecodeError::Broken => BackendError::Internal(
            "the engine failed earlier and has to be started again".to_owned(),
        ),
        _ => BackendError::Internal("the engine failed while generating".to_owned()),
    }
}

impl Job {
    /// Passes events on, and notices when nobody listens.
    fn send(&self, events: Vec<BackendEvent>) -> Result<(), JobError> {
        for event in events {
            self.events.send(event).map_err(|_| JobError::Cancelled)?;
        }

        Ok(())
    }

    /// Reports how the job failed, if it did.
    fn report(self, outcome: Result<(), JobError>) {
        let error = match outcome {
            Ok(()) | Err(JobError::Cancelled) => return,
            Err(JobError::Decode(error)) => {
                tracing::error!("a generation failed: {error}");
                public_error(&error)
            }
            Err(JobError::Response(error)) => {
                tracing::error!("an answer could not be decoded: {error}");
                BackendError::Internal("the answer could not be decoded".to_owned())
            }
        };
        // Without a listener there is nobody to tell.
        let _ = self.events.send(BackendEvent::Error(error));
    }
}

/// The requests that run, and what they are owed.
struct Scheduler<'a, R> {
    /// Generates.
    runner: &'a mut R,
    /// Counts.
    metrics: &'a Registry,
    /// The job in each slot.
    jobs: Vec<Option<Job>>,
    /// The slot that is first in line for a pass.
    next_pass: usize,
    /// The slot that is first in line for rows of a window.
    next_window: usize,
    /// How long windows may still take before the next pass. A pass sets it to its own time.
    owed: Duration,
}

impl<R: Runner> Scheduler<'_, R> {
    /// The slots with a job, starting at one of them.
    fn active(&self, first: usize) -> Vec<usize> {
        let slots = self.jobs.len();
        (0..slots)
            .map(|index| (first + index) % slots)
            .filter(|slot| self.jobs[*slot].is_some())
            .collect()
    }

    /// Takes a job into a free slot, unless nobody waits for it any more.
    fn admit(&mut self, job: Job) {
        self.metrics
            .requests
            .queue
            .observe_duration(job.queued.elapsed());
        if job.cancel.is_cancelled() {
            return;
        }

        let Some(slot) = self.jobs.iter().position(Option::is_none) else {
            return;
        };
        let begun = self.runner.begin((slot, &job.prompt, job.options.clone()));
        self.jobs[slot] = Some(job);
        if let Err(error) = begun {
            self.leave((slot, Err(error.into())));
        }

        self.count_active();
    }

    /// Ends a slot's job.
    fn leave(&mut self, (slot, outcome): (usize, Result<(), JobError>)) {
        self.runner.end(slot);
        self.runner.publish(self.metrics);
        if let Some(job) = self.jobs[slot].take() {
            job.report(outcome);
        }

        self.count_active();
    }

    /// Publishes how many slots are in use.
    fn count_active(&self) {
        let active = self.jobs.iter().flatten().count();
        self.metrics
            .pipeline
            .slots_active
            .set(i64::try_from(active).unwrap_or(i64::MAX));
    }

    /// Ends the jobs that nobody waits for.
    fn drop_cancelled(&mut self) {
        for slot in self.active(0) {
            let is_cancelled = self.jobs[slot]
                .as_ref()
                .is_some_and(|job| job.cancel.is_cancelled());
            if is_cancelled {
                self.leave((slot, Err(JobError::Cancelled)));
            }
        }
    }

    /// Runs the next piece of work: a pass for one slot or a window for all the others.
    ///
    /// After a pass the others get windows for as long as it took. Nobody waits longer than that, and the slots that
    /// need passes take turns.
    fn work(&mut self) {
        let slots = self.jobs.len();
        let passing = self
            .active(self.next_pass)
            .into_iter()
            .find(|slot| self.runner.needs_pass(*slot));
        let mut others = self.active(self.next_window);
        others.retain(|slot| !self.runner.needs_pass(*slot));
        let start = Instant::now();
        match passing {
            Some(slot) if others.is_empty() || self.owed.is_zero() => {
                self.next_pass = (slot + 1) % slots;
                let result = self.runner.pass((slot, !others.is_empty()));
                self.owed = start.elapsed();
                self.take((slot, result));
            }
            _ => {
                self.next_window = (self.next_window + 1) % slots;
                let results = self.runner.step(&others);
                let elapsed = start.elapsed();
                self.owed = self.owed.saturating_sub(elapsed);
                let rows = results.iter().flatten().map(|step| step.rows).sum();
                if rows > 0 {
                    let windows = &self.metrics.pipeline.window_duration;
                    windows.get(WindowSize::new(rows)).observe_duration(elapsed);
                }

                for (slot, result) in others.into_iter().zip(results) {
                    self.take((slot, result));
                }
            }
        }
    }

    /// Takes what a slot got.
    fn take(&mut self, (slot, result): (usize, Result<Step, DecodeError>)) {
        let outcome = match result {
            Ok(step) => self.pass_on((slot, step)),
            Err(error) => Err(error.into()),
        };
        match outcome {
            Ok(false) => {}
            Ok(true) => self.leave((slot, Ok(()))),
            Err(error) => self.leave((slot, Err(error))),
        }
    }

    /// Passes a slot's token on. Returns whether its answer is complete.
    fn pass_on(&mut self, (slot, step): (usize, Step)) -> Result<bool, JobError> {
        let pipeline = &self.metrics.pipeline;
        pipeline.prefill_tokens.add(step.fed as u64);
        let (Some(token), Some(job)) = (step.token, self.jobs[slot].as_mut()) else {
            return Ok(false);
        };
        pipeline.decode_tokens.inc();
        let (events, next) = job.answer.push(token)?;
        job.send(events)?;
        // What the text ends is not the engine's reason.
        let finish = self.runner.finish(slot);
        let ended = match next {
            Next::End => None,
            Next::Continue | Next::Force(_) if finish.is_some() => finish,
            Next::Force(token) => {
                self.runner.force((slot, token));
                return Ok(false);
            }
            Next::Continue => return Ok(false),
        };
        let events = job.answer.finish(ended)?;
        job.send(events)?;
        Ok(true)
    }
}

/// Runs jobs until the queue's other end is gone and all of them are done.
pub fn work(runner: &mut impl Runner, (queue, metrics): (&Receiver<Job>, &Arc<Registry>)) {
    let slots = runner.slots().max(1);
    let mut scheduler = Scheduler {
        runner,
        metrics,
        jobs: (0..slots).map(|_| None).collect(),
        next_pass: 0,
        next_window: 0,
        owed: Duration::ZERO,
    };
    let mut is_open = true;
    loop {
        scheduler.drop_cancelled();
        while is_open && scheduler.jobs.iter().any(Option::is_none) {
            let is_idle = scheduler.jobs.iter().all(Option::is_none);
            let job = if is_idle {
                queue.recv().map_err(|_| TryRecvError::Disconnected)
            } else {
                queue.try_recv()
            };
            match job {
                Ok(job) => scheduler.admit(job),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => is_open = false,
            }
        }

        if scheduler.jobs.iter().all(Option::is_none) {
            return;
        }

        scheduler.work();
    }
}
