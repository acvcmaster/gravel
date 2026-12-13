//! The engine's thread: it takes requests into slots and generates their answers together. See "Scheduling" in
//! `docs/spec/batching.md`.

use std::cmp::Reverse;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

use gravel_metrics::{CacheResult, Registry, WindowSize};
use gravel_server::{BackendError, BackendEvent, CancelToken};

use super::answer::{Answer, Next};
use crate::decode::{DecodeError, Finish, GenerationOptions, Step};
use crate::response::ResponseError;
use crate::vision::PromptImages;

/// How often the engine's counters are published while requests run.
const PUBLISH_EVERY: Duration = Duration::from_secs(1);

/// What generates tokens, one sequence in each slot. The card does, and scripts do in tests.
pub trait Runner {
    /// How many sequences can run at once, at least 1.
    fn slots(&self) -> usize;

    /// How many tokens of a prompt with these images a free slot would reuse from its last sequence.
    fn reusable(&self, start: (usize, &[u32], &PromptImages)) -> usize;

    /// Starts a sequence in a slot in place of its last one, without running anything. Returns how many tokens of the
    /// prompt it reuses from that one, which then do not run.
    ///
    /// # Errors
    ///
    /// Fails if the sequence cannot start.
    fn begin(&mut self, start: (usize, &[u32], GenerationOptions)) -> Result<usize, DecodeError>;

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

    /// Puts this token in the place of the slot's last one, which was not run yet. It does not end the sequence, even if
    /// the last one did, unless that was the last one allowed.
    fn replace(&mut self, replaced: (usize, u32));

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

    /// Counts the reused tokens and tells the client. The usage it has so far was sent before the engine had looked.
    fn note_reused(&mut self, (reused, metrics): (usize, &Registry)) -> Result<(), JobError> {
        let memory = &metrics.memory;
        let result = if reused > 0 {
            CacheResult::Hit
        } else {
            CacheResult::Miss
        };
        memory.prefix_cache_lookups.get(result).inc();
        memory.prefix_cache_tokens.add(reused as u64);
        self.answer.set_cached(reused as u64);
        self.send(vec![BackendEvent::Usage(self.answer.usage())])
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
    /// For each slot, how many jobs had been admitted when it last took one.
    taken: Vec<u64>,
    /// Jobs admitted so far.
    admitted: u64,
    /// When the engine's counters were published last.
    published: Instant,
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

    /// The free slot that reuses the most of a prompt. Of those that reuse the same, such as none, it is the one whose
    /// last conversation is the oldest, and the first one while there are unused ones.
    fn best_slot(&self, (prompt, images): (&[u32], &PromptImages)) -> Option<usize> {
        (0..self.jobs.len())
            .filter(|slot| self.jobs[*slot].is_none())
            .max_by_key(|slot| {
                let reused = self.runner.reusable((*slot, prompt, images));
                (reused, Reverse((self.taken[*slot], *slot)))
            })
    }

    /// Takes a job into a free slot, unless nobody waits for it any more.
    fn admit(&mut self, mut job: Job) {
        self.metrics
            .requests
            .queue
            .observe_duration(job.queued.elapsed());
        if job.cancel.is_cancelled() {
            return;
        }

        let Some(slot) = self.best_slot((&job.prompt, &job.options.images)) else {
            return;
        };
        self.admitted += 1;
        self.taken[slot] = self.admitted;
        let start = Instant::now();
        let begun = self
            .runner
            .begin((slot, &job.prompt, job.options.clone()))
            .map_err(JobError::from)
            .and_then(|reused| job.note_reused((reused, self.metrics)));
        job.answer.add_prompt_time(start.elapsed());
        // The first token comes with the end of the prompt, so what it has to be is settled before.
        if let (Ok(()), Some(token)) = (&begun, job.answer.first()) {
            self.runner.force((slot, token));
        }

        self.jobs[slot] = Some(job);
        self.count_active();
        if let Err(error) = begun {
            self.leave((slot, Err(error)));
        }
    }

    /// Publishes the engine's counters.
    fn publish(&mut self) {
        self.runner.publish(self.metrics);
        self.published = Instant::now();
    }

    /// Ends a slot's job.
    fn leave(&mut self, (slot, outcome): (usize, Result<(), JobError>)) {
        self.runner.end(slot);
        self.publish();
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
                self.take((slot, result, self.owed));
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
                    self.take((slot, result, elapsed));
                }
            }
        }

        if self.published.elapsed() >= PUBLISH_EVERY {
            self.publish();
        }
    }

    /// Takes what a slot got, and how long that took.
    fn take(&mut self, (slot, result, elapsed): (usize, Result<Step, DecodeError>, Duration)) {
        let outcome = match result {
            Ok(step) => {
                // Decoding time is the answer's, not the prompt's.
                if let Some(job) = self.jobs[slot].as_mut().filter(|_| step.fed > 0) {
                    job.answer.add_prompt_time(elapsed);
                }

                self.pass_on((slot, step))
            }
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
        let ended = match next {
            // What the text ends is not the engine's reason.
            Next::End => None,
            next => {
                let forced = match next {
                    Next::Force(token) => Some(token),
                    Next::Replace(token, forced) => {
                        // This may go on after a token that had ended the sequence, so the reason is asked for after it.
                        self.runner.replace((slot, token));
                        forced
                    }
                    Next::Continue | Next::End => None,
                };
                if let Some(token) = forced {
                    self.runner.force((slot, token));
                }

                let finish = self.runner.finish(slot);
                if finish.is_none() {
                    return Ok(false);
                }

                finish
            }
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
        taken: vec![0; slots],
        admitted: 0,
        published: Instant::now(),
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
