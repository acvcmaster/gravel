//! The engine's thread: it takes one request after another and generates its answer.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, Instant};

use gravel_metrics::{CacheResult, Registry, WindowSize};
use gravel_server::{BackendError, BackendEvent, CancelToken};

use super::answer::{Answer, Next};
use crate::decode::{DecodeError, Finish, GenerationOptions, WINDOW_ROWS};
use crate::response::ResponseError;

/// How often a long request publishes the engine's counters.
const PUBLISH_EVERY: Duration = Duration::from_secs(1);

/// What generates tokens, one sequence at a time. The card does, and scripts do in tests.
pub trait Runner {
    /// Starts a sequence in place of the last one, without running anything. Returns how many tokens of the prompt it
    /// reuses from that one, which [`Self::feed`] then does not run.
    ///
    /// # Errors
    ///
    /// Fails if the sequence cannot start.
    fn begin(&mut self, start: (&[u32], GenerationOptions)) -> Result<usize, DecodeError>;

    /// Runs the next part of what is left of the prompt and returns its tokens, or `None` after the last.
    ///
    /// # Errors
    ///
    /// Reports a failed window.
    fn feed(&mut self) -> Result<Option<usize>, DecodeError>;

    /// Generates the next token, or `None` after the last.
    ///
    /// # Errors
    ///
    /// Reports a failed window.
    fn next_token(&mut self) -> Result<Option<u32>, DecodeError>;

    /// Makes the next token this one.
    fn force(&mut self, token: u32);

    /// Puts this token in the place of the last one, which was not run yet. It does not end the sequence, even if
    /// the last one did, unless that was the last one allowed.
    fn replace(&mut self, token: u32);

    /// Rows of the window that the last token came from, or 0 if it came from the same window as the token before it, as
    /// drafted tokens do.
    fn window_rows(&self) -> usize {
        1
    }

    /// Why the sequence ended, once it has.
    fn finish(&self) -> Option<Finish>;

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

/// One job being run.
struct Run<'a, R> {
    /// Generates.
    runner: &'a mut R,
    /// Counts.
    metrics: &'a Registry,
    /// The job.
    job: Job,
    /// When the engine's counters were published last.
    published: Instant,
}

impl<R: Runner> Run<'_, R> {
    /// Passes events on, and notices when nobody listens.
    fn send(&self, events: Vec<BackendEvent>) -> Result<(), JobError> {
        for event in events {
            self.job
                .events
                .send(event)
                .map_err(|_| JobError::Cancelled)?;
        }

        Ok(())
    }

    /// Stops if the client went away.
    fn check_cancel(&self) -> Result<(), JobError> {
        if self.job.cancel.is_cancelled() {
            return Err(JobError::Cancelled);
        }

        Ok(())
    }

    /// Publishes the engine's counters if it is time to.
    fn publish_if_due(&mut self) {
        if self.published.elapsed() >= PUBLISH_EVERY {
            self.runner.publish(self.metrics);
            self.published = Instant::now();
        }
    }

    /// Records a window.
    fn count_window(&self, (rows, start): (usize, Instant)) {
        let windows = &self.metrics.pipeline.window_duration;
        windows
            .get(WindowSize::new(rows))
            .observe_duration(start.elapsed());
    }

    /// Counts the reused tokens and tells the client. The usage it has so far was sent before the engine had looked.
    fn note_reused(&mut self, reused: usize) -> Result<(), JobError> {
        let memory = &self.metrics.memory;
        let result = if reused > 0 {
            CacheResult::Hit
        } else {
            CacheResult::Miss
        };
        memory.prefix_cache_lookups.get(result).inc();
        memory.prefix_cache_tokens.add(reused as u64);
        self.job.answer.set_cached(reused as u64);
        self.send(vec![BackendEvent::Usage(self.job.answer.usage())])
    }

    /// Feeds the prompt.
    fn prefill(&mut self) -> Result<(), JobError> {
        let reused = self
            .runner
            .begin((&self.job.prompt, self.job.options.clone()))?;
        self.note_reused(reused)?;
        let pipeline = &self.metrics.pipeline;
        loop {
            self.check_cancel()?;
            let window = Instant::now();
            let Some(rows) = self.runner.feed()? else {
                break;
            };
            // A pass of the prompt path is not a window.
            if rows <= WINDOW_ROWS {
                self.count_window((rows, window));
            }

            pipeline.prefill_tokens.add(rows as u64);
            self.publish_if_due();
        }

        Ok(())
    }

    /// Generates the answer.
    fn decode(&mut self) -> Result<(), JobError> {
        let pipeline = &self.metrics.pipeline;
        let mut ended = false;
        let mut generated = 0;
        if let Some(token) = self.job.answer.first() {
            self.runner.force(token);
        }

        while !ended {
            self.check_cancel()?;
            let window = Instant::now();
            let Some(token) = self.runner.next_token()? else {
                break;
            };
            // The first token comes from the prompt's last window.
            let rows = self.runner.window_rows();
            if generated > 0 && rows > 0 {
                self.count_window((rows, window));
            }

            generated += 1;
            pipeline.decode_tokens.inc();
            self.publish_if_due();
            let (events, next) = self.job.answer.push(token)?;
            self.send(events)?;
            match next {
                Next::Continue => {}
                Next::Force(token) => self.runner.force(token),
                Next::Replace(token, next) => {
                    self.runner.replace(token);
                    if let Some(next) = next {
                        self.runner.force(next);
                    }
                }
                Next::End => ended = true,
            }
        }

        let finish = self.runner.finish().filter(|_| !ended);
        let events = self.job.answer.finish(finish)?;
        self.send(events)
    }

    /// Runs the job and reports how it failed, if it did.
    fn run(mut self) {
        let outcome = self
            .check_cancel()
            .and_then(|()| self.prefill())
            .and_then(|()| self.decode());
        self.runner.publish(self.metrics);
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
        let _ = self.job.events.send(BackendEvent::Error(error));
    }
}

/// Runs jobs until the queue's other end is gone.
pub fn work(runner: &mut impl Runner, (jobs, metrics): (&Receiver<Job>, &Arc<Registry>)) {
    let slots = &metrics.pipeline.slots_active;
    for job in jobs {
        metrics
            .requests
            .queue
            .observe_duration(job.queued.elapsed());
        slots.set(1);
        Run {
            runner: &mut *runner,
            metrics,
            job,
            published: Instant::now(),
        }
        .run();
        slots.set(0);
    }
}
