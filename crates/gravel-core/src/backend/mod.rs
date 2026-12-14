//! The engine as the server and the command line see it: a [`Backend`] in this process.
//!
//! One thread owns the engine and runs as many requests at a time as it has slots. Requests are rendered and checked
//! on the caller's thread, so that a refused one never waits, and then queue for a slot.

mod answer;
mod card;
mod forced_call;
mod images;
mod probe;
mod prompt;
mod requests;
mod stop;
mod worker;

use std::sync::Arc;
use std::sync::mpsc::{
    Receiver, RecvTimeoutError, SyncSender, TrySendError, channel, sync_channel,
};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gravel_metrics::Registry;
use gravel_model::identity::{ModelName, NameError};
use gravel_model::pack::{Pack, SectionKind};
use gravel_server::{
    Backend, BackendError, BackendEvent, CancelToken, ChatRequest, CompletionRequest, EventStream,
    ModelInfo, Sampling,
};
use gravel_tokenizer::{Tokenizer, TokenizerAssets, TokenizerError};

pub use answer::{Answer, AnswerOptions, Next};
pub use card::{CardOptions, CardRunner, PeerOptions};
pub use gravel_sys::nvml::Telemetry;
pub use probe::GpuProbe;
pub use requests::RequestSettings;
pub use worker::Runner;

use crate::cpu::CpuRunner;
use crate::decode::DecodeError;
pub use crate::decode::Step;
use crate::vision::ImageFile;
use prompt::Room;
use worker::{Job, work};

/// How often a waiting stream looks at its cancel token.
const CANCEL_POLL: Duration = Duration::from_millis(50);

/// Why the engine could not start.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    /// The pack could not be read.
    #[error("cannot read the pack")]
    Pack(#[from] gravel_model::safetensors::Error),
    /// The pack lacks a file of the tokenizer.
    #[error("the pack has no {0}")]
    MissingFile(&'static str),
    /// The model id to report is not a valid one.
    #[error(transparent)]
    ModelName(#[from] NameError),
    /// The tokenizer's files are not valid.
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
    /// The model could not be loaded.
    #[error(transparent)]
    Decode(#[from] DecodeError),
    /// The engine's thread could not start.
    #[error("cannot start the engine's thread")]
    Thread(#[from] std::io::Error),
    /// The engine's thread ended while it was loading.
    #[error("the engine's thread ended while it was loading")]
    Lost,
}

/// The name to report: the pack's, with the id that the settings give instead, if any.
fn served_name((pack, id): (&ModelName, Option<&str>)) -> Result<ModelName, NameError> {
    match id {
        Some(id) => pack.with_id(id),
        None => Ok(pack.clone()),
    }
}

/// Loads the tokenizer from the pack's copy of the checkpoint's files.
fn load_tokenizer(pack: &Pack) -> Result<Tokenizer, LoadError> {
    let read = |name: &'static str| -> Result<Vec<u8>, LoadError> {
        let location = pack
            .tensor((SectionKind::Blobs, name))
            .ok_or(LoadError::MissingFile(name))?;
        let length = usize::try_from(location.range.length).unwrap_or(usize::MAX);
        let mut bytes = vec![0; length];
        pack.read((location.range.offset, &mut bytes))?;
        Ok(bytes)
    };
    Ok(Tokenizer::load(TokenizerAssets {
        tiktoken_model: &read("tiktoken.model")?,
        tokenizer_config: &read("tokenizer_config.json")?,
    })?)
}

/// The model in this process.
pub struct EngineBackend {
    /// The tokenizer.
    tokenizer: Arc<Tokenizer>,
    /// Tokens of context.
    context: usize,
    /// How requests are treated.
    settings: RequestSettings,
    /// The name that the APIs report.
    model: ModelName,
    /// The queue. `None` only while dropping.
    jobs: Option<SyncSender<Job>>,
    /// The engine's thread. `None` only while dropping.
    thread: Option<JoinHandle<()>>,
}

impl EngineBackend {
    /// Loads the model on a card, or on the CPU alone without one (`crate::cpu`), and returns when it can answer. On a
    /// card it pins 18 GB of RAM.
    ///
    /// # Errors
    ///
    /// Fails if the model does not fit, with the numbers, and reports any failure of the pack, the drive
    /// or the driver.
    pub fn load((options, metrics): (CardOptions, Arc<Registry>)) -> Result<Self, LoadError> {
        let pack = Pack::open(&options.pack)?;
        let tokenizer = Arc::new(load_tokenizer(&pack)?);
        let settings = options.requests.clone();
        let model = served_name((pack.model_name(), settings.model_id.as_deref()))?;
        let counters = Arc::clone(&metrics);
        if options.card.is_none() {
            let make = move || {
                let runner = CpuRunner::load((&options, &pack))?;
                runner.publish_plan(&counters);
                let context = runner.context();
                Ok((runner, context))
            };
            return Self::start((tokenizer, metrics, settings, model), make);
        }

        let make = move || {
            let runner = CardRunner::load((&options, &pack))?;
            runner.publish_plan(&counters);
            let context = runner.context();
            Ok((runner, context))
        };
        Self::start((tokenizer, metrics, settings, model), make)
    }

    /// Starts a backend over any source of tokens, with the default settings for requests and name. `make` is that of
    /// [`Self::start`].
    ///
    /// # Errors
    ///
    /// As [`Self::start`].
    pub fn with_runner<R, F>(
        (tokenizer, metrics): (Arc<Tokenizer>, Arc<Registry>),
        make: F,
    ) -> Result<Self, LoadError>
    where
        R: Runner,
        F: FnOnce() -> Result<(R, usize), DecodeError> + Send + 'static,
    {
        let settings = RequestSettings::default();
        Self::start((tokenizer, metrics, settings, ModelName::default()), make)
    }

    /// Starts a backend over any source of tokens, which reports `model`. `make` runs on the engine's thread and
    /// returns the source and its context.
    ///
    /// # Errors
    ///
    /// Fails if `make` does or the thread cannot start.
    pub fn start<R, F>(
        (tokenizer, metrics, settings, model): (
            Arc<Tokenizer>,
            Arc<Registry>,
            RequestSettings,
            ModelName,
        ),
        make: F,
    ) -> Result<Self, LoadError>
    where
        R: Runner,
        F: FnOnce() -> Result<(R, usize), DecodeError> + Send + 'static,
    {
        let (jobs, queue) = sync_channel(settings.queue);
        let (ready, loaded) = channel();
        let thread = std::thread::Builder::new()
            .name("gravel-engine".to_owned())
            .spawn(move || {
                let mut runner = match make() {
                    Ok((runner, context)) => {
                        let _ = ready.send(Ok(context));
                        runner
                    }
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                work(&mut runner, (&queue, &metrics));
            })?;
        let context = loaded.recv().map_err(|_| LoadError::Lost)??;
        Ok(Self {
            tokenizer,
            context,
            settings,
            model,
            jobs: Some(jobs),
            thread: Some(thread),
        })
    }

    /// Queues a request that was rendered.
    fn submit(
        &self,
        (prompt, options, request): ((Vec<u32>, &[ImageFile]), AnswerOptions, Limits<'_>),
    ) -> Result<EventStream, BackendError> {
        let (prompt, files) = prompt;
        let room = Room {
            prompt: prompt.len(),
            max_tokens: request.max_tokens,
            context: self.context,
            default: self.settings.max_tokens,
        };
        let sampling = (request.sampling, &self.settings.sampling);
        let mut generation = prompt::options(sampling, room)?;
        generation.images = images::prepare((&prompt, files))?;
        let answer = Answer::new(&self.tokenizer, options);
        let first = BackendEvent::Usage(answer.usage());
        let (events, received) = channel();
        let job = Job {
            prompt,
            options: generation,
            answer,
            cancel: request.cancel.clone(),
            events,
            queued: Instant::now(),
        };
        let gone = || BackendError::Internal("the engine has stopped".to_owned());
        self.jobs
            .as_ref()
            .ok_or_else(gone)?
            .try_send(job)
            .map_err(|error| match error {
                TrySendError::Full(_) => BackendError::Overloaded(format!(
                    "{} requests are already waiting: try again later",
                    self.settings.queue
                )),
                TrySendError::Disconnected(_) => gone(),
            })?;
        Ok(Box::new(Events {
            first: Some(first),
            received,
            cancel: request.cancel.clone(),
            ended: false,
        }))
    }
}

/// What both kinds of request limit.
#[derive(Clone, Copy)]
struct Limits<'a> {
    /// The sampling parameters.
    sampling: &'a Sampling,
    /// The most tokens to generate.
    max_tokens: Option<u32>,
    /// Raised when the client goes away.
    cancel: &'a CancelToken,
}

impl Backend for EngineBackend {
    fn chat(&self, request: ChatRequest) -> Result<EventStream, BackendError> {
        let rendered = prompt::chat((&self.tokenizer, &self.settings), &request)?;
        let options = AnswerOptions {
            parser: Some(rendered.parser),
            stream: request.stream,
            stop: request.stop,
            single_call: rendered.single_call,
            required_call: rendered.required_call,
            reasoning_budget: request.reasoning_budget_tokens,
            prompt_tokens: rendered.tokens.len() as u64,
        };
        let limits = Limits {
            sampling: &request.sampling,
            max_tokens: request.max_tokens,
            cancel: &request.cancel,
        };
        self.submit(((rendered.tokens, &rendered.images), options, limits))
    }

    fn complete(&self, request: CompletionRequest) -> Result<EventStream, BackendError> {
        let tokens = self.tokenizer.encode_text(&request.prompt);
        let options = AnswerOptions {
            parser: None,
            stream: request.stream,
            stop: request.stop,
            single_call: false,
            required_call: Vec::new(),
            reasoning_budget: None,
            prompt_tokens: tokens.len() as u64,
        };
        let limits = Limits {
            sampling: &request.sampling,
            max_tokens: request.max_tokens,
            cancel: &request.cancel,
        };
        self.submit(((tokens, &[]), options, limits))
    }

    fn count_tokens(&self, request: &ChatRequest) -> Result<u64, BackendError> {
        Ok(prompt::chat((&self.tokenizer, &self.settings), request)?
            .tokens
            .len() as u64)
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            id: self.model.id().to_owned(),
            created: 0,
            owned_by: self.model.owned_by().to_owned(),
            context_length: self.context as u64,
            supports_response_format: false,
        }
    }
}

impl Drop for EngineBackend {
    /// Waits for the engine to finish what is queued. Cancel the requests first to make that short.
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The events of one request.
struct Events {
    /// The prompt's counts, known before the engine is free.
    first: Option<BackendEvent>,
    /// The engine's events.
    received: Receiver<BackendEvent>,
    /// The request's token.
    cancel: CancelToken,
    /// Whether the last event is out.
    ended: bool,
}

impl Iterator for Events {
    type Item = BackendEvent;

    fn next(&mut self) -> Option<BackendEvent> {
        if self.ended {
            return None;
        }

        if let Some(first) = self.first.take() {
            return Some(first);
        }

        loop {
            if self.cancel.is_cancelled() {
                self.ended = true;
                return None;
            }

            match self.received.recv_timeout(CANCEL_POLL) {
                Ok(event) => {
                    self.ended = matches!(event, BackendEvent::Finish(_) | BackendEvent::Error(_));
                    return Some(event);
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    self.ended = true;
                    let lost = BackendError::Internal("the engine has stopped".to_owned());
                    return (!self.cancel.is_cancelled()).then_some(BackendEvent::Error(lost));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod served_name {
        use super::*;

        #[test]
        fn is_the_packs_without_an_id_of_its_own() {
            let pack = ModelName::new(("swift-qwen4-35b-a3b", "UkisAI")).unwrap();
            assert_eq!(served_name((&pack, None)), Ok(pack));
        }

        #[test]
        fn takes_the_id_of_the_settings_and_keeps_the_owner() {
            let pack = ModelName::new(("swift-qwen4-35b-a3b", "UkisAI")).unwrap();
            let name = served_name((&pack, Some("swift"))).unwrap();
            assert_eq!((name.id(), name.owned_by()), ("swift", "UkisAI"));
        }

        #[test]
        fn refuses_a_bad_id() {
            assert!(served_name((&ModelName::default(), Some("Not Valid"))).is_err());
        }
    }
}
