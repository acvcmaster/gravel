//! A [`Backend`] over the `OpenAI` API of a running server.

mod body;
mod endpoint;
mod http;
mod wire;

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use gravel_server::{
    Backend, BackendError, BackendEvent, CancelToken, ChatRequest, CompletionRequest, EventStream,
    ModelInfo,
};

pub use endpoint::Endpoint;
pub use http::Key;

use body::EventParser;
use http::{Body, Request, Response};
use wire::Translator;

/// The most bytes in a response that is not a stream.
const MAX_BODY: usize = 256 * 1024 * 1024;

/// How long the server may take to name its model, which needs no generation.
const MODEL_PATIENCE: Duration = Duration::from_secs(10);

/// A failure of the remote client.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum RemoteError {
    /// The server could not be reached, or the connection was lost.
    #[error("{0}")]
    Connection(String),
    /// The server answered with an error, or the request was cancelled.
    #[error(transparent)]
    Backend(#[from] BackendError),
}

/// Tells whether a backend's failure was one of the connection, which [`BackendError`] cannot say.
/// Clones share the flag. A backend without a connection just never raises it.
#[derive(Clone, Debug, Default)]
pub struct Link(Arc<AtomicBool>);

impl Link {
    /// Whether the connection failed in the latest request.
    pub fn is_lost(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    /// Converts an error, recording its class.
    fn record(&self, error: RemoteError) -> BackendError {
        match error {
            RemoteError::Connection(message) => {
                self.0.store(true, Ordering::Relaxed);
                BackendError::Internal(message)
            }
            RemoteError::Backend(error) => error,
        }
    }
}

/// A server, as a backend.
#[derive(Debug)]
pub struct RemoteBackend {
    /// Where the server is.
    endpoint: Endpoint,
    /// The API key.
    key: Option<Key>,
    /// The model it serves.
    info: ModelInfo,
    /// The state of the connection.
    link: Link,
}

impl RemoteBackend {
    /// Connects to a server and asks for its model, which also checks the address and the key.
    pub fn connect((endpoint, key): (Endpoint, Option<Key>)) -> Result<Self, RemoteError> {
        let request = Request {
            method: "GET",
            path: "/models",
            body: &[],
            key: key.as_ref(),
            patience: Some(MODEL_PATIENCE),
        };
        let mut response = http::send(&endpoint, (&request, &CancelToken::new()))?;
        let body = response.body.read_all(MAX_BODY)?;
        if response.status != 200 {
            return Err(wire::status_error((response.status, &body), key.as_ref()).into());
        }

        let info = wire::model_info(&body)?;
        Ok(Self {
            endpoint,
            key,
            info,
            link: Link::default(),
        })
    }

    /// The state of the connection.
    pub fn link(&self) -> Link {
        self.link.clone()
    }

    /// Starts a generation.
    fn start(
        &self,
        (path, body, stream, cancel): (&str, &[u8], bool, CancelToken),
    ) -> Result<EventStream, RemoteError> {
        let request = Request {
            method: "POST",
            path,
            body,
            key: self.key.as_ref(),
            patience: None,
        };
        let mut response = http::send(&self.endpoint, (&request, &cancel))?;
        if response.status != 200 {
            let body = response.body.read_all(MAX_BODY)?;
            return Err(wire::status_error((response.status, &body), self.key.as_ref()).into());
        }

        let mut translator = Translator::new(self.key.clone());
        if !stream {
            let mut events = translator.events(&response.body.read_all(MAX_BODY)?)?;
            events.push(translator.end());
            return Ok(Box::new(events.into_iter()));
        }

        let Response {
            content_type, body, ..
        } = response;
        if !content_type.starts_with("text/event-stream") {
            return Err(wire::unexpected("it is not an event stream").into());
        }

        Ok(Box::new(RemoteEvents {
            body: Some(body),
            parser: EventParser::default(),
            translator,
            ready: VecDeque::new(),
            cancel,
            link: self.link.clone(),
        }))
    }
}

impl Backend for RemoteBackend {
    fn chat(&self, request: ChatRequest) -> Result<EventStream, BackendError> {
        self.link.0.store(false, Ordering::Relaxed);
        let body = wire::chat_body(&request, &self.info.id)?;
        self.start(("/chat/completions", &body, request.stream, request.cancel))
            .map_err(|error| self.link.record(error))
    }

    fn complete(&self, request: CompletionRequest) -> Result<EventStream, BackendError> {
        self.link.0.store(false, Ordering::Relaxed);
        let body = wire::completion_body(&request, &self.info.id);
        self.start(("/completions", &body, request.stream, request.cancel))
            .map_err(|error| self.link.record(error))
    }

    fn count_tokens(&self, _request: &ChatRequest) -> Result<u64, BackendError> {
        Err(BackendError::InvalidRequest {
            message: "the OpenAI API of a server cannot count tokens".to_owned(),
            param: None,
        })
    }

    fn model_info(&self) -> ModelInfo {
        self.info.clone()
    }
}

/// The events of a streamed response.
struct RemoteEvents {
    /// The response, until it ends. Dropping it closes the connection, which is how the server
    /// learns of a cancellation.
    body: Option<Body>,
    /// Splits the events out of the body.
    parser: EventParser,
    /// Reads the events.
    translator: Translator,
    /// Events that are due.
    ready: VecDeque<BackendEvent>,
    /// The request's token.
    cancel: CancelToken,
    /// The state of the connection.
    link: Link,
}

impl RemoteEvents {
    /// Ends the stream with its last event, closing the connection.
    fn end(&mut self, last: BackendEvent) {
        self.ready.push_back(last);
        self.body = None;
    }

    /// Ends the stream with the finish reason, or with an error if there was none.
    fn finish(&mut self) {
        let last = self.translator.end();
        self.end(last);
    }

    /// Takes in decoded bytes.
    fn take_in(&mut self, bytes: &[u8]) -> Result<(), BackendError> {
        for data in self.parser.push(bytes).map_err(BackendError::Internal)? {
            if data.trim() == "[DONE]" {
                self.finish();
                return Ok(());
            }

            self.ready.extend(self.translator.events(data.as_bytes())?);
        }

        Ok(())
    }

    /// Reads once from the server.
    fn advance(&mut self) {
        let Some(body) = &mut self.body else {
            return;
        };
        let result = match body.read() {
            Ok(Some(bytes)) => self.take_in(&bytes),
            // If the connection breaks after the finish reason, the answer is complete: only the usage
            // and the end marker can be missing.
            Err(RemoteError::Connection(_)) if self.translator.has_finish() => {
                self.finish();
                Ok(())
            }
            Ok(None) => {
                self.finish();
                Ok(())
            }
            Err(error) => Err(self.link.record(error)),
        };
        if let Err(error) = result {
            self.end(BackendEvent::Error(error));
        }
    }
}

impl Iterator for RemoteEvents {
    type Item = BackendEvent;

    fn next(&mut self) -> Option<BackendEvent> {
        loop {
            if self.cancel.is_cancelled() {
                self.body = None;
                return None;
            }

            if let Some(event) = self.ready.pop_front() {
                return Some(event);
            }

            self.body.as_ref()?;
            self.advance();
        }
    }
}

#[cfg(test)]
mod tests;
