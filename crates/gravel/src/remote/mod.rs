//! A [`Backend`] over the `OpenAI` API of a running server.

mod body;
mod endpoint;
mod events;
mod http;
mod wire;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use gravel_server::{
    Backend, BackendError, CancelToken, ChatRequest, CompletionRequest, EventStream, ModelInfo,
};

pub use endpoint::Endpoint;
pub use http::Key;

use events::RemoteEvents;
use http::{CONNECT_TIMEOUT, Request};
use wire::Translator;

/// The most bytes in a response that is not a stream.
const MAX_BODY: usize = 256 * 1024 * 1024;

/// Asks for a stream that can be resumed. Servers that cannot do that ignore it.
const RESUMABLE: &str = "x-gravel-resumable: true\r\n";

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
pub struct Link(Arc<LinkState>);

/// The state of a connection.
#[derive(Debug, Default)]
struct LinkState {
    /// Whether it failed for good.
    lost: AtomicBool,
    /// Whether it broke and is being made again.
    reconnecting: AtomicBool,
}

impl Link {
    /// Whether the connection failed in the latest request.
    pub fn is_lost(&self) -> bool {
        self.0.lost.load(Ordering::Relaxed)
    }

    /// Whether the connection broke in the middle of an answer and is being made again.
    pub fn is_reconnecting(&self) -> bool {
        self.0.reconnecting.load(Ordering::Relaxed)
    }

    /// Records whether the connection is being made again.
    fn set_reconnecting(&self, reconnecting: bool) {
        self.0.reconnecting.store(reconnecting, Ordering::Relaxed);
    }

    /// Converts an error, recording its class.
    fn record(&self, error: RemoteError) -> BackendError {
        match error {
            RemoteError::Connection(message) => {
                self.0.lost.store(true, Ordering::Relaxed);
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
    /// Whether to ask for streams that can be resumed.
    resumable: bool,
}

impl RemoteBackend {
    /// Connects to a server and asks for its model, which also checks the address and the key.
    pub fn connect((endpoint, key): (Endpoint, Option<Key>)) -> Result<Self, RemoteError> {
        let request = Request {
            method: "GET",
            path: "/models",
            body: &[],
            key: key.as_ref(),
            headers: "",
            connect: CONNECT_TIMEOUT,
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
            resumable: false,
        })
    }

    /// Sets whether to ask for streams that can be resumed. They are not by default.
    pub fn resumable(self, resumable: bool) -> Self {
        Self { resumable, ..self }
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
            headers: if stream && self.resumable {
                RESUMABLE
            } else {
                ""
            },
            connect: CONNECT_TIMEOUT,
            patience: None,
        };
        let mut response = http::send(&self.endpoint, (&request, &cancel))?;
        if response.status != 200 {
            let body = response.body.read_all(MAX_BODY)?;
            return Err(wire::status_error((response.status, &body), self.key.as_ref()).into());
        }

        let translator = Translator::new(self.key.clone());
        if stream {
            return Ok(Box::new(RemoteEvents::new(
                self,
                (response, translator, cancel),
            )?));
        }

        let mut translator = translator;
        let mut events = translator.events(&response.body.read_all(MAX_BODY)?)?;
        events.push(translator.end());
        Ok(Box::new(events.into_iter()))
    }
}

impl Backend for RemoteBackend {
    fn chat(&self, request: ChatRequest) -> Result<EventStream, BackendError> {
        self.link.0.lost.store(false, Ordering::Relaxed);
        let body = wire::chat_body(&request, &self.info.id)?;
        self.start(("/chat/completions", &body, request.stream, request.cancel))
            .map_err(|error| self.link.record(error))
    }

    fn complete(&self, request: CompletionRequest) -> Result<EventStream, BackendError> {
        self.link.0.lost.store(false, Ordering::Relaxed);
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

#[cfg(test)]
mod tests;
