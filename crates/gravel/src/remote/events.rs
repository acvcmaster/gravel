//! The events of a streamed answer, across lost connections if the server can resume it.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use gravel_server::{BackendError, BackendEvent, CancelToken};

use super::body::EventParser;
use super::http::{self, Body, Key, Request, Response};
use super::wire::{self, Translator};
use super::{Endpoint, Link, RemoteBackend, RemoteError};

/// How long to try to get back to a stream without receiving anything new.
const RESUME_PATIENCE: Duration = Duration::from_secs(30);

/// How long one attempt may take to connect, and then to be answered.
const ATTEMPT: Duration = Duration::from_secs(2);

/// The pause after the first failed attempt. It doubles with each one.
const FIRST_PAUSE: Duration = Duration::from_millis(100);

/// The longest pause between attempts.
const MAX_PAUSE: Duration = Duration::from_secs(2);

/// How often a pause looks at the cancel token.
const POLL: Duration = Duration::from_millis(20);

/// How long a resumable stream may be silent, which is more than two keep-alive frames. Coming back costs
/// nothing, so this can be short.
const STALL: Duration = Duration::from_secs(40);

/// How long to try to tell the server to stop, at each step. A command that was interrupted has half a second
/// to end.
const STOP_PATIENCE: Duration = Duration::from_millis(200);

/// A connection that was lost, and is not yet proved to work again by a new event.
#[derive(Debug)]
struct Outage {
    /// When it was lost.
    since: Instant,
    /// How long to wait before the next attempt.
    pause: Duration,
}

/// The events of a streamed response.
pub struct RemoteEvents {
    /// The response, until it ends. Closing the connection stops the generation, unless it is resumable.
    body: Option<Body>,
    /// The stream's id, while the server may still be at work on it for us.
    stream_id: Option<String>,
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
    /// The outage, if there is one.
    outage: Option<Outage>,
    /// Where the server is.
    endpoint: Endpoint,
    /// The API key.
    key: Option<Key>,
}

/// Checks that a response is an event stream, and takes what is needed of it.
fn open(response: Response) -> Result<(Body, Option<String>), BackendError> {
    let Response {
        content_type,
        stream_id,
        mut body,
        ..
    } = response;
    if !content_type.starts_with("text/event-stream") {
        return Err(wire::unexpected("it is not an event stream"));
    }

    if stream_id.is_some() {
        body.set_stall(STALL);
    }

    Ok((body, stream_id))
}

impl RemoteEvents {
    /// Starts reading a successful response.
    pub fn new(
        backend: &RemoteBackend,
        (response, translator, cancel): (Response, Translator, CancelToken),
    ) -> Result<Self, BackendError> {
        let (body, stream_id) = open(response)?;
        Ok(Self {
            body: Some(body),
            stream_id,
            parser: EventParser::default(),
            translator,
            ready: VecDeque::new(),
            cancel,
            link: backend.link.clone(),
            outage: None,
            endpoint: backend.endpoint.clone(),
            key: backend.key.clone(),
        })
    }

    /// Ends the stream with its last event, closing the connection.
    fn end(&mut self, last: BackendEvent) {
        if matches!(last, BackendEvent::Finish(_)) {
            self.stream_id = None;
        }

        self.ready.push_back(last);
        self.stop();
    }

    /// Closes the connection, and tells the server to stop if it would go on without us. If that fails,
    /// the server stops by itself after a while.
    fn stop(&mut self) {
        self.body = None;
        let Some(id) = self.stream_id.take() else {
            return;
        };
        let request = Request {
            method: "DELETE",
            path: &format!("/streams/{id}"),
            body: &[],
            key: self.key.as_ref(),
            headers: "",
            connect: STOP_PATIENCE,
            patience: Some(STOP_PATIENCE),
        };
        // The request's own token may be raised already.
        if let Err(error) = http::send(&self.endpoint, (&request, &CancelToken::new())) {
            tracing::debug!("cannot tell the server to stop: {error}");
        }
    }

    /// Ends the stream with the finish reason, or with an error if there was none.
    fn finish(&mut self) {
        let last = self.translator.end();
        self.end(last);
    }

    /// Takes in decoded bytes.
    fn take_in(&mut self, bytes: &[u8]) -> Result<(), BackendError> {
        for data in self.parser.push(bytes).map_err(BackendError::Internal)? {
            self.outage = None;
            if data.trim() == "[DONE]" {
                self.finish();
                return Ok(());
            }

            self.ready.extend(self.translator.events(data.as_bytes())?);
        }

        Ok(())
    }

    /// Waits, unless the request is cancelled. Returns whether it is not.
    fn pause(&self, length: Duration) -> bool {
        let start = Instant::now();
        while !self.cancel.is_cancelled() && start.elapsed() < length {
            std::thread::sleep(POLL);
        }

        !self.cancel.is_cancelled()
    }

    /// Asks once for the rest of a stream. `Ok(None)` means that trying again may help.
    fn attempt(&self, id: &str) -> Result<Option<Body>, BackendError> {
        let last = self.parser.last_id().unwrap_or(0);
        let request = Request {
            method: "GET",
            path: &format!("/streams/{id}"),
            body: &[],
            key: self.key.as_ref(),
            headers: &format!("Last-Event-ID: {last}\r\n"),
            connect: ATTEMPT,
            patience: Some(ATTEMPT),
        };
        match http::send(&self.endpoint, (&request, &self.cancel)) {
            Ok(response) if response.status == 200 => open(response).map(|(body, _)| Some(body)),
            // A proxy in between answers like this while it cannot reach the server.
            Ok(response) if response.status >= 500 => Ok(None),
            Ok(response) => Err(BackendError::Internal(format!(
                "the server no longer has the rest of the answer ({})",
                response.status
            ))),
            Err(RemoteError::Connection(_)) => Ok(None),
            Err(RemoteError::Backend(error)) => Err(error),
        }
    }

    /// Gets back to a stream whose connection was lost, or fails with the reason it was. Returns early if
    /// the request is cancelled.
    fn reconnect(&mut self, lost: RemoteError) -> Result<(), BackendError> {
        self.body = None;
        let Some(id) = self.stream_id.clone() else {
            return Err(self.link.record(lost));
        };
        self.parser.restart();
        if self.outage.is_none() {
            tracing::warn!("{lost}; reconnecting");
        }

        let mut outage = self.outage.take().unwrap_or_else(|| Outage {
            since: Instant::now(),
            pause: Duration::ZERO,
        });
        while outage.since.elapsed() < RESUME_PATIENCE && self.pause(outage.pause) {
            outage.pause = (outage.pause * 2).clamp(FIRST_PAUSE, MAX_PAUSE);
            match self.attempt(&id) {
                Ok(None) => {}
                Ok(Some(body)) => {
                    self.body = Some(body);
                    self.outage = Some(outage);
                    return Ok(());
                }
                // The id stays, to stop the stream with.
                Err(_) if self.cancel.is_cancelled() => break,
                Err(error) => {
                    self.stream_id = None;
                    let why = RemoteError::Connection(format!("{lost}, and {error}"));
                    return Err(self.link.record(why));
                }
            }
        }

        if self.cancel.is_cancelled() {
            return Err(BackendError::Cancelled);
        }

        self.stream_id = None;
        let patience = RESUME_PATIENCE.as_secs();
        let why = format!("{lost}, and could not reconnect within {patience} s");
        Err(self.link.record(RemoteError::Connection(why)))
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
            Err(lost @ RemoteError::Connection(_)) => {
                self.link.set_reconnecting(self.stream_id.is_some());
                let result = self.reconnect(lost);
                self.link.set_reconnecting(false);
                result
            }
            Err(RemoteError::Backend(error)) => Err(error),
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
                self.stop();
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

impl Drop for RemoteEvents {
    /// Stops a generation that nobody reads to the end.
    fn drop(&mut self) {
        self.stop();
    }
}
