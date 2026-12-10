//! Runs a generation for either API: the disconnect watcher, streaming and collecting.

use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use gravel_metrics::Outcome;
use serde_json::Value;

use crate::backend::{
    BackendError, BackendEvent, CancelToken, EventStream, FinishReason, ToolCallAbortReason, Usage,
};
use crate::connection::{Exchange, Finished};
use crate::error::{ApiError, ErrorKind};
use crate::http::EventWriter;
use crate::server::Shared;

/// Turns events into SSE bytes for one API.
pub(crate) trait Encoder {
    /// The frame to send while the stream is silent, if one may be sent in the current state.
    fn keepalive(&self) -> Option<&'static [u8]>;

    /// Appends what goes out before the first event.
    fn start(&mut self, out: &mut Vec<u8>);

    /// Appends the frames of an event. An error means the backend broke the event contract.
    fn event(&mut self, input: (&BackendEvent, &mut Vec<u8>)) -> Result<(), ApiError>;

    /// Appends the last frames of a successful stream.
    fn finish(&mut self, out: &mut Vec<u8>);

    /// Appends the frames of a failure in mid-stream.
    fn fail(&mut self, input: (&ApiError, &mut Vec<u8>));
}

/// Appends a `data:` frame.
pub(crate) fn push_data(out: &mut Vec<u8>, value: &Value) {
    out.extend_from_slice(b"data: ");
    out.extend_from_slice(value.to_string().as_bytes());
    out.extend_from_slice(b"\n\n");
}

/// Appends an `event:` and `data:` frame.
pub(crate) fn push_event(out: &mut Vec<u8>, (name, value): (&str, &Value)) {
    out.extend_from_slice(b"event: ");
    out.extend_from_slice(name.as_bytes());
    out.push(b'\n');
    push_data(out, value);
}

/// A tool call put together from events.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CollectedCall {
    /// The position of the call.
    pub index: u32,
    /// The id, if the backend gave one.
    pub id: Option<String>,
    /// The tool name.
    pub name: String,
    /// The arguments as JSON text.
    pub arguments: String,
}

/// A whole generation, for a non-streaming response.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Collected {
    /// The reasoning text.
    pub reasoning: String,
    /// The answer text.
    pub text: String,
    /// The tool calls.
    pub calls: Vec<CollectedCall>,
    /// The last usage.
    pub usage: Usage,
    /// The finish reason, which is set by the time a renderer runs.
    pub finish: Option<FinishReason>,
    /// Whether a tool call was voided.
    pub aborted: bool,
}

impl Collected {
    /// Adds an event, other than an error.
    fn add(&mut self, event: BackendEvent) {
        match event {
            BackendEvent::ReasoningDelta(text) => self.reasoning.push_str(&text),
            BackendEvent::TextDelta(text) => self.text.push_str(&text),
            BackendEvent::ToolCallStart { index, id, name } => self.calls.push(CollectedCall {
                index,
                id,
                name,
                arguments: String::new(),
            }),
            BackendEvent::ToolCallDelta { index, arguments } => {
                if let Some(call) = self.calls.iter_mut().find(|call| call.index == index) {
                    call.arguments.push_str(&arguments);
                }
            }
            BackendEvent::ToolCallAbort { index, .. } => {
                self.calls.retain(|call| call.index != index);
                self.aborted = true;
            }
            BackendEvent::Usage(usage) => self.usage = usage,
            BackendEvent::Finish(reason) => self.finish = Some(reason),
            BackendEvent::ToolCallEnd { .. } | BackendEvent::Error(_) => {}
        }
    }

    /// After a voided call, what remains is a normal response: it must not ask for tool results
    /// that nothing will produce, or fail for lack of a finish reason.
    fn settle_after_abort(&mut self) {
        if !self.aborted {
            return;
        }

        let waits_for_tools = matches!(self.finish, None | Some(FinishReason::ToolCalls));
        if waits_for_tools && self.calls.is_empty() {
            self.finish = Some(FinishReason::Stop);
        }

        if self.finish.is_none() {
            self.finish = Some(FinishReason::ToolCalls);
        }
    }
}

/// Renders a whole generation as a response body.
pub(crate) type Render<'a> = Box<dyn FnOnce(&Collected) -> Result<Value, ApiError> + 'a>;

/// Starts the backend.
pub(crate) type Start<'a> = Box<dyn FnOnce() -> Result<EventStream, BackendError> + 'a>;

/// How a generation answers.
pub(crate) enum Mode<'a> {
    /// As events.
    Stream(Box<dyn Encoder + 'a>),
    /// As one body.
    Collect(Render<'a>),
}

/// A generation to run.
pub(crate) struct Job<'a> {
    /// Starts the backend.
    pub start: Start<'a>,
    /// The token the backend watches.
    pub cancel: CancelToken,
    /// How to answer.
    pub mode: Mode<'a>,
}

/// Watches the client while a request generates, on its own thread.
///
/// The thread blocks in `peek` on a clone of the socket. A FIN or a reset wakes it at once, so
/// cancellation does not wait for the next write. Stopping the watcher only raises a flag: it
/// notices within the socket's poll interval, and is not joined, so a response never waits for it.
struct Watcher {
    /// Tells the thread to stop.
    done: Arc<AtomicBool>,
}

impl Watcher {
    /// Starts watching. If the thread cannot start, a disconnect is noticed at the next write only.
    fn start(
        exchange: &Exchange<'_>,
        (cancel, writer): (&CancelToken, Option<&Arc<EventWriter>>),
    ) -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let context = WatchContext {
            shared: Arc::clone(exchange.shared),
            cancel: cancel.clone(),
            writer: writer.cloned(),
            done: Arc::clone(&done),
        };
        let started = exchange.stream.try_clone().and_then(|stream| {
            std::thread::Builder::new()
                .name("gravel-watch".to_owned())
                .spawn(move || watch(&stream, &context))
        });
        if let Err(error) = started {
            tracing::warn!(%error, "cannot watch the client for a disconnect");
        }

        Self { done }
    }
}

impl Drop for Watcher {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Relaxed);
    }
}

/// What the watcher thread works with.
struct WatchContext {
    /// The server state.
    shared: Arc<Shared>,
    /// Raised when the client leaves.
    cancel: CancelToken,
    /// The stream to send keep-alive frames on, if the response is streaming.
    writer: Option<Arc<EventWriter>>,
    /// Raised when the request ended.
    done: Arc<AtomicBool>,
}

/// The body of the watcher thread.
///
/// A half-closed connection counts as gone, since no client of these APIs half-closes. While
/// pipelined bytes are waiting, `peek` cannot see a FIN behind them, and only a write can tell.
fn watch(stream: &TcpStream, context: &WatchContext) {
    let config = &context.shared.config;
    let mut byte = [0u8; 1];
    while !context.done.load(Ordering::Relaxed) {
        if context.shared.shutdown.load(Ordering::Relaxed) {
            context.cancel.cancel();
            return;
        }

        match stream.peek(&mut byte) {
            Ok(0) => {
                raise_unless_done(context);
                return;
            }
            Ok(_) => std::thread::sleep(config.poll_interval),
            Err(error) => match error.kind() {
                std::io::ErrorKind::WouldBlock
                | std::io::ErrorKind::TimedOut
                | std::io::ErrorKind::Interrupted => {}
                _ => {
                    raise_unless_done(context);
                    return;
                }
            },
        }

        if context.done.load(Ordering::Relaxed) {
            return;
        }

        let Some(writer) = &context.writer else {
            continue;
        };
        if writer.keepalive_if_due(config.keepalive_interval).is_err() {
            context.cancel.cancel();
            return;
        }
    }
}

/// Raises the cancel token, unless the request already ended and it no longer matters.
fn raise_unless_done(context: &WatchContext) {
    if !context.done.load(Ordering::Relaxed) {
        context.cancel.cancel();
    }
}

/// Times the outputs of a generation.
struct Timing<'a> {
    /// The exchange, for the metrics and the start time.
    exchange: &'a Exchange<'a>,
    /// The time to the first output.
    ttft: Option<Duration>,
    /// When the last output came.
    last: Option<Instant>,
}

impl<'a> Timing<'a> {
    /// Starts timing.
    fn new(exchange: &'a Exchange<'a>) -> Self {
        Self {
            exchange,
            ttft: None,
            last: None,
        }
    }

    /// Records an event, if it is an output.
    fn observe(&mut self, event: &BackendEvent) {
        let output = matches!(
            event,
            BackendEvent::ReasoningDelta(_)
                | BackendEvent::TextDelta(_)
                | BackendEvent::ToolCallStart { .. }
                | BackendEvent::ToolCallDelta { .. }
        );
        if !output {
            return;
        }

        let now = Instant::now();
        let requests = &self.exchange.shared.metrics.requests;
        if let Some(last) = self.last {
            requests.inter_token.observe_duration(now - last);
        } else {
            let ttft = now - self.exchange.started;
            requests.ttft.observe_duration(ttft);
            self.ttft = Some(ttft);
        }

        self.last = Some(now);
    }
}

/// A request that ended because the client went away. The connection is not reusable.
fn cancelled((usage, ttft): (Option<Usage>, Option<Duration>)) -> Finished {
    Finished {
        status: 499,
        outcome: Outcome::Cancelled,
        usage,
        ttft,
        close: true,
    }
}

/// The error for a backend that ended its events with no finish reason.
fn no_finish() -> ApiError {
    ApiError::new(
        ErrorKind::Internal,
        "the backend ended the generation without a finish reason",
    )
}

/// Counts and logs a voided tool call.
fn note_abort(exchange: &Exchange<'_>, (index, reason): (u32, ToolCallAbortReason)) {
    let aborts = &exchange.shared.metrics.requests.tool_call_aborts;
    aborts.get(exchange.api).inc();
    tracing::warn!(
        target: "gravel::request",
        id = %exchange.id,
        index,
        reason = reason.as_str(),
        "voided a tool call"
    );
}

/// The error a stream ends with when one of its tool calls is voided.
fn abort_error((index, reason): (u32, ToolCallAbortReason)) -> ApiError {
    ApiError {
        code: Some("tool_call_aborted"),
        ..ApiError::new(
            ErrorKind::Internal,
            format!(
                "tool call {index} was voided: {}; discard its partial arguments",
                reason.as_str()
            ),
        )
    }
}

/// Runs a generation and sends its response.
pub(crate) fn run(exchange: &Exchange<'_>, job: Job<'_>) -> Finished {
    let Job {
        start,
        cancel,
        mode,
    } = job;
    let in_flight = &exchange.shared.metrics.requests.in_flight;
    in_flight.add(1);
    let finished = match mode {
        Mode::Stream(encoder) => run_stream(exchange, (start, &cancel, encoder)),
        Mode::Collect(render) => run_collect(exchange, (start, &cancel, render)),
    };
    in_flight.add(-1);
    finished
}

/// Starts the backend, mapping a refusal to a response or to a cancellation.
fn start_backend(
    exchange: &Exchange<'_>,
    (start, cancel): (Start<'_>, &CancelToken),
) -> Result<EventStream, Finished> {
    start().map_err(|error| {
        if error == BackendError::Cancelled || cancel.is_cancelled() {
            return cancelled((None, None));
        }

        exchange.send_error(&ApiError::from(&error))
    })
}

/// Collects a generation and sends it as one body.
fn run_collect(
    exchange: &Exchange<'_>,
    (start, cancel, render): (Start<'_>, &CancelToken, Render<'_>),
) -> Finished {
    let watcher = Watcher::start(exchange, (cancel, None));
    let events = match start_backend(exchange, (start, cancel)) {
        Ok(events) => events,
        Err(finished) => return finished,
    };
    let mut timing = Timing::new(exchange);
    let mut collected = Collected::default();
    let mut failure = None;
    for event in events {
        if cancel.is_cancelled() {
            break;
        }

        timing.observe(&event);
        if let BackendEvent::Error(error) = event {
            failure = Some(error);
            break;
        }

        if let BackendEvent::ToolCallAbort { index, reason } = &event {
            note_abort(exchange, (*index, *reason));
        }

        collected.add(event);
    }
    drop(watcher);
    collected.settle_after_abort();
    let usage = Some(collected.usage);
    if cancel.is_cancelled() || failure == Some(BackendError::Cancelled) {
        return cancelled((usage, timing.ttft));
    }

    let result = match failure {
        Some(error) => Err(ApiError::from(&error)),
        None if collected.finish.is_none() => Err(no_finish()),
        None => render(&collected),
    };
    let finished = match result {
        Ok(body) => {
            exchange.send_json((200, &body));
            Finished::plain(200, Outcome::Ok)
        }
        Err(error) => exchange.send_error(&error),
    };
    Finished {
        usage,
        ttft: timing.ttft,
        ..finished
    }
}

/// Streams a generation as server-sent events.
fn run_stream(
    exchange: &Exchange<'_>,
    (start, cancel, mut encoder): (Start<'_>, &CancelToken, Box<dyn Encoder + '_>),
) -> Finished {
    let chunked = exchange.head.minor == 1;
    let Ok(writer) = EventWriter::new(exchange.stream, chunked) else {
        return cancelled((None, None));
    };
    let writer = Arc::new(writer);
    let watcher = Watcher::start(exchange, (cancel, Some(&writer)));
    let events = match start_backend(exchange, (start, cancel)) {
        Ok(events) => events,
        Err(finished) => return finished,
    };
    let mut head = exchange.response_head((200, "text/event-stream"));
    head.close = head.close || !chunked;
    if writer.start(&head).is_err() {
        cancel.cancel();
        return cancelled((None, None));
    }

    let mut pump = Pump {
        writer: &writer,
        cancel,
        buffer: Vec::with_capacity(1024),
    };
    encoder.start(&mut pump.buffer);
    let mut timing = Timing::new(exchange);
    let (ending, usage) = if pump.flush(&*encoder) {
        stream_events((events, exchange), (&mut pump, &mut *encoder, &mut timing))
    } else {
        (StreamEnd::Cancelled, Usage::default())
    };
    drop(watcher);
    let (usage, ttft) = (Some(usage), timing.ttft);
    let outcome = match ending {
        StreamEnd::Cancelled => {
            writer.abandon();
            return cancelled((usage, ttft));
        }
        StreamEnd::Aborted => Outcome::ToolCallAborted,
        StreamEnd::Finished => {
            encoder.finish(&mut pump.buffer);
            Outcome::Ok
        }
        StreamEnd::Failed(error) => {
            encoder.fail((&error, &mut pump.buffer));
            error.outcome()
        }
    };
    if !pump.flush(&*encoder) || writer.end().is_err() {
        writer.abandon();
        return cancelled((usage, ttft));
    }

    Finished {
        status: 200,
        outcome,
        usage,
        ttft,
        close: !chunked,
    }
}

/// How the event loop of a stream ended.
enum StreamEnd {
    /// With a finish reason.
    Finished,
    /// The client went away.
    Cancelled,
    /// The backend failed.
    Failed(ApiError),
    /// A tool call was voided, and the error frame went out.
    Aborted,
}

/// Moves encoded bytes to the socket.
struct Pump<'a> {
    /// The socket writer.
    writer: &'a EventWriter,
    /// Raised if a write fails.
    cancel: &'a CancelToken,
    /// The frames of the current event.
    buffer: Vec<u8>,
}

impl Pump<'_> {
    /// Sends the buffer now and refreshes the keep-alive frame. On a write failure, raises the
    /// cancel token and returns false.
    fn flush(&mut self, encoder: &(dyn Encoder + '_)) -> bool {
        let sent = self.writer.send(&self.buffer);
        self.buffer.clear();
        self.writer.set_keepalive(encoder.keepalive());
        if sent.is_err() {
            self.cancel.cancel();
            return false;
        }

        true
    }
}

/// Forwards events until the end of the generation.
fn stream_events(
    (events, exchange): (EventStream, &Exchange<'_>),
    (pump, encoder, timing): (&mut Pump<'_>, &mut (dyn Encoder + '_), &mut Timing<'_>),
) -> (StreamEnd, Usage) {
    let mut usage = Usage::default();
    let mut finished = false;
    for event in events {
        if pump.cancel.is_cancelled() {
            return (StreamEnd::Cancelled, usage);
        }

        timing.observe(&event);
        match &event {
            BackendEvent::Error(BackendError::Cancelled) => return (StreamEnd::Cancelled, usage),
            BackendEvent::Error(error) => {
                return (StreamEnd::Failed(ApiError::from(error)), usage);
            }
            BackendEvent::ToolCallAbort { index, reason } => {
                note_abort(exchange, (*index, *reason));
                let error = abort_error((*index, *reason));
                encoder.fail((&error, &mut pump.buffer));
                if !pump.flush(encoder) {
                    return (StreamEnd::Cancelled, usage);
                }

                // Nothing more can be sent, so the backend should stop now. Raised before `events`
                // is dropped, for a backend that looks at the token as its stream goes away.
                pump.cancel.cancel();
                return (StreamEnd::Aborted, usage);
            }
            BackendEvent::Usage(latest) => usage = *latest,
            BackendEvent::Finish(_) => finished = true,
            _ => {}
        }
        if let Err(error) = encoder.event((&event, &mut pump.buffer)) {
            return (StreamEnd::Failed(error), usage);
        }

        if !pump.flush(encoder) {
            return (StreamEnd::Cancelled, usage);
        }
    }

    if pump.cancel.is_cancelled() {
        return (StreamEnd::Cancelled, usage);
    }

    if !finished {
        return (StreamEnd::Failed(no_finish()), usage);
    }

    (StreamEnd::Finished, usage)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    mod push_event {
        use super::*;

        #[test]
        fn frames_the_event_and_its_data() {
            let mut out = Vec::new();
            push_event(&mut out, ("ping", &json!({"type": "ping"})));
            assert_eq!(out, b"event: ping\ndata: {\"type\":\"ping\"}\n\n");
        }

        #[test]
        fn data_with_line_breaks_stays_on_one_line() {
            let mut out = Vec::new();
            push_data(&mut out, &json!({"text": "a\nb\r\n\n"}));
            let text = String::from_utf8(out).unwrap();
            assert_eq!(text.matches('\n').count(), 2, "{text}");
        }
    }

    mod add {
        use super::*;

        #[test]
        fn assembles_text_reasoning_and_calls() {
            let mut collected = Collected::default();
            for event in [
                BackendEvent::ReasoningDelta("r1".into()),
                BackendEvent::ReasoningDelta("r2".into()),
                BackendEvent::TextDelta("t".into()),
                BackendEvent::ToolCallStart {
                    index: 0,
                    id: None,
                    name: "f".into(),
                },
                BackendEvent::ToolCallDelta {
                    index: 0,
                    arguments: "{\"a\"".into(),
                },
                BackendEvent::ToolCallDelta {
                    index: 0,
                    arguments: ":1}".into(),
                },
                BackendEvent::ToolCallEnd { index: 0 },
                BackendEvent::Finish(FinishReason::ToolCalls),
            ] {
                collected.add(event);
            }
            assert_eq!(collected.reasoning, "r1r2");
            assert_eq!(collected.text, "t");
            assert_eq!(collected.calls[0].arguments, "{\"a\":1}");
            assert_eq!(collected.finish, Some(FinishReason::ToolCalls));
        }
    }

    mod settle_after_abort {
        use super::*;

        /// Collects a call at each index, voids index 0, then applies a finish reason.
        fn collected((calls, finish): (u32, Option<FinishReason>)) -> Collected {
            let mut collected = Collected::default();
            for index in 0..calls {
                collected.add(BackendEvent::ToolCallStart {
                    index,
                    id: None,
                    name: "f".into(),
                });
            }
            collected.add(BackendEvent::ToolCallAbort {
                index: 0,
                reason: ToolCallAbortReason::Malformed,
            });
            collected.finish = finish;
            collected.settle_after_abort();
            collected
        }

        #[test]
        fn a_lone_voided_call_finishes_normally() {
            let result = collected((1, Some(FinishReason::ToolCalls)));
            assert_eq!(result.calls, []);
            assert_eq!(result.finish, Some(FinishReason::Stop));
            assert_eq!(collected((1, None)).finish, Some(FinishReason::Stop));
        }

        #[test]
        fn other_calls_keep_their_finish_reason() {
            let result = collected((2, Some(FinishReason::ToolCalls)));
            assert_eq!(result.calls.len(), 1);
            assert_eq!(result.calls[0].index, 1);
            assert_eq!(result.finish, Some(FinishReason::ToolCalls));
            assert_eq!(collected((2, None)).finish, Some(FinishReason::ToolCalls));
        }

        #[test]
        fn a_limit_reached_stays_reported() {
            let result = collected((1, Some(FinishReason::Length)));
            assert_eq!(result.finish, Some(FinishReason::Length));
        }

        #[test]
        fn does_nothing_without_an_abort() {
            let mut untouched = Collected::default();
            untouched.settle_after_abort();
            assert_eq!(untouched.finish, None);
        }
    }
}
