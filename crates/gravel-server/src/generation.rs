//! Runs a generation for either API: the disconnect watcher, streaming and collecting.

use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use gravel_metrics::Outcome;
use serde_json::{Value, json};

use crate::backend::{
    BackendError, BackendEvent, CancelToken, EventStream, FinishReason, ToolCallAbortReason, Usage,
};
use crate::connection::{Exchange, Finished};
use crate::error::{ApiError, ErrorKind};
use crate::http::EventWriter;
use crate::replay::{End, Replay};
use crate::server::Shared;

/// The request header that asks for a resumable stream.
const RESUMABLE_HEADER: &str = "x-gravel-resumable";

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
        (cancel, writer, replay): (
            &CancelToken,
            Option<&Arc<EventWriter>>,
            Option<&Arc<Replay>>,
        ),
    ) -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let context = WatchContext {
            shared: Arc::clone(exchange.shared),
            cancel: cancel.clone(),
            writer: writer.cloned(),
            replay: replay.cloned(),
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
    /// If the stream is resumable, where it goes on without the client.
    replay: Option<Arc<Replay>>,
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

        if let Some(replay) = &context.replay {
            if replay.is_abandoned(config.resume_window) {
                context.cancel.cancel();
                return;
            }

            if !replay.has_original() {
                std::thread::sleep(config.poll_interval);
                continue;
            }
        }

        match stream.peek(&mut byte) {
            Ok(0) => {
                if client_left(context) {
                    continue;
                }

                return;
            }
            Ok(_) => std::thread::sleep(config.poll_interval),
            Err(error) => match error.kind() {
                std::io::ErrorKind::WouldBlock
                | std::io::ErrorKind::TimedOut
                | std::io::ErrorKind::Interrupted => {}
                _ => {
                    if client_left(context) {
                        continue;
                    }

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
        if writer.keepalive_if_due(config.keepalive_interval).is_err() && !client_left(context) {
            return;
        }
    }
}

/// Reacts to the client going away: a resumable stream goes on without it, and anything else is cancelled,
/// unless it already ended and it no longer matters. Returns whether there is still something to watch.
fn client_left(context: &WatchContext) -> bool {
    if let Some(replay) = &context.replay {
        replay.leave_original();
        return true;
    }

    if !context.done.load(Ordering::Relaxed) {
        context.cancel.cancel();
    }

    false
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

/// Whether the client asks for a stream it can come back to.
fn wants_resumable(exchange: &Exchange<'_>) -> Result<bool, ApiError> {
    match exchange.head.header(RESUMABLE_HEADER) {
        None | Some(b"false") => Ok(false),
        Some(b"true") => Ok(true),
        Some(_) => Err(ApiError::invalid(
            RESUMABLE_HEADER,
            format!("{RESUMABLE_HEADER} must be true or false"),
        )),
    }
}

/// Runs a generation and sends its response.
pub(crate) fn run(exchange: &Exchange<'_>, job: Job<'_>) -> Finished {
    let Job {
        start,
        cancel,
        mode,
    } = job;
    let resumable = match (wants_resumable(exchange), &mode) {
        (Ok(true), Mode::Collect(_)) => {
            return exchange.send_error(&ApiError::invalid(
                RESUMABLE_HEADER,
                "only a stream can be resumable",
            ));
        }
        (Ok(resumable), _) => resumable,
        (Err(error), _) => return exchange.send_error(&error),
    };
    let in_flight = &exchange.shared.metrics.requests.in_flight;
    in_flight.add(1);
    let finished = match mode {
        Mode::Stream(encoder) if resumable => run_resumable(exchange, (start, &cancel, encoder)),
        Mode::Stream(encoder) => run_stream(exchange, (start, &cancel, encoder, None)),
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

/// Collects a generation and sends it as one body. Its outputs are not timed: a backend may hold them all
/// until the end, and the client sees none before that.
fn run_collect(
    exchange: &Exchange<'_>,
    (start, cancel, render): (Start<'_>, &CancelToken, Render<'_>),
) -> Finished {
    let watcher = Watcher::start(exchange, (cancel, None, None));
    let events = match start_backend(exchange, (start, cancel)) {
        Ok(events) => events,
        Err(finished) => return finished,
    };
    let mut collected = Collected::default();
    let mut failure = None;
    for event in events {
        if cancel.is_cancelled() {
            break;
        }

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
        return cancelled((usage, None));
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
    Finished { usage, ..finished }
}

/// Streams a generation that goes on if the client leaves, and can be read again.
fn run_resumable(
    exchange: &Exchange<'_>,
    (start, cancel, encoder): (Start<'_>, &CancelToken, Box<dyn Encoder + '_>),
) -> Finished {
    let (replays, config) = (&exchange.shared.replays, &exchange.shared.config);
    let limits = (config.resume_window, config.resume_bytes);
    replays.sweep(limits);
    let replay = Arc::new(Replay::new(cancel.clone()));
    let id = match replays.add(&replay) {
        Ok(id) => id,
        Err(error) => {
            tracing::error!(%error, "cannot make a stream id");
            let error = ApiError::new(ErrorKind::Internal, "cannot make the stream resumable");
            return exchange.send_error(&error);
        }
    };
    let finished = run_stream(exchange, (start, cancel, encoder, Some((&replay, &id))));
    replay.leave_original();
    // What was refused or cancelled has no end to come back for.
    let end = if finished.status == 200 {
        End::Complete
    } else {
        replays.remove(&id);
        End::Cut
    };
    replay.end(end);
    replays.sweep(limits);
    finished
}

/// The error for a stream that is not there, or not any more.
fn no_stream() -> ApiError {
    ApiError::new(
        ErrorKind::NotFound,
        "no such stream: it was stopped, or nobody came back for it in time",
    )
}

/// Serves `DELETE /v1/streams/{id}`: stops the generation and forgets the stream.
pub(crate) fn stop(exchange: &Exchange<'_>, id: &str) -> Finished {
    let replays = &exchange.shared.replays;
    let Some(replay) = replays.find(id) else {
        return exchange.send_error(&no_stream());
    };
    replay.cancel.cancel();
    replays.remove(id);
    exchange.send_json((200, &json!({"id": id, "object": "stream", "deleted": true})));
    Finished::plain(200, Outcome::Ok)
}

/// The last event a returning client has, from the standard header. 0 without one.
fn last_event(exchange: &Exchange<'_>) -> Option<usize> {
    let Some(value) = exchange.head.header("last-event-id") else {
        return Some(0);
    };
    std::str::from_utf8(value).ok()?.trim().parse().ok()
}

/// Serves `GET /v1/streams/{id}`: sends the events after the last one the client has, and then those to
/// come.
pub(crate) fn resume(exchange: &Exchange<'_>, id: &str) -> Finished {
    let config = &exchange.shared.config;
    let limits = (config.resume_window, config.resume_bytes);
    exchange.shared.replays.sweep(limits);
    let Some(replay) = exchange.shared.replays.find(id) else {
        return exchange.send_error(&no_stream());
    };
    let Some(mut reader) = last_event(exchange).and_then(|last| replay.read_after(last)) else {
        return exchange.send_error(&ApiError::invalid(
            "last-event-id",
            "last-event-id is not the number of an event of this stream",
        ));
    };
    let chunked = exchange.head.minor == 1;
    let Ok(writer) = EventWriter::new(exchange.stream, chunked) else {
        return cancelled((None, None));
    };
    let writer = Arc::new(writer);
    let gone = CancelToken::new();
    let _watcher = Watcher::start(exchange, (&gone, Some(&writer), None));
    let mut head = exchange.response_head((200, "text/event-stream"));
    head.close = head.close || !chunked;
    head.stream_id = Some(id);
    let mut connected = writer.start(&head).is_ok();
    let mut complete = false;
    while connected && !complete {
        let batch = reader.next_batch(config.poll_interval);
        connected = !gone.is_cancelled() && writer.send(&batch.bytes).is_ok();
        writer.set_keepalive(batch.keepalive);
        if batch.end == Some(End::Cut) {
            break;
        }

        complete = batch.end == Some(End::Complete);
    }

    if !complete || writer.end().is_err() {
        writer.abandon();
        return cancelled((None, None));
    }

    Finished {
        close: !chunked,
        ..Finished::plain(200, Outcome::Ok)
    }
}

/// Where a resumable stream is kept, and its id.
type Resumable<'a> = (&'a Arc<Replay>, &'a str);

/// Streams a generation as server-sent events. If it is resumable, it goes on without the client.
fn run_stream(
    exchange: &Exchange<'_>,
    (start, cancel, mut encoder, resumable): (
        Start<'_>,
        &CancelToken,
        Box<dyn Encoder + '_>,
        Option<Resumable<'_>>,
    ),
) -> Finished {
    let replay = resumable.map(|(replay, _)| replay);
    let chunked = exchange.head.minor == 1;
    let Ok(writer) = EventWriter::new(exchange.stream, chunked) else {
        return cancelled((None, None));
    };
    let writer = Arc::new(writer);
    let watcher = Watcher::start(exchange, (cancel, Some(&writer), replay));
    let events = match start_backend(exchange, (start, cancel)) {
        Ok(events) => events,
        Err(finished) => return finished,
    };
    let mut head = exchange.response_head((200, "text/event-stream"));
    head.close = head.close || !chunked;
    head.stream_id = resumable.map(|(_, id)| id);
    // A client that left before this does not know the id, so it cannot come back.
    let left = replay.is_some_and(|replay| !replay.has_original());
    if left || writer.start(&head).is_err() {
        cancel.cancel();
        return cancelled((None, None));
    }

    let mut pump = Pump {
        writer: &writer,
        cancel,
        replay: replay.map(Arc::as_ref),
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
    let sent = pump.flush(&*encoder) && pump.has_client() && writer.end().is_ok();
    if !sent {
        writer.abandon();
    }

    // The answer of a resumable stream is complete whether or not the client is there.
    if !sent && replay.is_none() {
        return cancelled((usage, ttft));
    }

    Finished {
        status: 200,
        outcome,
        usage,
        ttft,
        close: !chunked || !sent,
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
    /// Where the events are kept, if the stream is resumable.
    replay: Option<&'a Replay>,
    /// The frames of the current event.
    buffer: Vec<u8>,
}

impl Pump<'_> {
    /// Whether the client is still there, as far as is known.
    fn has_client(&self) -> bool {
        self.replay.is_none_or(Replay::has_original)
    }

    /// Sends the buffer now and refreshes the keep-alive frame. On a write failure, a resumable stream goes
    /// on without the client. Any other raises the cancel token and returns false.
    fn flush(&mut self, encoder: &(dyn Encoder + '_)) -> bool {
        if let Some(replay) = self.replay {
            let numbered = replay.push((&self.buffer, encoder.keepalive()));
            self.buffer.clear();
            self.writer.set_keepalive(encoder.keepalive());
            if replay.has_original() && self.writer.send(&numbered).is_err() {
                replay.leave_original();
            }

            return true;
        }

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
