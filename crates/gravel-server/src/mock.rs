//! A scripted backend for tests and the SDK harness. It generates nothing real.
//!
//! Without a script it answers from the last user message. These words in it pick a behaviour:
//! `__wait_cancel__` (stream until cancelled), `__stream_error__` (fail in mid-stream),
//! `__reject__` (a 400 from `chat`), `__overload__` (a 503 or 529 from `chat`) and `__parallel__`
//! (call every tool).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crate::backend::{
    Backend, BackendError, BackendEvent, CancelToken, ChatRequest, CompletionRequest, ContentPart,
    EventStream, FinishReason, ImageSource, Message, ModelInfo, ReasoningEffort, Role, ToolChoice,
    Usage,
};

/// The model id the mock reports.
pub const MOCK_MODEL: &str = "mock-qwen4";

/// One step of a scripted generation.
#[derive(Debug)]
pub enum MockStep {
    /// Yield this event.
    Emit(BackendEvent),
    /// Block until the test sends on the channel, or cancellation.
    WaitGate(Receiver<()>),
    /// Block until cancelled, then end the stream.
    WaitCancel,
}

/// What the tests can observe and control, shared with the running generations.
#[derive(Debug, Default)]
pub struct MockState {
    /// The scripts for the next generations, used before the built-in behaviour.
    pub scripts: Mutex<VecDeque<Vec<MockStep>>>,
    /// The last chat request.
    pub last_chat: Mutex<Option<ChatRequest>>,
    /// The last completion request.
    pub last_completion: Mutex<Option<CompletionRequest>>,
    /// How many generations saw their cancel token raised.
    pub cancellations: AtomicU64,
    /// Whether the backend claims to honour `response_format`.
    pub supports_response_format: AtomicBool,
}

/// Takes a lock, surviving a panic in another test thread.
fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The mock engine.
#[derive(Clone, Debug, Default)]
pub struct MockBackend {
    /// The shared state.
    pub state: Arc<MockState>,
}

impl MockBackend {
    /// Creates a mock.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Queues a script for the next generation.
    pub fn push_script(&self, steps: Vec<MockStep>) {
        locked(&self.state.scripts).push_back(steps);
    }

    /// The last chat request seen.
    #[must_use]
    pub fn last_chat(&self) -> Option<ChatRequest> {
        locked(&self.state.last_chat).clone()
    }

    /// The last completion request seen.
    #[must_use]
    pub fn last_completion(&self) -> Option<CompletionRequest> {
        locked(&self.state.last_completion).clone()
    }

    /// How many generations saw their cancel token raised.
    #[must_use]
    pub fn cancellations(&self) -> u64 {
        self.state.cancellations.load(Ordering::Relaxed)
    }

    /// Wraps steps into a stream.
    fn stream(&self, (steps, cancel): (Vec<MockStep>, CancelToken)) -> EventStream {
        Box::new(MockEvents {
            steps: steps.into(),
            cancel,
            state: Arc::clone(&self.state),
            counted: false,
        })
    }
}

/// A generation in progress.
struct MockEvents {
    /// What is left.
    steps: VecDeque<MockStep>,
    /// The request's token.
    cancel: CancelToken,
    /// The shared state.
    state: Arc<MockState>,
    /// Whether this generation's cancellation was counted.
    counted: bool,
}

impl Iterator for MockEvents {
    type Item = BackendEvent;

    fn next(&mut self) -> Option<BackendEvent> {
        loop {
            if self.cancel.is_cancelled() {
                if !self.counted {
                    self.counted = true;
                    self.state.cancellations.fetch_add(1, Ordering::Relaxed);
                }
                return None;
            }

            match self.steps.pop_front()? {
                MockStep::Emit(event) => return Some(event),
                MockStep::WaitGate(gate) => loop {
                    match gate.recv_timeout(Duration::from_millis(1)) {
                        Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                        Err(RecvTimeoutError::Timeout) if self.cancel.is_cancelled() => break,
                        Err(RecvTimeoutError::Timeout) => {}
                    }
                },
                MockStep::WaitCancel => {
                    while !self.cancel.is_cancelled() {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
            }
        }
    }
}

impl Drop for MockEvents {
    /// The server stops calling `next` once the token is raised, so count here as well.
    fn drop(&mut self) {
        if self.cancel.is_cancelled() && !self.counted {
            self.state.cancellations.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The text of a message, ignoring images.
fn message_text(message: &Message) -> String {
    message
        .content
        .iter()
        .filter_map(|part| match part {
            ContentPart::Text(text) => Some(text.as_str()),
            ContentPart::Image(_) => None,
        })
        .collect()
}

/// Describes the images of a message, so that a client can check they got through.
fn describe_images(message: &Message) -> Vec<String> {
    message
        .content
        .iter()
        .filter_map(|part| match part {
            ContentPart::Image(ImageSource::Base64 { media_type, data }) => {
                Some(format!("{media_type}:{}b64", data.len()))
            }
            ContentPart::Image(ImageSource::Url(url)) => Some(url.clone()),
            ContentPart::Text(_) => None,
        })
        .collect()
}

/// A rough token count: one token per word.
fn rough_tokens(text: &str) -> u64 {
    text.split_whitespace().count() as u64
}

/// The prompt tokens of a request by the mock's measure.
fn prompt_tokens(request: &ChatRequest) -> u64 {
    request
        .messages
        .iter()
        .map(|message| rough_tokens(&message_text(message)) + 1)
        .sum()
}

/// Emits text as word-sized deltas.
fn words(text: &str, emit: impl Fn(String) -> BackendEvent) -> Vec<MockStep> {
    text.split_inclusive(' ')
        .map(|word| MockStep::Emit(emit(word.to_owned())))
        .collect()
}

/// The arguments the mock passes to every tool, in two deltas.
const TOOL_ARGUMENTS: [&str; 2] = ["{\"city\":", "\"Paris\"}"];

/// Emits one tool call.
fn tool_call((index, name): (u32, &str), steps: &mut Vec<MockStep>) {
    steps.push(MockStep::Emit(BackendEvent::ToolCallStart {
        index,
        id: None,
        name: name.to_owned(),
    }));
    steps.extend(TOOL_ARGUMENTS.iter().map(|arguments| {
        MockStep::Emit(BackendEvent::ToolCallDelta {
            index,
            arguments: (*arguments).to_owned(),
        })
    }));
    steps.push(MockStep::Emit(BackendEvent::ToolCallEnd { index }));
}

/// The tools a request should call, if any.
fn tools_to_call<'a>(request: &'a ChatRequest, last_user: &str) -> Vec<&'a str> {
    if request
        .messages
        .last()
        .is_some_and(|last| last.role == Role::Tool)
    {
        return Vec::new();
    }

    match &request.tool_choice {
        ToolChoice::None => Vec::new(),
        ToolChoice::Named(name) => vec![name],
        ToolChoice::Auto | ToolChoice::Required => {
            let names = request.tools.iter().map(|tool| tool.name.as_str());
            if last_user.contains("__parallel__") && request.parallel_tool_calls {
                names.collect()
            } else {
                names.take(1).collect()
            }
        }
    }
}

/// The answer text for a request without tool calls.
fn answer(request: &ChatRequest, last_user_message: Option<&Message>) -> String {
    let mut text = "Hello from the mock backend.".to_owned();
    if let Some(result) = request
        .messages
        .last()
        .filter(|last| last.role == Role::Tool)
    {
        text = format!("The tool said: {}", message_text(result));
    }

    let images = last_user_message.map_or_default(describe_images);
    if !images.is_empty() {
        text = format!("{text} Images: {}", images.join(" "));
    }
    text
}

/// Finishes a script with a usage and a finish reason.
fn finish(steps: &mut Vec<MockStep>, (usage, reason): (Usage, FinishReason)) {
    steps.push(MockStep::Emit(BackendEvent::Usage(usage)));
    steps.push(MockStep::Emit(BackendEvent::Finish(reason)));
}

/// Clips text at the first stop sequence, and generated words at `max_tokens`.
fn clip(text: &str, (stop, max_tokens): (&[String], Option<u32>)) -> (String, FinishReason) {
    let stopped = stop
        .iter()
        .filter_map(|sequence| text.find(sequence.as_str()).map(|at| (at, sequence)))
        .min_by_key(|(at, _)| *at);
    let (text, mut reason) = match stopped {
        Some((at, sequence)) => (&text[..at], FinishReason::StopSequence(sequence.clone())),
        None => (text, FinishReason::Stop),
    };
    let Some(limit) = max_tokens.map(|limit| limit as usize) else {
        return (text.to_owned(), reason);
    };
    let mut pieces = text.split_inclusive(' ');
    let clipped: String = pieces.by_ref().take(limit).collect();
    if pieces.next().is_some() {
        reason = FinishReason::Length;
    }
    (clipped, reason)
}

/// Builds the steps of a request from the built-in behaviour.
fn chat_steps(request: &ChatRequest) -> Result<Vec<MockStep>, BackendError> {
    let last_user_message = request
        .messages
        .iter()
        .rev()
        .find(|message| message.role == Role::User);
    let last_user = last_user_message.map_or_default(message_text);
    if last_user.contains("__reject__") {
        return Err(BackendError::InvalidRequest {
            message: "the mock rejects this request".to_owned(),
            param: Some("messages".to_owned()),
        });
    }

    if last_user.contains("__overload__") {
        return Err(BackendError::Overloaded(
            "the mock is overloaded".to_owned(),
        ));
    }

    let mut usage = Usage {
        prompt_tokens: prompt_tokens(request),
        ..Usage::default()
    };
    let mut steps = vec![MockStep::Emit(BackendEvent::Usage(usage))];
    if last_user.contains("__wait_cancel__") {
        steps.push(MockStep::Emit(BackendEvent::TextDelta(
            "waiting".to_owned(),
        )));
        steps.push(MockStep::WaitCancel);
        return Ok(steps);
    }

    if last_user.contains("__stream_error__") {
        steps.push(MockStep::Emit(BackendEvent::TextDelta(
            "partial".to_owned(),
        )));
        steps.push(MockStep::Emit(BackendEvent::Error(BackendError::Internal(
            "the mock failed in mid-stream".to_owned(),
        ))));
        return Ok(steps);
    }

    if !matches!(request.reasoning, None | Some(ReasoningEffort::Off)) {
        steps.extend(words(
            "Let me think about it.",
            BackendEvent::ReasoningDelta,
        ));
        usage.reasoning_tokens = 5;
    }

    let calls = tools_to_call(request, &last_user);
    if !calls.is_empty() {
        for (name, index) in calls.iter().zip(0u32..) {
            tool_call((index, name), &mut steps);
        }
        usage.completion_tokens = usage.reasoning_tokens + 2 * calls.len() as u64;
        finish(&mut steps, (usage, FinishReason::ToolCalls));
        return Ok(steps);
    }

    let text = answer(request, last_user_message);
    let (text, reason) = clip(&text, (&request.stop, request.max_tokens));
    steps.extend(words(&text, BackendEvent::TextDelta));
    usage.completion_tokens = usage.reasoning_tokens + rough_tokens(&text);
    finish(&mut steps, (usage, reason));
    Ok(steps)
}

impl Backend for MockBackend {
    fn chat(&self, request: ChatRequest) -> Result<EventStream, BackendError> {
        *locked(&self.state.last_chat) = Some(request.clone());
        let scripted = locked(&self.state.scripts).pop_front();
        let steps = match scripted {
            Some(steps) => steps,
            None => chat_steps(&request)?,
        };
        Ok(self.stream((steps, request.cancel)))
    }

    fn complete(&self, request: CompletionRequest) -> Result<EventStream, BackendError> {
        *locked(&self.state.last_completion) = Some(request.clone());
        let scripted = locked(&self.state.scripts).pop_front();
        if let Some(steps) = scripted {
            return Ok(self.stream((steps, request.cancel)));
        }

        let (text, reason) = clip(
            " upon a time in a mock",
            (&request.stop, request.max_tokens),
        );
        let usage = Usage {
            prompt_tokens: rough_tokens(&request.prompt),
            completion_tokens: rough_tokens(&text),
            ..Usage::default()
        };
        let mut steps = words(&text, BackendEvent::TextDelta);
        finish(&mut steps, (usage, reason));
        Ok(self.stream((steps, request.cancel)))
    }

    fn count_tokens(&self, request: &ChatRequest) -> Result<u64, BackendError> {
        Ok(prompt_tokens(request))
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            id: MOCK_MODEL.to_owned(),
            created: 1_700_000_000,
            owned_by: "gravel".to_owned(),
            context_length: 4096,
            supports_response_format: self.state.supports_response_format.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod clip {
        use super::*;

        #[test]
        fn stops_at_the_earliest_sequence() {
            let stops = ["c".to_owned(), "b".to_owned()];
            let (text, reason) = clip("a b c", (&stops, None));
            assert_eq!(text, "a ");
            assert_eq!(reason, FinishReason::StopSequence("b".to_owned()));
        }

        #[test]
        fn reports_length_only_when_it_cut_something() {
            assert_eq!(clip("a b c", (&[], Some(2))).1, FinishReason::Length);
            assert_eq!(clip("a b c", (&[], Some(2))).0, "a b ");
            assert_eq!(clip("a b", (&[], Some(2))).1, FinishReason::Stop);
        }
    }
}
