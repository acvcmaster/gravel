//! The interface to the engine: normalized requests in, a blocking iterator of events out.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde_json::Value;

/// A flag the server raises when the client goes away. Cloning shares the flag.
///
/// A backend polls it, typically once per decode window, and ends its stream soon after.
#[derive(Clone, Debug, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    /// Creates a token that is not cancelled.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Raises the flag.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    /// Whether the flag was raised.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// The author of a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// System instructions, `OpenAI`'s `developer` role and Anthropic's `system` field.
    System,
    /// The user.
    User,
    /// The model. A last message with this role asks to continue it.
    Assistant,
    /// A tool result. See [`Message::tool_call_id`].
    Tool,
}

/// Where an image is. The server never fetches or decodes one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageSource {
    /// Inline base64 data, whose alphabet the server checked.
    Base64 {
        /// The media type, such as `image/png`.
        media_type: String,
        /// The base64 text.
        data: String,
    },
    /// An `http` or `https` URL, for the backend to fetch or refuse.
    Url(String),
}

/// One part of a message's content.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContentPart {
    /// Text.
    Text(String),
    /// An image.
    Image(ImageSource),
}

/// A tool call made earlier by the model, as sent back by the client.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    /// The call id.
    pub id: String,
    /// The tool name.
    pub name: String,
    /// The arguments as JSON text, in the client's key order.
    pub arguments: String,
}

/// One message of a conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    /// The author.
    pub role: Role,
    /// The content parts, in order.
    pub content: Vec<ContentPart>,
    /// The reasoning of an earlier assistant turn, if the client sent it back.
    pub reasoning: Option<String>,
    /// The tool calls of an assistant turn.
    pub tool_calls: Vec<ToolCall>,
    /// For [`Role::Tool`], the call this message answers.
    pub tool_call_id: Option<String>,
    /// For [`Role::Tool`], whether the client marked the result as an error.
    pub is_error: bool,
}

impl Message {
    /// Creates a message with only content.
    #[must_use]
    pub fn new(role: Role, content: Vec<ContentPart>) -> Self {
        Self {
            role,
            content,
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            is_error: false,
        }
    }
}

/// A tool the model may call.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolDefinition {
    /// The tool name.
    pub name: String,
    /// What the tool does.
    pub description: Option<String>,
    /// The JSON schema of the arguments, in the client's key order.
    pub parameters: Value,
    /// Whether the client asked for strict adherence to the schema (`OpenAI`'s `strict`).
    pub strict: bool,
    /// The whole tool object in `OpenAI` form, with every field and in the client's key order. The
    /// official Qwen4 encoder prints this object into the prompt, so render from it to match its
    /// tokens. An Anthropic tool is converted to this form.
    pub raw: Value,
}

/// Whether and which tool the model must call.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ToolChoice {
    /// The model decides.
    #[default]
    Auto,
    /// The model must not call a tool.
    None,
    /// The model must call some tool.
    Required,
    /// The model must call this tool. The server checked that it is in the request's tools.
    Named(String),
}

/// A required shape of the output. Anything but `Text` reaches the backend only if
/// [`ModelInfo::supports_response_format`] is set.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ResponseFormat {
    /// Free text.
    #[default]
    Text,
    /// Some JSON object.
    JsonObject,
    /// JSON following a schema, which is the whole `json_schema` object for `OpenAI` and the
    /// `schema` for Anthropic.
    JsonSchema(Value),
}

/// How much the model should reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    /// No reasoning.
    Off,
    /// Short reasoning.
    Low,
    /// Moderate reasoning.
    Medium,
    /// Long reasoning.
    High,
    /// The longest reasoning.
    XHigh,
}

/// The sampling parameters the client set. `None` means the engine's default.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sampling {
    /// The temperature.
    pub temperature: Option<f64>,
    /// The nucleus probability.
    pub top_p: Option<f64>,
    /// The number of top tokens kept.
    pub top_k: Option<u32>,
    /// The random seed.
    pub seed: Option<u64>,
}

/// A normalized chat request from either API.
#[derive(Clone, Debug)]
pub struct ChatRequest {
    /// The conversation, never empty.
    pub messages: Vec<Message>,
    /// The tools the model may call.
    pub tools: Vec<ToolDefinition>,
    /// Whether and which tool the model must call.
    pub tool_choice: ToolChoice,
    /// Whether the model may make several tool calls in a turn.
    pub parallel_tool_calls: bool,
    /// The sampling parameters.
    pub sampling: Sampling,
    /// Sequences that end generation. The backend enforces them, and excludes them from the text.
    pub stop: Vec<String>,
    /// The most tokens to generate, reasoning included. `None` means up to the context limit.
    pub max_tokens: Option<u32>,
    /// The reasoning level. `None` means the engine's default.
    pub reasoning: Option<ReasoningEffort>,
    /// Anthropic's `budget_tokens`, a limit on reasoning tokens, if set.
    pub reasoning_budget_tokens: Option<u32>,
    /// The required shape of the output.
    pub response_format: ResponseFormat,
    /// Whether the client streams. Backends may ignore it: events are the same either way.
    pub stream: bool,
    /// Raised when the client goes away.
    pub cancel: CancelToken,
}

/// A normalized raw completion request: the prompt text goes to the model without a chat template.
#[derive(Clone, Debug)]
pub struct CompletionRequest {
    /// The prompt text.
    pub prompt: String,
    /// The sampling parameters.
    pub sampling: Sampling,
    /// Sequences that end generation.
    pub stop: Vec<String>,
    /// The most tokens to generate.
    pub max_tokens: Option<u32>,
    /// Whether the client streams.
    pub stream: bool,
    /// Raised when the client goes away.
    pub cancel: CancelToken,
}

/// Token counts of a request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    /// Prompt tokens, including cached ones.
    pub prompt_tokens: u64,
    /// Prompt tokens served from the prefix cache.
    pub cached_prompt_tokens: u64,
    /// Generated tokens, including reasoning.
    pub completion_tokens: u64,
    /// Generated tokens that were reasoning.
    pub reasoning_tokens: u64,
    /// How long the engine worked on the prompt of this request, once it has run. It includes neither the queue nor
    /// the turns of other requests.
    pub prompt_time: Option<Duration>,
}

impl Usage {
    /// The prompt tokens that had to run, which are those not served from the prefix cache.
    #[must_use]
    pub fn prompt_tokens_run(&self) -> u64 {
        self.prompt_tokens.saturating_sub(self.cached_prompt_tokens)
    }

    /// The prompt tokens run per second. `None` if it was not measured.
    #[allow(
        clippy::cast_precision_loss,
        reason = "token counts are far below 2^52"
    )]
    #[must_use]
    pub fn prompt_rate(&self) -> Option<f64> {
        let seconds = self.prompt_time?.as_secs_f64();
        (seconds > 0.0 && self.prompt_tokens_run() > 0)
            .then(|| self.prompt_tokens_run() as f64 / seconds)
    }
}

/// Why generation ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// The model ended its turn.
    Stop,
    /// One of the request's stop sequences matched; this is the sequence.
    StopSequence(String),
    /// The token limit was reached.
    Length,
    /// The model made tool calls and waits for the results.
    ToolCalls,
}

/// Why a tool call was voided. There is deliberately no free text here: a reason goes to the client,
/// and must not be able to carry the model's arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolCallAbortReason {
    /// The call's content is not valid.
    Malformed,
    /// Generation ended inside the call.
    Unterminated,
}

impl ToolCallAbortReason {
    /// The reason as shown to the client.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Malformed => "the model produced a malformed tool call",
            Self::Unterminated => "the model did not finish the tool call",
        }
    }
}

/// One item of a generation.
///
/// The order a backend must follow:
///
/// 1. Send a [`Self::Usage`] with the prompt counts as soon as the prompt is tokenized, ahead of
///    prefill. Anthropic's `message_start` carries those counts, and waits for the first event.
/// 2. Any number of reasoning and text deltas and tool calls. A tool call is `ToolCallStart`, any
///    `ToolCallDelta`s, then `ToolCallEnd`, with the same `index`, and nothing else may come between
///    them: Anthropic's content blocks are strictly sequential. Indexes count up from 0. Each delta
///    is sent as soon as it is known, and is any piece of the JSON text.
///    A call that proves malformed after its start ends with `ToolCallAbort` instead of
///    `ToolCallEnd`, and generation carries on: the server cancels a stream, as its client cannot
///    take the fragments back, while a whole response just leaves the call out.
/// 3. A last [`Self::Usage`] (the latest one wins), then [`Self::Finish`], then end of iteration.
///
/// [`Self::Error`] ends the generation at any point. When cancelled, the stream just ends.
#[derive(Clone, Debug, PartialEq)]
pub enum BackendEvent {
    /// More reasoning text.
    ReasoningDelta(String),
    /// More answer text.
    TextDelta(String),
    /// A tool call begins.
    ToolCallStart {
        /// The position of the call in this turn.
        index: u32,
        /// The call id. `None` lets the server generate one in the API's style.
        id: Option<String>,
        /// The tool name.
        name: String,
    },
    /// More of a tool call's arguments, as JSON text.
    ToolCallDelta {
        /// The position of the call in this turn.
        index: u32,
        /// The next piece of JSON text.
        arguments: String,
    },
    /// A tool call is complete.
    ToolCallEnd {
        /// The position of the call in this turn.
        index: u32,
    },
    /// A tool call that started has proved malformed and is void.
    ToolCallAbort {
        /// The position of the call in this turn.
        index: u32,
        /// Why.
        reason: ToolCallAbortReason,
    },
    /// The token counts so far.
    Usage(Usage),
    /// Generation ended.
    Finish(FinishReason),
    /// Generation failed.
    Error(BackendError),
}

/// A failure of the backend.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BackendError {
    /// The request cannot be served as written: maps to HTTP 400.
    #[error("{message}")]
    InvalidRequest {
        /// What is wrong, safe to show to the client.
        message: String,
        /// The request field at fault, if one is.
        param: Option<String>,
    },
    /// The prompt and output do not fit the context: maps to HTTP 400.
    #[error("{0}")]
    ContextLengthExceeded(String),
    /// No capacity now, try again: maps to HTTP 503, or 529 for Anthropic.
    #[error("{0}")]
    Overloaded(String),
    /// The request was cancelled through its token.
    #[error("the request was cancelled")]
    Cancelled,
    /// Anything else: maps to HTTP 500.
    #[error("{0}")]
    Internal(String),
}

/// What the backend serves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    /// The model id reported in every response, whatever name the client asked for.
    pub id: String,
    /// When the model was created, in seconds since the epoch.
    pub created: u64,
    /// The owner reported by `/v1/models`.
    pub owned_by: String,
    /// The context size in tokens.
    pub context_length: u64,
    /// Whether the backend honours [`ChatRequest::response_format`].
    pub supports_response_format: bool,
}

/// The events of one generation. Each `next` blocks until an event is ready.
pub type EventStream = Box<dyn Iterator<Item = BackendEvent> + Send>;

/// The engine, as the server sees it. Calls arrive concurrently from connection threads.
pub trait Backend: Send + Sync + 'static {
    /// Starts a chat generation. May block on admission, with [`ChatRequest::cancel`] raised if the
    /// client leaves meanwhile. An `Err` here becomes a proper HTTP error; once this returns `Ok`
    /// the response headers go out and later failures are in-stream [`BackendEvent::Error`]s.
    ///
    /// # Errors
    /// Returns an error when the request cannot start.
    fn chat(&self, request: ChatRequest) -> Result<EventStream, BackendError>;

    /// Starts a raw completion, under the same rules as [`Self::chat`].
    ///
    /// # Errors
    /// Returns an error when the request cannot start.
    fn complete(&self, request: CompletionRequest) -> Result<EventStream, BackendError>;

    /// Counts the prompt tokens of a request as [`Self::chat`] would.
    ///
    /// # Errors
    /// Returns an error when the request cannot be rendered.
    fn count_tokens(&self, request: &ChatRequest) -> Result<u64, BackendError>;

    /// Describes the model.
    fn model_info(&self) -> ModelInfo;
}

#[cfg(test)]
mod tests {
    use super::*;

    mod prompt_rate {
        use super::*;

        #[test]
        fn counts_only_what_ran_and_needs_a_time() {
            let mut usage = Usage {
                prompt_tokens: 1200,
                cached_prompt_tokens: 200,
                ..Usage::default()
            };
            assert_eq!(usage.prompt_rate(), None);
            usage.prompt_time = Some(Duration::from_millis(500));
            assert_eq!(usage.prompt_tokens_run(), 1000);
            assert_eq!(usage.prompt_rate(), Some(2000.0));
            usage.prompt_time = Some(Duration::ZERO);
            assert_eq!(usage.prompt_rate(), None);
        }
    }

    mod cancel {
        use super::*;

        #[test]
        fn is_seen_by_every_clone() {
            let token = CancelToken::new();
            let clone = token.clone();
            assert!(!clone.is_cancelled());
            token.cancel();
            assert!(clone.is_cancelled());
        }
    }
}
