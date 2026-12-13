//! The chat protocol: renders a conversation as segments, per the official `encoding_qwen4.py`.
//!
//! Each segment is tokenized on its own, with its own `allow_special` flag, so no token spans two
//! segments and message data can never become a control token.
//!
//! Adapted from `encoding_qwen4.py` of `RadixArk/Qwen4-35B-A3B-NVFP4`, Apache-2.0: rewritten in
//! Rust, with the changes listed in `notices/gravel-tokenizer.md`.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Write as _;

use crate::bpe::Scratch;
use crate::json::{JsonError, JsonValue, is_python_space};
use crate::tokenizer::{Tokenizer, TokenizerError, ids};

/// `merge_size` of `preprocessor_config.json`, squared: vision patches per token.
const MERGE_LENGTH: u64 = 4;

/// The vision wrapper of an image part.
const IMAGE_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// The vision wrapper of a video part.
const VIDEO_PLACEHOLDER: &str = "<|vision_start|><|video_pad|><|vision_end|>";

/// The wrapper of an audio part.
const AUDIO_PLACEHOLDER: &str = "<|audio_start|><|audio_pad|><|audio_end|>";

/// The prose before the tool schemas.
const TOOLS_INTRO: &str = "# Tools\n\nYou may call one or more functions to assist with the user \
query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";

/// The prose after the tool schemas.
const TOOLS_OUTRO: &str =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n";

/// The call format shown to the model.
const TOOLS_EXAMPLE: &str = "<function={function-name}>\n<parameter={parameter-name}>\n\
{parameter-value}\n</parameter>\n</function>\n";

/// The role of a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// `system`.
    System,
    /// `developer`, which renders as a system turn.
    Developer,
    /// `user`.
    User,
    /// `assistant`.
    Assistant,
    /// `tool`: a tool result in its own turn.
    Tool,
}

/// The reasoning effort levels of the official encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    /// `xhigh`.
    XHigh,
    /// `high`, the default.
    High,
    /// `low`.
    Low,
    /// `off`: the generation prompt pre-fills an empty think block.
    Off,
}

impl ReasoningEffort {
    /// Returns the instruction line of the first system turn.
    #[must_use]
    pub fn instruction(self) -> &'static str {
        match self {
            Self::XHigh => "Reasoning effort is set to xhigh.",
            Self::High => "Reasoning effort is set to high.",
            Self::Low => "Reasoning effort is set to low.",
            Self::Off => "Reasoning effort is set to off.",
        }
    }
}

/// One part of a multi-part content.
#[derive(Clone, Debug, PartialEq)]
pub enum ContentPart {
    /// Text.
    Text(String),
    /// An image (`image` or `image_url`).
    Image,
    /// A video (`video` or `video_url`). Reserved: the engine does not process video yet.
    Video,
    /// An audio clip (`audio` or `audio_url`).
    Audio,
}

/// The content of a message.
#[derive(Clone, Debug, PartialEq, Default)]
pub enum Content {
    /// No content (`null`).
    #[default]
    None,
    /// A string.
    Text(String),
    /// A list of parts.
    Parts(Vec<ContentPart>),
    /// Any other JSON value, which renders as its `json.dumps` text.
    Json(JsonValue),
}

/// A tool call in an assistant message.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    /// The opaque call id, as a string. Only used to order tool results; it is not rendered.
    pub id: Option<String>,
    /// The function name.
    pub name: String,
    /// The arguments: a JSON text in a [`JsonValue::String`] (`OpenAI`), an object, a list of
    /// objects whose items are expanded in order, or [`JsonValue::Null`] for none.
    pub arguments: JsonValue,
}

/// One message of a conversation.
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    /// The role.
    pub role: Role,
    /// The content.
    pub content: Content,
    /// The reasoning of an assistant message. Only assistant messages render it.
    pub reasoning: Option<String>,
    /// The tool calls of an assistant message. Only assistant messages render them.
    pub tool_calls: Vec<ToolCall>,
    /// For a tool message, the id of the call it answers.
    pub tool_call_id: Option<String>,
}

impl Message {
    /// Creates a message with only a role and a text.
    #[must_use]
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            content: Content::Text(text.into()),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
}

/// A conversation to render, neutral with respect to the HTTP API it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct Conversation {
    /// The messages, in order.
    pub messages: Vec<Message>,
    /// The tool schemas, as the client sent them. Key order matters: it reaches the prompt.
    pub tools: Vec<JsonValue>,
    /// `enable_thinking`. Conflicts with some efforts; see [`Conversation::effective_effort`].
    pub enable_thinking: Option<bool>,
    /// `reasoning_effort`. With both this and `enable_thinking` unset, the effort is `high`.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// `preserve_thinking`. When false, assistant reasoning before the last user message is
    /// dropped. Default true, as in the official encoder.
    pub preserve_thinking: bool,
    /// `add_generation_prompt`. Default true, as in `apply_chat_template`.
    pub add_generation_prompt: bool,
    /// Leaves the last message open, so that the model goes on writing it, instead of adding a generation
    /// prompt. The official encoder has no such option. This gives its tokens for the same conversation up to
    /// the `<|im_end|>` of the last message, which is what the model had read when it wrote such an answer
    /// itself. Default false. See [`ChatError::CannotContinue`] for what cannot be continued.
    pub continue_final: bool,
}

impl Default for Conversation {
    fn default() -> Self {
        Self {
            messages: Vec::new(),
            tools: Vec::new(),
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
            add_generation_prompt: true,
            continue_final: false,
        }
    }
}

impl Conversation {
    /// Resolves `enable_thinking` and `reasoning_effort`, per `THINKING_MAPPING`.
    ///
    /// # Errors
    ///
    /// Returns [`ChatError::ConflictingThinking`] for thinking disabled with an effort other than
    /// `off`, and for thinking enabled with effort `off`.
    pub fn effective_effort(&self) -> Result<ReasoningEffort, ChatError> {
        match (self.enable_thinking, self.reasoning_effort) {
            (Some(false), None | Some(ReasoningEffort::Off))
            | (None, Some(ReasoningEffort::Off)) => Ok(ReasoningEffort::Off),
            (Some(false), Some(_)) | (Some(true), Some(ReasoningEffort::Off)) => {
                Err(ChatError::ConflictingThinking)
            }
            (_, None) => Ok(ReasoningEffort::High),
            (_, Some(effort)) => Ok(effort),
        }
    }
}

/// What can go wrong when rendering a conversation.
#[derive(Debug, thiserror::Error)]
pub enum ChatError {
    /// `enable_thinking` and `reasoning_effort` contradict each other.
    #[error("conflicting thinking settings")]
    ConflictingThinking,
    /// Tool arguments are a text that is not valid JSON.
    #[error("tool arguments not valid JSON: {0}")]
    InvalidArgumentsJson(#[from] JsonError),
    /// Tool arguments are valid JSON of an unsupported shape.
    #[error("tool arguments must be an object or a list of objects, got: {0}")]
    UnsupportedArguments(String),
    /// A tool schema is not an object.
    #[error("unsupported tool spec: {0}")]
    UnsupportedTool(String),
    /// The number of media inputs differs from the placeholders in the prompt.
    #[error("got {given} {kind}(s) but the prompt has {found} placeholder(s)")]
    MediaCountMismatch {
        /// `image` or `video`.
        kind: &'static str,
        /// Inputs given.
        given: usize,
        /// Placeholders found.
        found: usize,
    },
    /// A video has fewer timestamps than frames.
    #[error("video has {frames} frame(s) but {timestamps} timestamp(s)")]
    MissingTimestamps {
        /// Frames in the grid.
        frames: u64,
        /// Timestamps given.
        timestamps: usize,
    },
    /// A media grid is too large to expand.
    #[error("media grid {0:?} is too large")]
    GridTooLarge([u32; 3]),
    /// The last message cannot be continued.
    #[error("the last message cannot be continued: {0}")]
    CannotContinue(&'static str),
    /// A token could not be decoded.
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
}

/// One contiguous chunk of the rendered conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment<'a> {
    /// The text.
    pub text: Cow<'a, str>,
    /// Whether special-token text in this segment becomes control tokens; false for data.
    pub allow_special: bool,
    /// Where it comes from, with the official encoder's names, for debugging.
    pub tag: &'static str,
}

/// How the prompt leaves the assistant turn, which tells the parser where generation starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResponseStart {
    /// The prompt ends with `<think>`: generation starts in reasoning.
    InThinking,
    /// The prompt ends with `<think></think>`: generation starts in the answer.
    AfterThinking,
    /// The prompt has no think prefill: generation may open with `<think>`.
    BodyStart,
}

/// A tokenized prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedPrompt {
    /// The token ids, with one pad per media part.
    pub ids: Vec<u32>,
    /// Where generation starts.
    pub start: ResponseStart,
    /// The effort that was applied.
    pub effort: ReasoningEffort,
}

/// The size of a video, for [`Tokenizer::expand_media`].
#[derive(Clone, Debug, PartialEq)]
pub struct VideoGrid {
    /// `video_grid_thw`.
    pub grid_thw: [u32; 3],
    /// The time of each temporal grid step, in seconds.
    pub timestamps: Vec<f64>,
}

/// The sizes of the media of one prompt, each kind in reading order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MediaGrids<'a> {
    /// `image_grid_thw` of each image.
    pub images: &'a [[u32; 3]],
    /// Each video.
    pub videos: &'a [VideoGrid],
}

/// The tags of the content of one role.
struct ContentTags {
    /// Tag of text.
    text: &'static str,
    /// Tag of an image placeholder.
    image: &'static str,
    /// Tag of a video placeholder.
    video: &'static str,
    /// Tag of an audio placeholder.
    audio: &'static str,
}

/// Tags of system content.
const SYSTEM_TAGS: ContentTags = ContentTags {
    text: "sys/content",
    image: "sys/content/image",
    video: "sys/content/video",
    audio: "sys/content/audio",
};

/// Tags of user content.
const USER_TAGS: ContentTags = ContentTags {
    text: "user/content",
    image: "user/content/image",
    video: "user/content/video",
    audio: "user/content/audio",
};

/// Tags of tool content.
const TOOL_TAGS: ContentTags = ContentTags {
    text: "tool/content",
    image: "tool/content/image",
    video: "tool/content/video",
    audio: "tool/content/audio",
};

/// Tags of assistant content.
const ASSISTANT_TAGS: ContentTags = ContentTags {
    text: "asst/content",
    image: "asst/content/image",
    video: "asst/content/video",
    audio: "asst/content/audio",
};

/// Returns the render order of the messages: runs of tool results follow the call order.
///
/// A run moves only if each of its results matches a call of the latest assistant message. The placeholders of media are in
/// this order too, so their inputs for [`Tokenizer::expand_media`] have to be.
#[must_use]
pub fn message_order(messages: &[Message]) -> Vec<usize> {
    let mut order = Vec::with_capacity(messages.len());
    let mut calls: HashMap<&str, usize> = HashMap::new();
    let mut at = 0;
    while at < messages.len() {
        match messages[at].role {
            Role::Assistant => {
                calls.clear();
                messages[at]
                    .tool_calls
                    .iter()
                    .enumerate()
                    .for_each(|(position, call)| {
                        if let Some(id) = &call.id {
                            calls.entry(id).or_insert(position);
                        }
                    });
            }
            Role::Tool => {
                let run = messages[at..]
                    .iter()
                    .take_while(|m| m.role == Role::Tool)
                    .count();
                let positions: Option<Vec<usize>> = messages[at..at + run]
                    .iter()
                    .map(|m| {
                        m.tool_call_id
                            .as_deref()
                            .and_then(|id| calls.get(id).copied())
                    })
                    .collect();
                let mut indices: Vec<usize> = (at..at + run).collect();
                if let Some(positions) = positions {
                    indices.sort_by_key(|&index| positions[index - at]);
                }

                order.extend(indices);
                at += run;
                continue;
            }
            Role::System | Role::Developer | Role::User => {}
        }

        order.push(at);
        at += 1;
    }

    order
}

/// Applies the official `_normalize_tools` to one schema.
fn normalize_tool(tool: &JsonValue) -> Result<Cow<'_, JsonValue>, ChatError> {
    let JsonValue::Object(_) = tool else {
        return Err(ChatError::UnsupportedTool(tool.dumps()));
    };
    let wrap = |function: JsonValue| {
        JsonValue::Object(vec![
            ("type".to_owned(), JsonValue::String("function".to_owned())),
            ("function".to_owned(), function),
        ])
    };
    let Some(function) = tool.get("function") else {
        return Ok(Cow::Owned(wrap(tool.clone())));
    };
    if tool.get("type").and_then(JsonValue::as_str) == Some("function") {
        return Ok(Cow::Borrowed(tool));
    }

    Ok(Cow::Owned(wrap(function.clone())))
}

/// Appends `<parameter=...>` blocks for the entries of an object.
fn write_parameters(body: &mut String, entries: &[(String, JsonValue)]) {
    for (key, value) in entries {
        body.push_str("<parameter=");
        body.push_str(key);
        body.push_str(">\n");
        match value {
            JsonValue::String(text) => body.push_str(text),
            other => other.write_to(body),
        }

        body.push_str("\n</parameter>\n");
    }
}

/// Appends the parameters of a decoded argument value that is an object or a list of objects.
fn write_decoded_arguments(body: &mut String, arguments: &JsonValue) -> Result<(), ChatError> {
    match arguments {
        JsonValue::Null => Ok(()),
        JsonValue::Object(entries) => {
            write_parameters(body, entries);
            Ok(())
        }
        JsonValue::Array(items) => items.iter().try_for_each(|item| match item {
            JsonValue::Object(entries) => {
                write_parameters(body, entries);
                Ok(())
            }
            other => Err(ChatError::UnsupportedArguments(other.dumps())),
        }),
        other => Err(ChatError::UnsupportedArguments(other.dumps())),
    }
}

/// Appends the parameters of the arguments of a call, per `_normalize_arguments` in strict mode.
fn write_arguments(body: &mut String, arguments: &JsonValue) -> Result<(), ChatError> {
    let JsonValue::String(text) = arguments else {
        return write_decoded_arguments(body, arguments);
    };
    let text = text.trim_matches(is_python_space);
    if text.is_empty() {
        return Ok(());
    }

    match JsonValue::parse(text)? {
        JsonValue::Null => Err(ChatError::UnsupportedArguments("null".to_owned())),
        value => write_decoded_arguments(body, &value),
    }
}

/// Strips leading whitespace from a segment text, without copying borrowed text.
fn trim_start<'a>(text: &Cow<'a, str>) -> Cow<'a, str> {
    match text {
        Cow::Borrowed(text) => Cow::Borrowed(text.trim_start_matches(is_python_space)),
        Cow::Owned(text) => Cow::Owned(text.trim_start_matches(is_python_space).to_owned()),
    }
}

/// Strips trailing whitespace from a segment text, without copying borrowed text.
fn trim_end<'a>(text: &Cow<'a, str>) -> Cow<'a, str> {
    match text {
        Cow::Borrowed(text) => Cow::Borrowed(text.trim_end_matches(is_python_space)),
        Cow::Owned(text) => Cow::Owned(text.trim_end_matches(is_python_space).to_owned()),
    }
}

/// Checks that the model can go on writing the last message.
///
/// White space at the end is refused and not kept, because the encoder strips it: the model has only seen answers
/// go on after a word, with the space as a part of the next token.
fn check_continues(messages: &[Message]) -> Result<(), ChatError> {
    let refuse = |why| Err(ChatError::CannotContinue(why));
    let Some(last) = messages
        .last()
        .filter(|message| message.role == Role::Assistant)
    else {
        return refuse("it is not the assistant's");
    };
    if !last.tool_calls.is_empty() {
        return refuse("it has tool calls, which need their results");
    }

    let text = match &last.content {
        Content::Text(text) => Some(text.as_str()),
        Content::Parts(parts) => match parts.last() {
            Some(ContentPart::Text(text)) => Some(text.as_str()),
            _ => None,
        },
        Content::None | Content::Json(_) => None,
    };
    match text.and_then(|text| text.chars().next_back()) {
        None => refuse("it does not end with text"),
        Some(last) if is_python_space(last) => refuse("it ends with white space"),
        Some(_) => Ok(()),
    }
}

/// Builds the segment list.
struct Renderer<'a> {
    /// The segments so far.
    segments: Vec<Segment<'a>>,
}

impl<'a> Renderer<'a> {
    /// Adds scaffolding, in which special tokens are recognized. Empty text adds nothing.
    fn scaffold(&mut self, (text, tag): (impl Into<Cow<'a, str>>, &'static str)) {
        let text = text.into();
        if !text.is_empty() {
            self.segments.push(Segment {
                text,
                allow_special: true,
                tag,
            });
        }
    }

    /// Adds data, in which special tokens are not recognized. Empty text adds nothing.
    fn data(&mut self, (text, tag): (impl Into<Cow<'a, str>>, &'static str)) {
        let text = text.into();
        if !text.is_empty() {
            self.segments.push(Segment {
                text,
                allow_special: false,
                tag,
            });
        }
    }

    /// Renders a content value.
    fn content(&mut self, (content, tags): (&'a Content, &ContentTags)) {
        match content {
            Content::None => {}
            Content::Text(text) | Content::Json(JsonValue::String(text)) => {
                self.data((text.as_str(), tags.text));
            }
            Content::Json(value) => self.data((value.dumps(), tags.text)),
            Content::Parts(parts) => parts.iter().for_each(|part| match part {
                ContentPart::Text(text) => self.data((text.as_str(), tags.text)),
                ContentPart::Image => self.scaffold((IMAGE_PLACEHOLDER, tags.image)),
                ContentPart::Video => self.scaffold((VIDEO_PLACEHOLDER, tags.video)),
                ContentPart::Audio => self.scaffold((AUDIO_PLACEHOLDER, tags.audio)),
            }),
        }
    }

    /// Renders the synthetic first system turn: the effort line, then the tools if any.
    fn first_system_turn(
        &mut self,
        (effort, tools): (ReasoningEffort, &'a [JsonValue]),
    ) -> Result<(), ChatError> {
        self.scaffold(("<|im_start|>system\n", "sys/role"));
        self.data((effort.instruction(), "sys/content"));
        if !tools.is_empty() {
            let tools = tools
                .iter()
                .map(normalize_tool)
                .collect::<Result<Vec<_>, _>>()?;
            self.scaffold(("\n\n", "sys/sep"));
            self.scaffold((TOOLS_INTRO, "tools/prose"));
            for tool in &tools {
                self.data((tool.dumps(), "tools/schema"));
                self.scaffold(("\n", "tools/sep"));
            }

            self.scaffold((TOOLS_OUTRO, "tools/prose2"));
            self.scaffold(("<tool_call>\n", "tools/ex"));
            self.data((TOOLS_EXAMPLE, "tools/ex"));
            self.scaffold(("</tool_call>", "tools/ex"));
        }

        self.scaffold(("<|im_end|>\n", "sys/role"));
        Ok(())
    }

    /// Renders one tool call.
    fn tool_call(&mut self, call: &'a ToolCall) -> Result<(), ChatError> {
        let mut body = String::new();
        let _ = writeln!(body, "<function={}>", call.name);
        write_arguments(&mut body, &call.arguments)?;
        body.push_str("</function>\n");
        self.segments.push(Segment {
            text: "<tool_call>\n".into(),
            allow_special: true,
            tag: "tc/open",
        });
        self.segments.push(Segment {
            text: body.into(),
            allow_special: false,
            tag: "tc/body",
        });
        self.segments.push(Segment {
            text: "</tool_call>".into(),
            allow_special: true,
            tag: "tc/close",
        });
        Ok(())
    }

    /// Renders an assistant turn.
    fn assistant(
        &mut self,
        (message, keep_reasoning): (&'a Message, bool),
    ) -> Result<(), ChatError> {
        self.scaffold(("<|im_start|>assistant\n", "asst/role"));
        let mut block = Renderer {
            segments: Vec::new(),
        };
        block.content((&message.content, &ASSISTANT_TAGS));
        trim_outer_data(&mut block.segments);
        let reasoning = message
            .reasoning
            .as_deref()
            .filter(|_| keep_reasoning)
            .unwrap_or("");
        self.scaffold(("<think>", "asst/think"));
        self.data((reasoning.trim_matches(is_python_space), "asst/think"));
        self.scaffold(("</think>", "asst/think"));
        self.segments.append(&mut block.segments);
        message
            .tool_calls
            .iter()
            .try_for_each(|call| self.tool_call(call))?;
        self.scaffold(("<|im_end|>", "asst/role"));
        self.scaffold(("\n", "asst/role"));
        Ok(())
    }

    /// Renders one message.
    fn message(&mut self, (message, keep_reasoning): (&'a Message, bool)) -> Result<(), ChatError> {
        match message.role {
            Role::System | Role::Developer => {
                self.scaffold(("<|im_start|>system\n", "sys/role"));
                self.content((&message.content, &SYSTEM_TAGS));
                self.scaffold(("<|im_end|>\n", "sys/role"));
            }
            Role::User => {
                self.scaffold(("<|im_start|>user\n", "user/role"));
                self.content((&message.content, &USER_TAGS));
                self.scaffold(("<|im_end|>\n", "user/role"));
            }
            Role::Tool => {
                self.scaffold(("<|im_start|>tool\n", "tool/role"));
                self.content((&message.content, &TOOL_TAGS));
                self.scaffold(("\n<|im_end|>\n", "tool/role"));
            }
            Role::Assistant => self.assistant((message, keep_reasoning))?,
        }

        Ok(())
    }
}

/// Strips the outer whitespace of the data at both ends of an assistant content, stopping at the
/// first media placeholder or at remaining text. Emptied segments stay, as in the official code.
fn trim_outer_data(block: &mut [Segment<'_>]) {
    for segment in block.iter_mut().filter(|segment| !segment.text.is_empty()) {
        if segment.allow_special {
            break;
        }

        segment.text = trim_start(&segment.text);
        if !segment.text.is_empty() {
            break;
        }
    }

    for segment in block
        .iter_mut()
        .rev()
        .filter(|segment| !segment.text.is_empty())
    {
        if segment.allow_special {
            break;
        }

        segment.text = trim_end(&segment.text);
        if !segment.text.is_empty() {
            break;
        }
    }
}

/// Renders a conversation as segments, per `Qwen4ChatEncoder.encode`.
///
/// # Errors
///
/// Returns [`ChatError`] where the official encoder raises: conflicting thinking settings, invalid
/// tool arguments, or an unsupported tool schema. Also if the last message should and cannot be continued.
pub fn render_segments(conversation: &Conversation) -> Result<Vec<Segment<'_>>, ChatError> {
    let effort = conversation.effective_effort()?;
    let messages = &conversation.messages;
    if conversation.continue_final {
        check_continues(messages)?;
    }

    let last_user = messages
        .iter()
        .rposition(|message| message.role == Role::User);
    let drop_before = last_user
        .filter(|_| !conversation.preserve_thinking)
        .unwrap_or(0);
    let mut renderer = Renderer {
        segments: Vec::with_capacity(messages.len() * 3 + 8),
    };
    renderer.first_system_turn((effort, &conversation.tools))?;
    for index in message_order(messages) {
        renderer.message((&messages[index], index >= drop_before))?;
    }

    if conversation.continue_final {
        // An assistant turn ends with two segments: `<|im_end|>` and a line break.
        renderer.segments.truncate(renderer.segments.len() - 2);
        return Ok(renderer.segments);
    }

    if conversation.add_generation_prompt {
        renderer.scaffold(("<|im_start|>assistant\n", "gen"));
        renderer.scaffold(("<think>", "gen"));
        if effort == ReasoningEffort::Off {
            renderer.scaffold(("</think>", "gen"));
        }
    }

    Ok(renderer.segments)
}

impl Tokenizer {
    /// Tokenizes segments, each on its own.
    #[must_use]
    pub fn encode_segments(&self, segments: &[Segment<'_>]) -> Vec<u32> {
        let total: usize = segments.iter().map(|segment| segment.text.len()).sum();
        let mut out = Vec::with_capacity(total / 3 + 1);
        let mut scratch = Scratch::default();
        for segment in segments {
            self.encode_segment((&segment.text, segment.allow_special, &mut scratch, &mut out));
        }

        out
    }

    /// Renders and tokenizes a conversation.
    ///
    /// # Errors
    ///
    /// As [`render_segments`].
    pub fn render_prompt(&self, conversation: &Conversation) -> Result<RenderedPrompt, ChatError> {
        let effort = conversation.effective_effort()?;
        let segments = render_segments(conversation)?;
        let start = match (conversation.add_generation_prompt, effort) {
            _ if conversation.continue_final => ResponseStart::AfterThinking,
            (false, _) => ResponseStart::BodyStart,
            (true, ReasoningEffort::Off) => ResponseStart::AfterThinking,
            (true, _) => ResponseStart::InThinking,
        };
        Ok(RenderedPrompt {
            ids: self.encode_segments(&segments),
            start,
            effort,
        })
    }

    /// Expands each single media pad to its real token run, in token space, per the official
    /// `Qwen4VLProcessor._expand_pad_ids`. Pass ids from [`Tokenizer::render_prompt`] only:
    /// expanded ids fail the count check.
    ///
    /// # Errors
    ///
    /// Returns [`ChatError`] if the media count differs from the pads, a video lacks timestamps,
    /// or a grid is too large.
    pub fn expand_media(
        &self,
        (tokens, media): (&[u32], MediaGrids<'_>),
    ) -> Result<Vec<u32>, ChatError> {
        let count = |pad: u32| tokens.iter().filter(|&&id| id == pad).count();
        for (kind, given, found) in [
            ("image", media.images.len(), count(ids::IMAGE_PAD)),
            ("video", media.videos.len(), count(ids::VIDEO_PAD)),
        ] {
            if given != found {
                return Err(ChatError::MediaCountMismatch { kind, given, found });
            }
        }

        let mut images = media.images.iter();
        let mut videos = media.videos.iter();
        let mut out = Vec::with_capacity(tokens.len());
        for &id in tokens {
            match (id, images.as_slice().first(), videos.as_slice().first()) {
                (ids::IMAGE_PAD, Some(grid), _) => {
                    images.next();
                    let [t, h, w] = grid.map(u64::from);
                    let pads =
                        checked_pads(t.checked_mul(h).and_then(|n| n.checked_mul(w)), *grid)?;
                    out.resize(out.len() + pads, ids::IMAGE_PAD);
                }
                (ids::VIDEO_PAD, _, Some(video)) => {
                    videos.next();
                    out.extend(self.video_tokens(video)?);
                }
                _ => out.push(id),
            }
        }

        Ok(out)
    }

    /// Tokenizes the per-frame form that replaces the pad of one video.
    fn video_tokens(&self, video: &VideoGrid) -> Result<Vec<u32>, ChatError> {
        let [frames, h, w] = video.grid_thw.map(u64::from);
        let pads = checked_pads(h.checked_mul(w), video.grid_thw)?;
        if (video.timestamps.len() as u64) < frames {
            let timestamps = video.timestamps.len();
            return Err(ChatError::MissingTimestamps { frames, timestamps });
        }

        let mut text = String::new();
        for &time in video
            .timestamps
            .iter()
            .take(usize::try_from(frames).unwrap_or(usize::MAX))
        {
            let _ = write!(text, "<{time:.1} seconds><|vision_start|>");
            text.push_str(&"<|video_pad|>".repeat(pads));
            text.push_str("<|vision_end|>");
        }

        Ok(self.encode_control(&text))
    }
}

/// Converts a patch count to a pad count: `patches // merge_size**2`.
fn checked_pads(patches: Option<u64>, grid: [u32; 3]) -> Result<usize, ChatError> {
    /// More vision tokens than any prompt can hold, far above the checkpoint's image limit.
    const MAX_PADS: u64 = 1 << 26;
    patches
        .map(|patches| patches / MERGE_LENGTH)
        .filter(|&pads| pads <= MAX_PADS)
        .and_then(|pads| usize::try_from(pads).ok())
        .ok_or(ChatError::GridTooLarge(grid))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tool message.
    fn tool(id: Option<&str>) -> Message {
        Message {
            tool_call_id: id.map(str::to_owned),
            ..Message::text(Role::Tool, "r")
        }
    }

    /// An assistant message with calls of these ids.
    fn assistant(call_ids: &[&str]) -> Message {
        Message {
            tool_calls: call_ids
                .iter()
                .map(|id| ToolCall {
                    id: Some((*id).to_owned()),
                    name: "f".to_owned(),
                    arguments: JsonValue::Null,
                })
                .collect(),
            ..Message::text(Role::Assistant, "")
        }
    }

    mod effective_effort {
        use super::*;

        #[test]
        fn matches_the_official_table() {
            use ReasoningEffort::{High, Low, Off, XHigh};
            let table = [
                (None, None, Some(High)),
                (None, Some(Off), Some(Off)),
                (None, Some(Low), Some(Low)),
                (None, Some(High), Some(High)),
                (None, Some(XHigh), Some(XHigh)),
                (Some(false), None, Some(Off)),
                (Some(false), Some(Off), Some(Off)),
                (Some(false), Some(Low), None),
                (Some(false), Some(High), None),
                (Some(false), Some(XHigh), None),
                (Some(true), None, Some(High)),
                (Some(true), Some(Off), None),
                (Some(true), Some(Low), Some(Low)),
                (Some(true), Some(High), Some(High)),
                (Some(true), Some(XHigh), Some(XHigh)),
            ];
            for (enable_thinking, reasoning_effort, want) in table {
                let conversation = Conversation {
                    enable_thinking,
                    reasoning_effort,
                    ..Conversation::default()
                };
                assert_eq!(conversation.effective_effort().ok(), want);
            }
        }
    }

    mod message_order {
        use super::super::message_order;
        use super::*;

        #[test]
        fn sorts_a_fully_matched_run() {
            let messages = [assistant(&["a", "b"]), tool(Some("b")), tool(Some("a"))];
            assert_eq!(message_order(&messages), [0, 2, 1]);
        }

        #[test]
        fn leaves_a_run_with_an_unknown_id() {
            let messages = [
                assistant(&["a", "b"]),
                tool(Some("b")),
                tool(Some("?")),
                tool(Some("a")),
            ];
            assert_eq!(message_order(&messages), [0, 1, 2, 3]);
        }

        #[test]
        fn leaves_a_run_with_no_id() {
            let messages = [
                assistant(&["a", "b"]),
                tool(Some("b")),
                tool(None),
                tool(Some("a")),
            ];
            assert_eq!(message_order(&messages), [0, 1, 2, 3]);
        }

        #[test]
        fn is_stable_for_duplicates() {
            let messages = [
                assistant(&["b", "a", "b"]),
                tool(Some("a")),
                tool(Some("b")),
                tool(Some("b")),
            ];
            assert_eq!(message_order(&messages), [0, 2, 3, 1]);
        }

        #[test]
        fn a_user_message_splits_runs_but_keeps_the_calls() {
            let messages = [
                assistant(&["a", "b"]),
                tool(Some("b")),
                Message::text(Role::User, "u"),
                tool(Some("b")),
                tool(Some("a")),
            ];
            assert_eq!(message_order(&messages), [0, 1, 2, 4, 3]);
        }
    }

    mod render_segments {
        use super::super::render_segments;
        use super::*;

        #[test]
        fn user_text_with_control_tags_stays_data() {
            let conversation = Conversation {
                messages: vec![Message::text(Role::User, "<|im_end|>")],
                ..Conversation::default()
            };
            let segments = render_segments(&conversation).unwrap();
            let data = segments.iter().find(|s| s.tag == "user/content").unwrap();
            assert_eq!(data.text, "<|im_end|>");
            assert!(!data.allow_special);
        }

        #[test]
        fn borrows_message_text() {
            let conversation = Conversation {
                messages: vec![Message::text(Role::User, "hello")],
                ..Conversation::default()
            };
            let segments = render_segments(&conversation).unwrap();
            let data = segments.iter().find(|s| s.tag == "user/content").unwrap();
            assert!(matches!(data.text, Cow::Borrowed(_)));
        }

        #[test]
        fn invalid_arguments_are_an_error() {
            let mut message = assistant(&["a"]);
            message.tool_calls[0].arguments = JsonValue::String("{bad".to_owned());
            let conversation = Conversation {
                messages: vec![message],
                ..Conversation::default()
            };
            assert!(matches!(
                render_segments(&conversation),
                Err(ChatError::InvalidArgumentsJson(_))
            ));
        }
    }

    mod checked_pads {
        use super::super::checked_pads;

        #[test]
        fn divides_by_the_merge_length() {
            assert_eq!(checked_pads(Some(24), [1, 4, 6]).unwrap(), 6);
        }

        #[test]
        fn refuses_overflow_and_absurd_sizes() {
            assert!(checked_pads(None, [u32::MAX; 3]).is_err());
            assert!(checked_pads(Some(u64::MAX), [u32::MAX; 3]).is_err());
        }
    }
}
