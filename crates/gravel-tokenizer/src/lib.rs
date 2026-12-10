//! The Qwen4 tokenizer, chat protocol, and thinking and tool-call parsing.

#![forbid(unsafe_code)]

mod bpe;
mod chat;
mod json;
mod pattern;
mod tokenizer;
mod unicode;
mod unicode_data;

pub use chat::{
    ChatError, Content, ContentPart, Conversation, MediaGrids, Message, ReasoningEffort,
    RenderedPrompt, ResponseStart, Role, Segment, ToolCall, VideoGrid, render_segments,
};
pub use json::{JsonError, JsonValue};
pub use tokenizer::{
    SamplingDefaults, StreamDecoder, Tokenizer, TokenizerAssets, TokenizerError, ids,
};
