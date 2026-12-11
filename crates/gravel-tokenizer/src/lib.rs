//! The Qwen4 tokenizer, chat protocol, and thinking and tool-call parsing.
//!
//! * [`Tokenizer`] is the BPE tokenizer built from `tiktoken.model` and `tokenizer_config.json`.
//! * [`render_segments`] and [`Tokenizer::render_prompt`] implement the official chat encoder.
//! * [`ResponseParser`] splits generated token ids into reasoning, text and tool calls.
//!
//! The behaviour follows `encoding_qwen4.py`, `tokenization_qwen4.py` and `qwen4_detector.py` of
//! `RadixArk/Qwen4-35B-A3B-NVFP4`. See `notices/gravel-tokenizer.md` for the licence of that material.

#![forbid(unsafe_code)]

mod bpe;
mod call_stream;
mod chat;
mod forced_call;
mod json;
mod parser;
mod pattern;
mod tokenizer;
mod unicode;
mod unicode_data;

pub use chat::{
    ChatError, Content, ContentPart, Conversation, MediaGrids, Message, ReasoningEffort,
    RenderedPrompt, ResponseStart, Role, Segment, ToolCall, VideoGrid, message_order,
    render_segments,
};
pub use json::{JsonError, JsonValue};
pub use parser::{
    EndReason, ParseEvent, ParseIssue, ParsedResponse, ParsedToolCall, ParserConfig, ResponseParser,
};
pub use tokenizer::{
    SamplingDefaults, StreamDecoder, Tokenizer, TokenizerAssets, TokenizerError, ids,
};
