//! The Qwen4 tokenizer, chat protocol, and thinking and tool-call parsing.

#![forbid(unsafe_code)]
#![allow(dead_code, reason = "the chat protocol, next, uses the rest")]

mod bpe;
mod json;
mod pattern;
mod tokenizer;
mod unicode;
mod unicode_data;

pub use json::{JsonError, JsonValue};
pub use tokenizer::{
    SamplingDefaults, StreamDecoder, Tokenizer, TokenizerAssets, TokenizerError, ids,
};
