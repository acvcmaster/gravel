//! The HTTP server: `OpenAI` and Anthropic compatible endpoints, metrics and a web page.
//!
//! The server is synchronous: one thread per connection over `httparse`, and while a request
//! generates, one more thread that watches for the client going away. It speaks only normalized
//! requests and events through [`Backend`]; tokens and templates live behind that trait.

#![forbid(unsafe_code)]

mod anthropic;
mod backend;
mod connection;
mod error;
mod generation;
mod http;
mod json;
pub mod mock;
mod openai;
mod origin;
mod replay;
mod search;
mod server;
mod web;

pub use backend::{
    Backend, BackendError, BackendEvent, CancelToken, ChatRequest, CompletionRequest, ContentPart,
    EventStream, FinishReason, ImageSource, Message, ModelInfo, ReasoningEffort, ResponseFormat,
    Role, Sampling, ToolCall, ToolCallAbortReason, ToolChoice, ToolDefinition, Usage,
};
pub use search::{
    DuckDuckGo, Exa, ExaAnswer, ExaKey, SearchError, SearchProvider, SearchQuery, SearchResult,
    WebSearch,
};
pub use server::{ApiKey, Server, ServerConfig, ServerError, ServerHandle, ServerParts};
