//! Builds chat requests from the command line's settings.

use gravel_server::{
    CancelToken, ChatRequest, ContentPart, Message, ResponseFormat, Role, ToolChoice,
};

use crate::cli::GenerationArgs;

/// Builds a request for a conversation, after the system prompt if there is one.
pub fn chat(
    generation: &GenerationArgs,
    (conversation, stream, cancel): (Vec<Message>, bool, CancelToken),
) -> ChatRequest {
    let system = generation
        .system
        .iter()
        .map(|text| Message::new(Role::System, vec![ContentPart::Text(text.clone())]));
    ChatRequest {
        messages: system.chain(conversation).collect(),
        tools: Vec::new(),
        tool_choice: ToolChoice::Auto,
        parallel_tool_calls: true,
        sampling: generation.sampling(),
        stop: generation.stop.clone(),
        max_tokens: generation.max_tokens,
        reasoning: generation.effort.map(Into::into),
        reasoning_budget_tokens: None,
        response_format: ResponseFormat::Text,
        stream,
        cancel,
    }
}
