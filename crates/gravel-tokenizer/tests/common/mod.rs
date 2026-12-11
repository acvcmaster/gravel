//! Shared helpers of the golden tests: load fixtures, and map fixture messages (the shapes the
//! official Python encoder accepts) to the neutral structs, as the server does for API requests.

#![allow(dead_code, reason = "each test binary uses a part of these helpers")]

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use gravel_tokenizer::{
    Content, ContentPart, Conversation, JsonValue, Message, ReasoningEffort, Role, Tokenizer,
    TokenizerAssets, ToolCall,
};

/// Returns the path of a fixture.
pub fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Reads and parses a JSON fixture.
pub fn fixture(name: &str) -> JsonValue {
    let text = std::fs::read_to_string(fixture_path(name)).unwrap();
    JsonValue::parse(&text).unwrap()
}

/// Returns the tokenizer on the committed vocabulary subset.
pub fn mini_tokenizer() -> Arc<Tokenizer> {
    static TOKENIZER: OnceLock<Arc<Tokenizer>> = OnceLock::new();
    Arc::clone(TOKENIZER.get_or_init(|| {
        let vocab = std::fs::read(fixture_path("mini_vocab.tiktoken")).unwrap();
        let config = std::fs::read(fixture_path("tokenizer_config.json")).unwrap();
        let assets = TokenizerAssets {
            tiktoken_model: &vocab,
            tokenizer_config: &config,
        };
        Arc::new(Tokenizer::load_subset(assets).unwrap())
    }))
}

/// Returns the items of an array.
pub fn array(value: &JsonValue) -> &[JsonValue] {
    match value {
        JsonValue::Array(items) => items,
        other => panic!("not an array: {other:?}"),
    }
}

/// Returns a field, which must exist.
pub fn field<'a>(value: &'a JsonValue, key: &str) -> &'a JsonValue {
    value.get(key).unwrap_or_else(|| panic!("no field {key}"))
}

/// Returns a string field.
pub fn text<'a>(value: &'a JsonValue, key: &str) -> &'a str {
    field(value, key).as_str().unwrap()
}

/// Returns a list of token ids.
pub fn id_list(value: &JsonValue) -> Vec<u32> {
    array(value)
        .iter()
        .map(|item| match item {
            JsonValue::Int(digits) => digits.parse().unwrap(),
            other => panic!("not an id: {other:?}"),
        })
        .collect()
}

/// Renders an opaque id as Python's `str()` does.
fn id_text(value: &JsonValue) -> Option<String> {
    match value {
        JsonValue::Null => None,
        JsonValue::String(text) => Some(text.clone()),
        other => Some(other.dumps()),
    }
}

/// Maps a `content` value.
fn content(value: Option<&JsonValue>) -> Content {
    match value {
        None | Some(JsonValue::Null) => Content::None,
        Some(JsonValue::String(text)) => Content::Text(text.clone()),
        Some(JsonValue::Array(parts)) => Content::Parts(parts.iter().map(part).collect()),
        Some(other) => Content::Json(other.clone()),
    }
}

/// Maps one content part.
fn part(value: &JsonValue) -> ContentPart {
    if let JsonValue::String(text) = value {
        return ContentPart::Text(text.clone());
    }

    match text(value, "type") {
        "text" => ContentPart::Text(
            value
                .get("text")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned(),
        ),
        "image" | "image_url" => ContentPart::Image,
        "video" | "video_url" => ContentPart::Video,
        "audio" | "audio_url" => ContentPart::Audio,
        other => panic!("unexpected part type {other}"),
    }
}

/// Maps `reasoning_content` or its alias `reasoning`, joining list forms.
fn reasoning(message: &JsonValue) -> Option<String> {
    match message
        .get("reasoning_content")
        .or_else(|| message.get("reasoning"))?
    {
        JsonValue::Null => None,
        JsonValue::String(text) => Some(text.clone()),
        JsonValue::Array(parts) => Some(
            parts
                .iter()
                .map(|part| match part {
                    JsonValue::String(text) => text.as_str(),
                    other => other.get("text").and_then(JsonValue::as_str).unwrap_or(""),
                })
                .collect(),
        ),
        other => panic!("unexpected reasoning {other:?}"),
    }
}

/// Maps one tool call, in its nested or flat form.
fn tool_call(value: &JsonValue) -> ToolCall {
    let inner = value.get("function").unwrap_or(value);
    ToolCall {
        id: value.get("id").and_then(id_text),
        name: inner
            .get("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned(),
        arguments: inner.get("arguments").cloned().unwrap_or(JsonValue::Null),
    }
}

/// Maps one message. `tool_call_id` wins over the legacy `id` when the key exists, even if null.
fn message(value: &JsonValue) -> Message {
    let role = match text(value, "role") {
        "system" => Role::System,
        "developer" => Role::Developer,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => panic!("unexpected role {other}"),
    };
    Message {
        role,
        content: content(value.get("content")),
        reasoning: reasoning(value),
        tool_calls: value.get("tool_calls").map_or_else(Vec::new, |calls| {
            array(calls).iter().map(tool_call).collect()
        }),
        tool_call_id: value
            .get("tool_call_id")
            .or_else(|| value.get("id"))
            .and_then(id_text),
    }
}

/// Maps a fixture case to a conversation.
pub fn conversation(case: &JsonValue) -> Conversation {
    let options = field(case, "options");
    let effort = options
        .get("reasoning_effort")
        .and_then(JsonValue::as_str)
        .map(|effort| match effort {
            "xhigh" => ReasoningEffort::XHigh,
            "high" => ReasoningEffort::High,
            "low" => ReasoningEffort::Low,
            "off" => ReasoningEffort::Off,
            other => panic!("unexpected effort {other}"),
        });
    let flag = |key: &str| match options.get(key) {
        Some(JsonValue::Bool(value)) => Some(*value),
        _ => None,
    };
    Conversation {
        messages: array(field(case, "messages")).iter().map(message).collect(),
        tools: match field(case, "tools") {
            JsonValue::Array(tools) => tools.clone(),
            _ => Vec::new(),
        },
        enable_thinking: flag("enable_thinking"),
        reasoning_effort: effort,
        preserve_thinking: flag("preserve_thinking").unwrap_or(true),
        add_generation_prompt: flag("add_generation_prompt").unwrap_or(true),
        continue_final: false,
    }
}
