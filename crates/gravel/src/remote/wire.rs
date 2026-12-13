//! Turns requests into the `OpenAI` API's JSON, and its responses into events.

use std::time::Duration;

use gravel_server::{
    BackendError, BackendEvent, ChatRequest, CompletionRequest, ContentPart, FinishReason,
    ImageSource, Message, ModelInfo, ReasoningEffort, ResponseFormat, Role, Sampling, ToolChoice,
    Usage,
};
use serde_json::{Map, Value, json};

use super::http::Key;
use crate::sanitize::sanitize_line;

/// The most characters of an unexpected response shown in an error.
const MAX_EXCERPT: usize = 300;

/// Refuses a request that this client cannot carry, rather than dropping part of it.
fn refuse<T>(param: &str) -> Result<T, BackendError> {
    Err(BackendError::InvalidRequest {
        message: format!("the remote client cannot carry {param}"),
        param: Some(param.to_owned()),
    })
}

/// Refuses the parts of a chat request that this client does not carry.
fn check_chat(request: &ChatRequest) -> Result<(), BackendError> {
    let is_tool_message =
        |message: &Message| message.role == Role::Tool || !message.tool_calls.is_empty();
    match () {
        () if !request.tools.is_empty() => refuse("tools"),
        () if request.tool_choice != ToolChoice::Auto => refuse("tool_choice"),
        () if request.messages.iter().any(is_tool_message) => refuse("tool messages"),
        () if request.response_format != ResponseFormat::Text => refuse("response_format"),
        () if request.reasoning_budget_tokens.is_some() => refuse("a reasoning token budget"),
        () => Ok(()),
    }
}

/// The URL of an image, with inline data as a data URL.
fn image_url(image: &ImageSource) -> String {
    match image {
        ImageSource::Url(url) => url.clone(),
        ImageSource::Base64 { media_type, data } => format!("data:{media_type};base64,{data}"),
    }
}

/// A message in the API's form.
fn message_json(message: &Message) -> Value {
    let role = match message.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let part = |part: &ContentPart| match part {
        ContentPart::Text(text) => json!({"type": "text", "text": text}),
        ContentPart::Image(image) => {
            json!({"type": "image_url", "image_url": {"url": image_url(image)}})
        }
    };
    let content = match message.content.as_slice() {
        [ContentPart::Text(text)] => json!(text),
        parts => parts.iter().map(part).collect(),
    };
    let mut object = json!({"role": role, "content": content});
    if let Some(reasoning) = &message.reasoning {
        object["reasoning_content"] = json!(reasoning);
    }

    object
}

/// The name of a reasoning level.
const fn effort_name(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Off => "none",
        ReasoningEffort::Low => "low",
        ReasoningEffort::Medium => "medium",
        ReasoningEffort::High => "high",
        ReasoningEffort::XHigh => "xhigh",
    }
}

/// The members common to both endpoints. What is not set is left out, for the server's default.
fn common(
    (model, stream): (&str, bool),
    (sampling, stop, max_tokens): (&Sampling, &[String], Option<u32>),
) -> Map<String, Value> {
    let members = [
        ("model", Some(json!(model))),
        ("stream", Some(json!(stream))),
        (
            "stream_options",
            stream.then(|| json!({"include_usage": true, "continuous_usage_stats": true})),
        ),
        ("temperature", sampling.temperature.map(Value::from)),
        ("top_p", sampling.top_p.map(Value::from)),
        ("top_k", sampling.top_k.map(Value::from)),
        ("seed", sampling.seed.map(Value::from)),
        ("stop", (!stop.is_empty()).then(|| json!(stop))),
        ("max_tokens", max_tokens.map(Value::from)),
    ];
    members
        .into_iter()
        .filter_map(|(name, value)| Some((name.to_owned(), value?)))
        .collect()
}

/// The body of a chat request.
pub fn chat_body(request: &ChatRequest, model: &str) -> Result<Vec<u8>, BackendError> {
    check_chat(request)?;
    let settings = (
        &request.sampling,
        request.stop.as_slice(),
        request.max_tokens,
    );
    let mut body = common((model, request.stream), settings);
    let messages = request.messages.iter().map(message_json).collect();
    body.insert("messages".to_owned(), messages);
    if let Some(effort) = request.reasoning {
        body.insert("reasoning_effort".to_owned(), json!(effort_name(effort)));
    }

    Ok(Value::Object(body).to_string().into_bytes())
}

/// The body of a raw completion request.
pub fn completion_body(request: &CompletionRequest, model: &str) -> Vec<u8> {
    let settings = (
        &request.sampling,
        request.stop.as_slice(),
        request.max_tokens,
    );
    let mut body = common((model, request.stream), settings);
    body.insert("prompt".to_owned(), json!(request.prompt));
    Value::Object(body).to_string().into_bytes()
}

/// Creates the error for a response that does not follow the API.
pub fn unexpected(what: &str) -> BackendError {
    BackendError::Internal(format!("unexpected response from the server: {what}"))
}

/// Cleans a message from the server for display.
fn clean(text: &str, key: Option<&Key>) -> String {
    let text = key.map_or_else(|| text.to_owned(), |key| key.redact(text));
    sanitize_line(&text)
}

/// The error in a response with an error status.
pub fn status_error((status, body): (u16, &[u8]), key: Option<&Key>) -> BackendError {
    let parsed: Option<Value> = serde_json::from_slice(body).ok();
    let error = parsed.as_ref().and_then(|value| value.get("error"));
    let detail = match error {
        Some(error) => error_message(error),
        None => String::from_utf8_lossy(body)
            .chars()
            .take(MAX_EXCERPT)
            .collect(),
    };
    let detail = clean(&detail, key);
    let code = error.and_then(|error| error["code"].as_str());
    match status {
        _ if code == Some("context_length_exceeded") => BackendError::ContextLengthExceeded(detail),
        401 | 403 => {
            let hint = if key.is_some() {
                "check GRAVEL_API_KEY"
            } else {
                "set GRAVEL_API_KEY"
            };
            BackendError::InvalidRequest {
                message: format!("the server refused the API key ({status}): {detail}; {hint}"),
                param: None,
            }
        }
        429 | 503 | 529 => {
            BackendError::Overloaded(format!("the server is overloaded ({status}): {detail}"))
        }
        300..=499 => BackendError::InvalidRequest {
            message: format!("the server refused the request ({status}): {detail}"),
            param: error.and_then(|error| error["param"].as_str().map(|text| clean(text, key))),
        },
        _ => BackendError::Internal(format!("the server failed ({status}): {detail}")),
    }
}

/// The text of an error object, which some servers send as a plain string.
fn error_message(error: &Value) -> String {
    error["message"]
        .as_str()
        .or_else(|| error.as_str())
        .map_or_else(|| error.to_string(), str::to_owned)
}

/// The error in a 200 response or an event.
fn inline_error(error: &Value, key: Option<&Key>) -> BackendError {
    let message = clean(&error_message(error), key);
    if error["code"] == "context_length_exceeded" {
        return BackendError::ContextLengthExceeded(message);
    }

    if error["type"] == "invalid_request_error" {
        return BackendError::InvalidRequest {
            message,
            param: error["param"].as_str().map(|text| clean(text, key)),
        };
    }

    BackendError::Internal(message)
}

/// Reads the `usage` of a chunk, and the time of the prompt from the `timings` that some servers send beside it.
fn usage(chunk: &Value) -> Option<Usage> {
    let value = &chunk["usage"];
    let count = |pointer: &str| value.pointer(pointer).and_then(Value::as_u64);
    let prompt_time = chunk
        .pointer("/timings/prompt_ms")
        .and_then(Value::as_f64)
        .and_then(|ms| Duration::try_from_secs_f64(ms / 1000.0).ok());
    Some(Usage {
        prompt_tokens: count("/prompt_tokens")?,
        cached_prompt_tokens: count("/prompt_tokens_details/cached_tokens").unwrap_or(0),
        completion_tokens: count("/completion_tokens")?,
        reasoning_tokens: count("/completion_tokens_details/reasoning_tokens").unwrap_or(0),
        prompt_time,
    })
}

/// Reads a finish reason. The API does not tell a stop sequence from the end of the turn.
fn finish_reason(name: &str) -> Result<FinishReason, BackendError> {
    match name {
        "stop" => Ok(FinishReason::Stop),
        "length" => Ok(FinishReason::Length),
        "tool_calls" => Ok(FinishReason::ToolCalls),
        other => {
            let other = sanitize_line(other);
            Err(unexpected(&format!("unknown finish reason {other:?}")))
        }
    }
}

/// Puts events together from the responses of one generation.
#[derive(Debug, Default)]
pub struct Translator {
    /// The API key, to keep out of messages.
    key: Option<Key>,
    /// The finish reason, held back because the last usage follows it on the wire and precedes it
    /// in the event contract.
    finish: Option<FinishReason>,
    /// The counts passed on last. Every chunk has some, and only new ones are news.
    usage: Option<Usage>,
}

impl Translator {
    /// Creates a translator.
    pub fn new(key: Option<Key>) -> Self {
        Self {
            key,
            ..Self::default()
        }
    }

    /// Whether the server sent a finish reason.
    pub fn has_finish(&self) -> bool {
        self.finish.is_some()
    }

    /// The event that ends a generation.
    pub fn end(&mut self) -> BackendEvent {
        self.finish.take().map_or_else(
            || {
                BackendEvent::Error(BackendError::Internal(
                    "the server ended the answer without a finish reason, so it may be incomplete"
                        .to_owned(),
                ))
            },
            BackendEvent::Finish,
        )
    }

    /// The events of a chunk, or of a whole response, which has the same shape with a `message`
    /// in place of the `delta`.
    pub fn events(&mut self, data: &[u8]) -> Result<Vec<BackendEvent>, BackendError> {
        let value: Value =
            serde_json::from_slice(data).map_err(|_| unexpected("it is not valid JSON"))?;
        if let Some(error) = value.get("error").filter(|error| !error.is_null()) {
            return Err(inline_error(error, self.key.as_ref()));
        }

        let choice = &value["choices"][0];
        let part = choice.get("delta").or_else(|| choice.get("message"));
        let part = part.unwrap_or(&Value::Null);
        if part["tool_calls"]
            .as_array()
            .is_some_and(|calls| !calls.is_empty())
        {
            return Err(unexpected("a tool call, though no tools were offered"));
        }

        let text = |value: &Value| value.as_str().filter(|s| !s.is_empty()).map(str::to_owned);
        let reasoning = text(&part["reasoning_content"]).or_else(|| text(&part["reasoning"]));
        let answer = text(&part["content"]).or_else(|| text(&choice["text"]));
        if let Some(name) = choice["finish_reason"].as_str() {
            self.finish = Some(finish_reason(name)?);
        }

        let counts = usage(&value).filter(|counts| self.usage.as_ref() != Some(counts));
        self.usage = counts.or(self.usage);
        let events = [
            reasoning.map(BackendEvent::ReasoningDelta),
            answer.map(BackendEvent::TextDelta),
            counts.map(BackendEvent::Usage),
        ];
        Ok(events.into_iter().flatten().collect())
    }
}

/// Reads the model from a list of models.
pub fn model_info(body: &[u8]) -> Result<ModelInfo, BackendError> {
    let value: Value =
        serde_json::from_slice(body).map_err(|_| unexpected("the model list is not valid JSON"))?;
    let model = &value["data"][0];
    let id = model["id"]
        .as_str()
        .filter(|id| !id.is_empty())
        .ok_or_else(|| unexpected("it lists no model"))?;
    Ok(ModelInfo {
        id: id.to_owned(),
        created: model["created"].as_u64().unwrap_or(0),
        owned_by: model["owned_by"].as_str().unwrap_or_default().to_owned(),
        context_length: model["context_length"].as_u64().unwrap_or(0),
        supports_response_format: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    mod events {
        use super::*;

        /// The events of one JSON value.
        fn of(value: &Value) -> Result<Vec<BackendEvent>, BackendError> {
            Translator::default().events(value.to_string().as_bytes())
        }

        #[test]
        fn accepts_both_names_of_the_reasoning() {
            for name in ["reasoning_content", "reasoning"] {
                let got = of(&json!({"choices": [{"delta": {name: "hm", "content": null}}]}));
                assert_eq!(got, Ok(vec![BackendEvent::ReasoningDelta("hm".to_owned())]));
            }
        }

        #[test]
        fn reports_a_running_usage() {
            let usage = json!({"prompt_tokens": 3, "completion_tokens": 2});
            let got = of(&json!({"choices": [{"delta": {"content": "a"}}], "usage": usage}));
            assert!(matches!(
                got.unwrap()[..],
                [
                    BackendEvent::TextDelta(_),
                    BackendEvent::Usage(Usage {
                        completion_tokens: 2,
                        ..
                    })
                ]
            ));
        }

        #[test]
        fn takes_the_time_of_the_prompt_if_the_server_tells_it() {
            let time = |timings: Value| {
                let usage = json!({"prompt_tokens": 3, "completion_tokens": 2});
                let chunk = json!({"choices": [], "usage": usage, "timings": timings});
                match of(&chunk).unwrap()[..] {
                    [BackendEvent::Usage(usage)] => usage.prompt_time,
                    ref other => panic!("{other:?}"),
                }
            };
            let known = time(json!({"prompt_n": 3, "prompt_ms": 1.5}));
            assert_eq!(known, Some(Duration::from_micros(1500)));
            for unknown in [
                Value::Null,
                json!({}),
                json!({"prompt_ms": -1}),
                json!({"prompt_ms": 1e300}),
                json!({"prompt_ms": "1"}),
            ] {
                assert_eq!(time(unknown), None);
            }
        }

        #[test]
        fn refuses_what_it_does_not_understand() {
            assert!(of(&json!({"choices": [{"finish_reason": "content_filter"}]})).is_err());
            let call = json!({"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]});
            assert!(of(&call).is_err());
            assert!(Translator::default().events(b"{").is_err());
        }
    }

    mod status_error {
        use super::*;

        #[test]
        fn cleans_the_message_and_hides_the_key() {
            let key = Key::new("SECRET".to_owned()).unwrap();
            let body = json!({"error": {"message": "\u{1b}[2Jbad SECRET\nkey"}}).to_string();
            let error = status_error((401, body.as_bytes()), Some(&key)).to_string();
            assert_eq!(
                error,
                "the server refused the API key (401): bad <redacted> key; check GRAVEL_API_KEY"
            );
        }

        #[test]
        fn maps_the_status() {
            let of = |status| status_error((status, b"<html>"), None);
            assert!(matches!(of(404), BackendError::InvalidRequest { .. }));
            assert!(matches!(of(503), BackendError::Overloaded(_)));
            assert!(matches!(of(500), BackendError::Internal(_)));
            let body = br#"{"error": {"message": "m", "code": "context_length_exceeded"}}"#;
            let long = status_error((400, body), None);
            assert_eq!(long, BackendError::ContextLengthExceeded("m".to_owned()));
        }
    }
}
