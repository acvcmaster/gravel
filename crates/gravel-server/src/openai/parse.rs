//! Reads `OpenAI` requests into the normalized types.

use serde_json::{Value, json};

use crate::backend::{
    CancelToken, ChatRequest, CompletionRequest, ContentPart, Message, ReasoningEffort,
    ResponseFormat, Role, Sampling, ToolCall, ToolChoice, ToolDefinition,
};
use crate::error::ApiError;
use crate::json::{
    Object, as_object, field, opt_array, opt_bool, opt_range, opt_str, opt_token_limit, opt_u32,
    opt_u64, parse_image_url, parse_object, refuse_unless_neutral, req_str,
};

/// What a stream reports about token counts (`stream_options`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum UsageReport {
    /// Nothing.
    #[default]
    Never,
    /// A last chunk (`include_usage`).
    AtEnd,
    /// Every chunk has the counts so far, and a last chunk the final ones (`continuous_usage_stats` with
    /// `include_usage`).
    Always,
}

/// A parsed chat request.
#[derive(Debug)]
pub(crate) struct ParsedChat {
    /// The normalized request.
    pub request: ChatRequest,
    /// What a stream reports about token counts.
    pub usage: UsageReport,
}

/// A parsed completion request.
#[derive(Debug)]
pub(crate) struct ParsedCompletion {
    /// The normalized request.
    pub request: CompletionRequest,
    /// What a stream reports about token counts.
    pub usage: UsageReport,
}

/// Refuses `n` other than 1.
fn check_n(object: &Object) -> Result<(), ApiError> {
    match opt_u64(object, "n")? {
        None | Some(1) => Ok(()),
        Some(_) => Err(ApiError::unsupported(
            "n",
            "n must be 1: this server returns one choice per request",
        )),
    }
}

/// Refuses the fields common to both endpoints that would change the output and cannot be honoured.
fn check_common_unsupported(object: &Object) -> Result<(), ApiError> {
    check_n(object)?;
    let zero = [json!(0), json!(0.0)];
    refuse_unless_neutral(object, ("frequency_penalty", &zero, "only 0 is accepted"))?;
    refuse_unless_neutral(object, ("presence_penalty", &zero, "only 0 is accepted"))?;
    let empty_object = [json!({})];
    refuse_unless_neutral(
        object,
        ("logit_bias", &empty_object, "no token-level access"),
    )
}

/// Reads the sampling fields.
fn sampling(object: &Object) -> Result<Sampling, ApiError> {
    Ok(Sampling {
        temperature: opt_range(object, ("temperature", 0.0, 2.0))?,
        top_p: opt_range(object, ("top_p", 0.0, 1.0))?,
        top_k: opt_u32(object, "top_k")?,
        seed: opt_u64(object, "seed")?,
    })
}

/// Reads `stop`: a string or an array of strings, none empty.
fn stop_sequences(object: &Object) -> Result<Vec<String>, ApiError> {
    let bad = || ApiError::invalid("stop", "stop must hold non-empty strings");
    let text = |item: &Value| {
        item.as_str()
            .filter(|text| !text.is_empty())
            .map(str::to_owned)
            .ok_or_else(bad)
    };
    match field(object, "stop") {
        None => Ok(Vec::new()),
        Some(Value::Array(items)) => items.iter().map(text).collect(),
        Some(item) => Ok(vec![text(item)?]),
    }
}

/// Reads `stream` and `stream_options`.
fn stream_flags(object: &Object) -> Result<(bool, UsageReport), ApiError> {
    let stream = opt_bool(object, "stream")?.unwrap_or(false);
    let Some(options) = field(object, "stream_options") else {
        return Ok((stream, UsageReport::Never));
    };
    let options = as_object(options, "stream_options")?;
    let flag = |name| opt_bool(options, name).map(|value| value.unwrap_or(false));
    let usage = match (flag("include_usage")?, flag("continuous_usage_stats")?) {
        (false, false) => UsageReport::Never,
        (true, false) => UsageReport::AtEnd,
        (true, true) => UsageReport::Always,
        (false, true) => {
            return Err(ApiError::invalid(
                "stream_options",
                "continuous_usage_stats needs include_usage",
            ));
        }
    };
    Ok((stream, usage))
}

/// Reads `max_completion_tokens`, which wins, or the older `max_tokens`.
fn max_tokens(object: &Object) -> Result<Option<u32>, ApiError> {
    let newer = opt_token_limit(object, "max_completion_tokens")?;
    let older = opt_token_limit(object, "max_tokens")?;
    Ok(newer.or(older))
}

/// Reads `reasoning_effort`.
fn reasoning_effort(object: &Object) -> Result<Option<ReasoningEffort>, ApiError> {
    opt_str(object, "reasoning_effort")?
        .map(|effort| match effort {
            "none" => Ok(ReasoningEffort::Off),
            "minimal" | "low" => Ok(ReasoningEffort::Low),
            "medium" => Ok(ReasoningEffort::Medium),
            "high" => Ok(ReasoningEffort::High),
            "xhigh" => Ok(ReasoningEffort::XHigh),
            other => Err(ApiError::invalid(
                "reasoning_effort",
                format!("unknown reasoning_effort {other:?}"),
            )),
        })
        .transpose()
}

/// Reads `response_format`.
fn response_format(object: &Object) -> Result<ResponseFormat, ApiError> {
    let Some(value) = field(object, "response_format") else {
        return Ok(ResponseFormat::Text);
    };
    let format = as_object(value, "response_format")?;
    match opt_str(format, "type")? {
        None | Some("text") => Ok(ResponseFormat::Text),
        Some("json_object") => Ok(ResponseFormat::JsonObject),
        Some("json_schema") => field(format, "json_schema")
            .cloned()
            .map(ResponseFormat::JsonSchema)
            .ok_or_else(|| {
                ApiError::invalid("response_format", "json_schema needs its json_schema field")
            }),
        Some(other) => Err(ApiError::invalid(
            "response_format",
            format!("unknown response_format type {other:?}"),
        )),
    }
}

/// Reads one element of a content array.
fn content_part(value: &Value, param: &str) -> Result<ContentPart, ApiError> {
    let part = as_object(value, param)?;
    match opt_str(part, "type")? {
        Some("text") => Ok(ContentPart::Text(part_text(part, param)?)),
        Some("image_url") => {
            let image = field(part, "image_url")
                .ok_or_else(|| ApiError::invalid(param, "an image_url part needs image_url"))?;
            let url = match image {
                Value::String(url) => url.as_str(),
                other => req_str(as_object(other, param)?, "url")
                    .map_err(|_| ApiError::invalid(param, "image_url needs a url"))?,
            };
            Ok(ContentPart::Image(parse_image_url(url, param)?))
        }
        other => Err(ApiError::unsupported(
            param,
            format!("unsupported content part type {other:?}: use text or image_url"),
        )),
    }
}

/// Reads the `text` of a text part, which may be empty.
fn part_text(part: &Object, param: &str) -> Result<String, ApiError> {
    opt_str(part, "text")?
        .map(str::to_owned)
        .ok_or_else(|| ApiError::invalid(param, "a text part needs text"))
}

/// Reads `content`: absent, a string or an array of parts.
fn content(message: &Object, param: &str) -> Result<Vec<ContentPart>, ApiError> {
    match field(message, "content") {
        None => Ok(Vec::new()),
        Some(Value::String(text)) => Ok(vec![ContentPart::Text(text.clone())]),
        Some(Value::Array(parts)) => parts
            .iter()
            .enumerate()
            .map(|(index, part)| content_part(part, &format!("{param}.content[{index}]")))
            .collect(),
        Some(_) => Err(ApiError::invalid(
            param,
            "content must be a string or an array of parts",
        )),
    }
}

/// Reads an assistant message's `tool_calls`.
fn tool_calls(message: &Object, param: &str) -> Result<Vec<ToolCall>, ApiError> {
    opt_array(message, "tool_calls")?
        .iter()
        .map(|call| {
            let call = as_object(call, param)?;
            let function = field(call, "function")
                .ok_or_else(|| ApiError::invalid(param, "a tool call needs a function"))?;
            let function = as_object(function, param)?;
            Ok(ToolCall {
                id: req_str(call, "id")?.to_owned(),
                name: req_str(function, "name")?.to_owned(),
                arguments: opt_str(function, "arguments")?.unwrap_or("{}").to_owned(),
            })
        })
        .collect()
}

/// Reads one message.
fn message(value: &Value, index: usize) -> Result<Message, ApiError> {
    let param = format!("messages[{index}]");
    let object = as_object(value, &param)?;
    let role = match opt_str(object, "role")? {
        Some("system" | "developer") => Role::System,
        Some("user") => Role::User,
        Some("assistant") => Role::Assistant,
        Some("tool") => Role::Tool,
        other => {
            return Err(ApiError::invalid(
                &format!("{param}.role"),
                format!(
                    "unsupported role {other:?}: use system, developer, user, assistant or tool"
                ),
            ));
        }
    };
    let mut parsed = Message::new(role, content(object, &param)?);
    match role {
        Role::Assistant => {
            parsed.tool_calls = tool_calls(object, &param)?;
            let reasoning = opt_str(object, "reasoning_content")?;
            let reasoning =
                reasoning.map_or_else(|| opt_str(object, "reasoning"), |r| Ok(Some(r)))?;
            parsed.reasoning = reasoning.map(str::to_owned);
        }
        Role::Tool => {
            parsed.tool_call_id = Some(req_str(object, "tool_call_id")?.to_owned());
        }
        Role::System | Role::User => {}
    }
    Ok(parsed)
}

/// Reads `tools`.
fn tools(object: &Object) -> Result<Vec<ToolDefinition>, ApiError> {
    opt_array(object, "tools")?
        .iter()
        .map(|raw| {
            let tool = as_object(raw, "tools")?;
            if opt_str(tool, "type")? != Some("function") {
                return Err(ApiError::unsupported(
                    "tools",
                    "only tools of type function are supported",
                ));
            }

            let function = field(tool, "function")
                .ok_or_else(|| ApiError::invalid("tools", "a tool needs a function"))?;
            let function = as_object(function, "tools")?;
            Ok(ToolDefinition {
                name: req_str(function, "name")?.to_owned(),
                description: opt_str(function, "description")?.map(str::to_owned),
                parameters: field(function, "parameters")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                strict: opt_bool(function, "strict")?.unwrap_or(false),
                raw: raw.clone(),
            })
        })
        .collect()
}

/// Reads `tool_choice` and checks it against the tools.
fn tool_choice(object: &Object, tools: &[ToolDefinition]) -> Result<ToolChoice, ApiError> {
    let param = "tool_choice";
    let choice = match field(object, param) {
        None => ToolChoice::Auto,
        Some(Value::String(text)) => match text.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            other => {
                return Err(ApiError::invalid(
                    param,
                    format!("unknown tool_choice {other:?}"),
                ));
            }
        },
        Some(value) => {
            let function = field(as_object(value, param)?, "function")
                .ok_or_else(|| ApiError::invalid(param, "tool_choice needs a function"))?;
            ToolChoice::Named(req_str(as_object(function, param)?, "name")?.to_owned())
        }
    };
    check_tool_choice(&choice, (tools, param))?;
    Ok(choice)
}

/// Checks that a tool choice can be satisfied by the tools.
pub(crate) fn check_tool_choice(
    choice: &ToolChoice,
    (tools, param): (&[ToolDefinition], &str),
) -> Result<(), ApiError> {
    match choice {
        ToolChoice::Required if tools.is_empty() => Err(ApiError::invalid(
            param,
            "a tool is required but the request has no tools",
        )),
        ToolChoice::Named(name) if !tools.iter().any(|tool| tool.name == *name) => {
            Err(ApiError::invalid(
                param,
                format!("the chosen tool {name:?} is not in the tools"),
            ))
        }
        _ => Ok(()),
    }
}

/// Refuses the chat fields that would change the output and cannot be honoured.
fn check_chat_unsupported(object: &Object) -> Result<(), ApiError> {
    check_common_unsupported(object)?;
    let off = [json!(false)];
    refuse_unless_neutral(object, ("logprobs", &off, "no token-level access"))?;
    refuse_unless_neutral(
        object,
        ("top_logprobs", &[json!(0)], "no token-level access"),
    )?;
    let none: [Value; 0] = [];
    let use_tools = "use tools and tool_choice";
    refuse_unless_neutral(object, ("functions", &none, use_tools))?;
    refuse_unless_neutral(object, ("function_call", &none, use_tools))?;
    refuse_unless_neutral(object, ("audio", &none, "no audio output"))?;
    refuse_unless_neutral(object, ("prediction", &none, "no predicted outputs"))?;
    refuse_unless_neutral(object, ("web_search_options", &none, "no web search"))?;
    refuse_unless_neutral(
        object,
        ("modalities", &[json!(["text"])], "only text output"),
    )
}

/// Reads a chat completion request.
pub(crate) fn chat(body: &[u8]) -> Result<ParsedChat, ApiError> {
    let object = parse_object(body)?;
    req_str(&object, "model")?;
    check_chat_unsupported(&object)?;
    let messages = opt_array(&object, "messages")?;
    if messages.is_empty() {
        return Err(ApiError::invalid("messages", "messages must not be empty"));
    }

    let messages = messages
        .iter()
        .enumerate()
        .map(|(index, value)| message(value, index))
        .collect::<Result<Vec<_>, _>>()?;
    let tools = tools(&object)?;
    let tool_choice = tool_choice(&object, &tools)?;
    let (stream, usage) = stream_flags(&object)?;
    Ok(ParsedChat {
        request: ChatRequest {
            messages,
            tools,
            tool_choice,
            parallel_tool_calls: opt_bool(&object, "parallel_tool_calls")?.unwrap_or(true),
            sampling: sampling(&object)?,
            stop: stop_sequences(&object)?,
            max_tokens: max_tokens(&object)?,
            reasoning: reasoning_effort(&object)?,
            reasoning_budget_tokens: None,
            response_format: response_format(&object)?,
            stream,
            cancel: CancelToken::new(),
        },
        usage,
    })
}

/// Reads `prompt`: a string or an array of exactly one string.
fn prompt(object: &Object) -> Result<String, ApiError> {
    let param = "prompt";
    match field(object, param) {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(items)) => match items.as_slice() {
            [Value::String(text)] => Ok(text.clone()),
            _ => Err(ApiError::unsupported(
                param,
                "prompt must be one string: batches and token arrays are not supported",
            )),
        },
        Some(_) => Err(ApiError::invalid(param, "prompt must be a string")),
        None => Err(ApiError::invalid(param, "prompt is required")),
    }
}

/// Reads a completion request.
pub(crate) fn completion(body: &[u8]) -> Result<ParsedCompletion, ApiError> {
    let object = parse_object(body)?;
    req_str(&object, "model")?;
    check_common_unsupported(&object)?;
    refuse_unless_neutral(
        &object,
        ("echo", &[json!(false)], "the prompt is not echoed"),
    )?;
    refuse_unless_neutral(&object, ("logprobs", &[json!(0)], "no token-level access"))?;
    refuse_unless_neutral(
        &object,
        ("best_of", &[json!(1)], "one candidate per request"),
    )?;
    let none: [Value; 0] = [];
    refuse_unless_neutral(&object, ("suffix", &none, "no insertion mode"))?;
    let raw = "raw completions have no reasoning";
    refuse_unless_neutral(&object, ("reasoning_effort", &none, raw))?;
    let (stream, usage) = stream_flags(&object)?;
    Ok(ParsedCompletion {
        request: CompletionRequest {
            prompt: prompt(&object)?,
            sampling: sampling(&object)?,
            stop: stop_sequences(&object)?,
            max_tokens: opt_token_limit(&object, "max_tokens")?,
            stream,
            cancel: CancelToken::new(),
        },
        usage,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ImageSource;

    /// Parses a chat request from a JSON value.
    fn parse(value: &Value) -> Result<ParsedChat, ApiError> {
        chat(value.to_string().as_bytes())
    }

    /// A minimal valid request with more fields merged in.
    fn base(extra: &Value) -> Value {
        let mut value = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        let object = value.as_object_mut().unwrap();
        for (key, item) in extra.as_object().unwrap() {
            object.insert(key.clone(), item.clone());
        }
        value
    }

    mod chat {
        use super::*;

        #[test]
        fn parses_a_full_request() {
            let parsed = parse(&base(&json!({
                "stream": true,
                "stream_options": {"include_usage": true},
                "temperature": 0.5,
                "top_p": 0.9,
                "seed": 7,
                "stop": "END",
                "max_tokens": 10,
                "max_completion_tokens": 20,
                "reasoning_effort": "high",
                "parallel_tool_calls": false,
                "tools": [{"type": "function", "function": {
                    "name": "f", "parameters": {"type": "object", "z": 1, "a": 2}}}],
                "tool_choice": {"type": "function", "function": {"name": "f"}},
            })))
            .unwrap();
            let request = parsed.request;
            assert!(request.stream);
            assert_eq!(parsed.usage, UsageReport::AtEnd);
            assert_eq!(request.sampling.temperature, Some(0.5));
            assert_eq!(request.sampling.seed, Some(7));
            assert_eq!(request.stop, ["END"]);
            assert_eq!(request.max_tokens, Some(20));
            assert_eq!(request.reasoning, Some(ReasoningEffort::High));
            assert!(!request.parallel_tool_calls);
            assert_eq!(request.tool_choice, ToolChoice::Named("f".into()));
            assert_eq!(request.tools[0].raw["function"]["name"], "f");
            assert_eq!(
                request.tools[0].parameters.to_string(),
                r#"{"type":"object","z":1,"a":2}"#
            );
        }

        #[test]
        fn keeps_the_whole_tool_object_in_the_client_order() {
            let text = r#"{"strict":true,"type":"function","extra":1,"function":{"name":"f","z":2,"description":"d"}}"#;
            let body = format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"x"}}],"tools":[{text}]}}"#
            );
            let parsed = chat(body.as_bytes()).unwrap();
            assert_eq!(parsed.request.tools[0].raw.to_string(), text);
        }

        #[test]
        fn normalizes_every_message_kind() {
            let parsed = parse(&base(&json!({"messages": [
                {"role": "developer", "content": "be brief"},
                {"role": "user", "content": [
                    {"type": "text", "text": "what"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD", "detail": "low"}},
                    {"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}},
                ]},
                {"role": "assistant", "content": null, "reasoning_content": "hmm", "tool_calls": [
                    {"id": "c1", "type": "function",
                     "function": {"name": "f", "arguments": "{\"b\":1,\"a\":2}"}},
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "42"},
            ]})))
            .unwrap();
            let messages = parsed.request.messages;
            assert_eq!(messages[0].role, Role::System);
            assert_eq!(
                messages[1].content[1],
                ContentPart::Image(ImageSource::Base64 {
                    media_type: "image/png".into(),
                    data: "QUJD".into()
                })
            );
            assert_eq!(
                messages[1].content[2],
                ContentPart::Image(ImageSource::Url("https://example.invalid/a.png".into()))
            );
            assert_eq!(messages[2].reasoning.as_deref(), Some("hmm"));
            assert_eq!(messages[2].tool_calls[0].arguments, "{\"b\":1,\"a\":2}");
            assert_eq!(messages[3].tool_call_id.as_deref(), Some("c1"));
        }

        #[test]
        fn names_the_field_at_fault() {
            let cases = [
                (json!({"n": 2}), "n"),
                (json!({"temperature": 9}), "temperature"),
                (json!({"top_p": -1}), "top_p"),
                (json!({"max_tokens": 0}), "max_tokens"),
                (json!({"logprobs": true}), "logprobs"),
                (json!({"functions": []}), "functions"),
                (json!({"frequency_penalty": 0.5}), "frequency_penalty"),
                (json!({"logit_bias": {"1": 2}}), "logit_bias"),
                (json!({"modalities": ["text", "audio"]}), "modalities"),
                (json!({"reasoning_effort": "extreme"}), "reasoning_effort"),
                (json!({"stop": ""}), "stop"),
                (json!({"seed": -1}), "seed"),
                (json!({"tool_choice": "required"}), "tool_choice"),
                (
                    json!({"tool_choice": {"function": {"name": "nope"}}}),
                    "tool_choice",
                ),
                (json!({"tools": [{"type": "web_search"}]}), "tools"),
                (json!({"messages": []}), "messages"),
                (
                    json!({"messages": [{"role": "function"}]}),
                    "messages[0].role",
                ),
                (
                    json!({"stream_options": {"continuous_usage_stats": true}}),
                    "stream_options",
                ),
                (json!({"model": ""}), "model"),
                (
                    json!({"messages": [{"role": "user", "content": 5}]}),
                    "messages[0]",
                ),
            ];
            for (extra, param) in cases {
                let error = parse(&base(&extra)).unwrap_err();
                assert_eq!(error.param.as_deref(), Some(param), "{extra}");
            }
        }

        #[test]
        fn accepts_neutral_values_of_refused_fields() {
            let parsed = parse(&base(&json!({
                "n": 1, "logprobs": false, "frequency_penalty": 0, "presence_penalty": 0.0,
                "logit_bias": {}, "modalities": ["text"], "user": "someone", "store": false,
                "metadata": {"a": "b"},
            })));
            assert!(parsed.is_ok());
        }

        #[test]
        fn refuses_a_bad_body() {
            assert!(chat(b"not json").is_err());
            assert!(chat(b"[]").is_err());
        }
    }

    mod completion {
        use super::*;

        #[test]
        fn takes_a_string_or_a_single_element_array() {
            let body = json!({"model": "m", "prompt": "once"}).to_string();
            assert_eq!(completion(body.as_bytes()).unwrap().request.prompt, "once");
            let body = json!({"model": "m", "prompt": ["once"]}).to_string();
            assert_eq!(completion(body.as_bytes()).unwrap().request.prompt, "once");
        }

        #[test]
        fn refuses_batches_tokens_and_unsupported_fields() {
            let cases = [
                (json!({"prompt": ["a", "b"]}), "prompt"),
                (json!({"prompt": [1, 2, 3]}), "prompt"),
                (json!({}), "prompt"),
                (json!({"prompt": "a", "echo": true}), "echo"),
                (json!({"prompt": "a", "best_of": 2}), "best_of"),
                (json!({"prompt": "a", "suffix": "b"}), "suffix"),
                (
                    json!({"prompt": "a", "reasoning_effort": "low"}),
                    "reasoning_effort",
                ),
                (json!({"prompt": "a", "logprobs": 1}), "logprobs"),
                (json!({"prompt": "a", "n": 3}), "n"),
            ];
            for (mut body, param) in cases {
                body["model"] = json!("m");
                let error = completion(body.to_string().as_bytes()).unwrap_err();
                assert_eq!(error.param.as_deref(), Some(param), "{body}");
            }
        }
    }
}
