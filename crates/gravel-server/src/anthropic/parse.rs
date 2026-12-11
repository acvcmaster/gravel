//! Reads Anthropic requests into the normalized types.
//!
//! `cache_control` and the `anthropic-version` and `anthropic-beta` headers are never read: prefix
//! reuse is automatic, and there is only one version of this API here.

use serde_json::{Value, json};

use crate::backend::{
    CancelToken, ChatRequest, ContentPart, ImageSource, Message, ReasoningEffort, ResponseFormat,
    Role, Sampling, ToolCall, ToolChoice, ToolDefinition,
};
use crate::error::ApiError;
use crate::json::{
    Object, as_object, check_http_url, check_image_data, field, opt_array, opt_bool, opt_range,
    opt_str, opt_token_limit, opt_u32, parse_object, refuse_unless_neutral, req_str,
};
use crate::openai::check_tool_choice;

/// Budgets below this many tokens count as low effort.
const LOW_BUDGET: u32 = 4096;

/// Budgets below this many tokens count as medium effort.
const MEDIUM_BUDGET: u32 = 16_384;

/// Reads an image block's `source`.
fn image_source(block: &Object, param: &str) -> Result<ImageSource, ApiError> {
    let source = field(block, "source")
        .ok_or_else(|| ApiError::invalid(param, "an image block needs a source"))?;
    let source = as_object(source, param)?;
    match opt_str(source, "type")? {
        Some("base64") => {
            let media_type = req_str(source, "media_type")?;
            let data = req_str(source, "data")?;
            check_image_data((media_type, data), param)?;
            Ok(ImageSource::Base64 {
                media_type: media_type.to_owned(),
                data: data.to_owned(),
            })
        }
        Some("url") => {
            let url = req_str(source, "url")?;
            check_http_url(url, param)?;
            Ok(ImageSource::Url(url.to_owned()))
        }
        other => Err(ApiError::unsupported(
            param,
            format!("unsupported image source {other:?}: use base64 or url"),
        )),
    }
}

/// Reads the text of a text block, which may be empty.
fn block_text(block: &Object, param: &str) -> Result<String, ApiError> {
    opt_str(block, "text")?
        .map(str::to_owned)
        .ok_or_else(|| ApiError::invalid(param, "a text block needs text"))
}

/// Reads a `tool_result`'s content: a string or blocks of text and images.
fn tool_result_content(block: &Object, param: &str) -> Result<Vec<ContentPart>, ApiError> {
    match field(block, "content") {
        None => Ok(Vec::new()),
        Some(Value::String(text)) => Ok(vec![ContentPart::Text(text.clone())]),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|part| {
                let part = as_object(part, param)?;
                match opt_str(part, "type")? {
                    Some("text") => Ok(ContentPart::Text(block_text(part, param)?)),
                    Some("image") => Ok(ContentPart::Image(image_source(part, param)?)),
                    other => Err(ApiError::unsupported(
                        param,
                        format!("unsupported tool_result content {other:?}"),
                    )),
                }
            })
            .collect(),
        Some(_) => Err(ApiError::invalid(param, "tool_result content is malformed")),
    }
}

/// Builds up the normalized messages of one Anthropic turn. A turn can hold tool results and new
/// content together, which are separate messages after normalization, in block order.
struct Turn {
    /// The role of the turn's content.
    role: Role,
    /// The finished messages.
    done: Vec<Message>,
    /// The message being built.
    current: Message,
}

impl Turn {
    /// Starts a turn.
    fn new(role: Role) -> Self {
        Self {
            role,
            done: Vec::new(),
            current: Message::new(role, Vec::new()),
        }
    }

    /// Whether the current message has nothing in it.
    fn current_is_empty(&self) -> bool {
        let message = &self.current;
        message.content.is_empty() && message.reasoning.is_none() && message.tool_calls.is_empty()
    }

    /// Finishes the current message, if it has anything.
    fn flush(&mut self) {
        if !self.current_is_empty() {
            let next = Message::new(self.role, Vec::new());
            self.done.push(std::mem::replace(&mut self.current, next));
        }
    }

    /// Adds one content block.
    fn add(&mut self, (block, param): (&Object, &str)) -> Result<(), ApiError> {
        let assistant = self.role == Role::Assistant;
        match opt_str(block, "type")? {
            Some("text") => {
                let text = block_text(block, param)?;
                self.current.content.push(ContentPart::Text(text));
            }
            Some("image") => {
                let image = image_source(block, param)?;
                self.current.content.push(ContentPart::Image(image));
            }
            Some("tool_use") if assistant => {
                let input = field(block, "input").cloned().unwrap_or_else(|| json!({}));
                self.current.tool_calls.push(ToolCall {
                    id: req_str(block, "id")?.to_owned(),
                    name: req_str(block, "name")?.to_owned(),
                    arguments: input.to_string(),
                });
            }
            Some("thinking") if assistant => {
                let text = opt_str(block, "thinking")?.unwrap_or_default();
                self.current
                    .reasoning
                    .get_or_insert_default()
                    .push_str(text);
            }
            // Encrypted by another provider's model, so meaningless here.
            Some("redacted_thinking") if assistant => {}
            Some("tool_result") if !assistant => {
                self.flush();
                let mut result = Message::new(Role::Tool, tool_result_content(block, param)?);
                result.tool_call_id = Some(req_str(block, "tool_use_id")?.to_owned());
                result.is_error = opt_bool(block, "is_error")?.unwrap_or(false);
                self.done.push(result);
            }
            other => {
                return Err(ApiError::unsupported(
                    param,
                    format!("unsupported content block {other:?} in this role"),
                ));
            }
        }
        Ok(())
    }

    /// Ends the turn.
    fn finish(mut self) -> Vec<Message> {
        self.flush();
        self.done
    }
}

/// Reads one conversation turn into one or more messages.
fn turn(value: &Value, index: usize) -> Result<Vec<Message>, ApiError> {
    let param = format!("messages[{index}]");
    let object = as_object(value, &param)?;
    let role = match opt_str(object, "role")? {
        Some("user") => Role::User,
        Some("assistant") => Role::Assistant,
        other => {
            return Err(ApiError::invalid(
                &format!("{param}.role"),
                format!("unsupported role {other:?}: use user or assistant"),
            ));
        }
    };
    let mut builder = Turn::new(role);
    match field(object, "content") {
        Some(Value::String(text)) => {
            builder
                .current
                .content
                .push(ContentPart::Text(text.clone()));
        }
        Some(Value::Array(blocks)) => {
            for (position, block) in blocks.iter().enumerate() {
                let block_param = format!("{param}.content[{position}]");
                builder.add((as_object(block, &block_param)?, &block_param))?;
            }
        }
        _ => {
            return Err(ApiError::invalid(
                &format!("{param}.content"),
                "content must be a string or an array of blocks",
            ));
        }
    }
    Ok(builder.finish())
}

/// Reads `system`: a string or an array of text blocks.
fn system(object: &Object) -> Result<Option<Message>, ApiError> {
    let parts = match field(object, "system") {
        None => return Ok(None),
        Some(Value::String(text)) => vec![ContentPart::Text(text.clone())],
        Some(Value::Array(blocks)) => blocks
            .iter()
            .map(|block| {
                let block = as_object(block, "system")?;
                match opt_str(block, "type")? {
                    Some("text") => Ok(ContentPart::Text(block_text(block, "system")?)),
                    _ => Err(ApiError::invalid("system", "system blocks must be text")),
                }
            })
            .collect::<Result<_, _>>()?,
        Some(_) => {
            return Err(ApiError::invalid(
                "system",
                "system must be a string or an array of text blocks",
            ));
        }
    };
    Ok(Some(Message::new(Role::System, parts)))
}

/// Reads `tools`. Anthropic's server-side tools have a type other than `custom`.
fn tools(object: &Object) -> Result<Vec<ToolDefinition>, ApiError> {
    opt_array(object, "tools")?
        .iter()
        .map(|tool| {
            let tool = as_object(tool, "tools")?;
            if !matches!(opt_str(tool, "type")?, None | Some("custom")) {
                return Err(ApiError::unsupported(
                    "tools",
                    "server-side tools are not supported: define the tool with an input_schema",
                ));
            }

            let parameters = field(tool, "input_schema")
                .cloned()
                .ok_or_else(|| ApiError::invalid("tools", "a tool needs an input_schema"))?;
            let name = req_str(tool, "name")?;
            let description = opt_str(tool, "description")?;
            let strict = opt_bool(tool, "strict")?.unwrap_or(false);
            let mut function = json!({"name": name});
            if let Some(description) = description {
                function["description"] = json!(description);
            }
            function["parameters"] = parameters.clone();
            if strict {
                function["strict"] = json!(true);
            }
            Ok(ToolDefinition {
                name: name.to_owned(),
                description: description.map(str::to_owned),
                parameters,
                strict,
                raw: json!({"type": "function", "function": function}),
            })
        })
        .collect()
}

/// Reads `tool_choice` as the choice and whether parallel calls are allowed.
fn tool_choice(object: &Object, tools: &[ToolDefinition]) -> Result<(ToolChoice, bool), ApiError> {
    let param = "tool_choice";
    let Some(value) = field(object, param) else {
        return Ok((ToolChoice::Auto, true));
    };
    let choice = as_object(value, param)?;
    let parsed = match opt_str(choice, "type")? {
        Some("auto") => ToolChoice::Auto,
        Some("none") => ToolChoice::None,
        Some("any") => ToolChoice::Required,
        Some("tool") => ToolChoice::Named(req_str(choice, "name")?.to_owned()),
        other => {
            return Err(ApiError::invalid(
                param,
                format!("unknown tool_choice type {other:?}"),
            ));
        }
    };
    check_tool_choice(&parsed, (tools, param))?;
    let parallel = !opt_bool(choice, "disable_parallel_tool_use")?.unwrap_or(false);
    Ok((parsed, parallel))
}

/// Maps a stated effort.
fn effort_of(text: &str) -> Result<ReasoningEffort, ApiError> {
    match text {
        "low" => Ok(ReasoningEffort::Low),
        "medium" => Ok(ReasoningEffort::Medium),
        "high" => Ok(ReasoningEffort::High),
        "xhigh" | "max" => Ok(ReasoningEffort::XHigh),
        other => Err(ApiError::invalid(
            "output_config.effort",
            format!("unknown effort {other:?}"),
        )),
    }
}

/// Maps `thinking` and `output_config.effort` to a reasoning level and token budget.
///
/// Anthropic's models only think when asked, so no `thinking` means [`ReasoningEffort::Off`] here
/// rather than the engine's default. A budget maps to a level by size, and is passed on as well.
fn reasoning(object: &Object) -> Result<(Option<ReasoningEffort>, Option<u32>), ApiError> {
    let stated = match field(object, "output_config") {
        Some(config) => opt_str(as_object(config, "output_config")?, "effort")?
            .map(effort_of)
            .transpose()?,
        None => None,
    };
    let Some(value) = field(object, "thinking") else {
        return Ok((Some(ReasoningEffort::Off), None));
    };
    let thinking = as_object(value, "thinking")?;
    match opt_str(thinking, "type")? {
        Some("disabled") => Ok((Some(ReasoningEffort::Off), None)),
        Some("adaptive") => Ok((Some(stated.unwrap_or(ReasoningEffort::Medium)), None)),
        Some("enabled") => {
            let budget = opt_u32(thinking, "budget_tokens")?.ok_or_else(|| {
                ApiError::invalid("thinking.budget_tokens", "budget_tokens is required")
            })?;
            let by_size = match budget {
                0..LOW_BUDGET => ReasoningEffort::Low,
                LOW_BUDGET..MEDIUM_BUDGET => ReasoningEffort::Medium,
                _ => ReasoningEffort::High,
            };
            Ok((Some(stated.unwrap_or(by_size)), Some(budget)))
        }
        other => Err(ApiError::invalid(
            "thinking.type",
            format!("unknown thinking type {other:?}"),
        )),
    }
}

/// Reads `output_config.format`.
fn output_format(object: &Object) -> Result<ResponseFormat, ApiError> {
    let Some(config) = field(object, "output_config") else {
        return Ok(ResponseFormat::Text);
    };
    let Some(format) = field(as_object(config, "output_config")?, "format") else {
        return Ok(ResponseFormat::Text);
    };
    let param = "output_config.format";
    let format = as_object(format, param)?;
    match opt_str(format, "type")? {
        Some("json_schema") => field(format, "schema")
            .cloned()
            .map(ResponseFormat::JsonSchema)
            .ok_or_else(|| ApiError::invalid(param, "json_schema needs a schema")),
        other => Err(ApiError::invalid(
            param,
            format!("unknown format type {other:?}"),
        )),
    }
}

/// Refuses the fields that would change the behaviour and cannot be honoured.
fn check_unsupported(object: &Object) -> Result<(), ApiError> {
    let none: [Value; 0] = [];
    refuse_unless_neutral(object, ("mcp_servers", &[json!([])], "no MCP connector"))?;
    refuse_unless_neutral(object, ("container", &none, "no code execution containers"))
}

/// Reads what both endpoints share.
fn parse_request(object: &Object) -> Result<ChatRequest, ApiError> {
    req_str(object, "model")?;
    check_unsupported(object)?;
    let turns = opt_array(object, "messages")?;
    if turns.is_empty() {
        return Err(ApiError::invalid("messages", "messages must not be empty"));
    }

    let mut messages: Vec<Message> = system(object)?.into_iter().collect();
    for (index, value) in turns.iter().enumerate() {
        messages.extend(turn(value, index)?);
    }

    let tools = tools(object)?;
    let (tool_choice, parallel_tool_calls) = tool_choice(object, &tools)?;
    let (reasoning, reasoning_budget_tokens) = reasoning(object)?;
    Ok(ChatRequest {
        messages,
        tools,
        tool_choice,
        parallel_tool_calls,
        sampling: Sampling {
            temperature: opt_range(object, ("temperature", 0.0, 1.0))?,
            top_p: opt_range(object, ("top_p", 0.0, 1.0))?,
            top_k: opt_u32(object, "top_k")?,
            seed: None,
        },
        stop: Vec::new(),
        max_tokens: None,
        reasoning,
        reasoning_budget_tokens,
        response_format: output_format(object)?,
        stream: false,
        cancel: CancelToken::new(),
    })
}

/// Reads a `POST /v1/messages` body.
pub(crate) fn messages(body: &[u8]) -> Result<ChatRequest, ApiError> {
    let object = parse_object(body)?;
    let mut request = parse_request(&object)?;
    request.max_tokens = Some(
        opt_token_limit(&object, "max_tokens")?
            .ok_or_else(|| ApiError::invalid("max_tokens", "max_tokens is required"))?,
    );
    request.stream = opt_bool(&object, "stream")?.unwrap_or(false);
    let stops = opt_array(&object, "stop_sequences")?;
    request.stop = stops
        .iter()
        .map(|stop| {
            stop.as_str()
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| {
                    ApiError::invalid("stop_sequences", "stop_sequences must be non-empty strings")
                })
        })
        .collect::<Result<_, _>>()?;
    Ok(request)
}

/// Reads a `POST /v1/messages/count_tokens` body, which has no `max_tokens`.
pub(crate) fn count_tokens(body: &[u8]) -> Result<ChatRequest, ApiError> {
    parse_request(&parse_object(body)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parses a messages request with defaults for the required fields.
    fn parse(extra: &Value) -> Result<ChatRequest, ApiError> {
        let mut value = json!({
            "model": "m",
            "max_tokens": 5,
            "messages": [{"role": "user", "content": "hi"}],
        });
        for (key, item) in extra.as_object().unwrap() {
            value[key] = item.clone();
        }
        messages(value.to_string().as_bytes())
    }

    mod messages {
        use super::*;

        #[test]
        fn puts_the_system_prompt_first() {
            let request = parse(&json!({
                "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}],
            }))
            .unwrap();
            assert_eq!(request.messages[0].role, Role::System);
            assert_eq!(request.messages[0].content, [ContentPart::Text("s".into())]);
            assert_eq!(request.messages[1].role, Role::User);
        }

        #[test]
        fn ignores_cache_control_on_every_kind_of_block() {
            let cache = json!({"type": "ephemeral"});
            let request = parse(&json!({
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "a", "cache_control": cache},
                ]}],
                "tools": [{"name": "f", "input_schema": {}, "cache_control": cache}],
            }));
            assert!(request.is_ok());
        }

        #[test]
        fn splits_tool_results_from_new_content_in_order() {
            let request = parse(&json!({"messages": [
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hmm", "signature": "s"},
                    {"type": "text", "text": "calling"},
                    {"type": "tool_use", "id": "t1", "name": "f", "input": {"z": 1, "a": 2}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "ok", "is_error": true},
                    {"type": "text", "text": "next"},
                ]},
            ]}))
            .unwrap();
            let messages = request.messages;
            assert_eq!(messages.len(), 3);
            assert_eq!(messages[0].reasoning.as_deref(), Some("hmm"));
            assert_eq!(messages[0].tool_calls[0].arguments, r#"{"z":1,"a":2}"#);
            assert_eq!(messages[1].role, Role::Tool);
            assert_eq!(messages[1].tool_call_id.as_deref(), Some("t1"));
            assert!(messages[1].is_error);
            assert_eq!(messages[2].role, Role::User);
        }

        #[test]
        fn reads_images_of_both_sources() {
            let request = parse(&json!({"messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
                {"type": "image", "source": {"type": "url", "url": "http://example.invalid/a.png"}},
            ]}]}))
            .unwrap();
            assert_eq!(
                request.messages[0].content[1],
                ContentPart::Image(ImageSource::Url("http://example.invalid/a.png".into()))
            );
        }

        #[test]
        fn converts_a_tool_to_the_openai_form() {
            let request = parse(&json!({"tools": [{
                "name": "f",
                "description": "d",
                "input_schema": {"type": "object", "z": 1, "a": 2},
                "cache_control": {"type": "ephemeral"},
            }]}))
            .unwrap();
            assert_eq!(
                request.tools[0].raw.to_string(),
                r#"{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","z":1,"a":2}}}"#
            );
        }

        #[test]
        fn maps_tool_choice_and_parallelism() {
            let tools = json!([{"name": "f", "input_schema": {"type": "object"}}]);
            let request = parse(&json!({
                "tools": tools,
                "tool_choice": {"type": "any", "disable_parallel_tool_use": true},
            }))
            .unwrap();
            assert_eq!(request.tool_choice, ToolChoice::Required);
            assert!(!request.parallel_tool_calls);
            let request = parse(&json!({
                "tools": tools,
                "tool_choice": {"type": "tool", "name": "f"},
            }))
            .unwrap();
            assert_eq!(request.tool_choice, ToolChoice::Named("f".into()));
        }

        #[test]
        fn maps_thinking() {
            let level = |extra| parse(&extra).unwrap().reasoning;
            assert_eq!(level(json!({})), Some(ReasoningEffort::Off));
            assert_eq!(
                level(json!({"thinking": {"type": "disabled"}})),
                Some(ReasoningEffort::Off)
            );
            assert_eq!(
                level(json!({"thinking": {"type": "enabled", "budget_tokens": 1024}})),
                Some(ReasoningEffort::Low)
            );
            assert_eq!(
                level(json!({"thinking": {"type": "enabled", "budget_tokens": 8000}})),
                Some(ReasoningEffort::Medium)
            );
            let request = parse(&json!({
                "thinking": {"type": "enabled", "budget_tokens": 32000},
            }))
            .unwrap();
            assert_eq!(request.reasoning, Some(ReasoningEffort::High));
            assert_eq!(request.reasoning_budget_tokens, Some(32000));
            assert_eq!(
                level(json!({
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": "high"},
                })),
                Some(ReasoningEffort::High)
            );
        }

        #[test]
        fn reads_every_kind_of_tool_choice() {
            for (choice, wanted) in [
                (json!({"type": "auto"}), ToolChoice::Auto),
                (json!({"type": "none"}), ToolChoice::None),
                (json!({"type": "any"}), ToolChoice::Required),
                (
                    json!({"type": "tool", "name": "f"}),
                    ToolChoice::Named("f".to_owned()),
                ),
            ] {
                let request = parse(&json!({
                    "tools": [{"name": "f", "input_schema": {"type": "object"}}],
                    "tool_choice": choice,
                }))
                .unwrap();
                assert_eq!(request.tool_choice, wanted);
            }
        }

        #[test]
        fn names_the_field_at_fault() {
            let cases = [
                (json!({"max_tokens": null}), "max_tokens"),
                (json!({"max_tokens": 0}), "max_tokens"),
                (json!({"model": null}), "model"),
                (json!({"temperature": 1.5}), "temperature"),
                (json!({"messages": []}), "messages"),
                (
                    json!({"messages": [{"role": "system", "content": "x"}]}),
                    "messages[0].role",
                ),
                (
                    json!({"messages": [{"role": "user"}]}),
                    "messages[0].content",
                ),
                (json!({"stop_sequences": [""]}), "stop_sequences"),
                (json!({"tools": [{"name": "f"}]}), "tools"),
                (
                    json!({"tools": [{"type": "web_search_20250305", "name": "w"}]}),
                    "tools",
                ),
                (json!({"tool_choice": {"type": "any"}}), "tool_choice"),
                (
                    json!({"thinking": {"type": "enabled"}}),
                    "thinking.budget_tokens",
                ),
                (json!({"mcp_servers": [{"url": "x"}]}), "mcp_servers"),
            ];
            for (extra, param) in cases {
                let error = parse(&extra).unwrap_err();
                assert_eq!(error.param.as_deref(), Some(param), "{extra}");
            }
        }

        #[test]
        fn refuses_documents_and_assistant_only_blocks_from_the_user() {
            for block in [
                json!({"type": "document", "source": {}}),
                json!({"type": "tool_use", "id": "a", "name": "b", "input": {}}),
                json!({"type": "thinking", "thinking": "x"}),
            ] {
                let extra = json!({"messages": [{"role": "user", "content": [block]}]});
                let error = parse(&extra).unwrap_err();
                assert_eq!(error.param.as_deref(), Some("messages[0].content[0]"));
            }
        }
    }

    mod count_tokens {
        use super::*;

        #[test]
        fn does_not_need_max_tokens() {
            let body = json!({"model": "m", "messages": [{"role": "user", "content": "x"}]});
            assert!(count_tokens(body.to_string().as_bytes()).is_ok());
            assert!(messages(body.to_string().as_bytes()).is_err());
        }
    }
}
