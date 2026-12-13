//! Writes Anthropic responses and stream events.

use serde_json::{Value, json};

use crate::backend::{BackendEvent, FinishReason, Usage};
use crate::error::{ApiError, Dialect, ErrorKind};
use crate::generation::{Collected, Encoder, push_event};

/// A `ping` event, which keeps a silent stream alive.
const PING: &[u8] = b"event: ping\ndata: {\"type\":\"ping\"}\n\n";

/// The fields that identify a response.
#[derive(Clone, Debug)]
pub(crate) struct Identity {
    /// The message id.
    pub id: String,
    /// The model id.
    pub model: String,
}

/// Prompt tokens as Anthropic counts them, without the cached ones.
fn input_tokens(usage: &Usage) -> u64 {
    usage
        .prompt_tokens
        .saturating_sub(usage.cached_prompt_tokens)
}

/// The `stop_reason` and `stop_sequence` values.
fn stop_fields(reason: Option<&FinishReason>) -> (&'static str, Value) {
    match reason {
        None | Some(FinishReason::Stop) => ("end_turn", Value::Null),
        Some(FinishReason::StopSequence(sequence)) => ("stop_sequence", json!(sequence)),
        Some(FinishReason::Length) => ("max_tokens", Value::Null),
        Some(FinishReason::ToolCalls) => ("tool_use", Value::Null),
    }
}

/// The id of a tool call: the backend's, or one derived from the message and position.
fn call_id((backend_id, index): (Option<&str>, u32), message_id: &str) -> String {
    backend_id.map_or_else(
        || {
            let suffix = message_id.strip_prefix("msg_").unwrap_or(message_id);
            format!("toolu_{suffix}_{index}")
        },
        str::to_owned,
    )
}

/// The response body of a message.
pub(crate) fn message_body(identity: &Identity, collected: &Collected) -> Result<Value, ApiError> {
    let mut content = Vec::new();
    if !collected.reasoning.is_empty() {
        content.push(json!({
            "type": "thinking",
            "thinking": collected.reasoning,
            "signature": "",
        }));
    }

    if !collected.text.is_empty() {
        content.push(json!({"type": "text", "text": collected.text}));
    }

    for call in &collected.calls {
        // Unlike `OpenAI`, this API has `input` as an object, so broken JSON cannot pass through.
        let arguments = if call.arguments.is_empty() {
            "{}"
        } else {
            &call.arguments
        };
        let input: Value = serde_json::from_str(arguments).map_err(|_| {
            ApiError::new(
                ErrorKind::Internal,
                format!(
                    "the model produced invalid JSON arguments for tool {}",
                    call.name
                ),
            )
        })?;
        content.push(json!({
            "type": "tool_use",
            "id": call_id((call.id.as_deref(), call.index), &identity.id),
            "name": call.name,
            "input": input,
        }));
    }

    let (stop_reason, stop_sequence) = stop_fields(collected.finish.as_ref());
    Ok(json!({
        "id": identity.id,
        "type": "message",
        "role": "assistant",
        "model": identity.model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "usage": {
            "input_tokens": input_tokens(&collected.usage),
            "output_tokens": collected.usage.completion_tokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": collected.usage.cached_prompt_tokens,
        },
    }))
}

/// The open content block of a stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Block {
    /// A `thinking` block.
    Thinking,
    /// A `text` block.
    Text,
    /// A `tool_use` block for the call at this event index.
    Tool(u32),
}

/// Streams a message: `message_start`, `ping`, then `content_block_*` for each block in sequence,
/// then `message_delta` and `message_stop`.
#[derive(Debug)]
pub(crate) struct MessageEncoder {
    /// The message's identity.
    identity: Identity,
    /// Whether `message_start` went out.
    started: bool,
    /// The open block.
    open: Option<Block>,
    /// The index the next block gets.
    next_block: u32,
    /// The latest usage.
    usage: Usage,
    /// The finish reason.
    finish: Option<FinishReason>,
}

impl MessageEncoder {
    /// Creates an encoder.
    pub fn new(identity: Identity) -> Self {
        Self {
            identity,
            started: false,
            open: None,
            next_block: 0,
            usage: Usage::default(),
            finish: None,
        }
    }

    /// Appends `message_start` and a `ping`, if not done yet.
    fn ensure_started(&mut self, out: &mut Vec<u8>) {
        if self.started {
            return;
        }

        self.started = true;
        push_event(
            out,
            (
                "message_start",
                &json!({
                    "type": "message_start",
                    "message": {
                        "id": self.identity.id,
                        "type": "message",
                        "role": "assistant",
                        "model": self.identity.model,
                        "content": [],
                        "stop_reason": null,
                        "stop_sequence": null,
                        "usage": {
                            "input_tokens": input_tokens(&self.usage),
                            "output_tokens": 0,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": self.usage.cached_prompt_tokens,
                        },
                    },
                }),
            ),
        );
        out.extend_from_slice(PING);
    }

    /// The index of the open block, which is the last one given.
    fn open_index(&self) -> u32 {
        self.next_block.saturating_sub(1)
    }

    /// Appends the end of the open block, if any.
    fn close_block(&mut self, out: &mut Vec<u8>) {
        let Some(block) = self.open.take() else {
            return;
        };
        let index = self.open_index();
        if block == Block::Thinking {
            push_event(
                out,
                (
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "signature_delta", "signature": ""},
                    }),
                ),
            );
        }
        push_event(
            out,
            (
                "content_block_stop",
                &json!({"type": "content_block_stop", "index": index}),
            ),
        );
    }

    /// Closes the open block and opens another.
    fn open_block(&mut self, (block, content_block, out): (Block, Value, &mut Vec<u8>)) {
        self.close_block(out);
        let index = self.next_block;
        self.next_block += 1;
        self.open = Some(block);
        push_event(
            out,
            (
                "content_block_start",
                &json!({
                    "type": "content_block_start",
                    "index": index,
                    "content_block": content_block,
                }),
            ),
        );
    }

    /// Appends a delta to the open block.
    fn delta(&self, (delta, out): (Value, &mut Vec<u8>)) {
        push_event(
            out,
            (
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": self.open_index(),
                    "delta": delta,
                }),
            ),
        );
    }

    /// Checks that no tool call is open: its block would have to end before its arguments do.
    fn check_no_open_tool(&self) -> Result<(), ApiError> {
        let Some(Block::Tool(index)) = self.open else {
            return Ok(());
        };
        Err(ApiError::new(
            ErrorKind::Internal,
            format!("the backend sent other output inside tool call {index}"),
        ))
    }

    /// Checks that a tool call event belongs to the open block, as sequential blocks require.
    fn check_open_tool(&self, index: u32) -> Result<(), ApiError> {
        if self.open == Some(Block::Tool(index)) {
            return Ok(());
        }

        Err(ApiError::new(
            ErrorKind::Internal,
            format!("the backend sent an event for tool call {index}, which is not the open one"),
        ))
    }
}

impl Encoder for MessageEncoder {
    fn keepalive(&self) -> Option<&'static [u8]> {
        // A ping before `message_start` would break the documented order.
        self.started.then_some(PING)
    }

    fn start(&mut self, _out: &mut Vec<u8>) {}

    fn event(&mut self, (event, out): (&BackendEvent, &mut Vec<u8>)) -> Result<(), ApiError> {
        if let BackendEvent::Usage(usage) = event {
            self.usage = *usage;
        }

        self.ensure_started(out);
        match event {
            BackendEvent::ReasoningDelta(text) => {
                self.check_no_open_tool()?;
                if self.open != Some(Block::Thinking) {
                    let start = json!({"type": "thinking", "thinking": "", "signature": ""});
                    self.open_block((Block::Thinking, start, out));
                }
                self.delta((json!({"type": "thinking_delta", "thinking": text}), out));
            }
            BackendEvent::TextDelta(text) => {
                self.check_no_open_tool()?;
                if self.open != Some(Block::Text) {
                    self.open_block((Block::Text, json!({"type": "text", "text": ""}), out));
                }
                self.delta((json!({"type": "text_delta", "text": text}), out));
            }
            BackendEvent::ToolCallStart { index, id, name } => {
                self.check_no_open_tool()?;
                let id = call_id((id.as_deref(), *index), &self.identity.id);
                let start = json!({"type": "tool_use", "id": id, "name": name, "input": {}});
                self.open_block((Block::Tool(*index), start, out));
            }
            BackendEvent::ToolCallDelta { index, arguments } => {
                self.check_open_tool(*index)?;
                self.delta((
                    json!({"type": "input_json_delta", "partial_json": arguments}),
                    out,
                ));
            }
            BackendEvent::ToolCallEnd { index } => {
                self.check_open_tool(*index)?;
                self.close_block(out);
            }
            BackendEvent::Finish(reason) => self.finish = Some(reason.clone()),
            BackendEvent::Usage(_)
            | BackendEvent::ToolCallAbort { .. }
            | BackendEvent::Error(_) => {}
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<u8>) {
        self.ensure_started(out);
        self.close_block(out);
        let (stop_reason, stop_sequence) = stop_fields(self.finish.as_ref());
        push_event(
            out,
            (
                "message_delta",
                &json!({
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence},
                    "usage": {
                        "input_tokens": input_tokens(&self.usage),
                        "output_tokens": self.usage.completion_tokens,
                        "cache_read_input_tokens": self.usage.cached_prompt_tokens,
                    },
                }),
            ),
        );
        push_event(out, ("message_stop", &json!({"type": "message_stop"})));
    }

    /// Leaves an open block unclosed: a `content_block_stop` would present it as complete, and the
    /// `error` event ends the message anyway.
    fn fail(&mut self, (error, out): (&ApiError, &mut Vec<u8>)) {
        let id = &self.identity.id;
        let request_id = id.strip_prefix("msg_").unwrap_or(id);
        let body = error.body((Dialect::Anthropic, request_id));
        push_event(out, ("error", &body));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generation::CollectedCall;

    /// A fixed identity.
    fn identity() -> Identity {
        Identity {
            id: "msg_abc".into(),
            model: "m".into(),
        }
    }

    /// Encodes events and returns the parsed `(name, data)` pairs.
    fn encode(events: &[BackendEvent]) -> Vec<(String, Value)> {
        let mut encoder = MessageEncoder::new(identity());
        let mut out = Vec::new();
        encoder.start(&mut out);
        for event in events {
            encoder.event((event, &mut out)).unwrap();
        }
        encoder.finish(&mut out);
        String::from_utf8(out)
            .unwrap()
            .split("\n\n")
            .filter(|frame| !frame.is_empty())
            .map(|frame| {
                let (name, data) = frame.split_once('\n').unwrap();
                (
                    name.strip_prefix("event: ").unwrap().to_owned(),
                    serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap(),
                )
            })
            .collect()
    }

    /// The event names of a stream.
    fn names(frames: &[(String, Value)]) -> Vec<&str> {
        frames.iter().map(|(name, _)| name.as_str()).collect()
    }

    mod message_encoder {
        use super::*;

        #[test]
        fn follows_the_documented_order_with_every_block_kind() {
            let frames = encode(&[
                BackendEvent::Usage(Usage {
                    prompt_tokens: 7,
                    cached_prompt_tokens: 2,
                    ..Usage::default()
                }),
                BackendEvent::ReasoningDelta("r".into()),
                BackendEvent::TextDelta("t".into()),
                BackendEvent::ToolCallStart {
                    index: 0,
                    id: None,
                    name: "f".into(),
                },
                BackendEvent::ToolCallDelta {
                    index: 0,
                    arguments: "{}".into(),
                },
                BackendEvent::ToolCallEnd { index: 0 },
                BackendEvent::Usage(Usage {
                    prompt_tokens: 7,
                    cached_prompt_tokens: 2,
                    completion_tokens: 3,
                    reasoning_tokens: 1,
                    prompt_time: None,
                }),
                BackendEvent::Finish(FinishReason::ToolCalls),
            ]);
            assert_eq!(
                names(&frames),
                [
                    "message_start",
                    "ping",
                    "content_block_start",
                    "content_block_delta",
                    "content_block_delta",
                    "content_block_stop",
                    "content_block_start",
                    "content_block_delta",
                    "content_block_stop",
                    "content_block_start",
                    "content_block_delta",
                    "content_block_stop",
                    "message_delta",
                    "message_stop",
                ]
            );
            let usage = &frames[0].1["message"]["usage"];
            assert_eq!(usage["input_tokens"], 5);
            assert_eq!(usage["cache_read_input_tokens"], 2);
            assert_eq!(frames[4].1["delta"]["type"], "signature_delta");
            assert_eq!(frames[9].1["index"], 2);
            assert_eq!(frames[9].1["content_block"]["id"], "toolu_abc_0");
            assert_eq!(frames[12].1["delta"]["stop_reason"], "tool_use");
            assert_eq!(frames[12].1["usage"]["output_tokens"], 3);
        }

        #[test]
        fn reports_the_matched_stop_sequence() {
            let frames = encode(&[BackendEvent::Finish(FinishReason::StopSequence("X".into()))]);
            let delta = &frames
                .iter()
                .find(|(name, _)| name == "message_delta")
                .unwrap()
                .1;
            assert_eq!(delta["delta"]["stop_reason"], "stop_sequence");
            assert_eq!(delta["delta"]["stop_sequence"], "X");
        }

        #[test]
        fn closes_an_open_block_at_the_end() {
            let frames = encode(&[
                BackendEvent::TextDelta("t".into()),
                BackendEvent::Finish(FinishReason::Length),
            ]);
            assert_eq!(
                names(&frames)[2..],
                [
                    "content_block_start",
                    "content_block_delta",
                    "content_block_stop",
                    "message_delta",
                    "message_stop",
                ]
            );
        }

        #[test]
        fn refuses_interleaved_tool_calls() {
            let mut encoder = MessageEncoder::new(identity());
            let mut out = Vec::new();
            let start = |index| BackendEvent::ToolCallStart {
                index,
                id: None,
                name: "f".into(),
            };
            encoder.event((&start(0), &mut out)).unwrap();
            assert!(encoder.event((&start(1), &mut out)).is_err());
            let text = BackendEvent::TextDelta("x".into());
            assert!(encoder.event((&text, &mut out)).is_err());
            let other = BackendEvent::ToolCallDelta {
                index: 1,
                arguments: "{".into(),
            };
            assert!(encoder.event((&other, &mut out)).is_err());
        }

        #[test]
        fn has_no_keepalive_before_message_start() {
            let mut encoder = MessageEncoder::new(identity());
            assert_eq!(encoder.keepalive(), None);
            let mut out = Vec::new();
            encoder
                .event((&BackendEvent::TextDelta("t".into()), &mut out))
                .unwrap();
            assert_eq!(encoder.keepalive(), Some(PING));
        }
    }

    mod message_body {
        use super::*;

        #[test]
        fn orders_blocks_and_parses_tool_input() {
            let collected = Collected {
                reasoning: "r".into(),
                text: "t".into(),
                calls: vec![CollectedCall {
                    index: 0,
                    id: Some("own".into()),
                    name: "f".into(),
                    arguments: r#"{"z":1,"a":2}"#.into(),
                }],
                finish: Some(FinishReason::ToolCalls),
                ..Collected::default()
            };
            let body = message_body(&identity(), &collected).unwrap();
            assert_eq!(body["content"][0]["type"], "thinking");
            assert_eq!(body["content"][1]["text"], "t");
            assert_eq!(body["content"][2]["id"], "own");
            assert_eq!(body["content"][2]["input"].to_string(), r#"{"z":1,"a":2}"#);
            assert_eq!(body["stop_reason"], "tool_use");
        }

        #[test]
        fn reports_invalid_tool_json_rather_than_dropping_it() {
            let collected = Collected {
                calls: vec![CollectedCall {
                    arguments: "{oops".into(),
                    ..CollectedCall::default()
                }],
                ..Collected::default()
            };
            assert_eq!(
                message_body(&identity(), &collected).unwrap_err().kind,
                ErrorKind::Internal
            );
        }
    }
}
