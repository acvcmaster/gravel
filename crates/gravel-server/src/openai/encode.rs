//! Writes `OpenAI` responses and stream chunks.

use serde_json::{Value, json};

use crate::backend::{BackendEvent, FinishReason, Usage};
use crate::error::{ApiError, Dialect};
use crate::generation::{Collected, Encoder, push_data};
use crate::openai::parse::UsageReport;

/// A comment line, which SSE clients ignore.
const KEEPALIVE: &[u8] = b": keep-alive\n\n";

/// The end of an `OpenAI` stream.
const DONE: &[u8] = b"data: [DONE]\n\n";

/// The fields that identify a response.
#[derive(Clone, Debug)]
pub(crate) struct Identity {
    /// The response id.
    pub id: String,
    /// The creation time in seconds since the epoch.
    pub created: u64,
    /// The model id.
    pub model: String,
}

/// The `finish_reason` string.
fn finish_name(reason: &FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop | FinishReason::StopSequence(_) => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolCalls => "tool_calls",
    }
}

/// The `usage` object.
fn usage_json(usage: &Usage) -> Value {
    json!({
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": usage.cached_prompt_tokens},
        "completion_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
    })
}

/// The `timings` object of a chat completion, beside its final `usage`. What was not measured is left out.
fn timings_json(usage: &Usage) -> Value {
    let mut timings = json!({
        "prompt_n": usage.prompt_tokens_run(),
        "cache_n": usage.cached_prompt_tokens,
    });
    if let Some(time) = usage.prompt_time {
        timings["prompt_ms"] = json!(time.as_secs_f64() * 1000.0);
    }

    if let Some(rate) = usage.prompt_rate() {
        timings["prompt_per_second"] = json!(rate);
    }
    timings
}

/// The id of a tool call: the backend's, or one derived from the response and position.
fn call_id((backend_id, index): (Option<&str>, u32), response_id: &str) -> String {
    backend_id.map_or_else(
        || {
            let suffix = response_id.rsplit('-').next().unwrap_or(response_id);
            format!("call_{suffix}_{index}")
        },
        str::to_owned,
    )
}

/// The response body of a chat completion.
pub(crate) fn chat_body(identity: &Identity, collected: &Collected) -> Value {
    let only_calls = collected.text.is_empty() && !collected.calls.is_empty();
    let mut message = json!({
        "role": "assistant",
        "content": if only_calls { Value::Null } else { json!(collected.text) },
        "refusal": null,
    });
    if !collected.reasoning.is_empty() {
        message["reasoning_content"] = json!(collected.reasoning);
    }

    if !collected.calls.is_empty() {
        let calls: Vec<Value> = collected
            .calls
            .iter()
            .map(|call| {
                json!({
                    "id": call_id((call.id.as_deref(), call.index), &identity.id),
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                })
            })
            .collect();
        message["tool_calls"] = json!(calls);
    }

    json!({
        "id": identity.id,
        "object": "chat.completion",
        "created": identity.created,
        "model": identity.model,
        "choices": [{
            "index": 0,
            "message": message,
            "logprobs": null,
            "finish_reason": collected.finish.as_ref().map(finish_name),
        }],
        "usage": usage_json(&collected.usage),
        "timings": timings_json(&collected.usage),
    })
}

/// The response body of a raw completion.
pub(crate) fn completion_body(identity: &Identity, collected: &Collected) -> Value {
    json!({
        "id": identity.id,
        "object": "text_completion",
        "created": identity.created,
        "model": identity.model,
        "choices": [{
            "index": 0,
            "text": collected.text,
            "logprobs": null,
            "finish_reason": collected.finish.as_ref().map(finish_name),
        }],
        "usage": usage_json(&collected.usage),
    })
}

/// The error frame of a failed stream. The `OpenAI` SDK raises on the `error` member. There is no
/// `[DONE]` after it, which would tell a client that reads only the framing that all went well.
fn push_failure(error: &ApiError, (id, out): (&str, &mut Vec<u8>)) {
    push_data(out, &error.body((Dialect::OpenAi, id)));
}

/// The token counts of a stream, and which chunks report them.
#[derive(Debug)]
struct Counts {
    /// What to report.
    report: UsageReport,
    /// The latest counts, once the backend gave some.
    latest: Option<Usage>,
}

impl Counts {
    /// Starts at zero.
    fn new(report: UsageReport) -> Self {
        Self {
            report,
            latest: None,
        }
    }

    /// The `usage` of a chunk with output, if it has that member: null while the counts are not known, and when
    /// only the last chunk has them.
    fn running(&self) -> Option<Value> {
        match self.report {
            UsageReport::Never => None,
            UsageReport::AtEnd => Some(Value::Null),
            UsageReport::Always => Some(self.latest.as_ref().map_or(Value::Null, usage_json)),
        }
    }

    /// The `usage` of the chunk after the last output, if there is such a chunk.
    fn last(&self) -> Option<Value> {
        (self.report != UsageReport::Never).then(|| usage_json(&self.latest.unwrap_or_default()))
    }
}

/// A stream chunk of an object type.
fn chunk_of(
    (identity, object): (&Identity, &str),
    (choices, usage): (Value, Option<Value>),
) -> Value {
    let mut chunk = json!({
        "id": identity.id,
        "object": object,
        "created": identity.created,
        "model": identity.model,
        "choices": choices,
    });
    if let Some(usage) = usage {
        chunk["usage"] = usage;
    }
    chunk
}

/// Streams a chat completion as chunks.
#[derive(Debug)]
pub(crate) struct ChatEncoder {
    /// The response's identity.
    identity: Identity,
    /// The token counts.
    counts: Counts,
}

impl ChatEncoder {
    /// Creates an encoder.
    pub fn new(identity: Identity, report: UsageReport) -> Self {
        Self {
            identity,
            counts: Counts::new(report),
        }
    }

    /// A chunk with these `choices` and `usage`.
    fn chunk(&self, parts: (Value, Option<Value>)) -> Value {
        chunk_of((&self.identity, "chat.completion.chunk"), parts)
    }

    /// Appends a chunk with one delta.
    fn push_delta(&self, (delta, out): (Value, &mut Vec<u8>)) {
        let choices = json!([{
            "index": 0,
            "delta": delta,
            "logprobs": null,
            "finish_reason": null,
        }]);
        push_data(out, &self.chunk((choices, self.counts.running())));
    }
}

impl Encoder for ChatEncoder {
    fn keepalive(&self) -> Option<&'static [u8]> {
        Some(KEEPALIVE)
    }

    fn start(&mut self, out: &mut Vec<u8>) {
        self.push_delta((json!({"role": "assistant", "content": ""}), out));
    }

    fn event(&mut self, (event, out): (&BackendEvent, &mut Vec<u8>)) -> Result<(), ApiError> {
        match event {
            BackendEvent::ReasoningDelta(text) => {
                self.push_delta((json!({"reasoning_content": text}), out));
            }
            BackendEvent::TextDelta(text) => self.push_delta((json!({"content": text}), out)),
            BackendEvent::ToolCallStart { index, id, name } => {
                let id = call_id((id.as_deref(), *index), &self.identity.id);
                self.push_delta((
                    json!({"tool_calls": [{
                        "index": index,
                        "id": id,
                        "type": "function",
                        "function": {"name": name, "arguments": ""},
                    }]}),
                    out,
                ));
            }
            BackendEvent::ToolCallDelta { index, arguments } => self.push_delta((
                json!({"tool_calls": [{"index": index, "function": {"arguments": arguments}}]}),
                out,
            )),
            BackendEvent::Usage(usage) => self.counts.latest = Some(*usage),
            BackendEvent::Finish(reason) => {
                let choices = json!([{
                    "index": 0,
                    "delta": {},
                    "logprobs": null,
                    "finish_reason": finish_name(reason),
                }]);
                push_data(out, &self.chunk((choices, self.counts.running())));
            }
            BackendEvent::ToolCallEnd { .. }
            | BackendEvent::ToolCallAbort { .. }
            | BackendEvent::Error(_) => {}
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<u8>) {
        if let Some(usage) = self.counts.last() {
            let mut chunk = self.chunk((json!([]), Some(usage)));
            if let Some(usage) = &self.counts.latest {
                chunk["timings"] = timings_json(usage);
            }
            push_data(out, &chunk);
        }
        out.extend_from_slice(DONE);
    }

    fn fail(&mut self, (error, out): (&ApiError, &mut Vec<u8>)) {
        push_failure(error, (&self.identity.id, out));
    }
}

/// Streams a raw completion as chunks.
#[derive(Debug)]
pub(crate) struct CompletionEncoder {
    /// The response's identity.
    identity: Identity,
    /// The token counts.
    counts: Counts,
}

impl CompletionEncoder {
    /// Creates an encoder.
    pub fn new(identity: Identity, report: UsageReport) -> Self {
        Self {
            identity,
            counts: Counts::new(report),
        }
    }

    /// A chunk with these `choices` and `usage`.
    fn chunk(&self, parts: (Value, Option<Value>)) -> Value {
        chunk_of((&self.identity, "text_completion"), parts)
    }
}

impl Encoder for CompletionEncoder {
    fn keepalive(&self) -> Option<&'static [u8]> {
        Some(KEEPALIVE)
    }

    fn start(&mut self, _out: &mut Vec<u8>) {}

    fn event(&mut self, (event, out): (&BackendEvent, &mut Vec<u8>)) -> Result<(), ApiError> {
        let choice = |text: &str, finish: Value| json!([{"index": 0, "text": text, "logprobs": null, "finish_reason": finish}]);
        match event {
            BackendEvent::TextDelta(text) => {
                push_data(
                    out,
                    &self.chunk((choice(text, Value::Null), self.counts.running())),
                );
            }
            BackendEvent::Usage(usage) => self.counts.latest = Some(*usage),
            BackendEvent::Finish(reason) => {
                let choices = choice("", json!(finish_name(reason)));
                push_data(out, &self.chunk((choices, self.counts.running())));
            }
            _ => {}
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<u8>) {
        if let Some(usage) = self.counts.last() {
            push_data(out, &self.chunk((json!([]), Some(usage))));
        }
        out.extend_from_slice(DONE);
    }

    fn fail(&mut self, (error, out): (&ApiError, &mut Vec<u8>)) {
        push_failure(error, (&self.identity.id, out));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generation::CollectedCall;

    /// A fixed identity.
    fn identity() -> Identity {
        Identity {
            id: "chatcmpl-abc".into(),
            created: 5,
            model: "m".into(),
        }
    }

    /// The `data:` payloads in SSE bytes.
    fn frames(bytes: &[u8]) -> Vec<String> {
        String::from_utf8(bytes.to_vec())
            .unwrap()
            .split("\n\n")
            .filter(|frame| !frame.is_empty())
            .map(|frame| frame.strip_prefix("data: ").unwrap().to_owned())
            .collect()
    }

    mod chat_body {
        use super::*;

        #[test]
        fn has_null_content_with_only_tool_calls() {
            let collected = Collected {
                calls: vec![CollectedCall {
                    index: 0,
                    id: None,
                    name: "f".into(),
                    arguments: "{}".into(),
                }],
                finish: Some(FinishReason::ToolCalls),
                ..Collected::default()
            };
            let body = chat_body(&identity(), &collected);
            let message = &body["choices"][0]["message"];
            assert_eq!(message["content"], Value::Null);
            assert_eq!(message["tool_calls"][0]["id"], "call_abc_0");
            assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
        }

        #[test]
        fn reports_reasoning_and_usage_details() {
            let collected = Collected {
                reasoning: "r".into(),
                text: "t".into(),
                usage: Usage {
                    prompt_tokens: 3,
                    cached_prompt_tokens: 1,
                    completion_tokens: 2,
                    reasoning_tokens: 1,
                    prompt_time: None,
                },
                finish: Some(FinishReason::StopSequence("x".into())),
                ..Collected::default()
            };
            let body = chat_body(&identity(), &collected);
            assert_eq!(body["choices"][0]["message"]["reasoning_content"], "r");
            assert_eq!(body["choices"][0]["finish_reason"], "stop");
            assert_eq!(body["usage"]["total_tokens"], 5);
            assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 1);
            assert_eq!(
                body["usage"]["completion_tokens_details"]["reasoning_tokens"],
                1
            );
        }

        #[test]
        fn has_the_timings_that_were_measured_and_no_others() {
            let mut collected = Collected {
                usage: Usage {
                    prompt_tokens: 1200,
                    cached_prompt_tokens: 200,
                    prompt_time: Some(std::time::Duration::from_millis(250)),
                    ..Usage::default()
                },
                ..Collected::default()
            };
            assert_eq!(
                chat_body(&identity(), &collected)["timings"],
                json!({"prompt_n": 1000, "cache_n": 200, "prompt_ms": 250.0, "prompt_per_second": 4000.0})
            );
            collected.usage.prompt_time = None;
            assert_eq!(
                chat_body(&identity(), &collected)["timings"],
                json!({"prompt_n": 1000, "cache_n": 200})
            );
            assert!(
                completion_body(&identity(), &collected)
                    .get("timings")
                    .is_none()
            );
        }
    }

    mod chat_encoder {
        use super::*;

        /// Encodes events with an encoder.
        fn encode(report: UsageReport, events: &[BackendEvent]) -> Vec<String> {
            let mut encoder = ChatEncoder::new(identity(), report);
            let mut out = Vec::new();
            encoder.start(&mut out);
            for event in events {
                encoder.event((event, &mut out)).unwrap();
            }
            encoder.finish(&mut out);
            frames(&out)
        }

        #[test]
        fn opens_with_the_role_and_ends_with_done() {
            let frames = encode(
                UsageReport::Never,
                &[BackendEvent::Finish(FinishReason::Stop)],
            );
            assert!(frames[0].contains(r#""role":"assistant""#));
            assert!(frames[1].contains(r#""finish_reason":"stop""#));
            assert_eq!(frames[2], "[DONE]");
            assert!(!frames[1].contains("usage"));
        }

        #[test]
        fn sends_the_usage_chunk_last_with_empty_choices() {
            let frames = encode(
                UsageReport::AtEnd,
                &[
                    BackendEvent::Usage(Usage {
                        prompt_tokens: 3,
                        ..Usage::default()
                    }),
                    BackendEvent::Finish(FinishReason::Length),
                ],
            );
            assert!(frames[1].contains(r#""usage":null"#));
            let usage: Value = serde_json::from_str(&frames[2]).unwrap();
            assert_eq!(usage["choices"], json!([]));
            assert_eq!(usage["usage"]["prompt_tokens"], 3);
            assert_eq!(frames[3], "[DONE]");
        }

        #[test]
        fn reports_the_counts_so_far_in_every_chunk_when_asked() {
            let count = |completion_tokens| {
                BackendEvent::Usage(Usage {
                    prompt_tokens: 3,
                    completion_tokens,
                    ..Usage::default()
                })
            };
            let text = BackendEvent::TextDelta("a".into());
            let frames = encode(
                UsageReport::Always,
                &[
                    count(0),
                    count(1),
                    text.clone(),
                    count(2),
                    text,
                    count(3),
                    BackendEvent::Finish(FinishReason::Stop),
                ],
            );
            let (done, chunks) = frames.split_last().unwrap();
            assert_eq!(done, "[DONE]");
            let usages: Vec<Value> = chunks
                .iter()
                .map(|chunk| serde_json::from_str::<Value>(chunk).unwrap()["usage"].clone())
                .collect();
            // The role goes out before the backend has counted the prompt.
            assert_eq!(usages[0], Value::Null);
            let counts: Vec<_> = usages[1..]
                .iter()
                .map(|usage| usage["completion_tokens"].as_u64().unwrap())
                .collect();
            assert_eq!(counts, [1, 2, 3, 3]);
            assert!(usages[1..].iter().all(|usage| usage["prompt_tokens"] == 3));
        }

        #[test]
        fn streams_tool_calls_by_index() {
            let frames = encode(
                UsageReport::Never,
                &[
                    BackendEvent::ToolCallStart {
                        index: 1,
                        id: Some("own".into()),
                        name: "f".into(),
                    },
                    BackendEvent::ToolCallDelta {
                        index: 1,
                        arguments: "{".into(),
                    },
                    BackendEvent::ToolCallEnd { index: 1 },
                ],
            );
            let start: Value = serde_json::from_str(&frames[1]).unwrap();
            let call = &start["choices"][0]["delta"]["tool_calls"][0];
            assert_eq!(call["id"], "own");
            assert_eq!(call["index"], 1);
            assert_eq!(call["function"]["name"], "f");
            let delta: Value = serde_json::from_str(&frames[2]).unwrap();
            let call = &delta["choices"][0]["delta"]["tool_calls"][0];
            assert_eq!(call["function"]["arguments"], "{");
            assert!(call.get("id").is_none());
        }
    }

    mod completion_encoder {
        use super::*;

        #[test]
        fn streams_text_chunks() {
            let mut encoder = CompletionEncoder::new(identity(), UsageReport::Never);
            let mut out = Vec::new();
            encoder.start(&mut out);
            assert_eq!(out, b"");
            encoder
                .event((&BackendEvent::TextDelta("a".into()), &mut out))
                .unwrap();
            encoder.finish(&mut out);
            let frames = frames(&out);
            assert!(frames[0].contains(r#""object":"text_completion""#));
            assert!(frames[0].contains(r#""text":"a""#));
            assert_eq!(frames[1], "[DONE]");
        }
    }
}
