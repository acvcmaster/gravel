//! The Anthropic endpoints over loopback, each in both forms, against the mock backend.

#![allow(clippy::unwrap_used, reason = "tests may panic on unexpected values")]

mod common;

use std::sync::atomic::Ordering;

use common::{Sse, TestServer, parse_sse};
use gravel_metrics::{Api, Outcome};
use gravel_server::mock::{
    FRAGMENTS_A as MOCK_ARGUMENTS_A, FRAGMENTS_B as MOCK_ARGUMENTS_B, MOCK_MODEL, MockStep,
};
use gravel_server::{BackendEvent, ContentPart, FinishReason, ImageSource, ReasoningEffort, Role};
use serde_json::{Value, json};

/// The path of messages.
const MESSAGES: &str = "/v1/messages";

/// A messages body with more fields merged in.
fn message(extra: &Value) -> Value {
    let mut body = json!({
        "model": "any",
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "hi"}],
    });
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

/// Two tools.
fn tools() -> Value {
    let tool = |name: &str| {
        json!({"name": name, "description": "a tool", "input_schema": {
            "type": "object", "properties": {"city": {"type": "string"}},
        }})
    };
    json!([tool("weather"), tool("time")])
}

/// Posts a body and returns the response.
fn post(server: &TestServer, body: &Value) -> common::Response {
    server
        .client()
        .exchange((MESSAGES, body, "anthropic-version: 2023-06-01\r\n"))
}

/// Posts a streaming body and returns its events, checking each name against its `type`.
fn stream(server: &TestServer, extra: &Value) -> Vec<Sse> {
    let mut body = message(extra);
    body["stream"] = json!(true);
    let response = post(server, &body);
    assert_eq!(response.head.status, 200, "{}", response.text());
    assert_eq!(
        response.head.header("content-type"),
        Some("text/event-stream")
    );
    let events = parse_sse(&response.text());
    for event in &events {
        assert_eq!(
            event.event.as_deref().unwrap(),
            event.json()["type"],
            "{event:?}"
        );
    }
    events
}

/// The names of events.
fn names(events: &[Sse]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|event| event.event.as_deref())
        .collect()
}

/// The concatenated values of a delta field.
fn deltas(events: &[Sse], field: &str) -> String {
    events
        .iter()
        .map(Sse::json)
        .filter_map(|event| event["delta"][field].as_str().map(str::to_owned))
        .collect()
}

#[test]
fn a_message_answers_in_one_body() {
    let server = TestServer::start();
    let response = post(&server, &message(&json!({})));
    assert_eq!(response.head.status, 200, "{}", response.text());
    let body = response.json();
    assert_eq!(body["type"], "message");
    assert_eq!(body["role"], "assistant");
    assert_eq!(body["model"], MOCK_MODEL);
    assert!(body["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(
        body["content"],
        json!([{"type": "text", "text": "Hello from the mock backend."}])
    );
    assert_eq!(body["stop_reason"], "end_turn");
    assert_eq!(body["stop_sequence"], Value::Null);
    assert_eq!(body["usage"]["input_tokens"], 2);
    assert_eq!(body["usage"]["output_tokens"], 5);
    assert_eq!(server.count((Api::AnthropicMessages, Outcome::Ok)), 1);
}

#[test]
fn a_message_streams_in_the_documented_order() {
    let server = TestServer::start();
    let events = stream(&server, &json!({}));
    let names = names(&events);
    assert_eq!(names[..3], ["message_start", "ping", "content_block_start"]);
    assert_eq!(
        names[names.len() - 3..],
        ["content_block_stop", "message_delta", "message_stop"]
    );
    assert!(
        names[3..names.len() - 3]
            .iter()
            .all(|name| *name == "content_block_delta")
    );
    let start = events[0].json();
    assert_eq!(start["message"]["usage"]["input_tokens"], 2);
    assert_eq!(start["message"]["content"], json!([]));
    assert_eq!(start["message"]["stop_reason"], Value::Null);
    assert_eq!(deltas(&events, "text"), "Hello from the mock backend.");
    let delta = events[events.len() - 2].json();
    assert_eq!(delta["delta"]["stop_reason"], "end_turn");
    assert_eq!(delta["usage"]["output_tokens"], 5);
}

#[test]
fn parameters_reach_the_backend() {
    let server = TestServer::start();
    let body = message(&json!({
        "system": [
            {"type": "text", "text": "first", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "second"},
        ],
        "temperature": 0.5,
        "top_p": 0.9,
        "top_k": 20,
        "stop_sequences": ["END"],
        "metadata": {"user_id": "u"},
    }));
    assert_eq!(post(&server, &body).head.status, 200);
    let request = server.mock.last_chat().unwrap();
    assert_eq!(request.messages[0].role, Role::System);
    assert_eq!(request.messages[0].content.len(), 2);
    assert_eq!(request.sampling.temperature, Some(0.5));
    assert_eq!(request.sampling.top_k, Some(20));
    assert_eq!(request.max_tokens, Some(100));
    assert_eq!(request.stop, ["END"]);
    assert_eq!(request.reasoning, Some(ReasoningEffort::Off));
}

#[test]
fn a_tool_use_comes_back_in_one_body() {
    let server = TestServer::start();
    let body = post(&server, &message(&json!({"tools": tools()}))).json();
    assert_eq!(body["stop_reason"], "tool_use");
    let block = &body["content"][0];
    assert_eq!(block["type"], "tool_use");
    assert_eq!(block["name"], "weather");
    assert_eq!(block["input"], json!({"city": "Paris"}));
    assert!(block["id"].as_str().unwrap().starts_with("toolu_"));
}

#[test]
fn a_tool_use_streams_as_input_json_deltas() {
    let server = TestServer::start();
    let events = stream(
        &server,
        &json!({"tools": tools(), "tool_choice": {"type": "tool", "name": "time"}}),
    );
    let start = events
        .iter()
        .map(Sse::json)
        .find(|event| event["type"] == "content_block_start")
        .unwrap();
    assert_eq!(start["content_block"]["type"], "tool_use");
    assert_eq!(start["content_block"]["name"], "time");
    assert_eq!(start["content_block"]["input"], json!({}));
    assert_eq!(deltas(&events, "partial_json"), r#"{"city":"Paris"}"#);
    let delta = events[events.len() - 2].json();
    assert_eq!(delta["delta"]["stop_reason"], "tool_use");
}

#[test]
fn parallel_tool_uses_are_sequential_blocks() {
    let server = TestServer::start();
    let events = stream(
        &server,
        &json!({"tools": tools(), "messages": [{"role": "user", "content": "__parallel__"}]}),
    );
    let starts: Vec<Value> = events
        .iter()
        .map(Sse::json)
        .filter(|event| event["type"] == "content_block_start")
        .collect();
    assert_eq!(starts.len(), 2);
    assert_eq!(starts[0]["index"], 0);
    assert_eq!(starts[1]["index"], 1);
    assert_ne!(
        starts[0]["content_block"]["id"],
        starts[1]["content_block"]["id"]
    );
}

#[test]
fn disable_parallel_tool_use_reaches_the_backend() {
    let server = TestServer::start();
    let body = post(
        &server,
        &message(&json!({
            "tools": tools(),
            "messages": [{"role": "user", "content": "__parallel__"}],
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": true},
        })),
    )
    .json();
    assert_eq!(body["content"].as_array().unwrap().len(), 1);
    assert!(!server.mock.last_chat().unwrap().parallel_tool_calls);
}

#[test]
fn a_tool_result_round_trips() {
    let server = TestServer::start();
    let body = post(
        &server,
        &message(&json!({
            "tools": tools(),
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"z": 1, "a": 2}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [
                        {"type": "text", "text": "sunny"},
                    ]},
                ]},
            ],
        })),
    )
    .json();
    assert_eq!(body["content"][0]["text"], "The tool said: sunny");
    let request = server.mock.last_chat().unwrap();
    assert_eq!(
        request.messages[1].tool_calls[0].arguments,
        r#"{"z":1,"a":2}"#
    );
    assert_eq!(request.messages[2].role, Role::Tool);
    assert_eq!(request.messages[2].tool_call_id.as_deref(), Some("toolu_1"));
}

#[test]
fn thinking_maps_to_its_block_in_both_forms() {
    let server = TestServer::start();
    let thinking = json!({"thinking": {"type": "enabled", "budget_tokens": 2048}});
    let body = post(&server, &message(&thinking)).json();
    assert_eq!(body["content"][0]["type"], "thinking");
    assert_eq!(body["content"][0]["thinking"], "Let me think about it.");
    assert_eq!(body["content"][1]["type"], "text");
    let request = server.mock.last_chat().unwrap();
    assert_eq!(request.reasoning, Some(ReasoningEffort::Low));
    assert_eq!(request.reasoning_budget_tokens, Some(2048));

    let events = stream(&server, &thinking);
    assert_eq!(deltas(&events, "thinking"), "Let me think about it.");
    assert_eq!(deltas(&events, "text"), "Hello from the mock backend.");
    let parsed: Vec<Value> = events.iter().map(Sse::json).collect();
    let signature = parsed
        .iter()
        .position(|event| event["delta"]["type"] == "signature_delta")
        .unwrap();
    assert_eq!(parsed[signature + 1]["type"], "content_block_stop");
    assert_eq!(parsed[signature + 2]["content_block"]["type"], "text");
    assert_eq!(parsed[signature + 2]["index"], 1);
}

#[test]
fn thinking_sent_back_is_kept_as_reasoning() {
    let server = TestServer::start();
    let body = message(&json!({"messages": [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "because", "signature": "opaque"},
            {"type": "redacted_thinking", "data": "xyz"},
            {"type": "text", "text": "b"},
        ]},
        {"role": "user", "content": "c"},
    ]}));
    assert_eq!(post(&server, &body).head.status, 200);
    let request = server.mock.last_chat().unwrap();
    assert_eq!(request.messages[1].reasoning.as_deref(), Some("because"));
}

#[test]
fn images_pass_through_without_being_fetched() {
    let server = TestServer::start();
    let body = post(
        &server,
        &message(&json!({"messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJDRA=="}},
            {"type": "image", "source": {"type": "url", "url": "https://example.invalid/cat.png"}},
            {"type": "text", "text": "what?"},
        ]}]})),
    )
    .json();
    let text = body["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("image/jpeg:8b64"), "{text}");
    assert!(text.contains("https://example.invalid/cat.png"), "{text}");
    assert_eq!(
        server.mock.last_chat().unwrap().messages[0].content[0],
        ContentPart::Image(ImageSource::Base64 {
            media_type: "image/jpeg".into(),
            data: "QUJDRA==".into(),
        })
    );
}

#[test]
fn stop_sequences_are_reported() {
    let server = TestServer::start();
    let stop = json!({"stop_sequences": ["mock"]});
    let body = post(&server, &message(&stop)).json();
    assert_eq!(body["content"][0]["text"], "Hello from the ");
    assert_eq!(body["stop_reason"], "stop_sequence");
    assert_eq!(body["stop_sequence"], "mock");
    let events = stream(&server, &stop);
    let delta = events[events.len() - 2].json();
    assert_eq!(delta["delta"]["stop_reason"], "stop_sequence");
    assert_eq!(delta["delta"]["stop_sequence"], "mock");
}

#[test]
fn max_tokens_is_reported() {
    let server = TestServer::start();
    let body = post(&server, &message(&json!({"max_tokens": 1}))).json();
    assert_eq!(body["stop_reason"], "max_tokens");
}

#[test]
fn count_tokens_counts() {
    let server = TestServer::start();
    let body = json!({
        "model": "any",
        "system": "be brief",
        "messages": [{"role": "user", "content": "one two three"}],
    });
    let mut client = server.client();
    let response = client.exchange(("/v1/messages/count_tokens", &body, ""));
    assert_eq!(response.head.status, 200, "{}", response.text());
    assert_eq!(response.json(), json!({"input_tokens": 7}));
    assert_eq!(server.count((Api::AnthropicCountTokens, Outcome::Ok)), 1);
    let bad = json!({"model": "any", "messages": []});
    let response = client.exchange(("/v1/messages/count_tokens", &bad, ""));
    assert_eq!(response.head.status, 400);
    assert_eq!(response.json()["type"], "error");
}

/// Asserts an Anthropic-shaped error.
fn assert_error(response: &common::Response, (status, kind): (u16, &str)) {
    assert_eq!(response.head.status, status, "{}", response.text());
    let body = response.json();
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], kind);
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|text| !text.is_empty())
    );
    assert!(body["request_id"].as_str().is_some());
}

#[test]
fn malformed_requests_get_anthropic_errors() {
    let server = TestServer::start();
    let mut client = server.client();
    client.send(format!("POST {MESSAGES} HTTP/1.1\r\nContent-Length: 1\r\n\r\n{{").as_bytes());
    assert_error(&client.read_response(), (400, "invalid_request_error"));
    let missing = json!({"model": "m", "messages": [{"role": "user", "content": "x"}]});
    let response = client.exchange((MESSAGES, &missing, ""));
    assert_error(&response, (400, "invalid_request_error"));
    assert!(response.text().contains("max_tokens"));
    client.get(MESSAGES);
    assert_error(&client.read_response(), (405, "invalid_request_error"));
    assert_eq!(server.count((Api::AnthropicMessages, Outcome::Invalid)), 2);
}

#[test]
fn backend_refusals_become_http_errors() {
    let server = TestServer::start();
    let refuse = |word: &str, stream: bool| {
        message(&json!({"stream": stream, "messages": [{"role": "user", "content": word}]}))
    };
    assert_error(
        &post(&server, &refuse("__reject__", false)),
        (400, "invalid_request_error"),
    );
    assert_error(
        &post(&server, &refuse("__overload__", false)),
        (529, "overloaded_error"),
    );
    assert_error(
        &post(&server, &refuse("__overload__", true)),
        (529, "overloaded_error"),
    );
}

#[test]
fn a_failure_in_mid_stream_is_an_error_event() {
    let server = TestServer::start();
    let events = stream(
        &server,
        &json!({"messages": [{"role": "user", "content": "__stream_error__"}]}),
    );
    let last = events.last().unwrap();
    assert_eq!(last.event.as_deref(), Some("error"));
    assert_eq!(last.json()["error"]["type"], "api_error");
    assert!(!names(&events).contains(&"message_stop"));
    assert_eq!(server.count((Api::AnthropicMessages, Outcome::Error)), 1);
}

#[test]
fn a_failure_before_any_event_is_still_a_clean_error_event() {
    let server = TestServer::start();
    server
        .mock
        .push_script(vec![MockStep::Emit(BackendEvent::Error(
            gravel_server::BackendError::Internal("no".to_owned()),
        ))]);
    let events = stream(&server, &json!({}));
    assert_eq!(names(&events), ["error"]);
}

#[test]
fn invalid_tool_json_is_an_error_when_collecting_and_passes_through_when_streaming() {
    let server = TestServer::start();
    let script = || {
        vec![
            MockStep::Emit(BackendEvent::ToolCallStart {
                index: 0,
                id: Some("own".to_owned()),
                name: "f".to_owned(),
            }),
            MockStep::Emit(BackendEvent::ToolCallDelta {
                index: 0,
                arguments: "{oops".to_owned(),
            }),
            MockStep::Emit(BackendEvent::ToolCallEnd { index: 0 }),
            MockStep::Emit(BackendEvent::Finish(FinishReason::ToolCalls)),
        ]
    };
    server.mock.push_script(script());
    assert_error(&post(&server, &message(&json!({}))), (500, "api_error"));
    server.mock.push_script(script());
    let events = stream(&server, &json!({}));
    assert_eq!(deltas(&events, "partial_json"), "{oops");
}

#[test]
fn an_interleaved_tool_call_fails_the_stream_rather_than_corrupting_it() {
    let server = TestServer::start();
    let start = |index| {
        MockStep::Emit(BackendEvent::ToolCallStart {
            index,
            id: None,
            name: "f".to_owned(),
        })
    };
    server.mock.push_script(vec![
        start(0),
        start(1),
        MockStep::Emit(BackendEvent::ToolCallDelta {
            index: 0,
            arguments: "{".to_owned(),
        }),
    ]);
    let events = stream(&server, &json!({}));
    assert_eq!(events.last().unwrap().event.as_deref(), Some("error"));
}

#[test]
fn output_format_needs_backend_support() {
    let server = TestServer::start();
    let format = json!({"output_config": {"format": {"type": "json_schema", "schema": {}}}});
    assert_error(
        &post(&server, &message(&format)),
        (400, "invalid_request_error"),
    );
    server
        .mock
        .state
        .supports_response_format
        .store(true, Ordering::Relaxed);
    assert_eq!(post(&server, &message(&format)).head.status, 200);
}

#[test]
fn a_prefilled_assistant_turn_is_passed_on_last() {
    let server = TestServer::start();
    let body = message(&json!({"messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "Sure,"},
    ]}));
    assert_eq!(post(&server, &body).head.status, 200);
    let request = server.mock.last_chat().unwrap();
    assert_eq!(request.messages.last().unwrap().role, Role::Assistant);
}

/// A messages body whose user message is this word, with tools.
fn scenario(word: &str) -> Value {
    json!({"tools": tools(), "messages": [{"role": "user", "content": word}]})
}

#[test]
fn fragmented_calls_between_text_are_sequential_blocks() {
    let server = TestServer::start();
    let events = stream(&server, &scenario("__interleaved__"));
    let parsed: Vec<Value> = events.iter().map(Sse::json).collect();
    let blocks: Vec<(u64, String)> = parsed
        .iter()
        .filter(|event| event["type"] == "content_block_start")
        .map(|event| {
            let block = &event["content_block"];
            (
                event["index"].as_u64().unwrap(),
                block["type"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    let expected = ["text", "tool_use", "text", "tool_use", "text"];
    let kinds: Vec<&str> = blocks.iter().map(|(_, kind)| kind.as_str()).collect();
    assert_eq!(kinds, expected);
    assert_eq!(
        blocks.iter().map(|(index, _)| *index).collect::<Vec<_>>(),
        [0, 1, 2, 3, 4]
    );
    let arguments = |index: u64| -> String {
        parsed
            .iter()
            .filter(|event| event["index"] == index)
            .filter_map(|event| event["delta"]["partial_json"].as_str())
            .collect()
    };
    assert_eq!(arguments(1), MOCK_ARGUMENTS_A.concat());
    assert_eq!(arguments(3), MOCK_ARGUMENTS_B.concat());
    let stops = parsed
        .iter()
        .filter(|event| event["type"] == "content_block_stop")
        .count();
    assert_eq!(stops, 5);
    let start = parsed
        .iter()
        .find(|event| event["content_block"]["type"] == "tool_use")
        .unwrap();
    assert_eq!(start["content_block"]["input"], json!({}));
    let delta = &parsed[parsed.len() - 2];
    assert_eq!(delta["delta"]["stop_reason"], "tool_use");
    assert_eq!(parsed.last().unwrap()["type"], "message_stop");
}

#[test]
fn fragmented_calls_arrive_whole_in_one_body() {
    let server = TestServer::start();
    let body = post(&server, &message(&scenario("__interleaved__"))).json();
    assert_eq!(body["content"][0]["text"], "First. Then. Done.");
    assert_eq!(body["content"][1]["input"]["city"], "Zürich 東京 😀");
    assert_eq!(body["content"][1]["input"]["q"], "a\"b\n");
    assert_eq!(body["content"][2]["input"]["tz"], "Asia/東京");
    assert_eq!(body["stop_reason"], "tool_use");
}

#[test]
fn an_abort_ends_the_stream_with_an_error_event_and_no_success_marks() {
    let server = TestServer::start();
    let events = stream(&server, &scenario("__abort_mixed__"));
    let kinds = names(&events);
    assert_eq!(kinds.last(), Some(&"error"));
    assert!(!kinds.contains(&"message_stop"), "{kinds:?}");
    assert!(!kinds.contains(&"message_delta"), "{kinds:?}");
    let parsed: Vec<Value> = events.iter().map(Sse::json).collect();
    let stops = parsed
        .iter()
        .filter(|event| event["type"] == "content_block_stop")
        .count();
    assert_eq!(stops, 2, "the text and the good call, not the voided call");
    let last = events.last().unwrap();
    assert_eq!(last.json()["error"]["type"], "api_error");
    let reason = last.json()["error"]["message"].as_str().unwrap().to_owned();
    assert!(reason.contains("tool call 1"), "{reason}");
    assert!(!last.data.contains("SECRET"), "{reason}");
    assert_eq!(
        server.count((Api::AnthropicMessages, Outcome::ToolCallAborted)),
        1
    );
    assert_eq!(
        server.mock.cancellations(),
        1,
        "the backend must be cancelled"
    );
}

#[test]
fn an_abort_in_one_body_leaves_the_other_call() {
    let server = TestServer::start();
    let response = post(&server, &message(&scenario("__abort_mixed__")));
    assert_eq!(response.head.status, 200);
    let body = response.json();
    assert_eq!(body["content"].as_array().unwrap().len(), 2);
    assert_eq!(body["content"][0]["text"], "Checking. Sorry.");
    assert_eq!(body["content"][1]["name"], "weather");
    assert_eq!(body["stop_reason"], "tool_use");
    assert!(!response.text().contains("SECRET"));
    assert_eq!(server.count((Api::AnthropicMessages, Outcome::Ok)), 1);
}

#[test]
fn an_abort_of_the_only_output_in_one_body_finishes_normally() {
    let server = TestServer::start();
    let body = post(&server, &message(&scenario("__abort_only__"))).json();
    assert_eq!(body["content"], json!([]));
    assert_eq!(body["stop_reason"], "end_turn");
}
