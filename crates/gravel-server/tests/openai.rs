//! The `OpenAI` endpoints over loopback, each in both forms, against the mock backend.

#![allow(clippy::unwrap_used, reason = "tests may panic on unexpected values")]

mod common;

use std::sync::atomic::Ordering;

use common::{TestServer, parse_sse};
use gravel_metrics::{Api, Outcome};
use gravel_server::mock::{
    FRAGMENTS_A as MOCK_ARGUMENTS_A, FRAGMENTS_B as MOCK_ARGUMENTS_B, MOCK_MODEL, MockStep,
};
use gravel_server::{
    BackendEvent, ContentPart, FinishReason, ImageSource, ReasoningEffort, ResponseFormat, Role,
    ToolChoice, Usage,
};
use serde_json::{Value, json};

/// The path of chat completions.
const CHAT: &str = "/v1/chat/completions";

/// The path of completions.
const COMPLETIONS: &str = "/v1/completions";

/// A chat body with more fields merged in.
fn chat(extra: &Value) -> Value {
    let mut body = json!({"model": "any", "messages": [{"role": "user", "content": "hi"}]});
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

/// Two function tools.
fn tools() -> Value {
    let tool = |name: &str| {
        json!({"type": "function", "function": {
            "name": name,
            "description": "a tool",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }})
    };
    json!([tool("weather"), tool("time")])
}

/// Posts a body and returns the parsed response.
fn post(server: &TestServer, (path, body): (&str, &Value)) -> common::Response {
    server.client().exchange((path, body, ""))
}

/// The counts after this many generated tokens.
fn counted(completion_tokens: u64) -> BackendEvent {
    BackendEvent::Usage(Usage {
        completion_tokens,
        ..Usage::default()
    })
}

/// Posts a streaming chat body and returns its frames.
fn stream(server: &TestServer, body: &Value) -> Vec<Value> {
    stream_of(server, (CHAT, body))
}

/// Posts a streaming body and returns its frames, checking the `[DONE]` at the end.
fn stream_of(server: &TestServer, request: (&str, &Value)) -> Vec<Value> {
    let response = post(server, request);
    assert_eq!(response.head.status, 200, "{}", response.text());
    assert_eq!(
        response.head.header("content-type"),
        Some("text/event-stream")
    );
    let frames = parse_sse(&response.text());
    assert_eq!(frames.last().unwrap().data, "[DONE]");
    frames[..frames.len() - 1]
        .iter()
        .map(common::Sse::json)
        .collect()
}

/// The concatenated values of a delta field.
fn deltas(frames: &[Value], field: &str) -> String {
    frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"][field].as_str())
        .collect()
}

#[test]
fn chat_answers_in_one_body() {
    let server = TestServer::start();
    let response = post(&server, (CHAT, &chat(&json!({}))));
    assert_eq!(response.head.status, 200);
    assert_eq!(
        response.head.header("content-type"),
        Some("application/json")
    );
    let body = response.json();
    assert_eq!(body["object"], "chat.completion");
    assert!(body["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(body["model"], MOCK_MODEL);
    let choice = &body["choices"][0];
    assert_eq!(choice["message"]["role"], "assistant");
    assert_eq!(choice["message"]["content"], "Hello from the mock backend.");
    assert_eq!(choice["finish_reason"], "stop");
    assert_eq!(body["usage"]["prompt_tokens"], 2);
    assert_eq!(body["usage"]["completion_tokens"], 5);
    assert_eq!(body["usage"]["total_tokens"], 7);
    assert_eq!(body["timings"]["prompt_n"], 2);
}

#[test]
fn chat_streams_chunks() {
    let server = TestServer::start();
    let frames = stream(&server, &chat(&json!({"stream": true})));
    assert_eq!(frames[0]["object"], "chat.completion.chunk");
    assert_eq!(frames[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(deltas(&frames, "content"), "Hello from the mock backend.");
    let last = frames.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert!(frames.iter().all(|frame| frame.get("usage").is_none()));
    let ids: Vec<_> = frames.iter().map(|frame| frame["id"].clone()).collect();
    assert!(ids.windows(2).all(|pair| pair[0] == pair[1]));
}

#[test]
fn chat_reports_usage_last_when_asked() {
    let server = TestServer::start();
    let frames = stream(
        &server,
        &chat(&json!({"stream": true, "stream_options": {"include_usage": true}})),
    );
    let (usage, rest) = frames.split_last().unwrap();
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["total_tokens"], 7);
    assert_eq!(
        usage["timings"],
        json!({"prompt_n": 2, "cache_n": 0, "prompt_ms": 1.0, "prompt_per_second": 2000.0})
    );
    assert!(rest.iter().all(|frame| frame["usage"].is_null()));
    assert!(rest.iter().all(|frame| frame.get("timings").is_none()));
}

#[test]
fn streams_report_running_counts_when_asked() {
    let server = TestServer::start();
    let options = json!({"include_usage": true, "continuous_usage_stats": true});
    for (path, mut body) in [
        (CHAT, chat(&json!({}))),
        (COMPLETIONS, json!({"model": "m", "prompt": "once"})),
    ] {
        server.mock.push_script(vec![
            MockStep::Emit(counted(1)),
            MockStep::Emit(BackendEvent::TextDelta("a".to_owned())),
            MockStep::Emit(counted(2)),
            MockStep::Emit(BackendEvent::TextDelta("b".to_owned())),
            MockStep::Emit(BackendEvent::Finish(FinishReason::Stop)),
        ]);
        body["stream"] = json!(true);
        body["stream_options"] = options.clone();
        let counts: Vec<u64> = stream_of(&server, (path, &body))
            .iter()
            .filter_map(|frame| frame["usage"]["completion_tokens"].as_u64())
            .collect();
        assert_eq!(counts, [1, 2, 2, 2], "{path}");
    }
}

#[test]
fn chat_passes_every_parameter_to_the_backend() {
    let server = TestServer::start();
    let body = chat(&json!({
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
        ],
        "temperature": 0.25,
        "top_p": 0.5,
        "seed": 42,
        "stop": ["A", "B"],
        "max_completion_tokens": 9,
        "reasoning_effort": "low",
        "tools": tools(),
        "tool_choice": "required",
        "parallel_tool_calls": false,
    }));
    assert_eq!(post(&server, (CHAT, &body)).head.status, 200);
    let request = server.mock.last_chat().unwrap();
    assert_eq!(request.messages[0].role, Role::System);
    assert_eq!(request.sampling.temperature, Some(0.25));
    assert_eq!(request.sampling.top_p, Some(0.5));
    assert_eq!(request.sampling.seed, Some(42));
    assert_eq!(request.stop, ["A", "B"]);
    assert_eq!(request.max_tokens, Some(9));
    assert_eq!(request.reasoning, Some(ReasoningEffort::Low));
    assert_eq!(request.tools.len(), 2);
    assert_eq!(request.tool_choice, ToolChoice::Required);
    assert!(!request.parallel_tool_calls);
    assert!(!request.stream);
    assert!(!request.cancel.is_cancelled());
}

#[test]
fn a_tool_call_comes_back_in_one_body() {
    let server = TestServer::start();
    let body = post(&server, (CHAT, &chat(&json!({"tools": tools()})))).json();
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], Value::Null);
    let call = &choice["message"]["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"]["name"], "weather");
    assert_eq!(call["function"]["arguments"], r#"{"city":"Paris"}"#);
    assert!(call["id"].as_str().unwrap().starts_with("call_"));
}

#[test]
fn a_tool_call_streams_by_index() {
    let server = TestServer::start();
    let frames = stream(
        &server,
        &chat(&json!({
            "stream": true,
            "tools": tools(),
            "tool_choice": {"type": "function", "function": {"name": "time"}},
        })),
    );
    let calls: Vec<&Value> = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["tool_calls"].get(0))
        .collect();
    assert_eq!(calls[0]["function"]["name"], "time");
    assert_eq!(calls[0]["function"]["arguments"], "");
    assert!(calls[0]["id"].as_str().is_some());
    assert!(calls[1].get("id").is_none());
    let joined: String = calls
        .iter()
        .filter_map(|call| call["function"]["arguments"].as_str())
        .collect();
    assert_eq!(joined, r#"{"city":"Paris"}"#);
    assert_eq!(
        frames.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls"
    );
}

#[test]
fn parallel_tool_calls_have_distinct_indexes_and_ids() {
    let server = TestServer::start();
    let messages = json!([{"role": "user", "content": "__parallel__"}]);
    let body = post(
        &server,
        (
            CHAT,
            &chat(&json!({"tools": tools(), "messages": messages})),
        ),
    )
    .json();
    let calls = body["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap();
    assert_eq!(calls.len(), 2);
    assert_ne!(calls[0]["id"], calls[1]["id"]);
    let frames = stream(
        &server,
        &chat(&json!({"stream": true, "tools": tools(), "messages": messages})),
    );
    let indexes: Vec<_> = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["tool_calls"][0]["index"].as_u64())
        .collect();
    assert_eq!(indexes, [0, 0, 0, 1, 1, 1]);
}

#[test]
fn a_tool_result_round_trips() {
    let server = TestServer::start();
    let body = post(
        &server,
        (
            CHAT,
            &chat(&json!({
                "tools": tools(),
                "messages": [
                    {"role": "user", "content": "weather?"},
                    {"role": "assistant", "content": null, "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "weather", "arguments": "{\"b\": 1, \"a\": 2}"},
                    }]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                ],
            })),
        ),
    )
    .json();
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "The tool said: sunny"
    );
    let request = server.mock.last_chat().unwrap();
    assert_eq!(
        request.messages[1].tool_calls[0].arguments,
        "{\"b\": 1, \"a\": 2}"
    );
    assert_eq!(request.messages[2].tool_call_id.as_deref(), Some("call_1"));
}

#[test]
fn reasoning_arrives_as_reasoning_content() {
    let server = TestServer::start();
    let body = post(&server, (CHAT, &chat(&json!({"reasoning_effort": "high"})))).json();
    let message = &body["choices"][0]["message"];
    assert_eq!(message["reasoning_content"], "Let me think about it.");
    assert_eq!(message["content"], "Hello from the mock backend.");
    assert_eq!(
        body["usage"]["completion_tokens_details"]["reasoning_tokens"],
        5
    );
    let frames = stream(
        &server,
        &chat(&json!({"stream": true, "reasoning_effort": "high"})),
    );
    assert_eq!(
        deltas(&frames, "reasoning_content"),
        "Let me think about it."
    );
    assert_eq!(deltas(&frames, "content"), "Hello from the mock backend.");
}

#[test]
fn images_pass_through_without_being_fetched() {
    let server = TestServer::start();
    let body = post(
        &server,
        (
            CHAT,
            &chat(&json!({"messages": [{"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                // A reserved domain: if the server ever fetched this, the test would hang or fail.
                {"type": "image_url", "image_url": {"url": "https://example.invalid/cat.png"}},
            ]}]})),
        ),
    )
    .json();
    let text = body["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(text.contains("image/png:12b64"), "{text}");
    assert!(text.contains("https://example.invalid/cat.png"), "{text}");
    let request = server.mock.last_chat().unwrap();
    assert_eq!(
        request.messages[0].content[2],
        ContentPart::Image(ImageSource::Url("https://example.invalid/cat.png".into()))
    );
}

#[test]
fn stop_and_max_tokens_map_to_their_finish_reasons() {
    let server = TestServer::start();
    let body = post(&server, (CHAT, &chat(&json!({"stop": "mock"})))).json();
    assert_eq!(body["choices"][0]["message"]["content"], "Hello from the ");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    let body = post(&server, (CHAT, &chat(&json!({"max_tokens": 2})))).json();
    assert_eq!(body["choices"][0]["finish_reason"], "length");
}

/// Asserts an `OpenAI`-shaped 400 about a field.
fn assert_invalid(response: &common::Response, param: &str) {
    assert_eq!(response.head.status, 400, "{}", response.text());
    let error = &response.json()["error"];
    assert_eq!(error["type"], "invalid_request_error");
    assert_eq!(error["param"], param);
    assert!(
        error["message"]
            .as_str()
            .is_some_and(|text| !text.is_empty())
    );
}

#[test]
fn n_above_one_has_a_clear_error() {
    let server = TestServer::start();
    let response = post(&server, (CHAT, &chat(&json!({"n": 2}))));
    assert_invalid(&response, "n");
    let message = response.json()["error"]["message"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(message.contains("n must be 1"), "{message}");
    assert_eq!(response.json()["error"]["code"], "unsupported_parameter");
    server.expect_count(((Api::OpenAiChat, Outcome::Invalid), 1));
    assert!(server.mock.last_chat().is_none());
}

#[test]
fn response_format_needs_backend_support() {
    let server = TestServer::start();
    let format = json!({"response_format": {"type": "json_object"}});
    assert_invalid(&post(&server, (CHAT, &chat(&format))), "response_format");
    let text = json!({"response_format": {"type": "text"}});
    assert_eq!(post(&server, (CHAT, &chat(&text))).head.status, 200);
    server
        .mock
        .state
        .supports_response_format
        .store(true, Ordering::Relaxed);
    assert_eq!(post(&server, (CHAT, &chat(&format))).head.status, 200);
    assert_eq!(
        server.mock.last_chat().unwrap().response_format,
        ResponseFormat::JsonObject
    );
    let schema = json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}});
    assert_eq!(post(&server, (CHAT, &chat(&schema))).head.status, 200);
    assert_eq!(
        server.mock.last_chat().unwrap().response_format,
        ResponseFormat::JsonSchema(json!({"name": "x"}))
    );
}

#[test]
fn malformed_bodies_get_openai_errors_and_keep_the_connection() {
    let server = TestServer::start();
    let mut client = server.client();
    client.send(format!("POST {CHAT} HTTP/1.1\r\nContent-Length: 5\r\n\r\n{{{{{{{{{{").as_bytes());
    let response = client.read_response();
    assert_invalid(&response, "body");
    assert_eq!(response.head.header("connection"), Some("keep-alive"));
    client.post((CHAT, &json!([1, 2]), ""));
    assert_invalid(&client.read_response(), "body");
    client.post((CHAT, &json!({"messages": []}), ""));
    assert_invalid(&client.read_response(), "model");
    client.get("/healthz");
    assert_eq!(client.read_response().head.status, 200);
}

#[test]
fn backend_refusals_become_http_errors() {
    let server = TestServer::start();
    let refuse = |word: &str| chat(&json!({"messages": [{"role": "user", "content": word}]}));
    let response = post(&server, (CHAT, &refuse("__reject__")));
    assert_invalid(&response, "messages");
    let response = post(&server, (CHAT, &refuse("__overload__")));
    assert_eq!(response.head.status, 503);
    assert_eq!(response.json()["error"]["type"], "server_error");
    server.expect_count(((Api::OpenAiChat, Outcome::Overloaded), 1));
    let mut streaming = refuse("__overload__");
    streaming["stream"] = json!(true);
    let response = post(&server, (CHAT, &streaming));
    assert_eq!(
        response.head.status, 503,
        "a refusal must precede the stream"
    );
}

#[test]
fn a_failure_in_mid_stream_is_an_error_frame() {
    let server = TestServer::start();
    let body = chat(&json!({
        "stream": true,
        "messages": [{"role": "user", "content": "__stream_error__"}],
    }));
    let response = post(&server, (CHAT, &body));
    assert_eq!(response.head.status, 200);
    let frames = parse_sse(&response.text());
    let error = frames.last().unwrap().json();
    assert_eq!(error["error"]["message"], "the mock failed in mid-stream");
    assert!(!response.text().contains("[DONE]"));
    server.expect_count(((Api::OpenAiChat, Outcome::Error), 1));
}

#[test]
fn a_failure_while_collecting_is_a_500() {
    let server = TestServer::start();
    let body = chat(&json!({"messages": [{"role": "user", "content": "__stream_error__"}]}));
    let response = post(&server, (CHAT, &body));
    assert_eq!(response.head.status, 500);
    assert_eq!(response.json()["error"]["type"], "server_error");
}

#[test]
fn completions_answer_in_one_body() {
    let server = TestServer::start();
    let body =
        json!({"model": "m", "prompt": "once", "max_tokens": 100, "seed": 3, "stop": "mock"});
    let response = post(&server, (COMPLETIONS, &body));
    assert_eq!(response.head.status, 200, "{}", response.text());
    let body = response.json();
    assert_eq!(body["object"], "text_completion");
    assert!(body["id"].as_str().unwrap().starts_with("cmpl-"));
    assert_eq!(body["choices"][0]["text"], " upon a time in a ");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["prompt_tokens"], 1);
    let request = server.mock.last_completion().unwrap();
    assert_eq!(request.prompt, "once");
    assert_eq!(request.sampling.seed, Some(3));
    server.expect_count(((Api::OpenAiCompletions, Outcome::Ok), 1));
}

#[test]
fn completions_stream_chunks() {
    let server = TestServer::start();
    let body = json!({
        "model": "m",
        "prompt": "once",
        "stream": true,
        "stream_options": {"include_usage": true},
    });
    let response = post(&server, (COMPLETIONS, &body));
    assert_eq!(response.head.status, 200);
    let frames = parse_sse(&response.text());
    assert_eq!(frames.last().unwrap().data, "[DONE]");
    let frames: Vec<Value> = frames[..frames.len() - 1]
        .iter()
        .map(common::Sse::json)
        .collect();
    let text: String = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(text, " upon a time in a mock");
    assert_eq!(frames[0]["object"], "text_completion");
    let (usage, rest) = frames.split_last().unwrap();
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["completion_tokens"], 6);
    assert_eq!(rest.last().unwrap()["choices"][0]["finish_reason"], "stop");
}

#[test]
fn completions_refuse_what_they_cannot_do() {
    let server = TestServer::start();
    let batch = json!({"model": "m", "prompt": ["a", "b"]});
    assert_invalid(&post(&server, (COMPLETIONS, &batch)), "prompt");
    let two = json!({"model": "m", "prompt": "a", "n": 2});
    assert_invalid(&post(&server, (COMPLETIONS, &two)), "n");
}

#[test]
fn models_list_and_retrieve() {
    let server = TestServer::start();
    let mut client = server.client();
    client.get("/v1/models");
    let list = client.read_response().json();
    assert_eq!(list["object"], "list");
    assert_eq!(list["data"][0]["id"], MOCK_MODEL);
    assert_eq!(list["data"][0]["object"], "model");
    assert_eq!(list["data"][0]["owned_by"], "gravel");
    client.get(&format!("/v1/models/{MOCK_MODEL}"));
    assert_eq!(client.read_response().json()["id"], MOCK_MODEL);
    client.get("/v1/models/other");
    let missing = client.read_response();
    assert_eq!(missing.head.status, 404);
    assert_eq!(missing.json()["error"]["code"], "model_not_found");
}

#[test]
fn text_with_special_characters_survives_the_framing() {
    let server = TestServer::start();
    let tricky = "line1\nline2\r\n\ndata: fake\n\n\u{1F600} \"quoted\"";
    server.mock.push_script(vec![
        gravel_server::mock::MockStep::Emit(gravel_server::BackendEvent::TextDelta(
            tricky.to_owned(),
        )),
        gravel_server::mock::MockStep::Emit(gravel_server::BackendEvent::Finish(
            gravel_server::FinishReason::Stop,
        )),
    ]);
    let frames = stream(&server, &chat(&json!({"stream": true})));
    assert_eq!(deltas(&frames, "content"), tricky);
}

/// A chat body whose user message is this word, with tools.
fn scenario(word: &str, stream: bool) -> Value {
    chat(&json!({
        "stream": stream,
        "tools": tools(),
        "messages": [{"role": "user", "content": word}],
    }))
}

/// The arguments of each call in streamed frames, by index, in order of arrival.
fn streamed_calls(frames: &[Value]) -> Vec<(u64, String, String)> {
    let mut calls: Vec<(u64, String, String)> = Vec::new();
    for call in frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["tool_calls"].get(0))
    {
        let index = call["index"].as_u64().unwrap();
        let fragment = call["function"]["arguments"].as_str().unwrap();
        if let Some(name) = call["function"]["name"].as_str() {
            assert_eq!(call["type"], "function");
            assert!(call["id"].as_str().is_some());
            assert_eq!(
                fragment, "",
                "the first chunk of a call has no arguments yet"
            );
            calls.push((index, name.to_owned(), String::new()));
            continue;
        }

        assert!(call.get("id").is_none() && call.get("type").is_none());
        let open = calls.last_mut().unwrap();
        assert_eq!(open.0, index);
        open.2.push_str(fragment);
    }
    calls
}

#[test]
fn fragmented_calls_between_text_stream_in_order_and_intact() {
    let server = TestServer::start();
    let frames = stream(&server, &scenario("__interleaved__", true));
    let kinds: Vec<&str> = frames
        .iter()
        .map(|frame| &frame["choices"][0]["delta"])
        .filter_map(|delta| {
            if delta["tool_calls"].is_array() {
                return Some("call");
            }

            let has_text = delta["content"]
                .as_str()
                .is_some_and(|text| !text.is_empty());
            has_text.then_some("text")
        })
        .collect();
    let mut runs = kinds.clone();
    runs.dedup();
    assert_eq!(runs, ["text", "call", "text", "call", "text"]);
    assert_eq!(deltas(&frames, "content"), "First. Then. Done.");
    let calls = streamed_calls(&frames);
    let (first, second) = (MOCK_ARGUMENTS_A.concat(), MOCK_ARGUMENTS_B.concat());
    assert_eq!(calls[0], (0, "weather".to_owned(), first.clone()));
    assert_eq!(calls[1], (1, "time".to_owned(), second));
    let parsed: Value = serde_json::from_str(&first).unwrap();
    assert_eq!(parsed["city"], "Zürich 東京 😀");
    assert_eq!(parsed["q"], "a\"b\n");
    assert_eq!(
        frames.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls"
    );
}

#[test]
fn fragmented_calls_arrive_whole_in_one_body() {
    let server = TestServer::start();
    let body = post(&server, (CHAT, &scenario("__interleaved__", false))).json();
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], "First. Then. Done.");
    assert_eq!(
        message["tool_calls"][0]["function"]["arguments"],
        MOCK_ARGUMENTS_A.concat()
    );
    assert_eq!(
        message["tool_calls"][1]["function"]["arguments"],
        MOCK_ARGUMENTS_B.concat()
    );
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
}

#[test]
fn an_abort_ends_the_stream_with_an_error_and_no_success_marks() {
    let server = TestServer::start();
    let mut client = server.client();
    let response = client.exchange((CHAT, &scenario("__abort_mixed__", true), ""));
    assert_eq!(response.head.status, 200);
    let text = response.text();
    assert!(!text.contains("[DONE]"), "{text}");
    assert!(!text.contains(r#""finish_reason":"tool_calls""#), "{text}");
    assert!(!text.contains(r#""finish_reason":"stop""#), "{text}");
    assert!(
        !text.contains("Sorry."),
        "nothing may follow the abort: {text}"
    );
    let frames = parse_sse(&text);
    let error = frames.last().unwrap().json();
    assert_eq!(error["error"]["type"], "server_error");
    assert_eq!(error["error"]["code"], "tool_call_aborted");
    let message = error["error"]["message"].as_str().unwrap();
    assert!(message.contains("tool call 1"), "{message}");
    assert!(!frames.last().unwrap().data.contains("SECRET"), "{message}");
    assert!(
        text.contains("SECRET"),
        "the fragment did go out before the abort"
    );
    server.expect_count(((Api::OpenAiChat, Outcome::ToolCallAborted), 1));
    assert_eq!(server.count((Api::OpenAiChat, Outcome::Error)), 0);
    assert_eq!(
        server
            .metrics
            .requests
            .tool_call_aborts
            .get(Api::OpenAiChat)
            .get(),
        1
    );
    assert_eq!(
        server.mock.cancellations(),
        1,
        "the backend must be cancelled"
    );
    client.get("/healthz");
    assert_eq!(
        client.read_response().head.status,
        200,
        "the body ended cleanly"
    );
}

#[test]
fn an_abort_in_one_body_leaves_the_other_call() {
    let server = TestServer::start();
    let response = post(&server, (CHAT, &scenario("__abort_mixed__", false)));
    assert_eq!(response.head.status, 200);
    let body = response.json();
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], "Checking. Sorry.");
    let calls = message["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "weather");
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert!(!response.text().contains("SECRET"));
    server.expect_count(((Api::OpenAiChat, Outcome::Ok), 1));
    assert_eq!(server.mock.cancellations(), 0);
    assert_eq!(
        server
            .metrics
            .requests
            .tool_call_aborts
            .get(Api::OpenAiChat)
            .get(),
        1
    );
}

#[test]
fn an_abort_of_the_only_output_in_one_body_finishes_normally() {
    let server = TestServer::start();
    let response = post(&server, (CHAT, &scenario("__abort_only__", false)));
    assert_eq!(response.head.status, 200);
    let body = response.json();
    assert_eq!(body["choices"][0]["message"]["content"], "");
    assert!(body["choices"][0]["message"].get("tool_calls").is_none());
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
}
