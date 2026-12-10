//! Real parser events through the real server, in both response forms.
//!
//! A tool call that a stream has to void can still be valid in a complete response, and must not
//! disappear from it. The token ids are the tokenizer's golden fixtures.

#![allow(clippy::unwrap_used, reason = "a test should panic on failure")]

use std::io::{Read as _, Write as _};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;

use gravel_core::response::ResponseEvents;
use gravel_metrics::{Api, Registry};
use gravel_server::{
    Backend, BackendError, BackendEvent, ChatRequest, CompletionRequest, EventStream, FinishReason,
    ModelInfo, Server, ServerConfig, ServerHandle, ServerParts, ToolCallAbortReason, Usage,
};
use gravel_tokenizer::{
    JsonValue, ParsedResponse, ParserConfig, ResponseStart, Tokenizer, TokenizerAssets,
};

/// The fixtures a stream voids although the complete response keeps a call.
const REVISED: [&str; 5] = [
    "dup_params",
    "stream_dup_string",
    "stream_dup_buffered",
    "stream_unclosed_string",
    "stream_unclosed_string_after_good",
];

/// Reads a fixture of the tokenizer's tests.
fn fixture_bytes(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../gravel-tokenizer/tests/fixtures")
        .join(name);
    std::fs::read(path).unwrap()
}

/// Loads the tokenizer on the fixtures' vocabulary.
fn tokenizer() -> Arc<Tokenizer> {
    let (vocab, config) = (
        fixture_bytes("mini_vocab.tiktoken"),
        fixture_bytes("tokenizer_config.json"),
    );
    let assets = TokenizerAssets {
        tiktoken_model: &vocab,
        tokenizer_config: &config,
    };
    Arc::new(Tokenizer::load_subset(assets).unwrap())
}

/// Finds a parse fixture by name, returning its token ids and parser configuration.
fn case(name: &str) -> (Vec<u32>, ParserConfig) {
    let text = String::from_utf8(fixture_bytes("parse.json")).unwrap();
    let parsed = JsonValue::parse(&text).unwrap();
    let JsonValue::Array(cases) = parsed.get("cases").unwrap() else {
        panic!("cases is not an array");
    };
    let found = cases
        .iter()
        .find(|item| item.get("name").unwrap().as_str() == Some(name))
        .unwrap_or_else(|| panic!("no fixture {name}"));
    let JsonValue::Array(ids) = found.get("ids").unwrap() else {
        panic!("ids is not an array");
    };
    let ids = ids
        .iter()
        .map(|id| match id {
            JsonValue::Int(digits) => digits.parse().unwrap(),
            other => panic!("not an id: {other:?}"),
        })
        .collect();
    let tools: Vec<JsonValue> = match found.get("tools").unwrap() {
        JsonValue::Array(tools) => tools.clone(),
        _ => Vec::new(),
    };
    let start = match found.get("start").unwrap().as_str().unwrap() {
        "thinking" => ResponseStart::InThinking,
        "after" => ResponseStart::AfterThinking,
        "body" => ResponseStart::BodyStart,
        other => panic!("unexpected start {other}"),
    };
    let config = ParserConfig {
        start,
        tools: tools.into(),
    };
    (ids, config)
}

/// Runs a fixture's tokens through the response events in one form.
fn events((tokens, config): (&[u32], &ParserConfig), stream: bool) -> Vec<BackendEvent> {
    let mut response = ResponseEvents::new(tokenizer(), (config.clone(), stream));
    let mut out: Vec<BackendEvent> = tokens
        .iter()
        .flat_map(|id| response.push(*id).unwrap())
        .collect();
    out.extend(response.finish().unwrap());
    let finish = if response.has_tool_calls() {
        FinishReason::ToolCalls
    } else {
        FinishReason::Stop
    };
    out.push(BackendEvent::Usage(Usage::default()));
    out.push(BackendEvent::Finish(finish));
    out
}

/// A backend that answers every chat with one fixture, as the engine will.
struct FixtureBackend {
    /// The fixture's token ids.
    tokens: Vec<u32>,
    /// The fixture's parser configuration.
    config: ParserConfig,
}

impl Backend for FixtureBackend {
    fn chat(&self, request: ChatRequest) -> Result<EventStream, BackendError> {
        let produced = events((&self.tokens, &self.config), request.stream);
        Ok(Box::new(produced.into_iter()))
    }

    fn complete(&self, _request: CompletionRequest) -> Result<EventStream, BackendError> {
        Err(BackendError::Internal("not used by this test".into()))
    }

    fn count_tokens(&self, _request: &ChatRequest) -> Result<u64, BackendError> {
        Ok(0)
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            id: "fixture".into(),
            created: 0,
            owned_by: "test".into(),
            context_length: 1,
            supports_response_format: false,
        }
    }
}

/// A server answering with one fixture.
struct FixtureServer {
    /// The running server.
    handle: ServerHandle,
    /// Its metrics.
    metrics: Arc<Registry>,
}

impl FixtureServer {
    /// Starts a server for a fixture.
    fn start(name: &str) -> Self {
        let (tokens, config) = case(name);
        let metrics = Arc::new(Registry::new());
        let server = Server::bind(ServerParts {
            config: ServerConfig {
                addr: "127.0.0.1:0".parse().unwrap(),
                ..ServerConfig::default()
            },
            backend: Arc::new(FixtureBackend { tokens, config }),
            metrics: Arc::clone(&metrics),
        })
        .unwrap();
        Self {
            handle: server.spawn().unwrap(),
            metrics,
        }
    }

    /// How many tool calls the `OpenAI` chat endpoint has voided.
    fn openai_aborts(&self) -> u64 {
        self.metrics
            .requests
            .tool_call_aborts
            .get(Api::OpenAiChat)
            .get()
    }
}

/// Sends a request on a closing connection, returning the whole raw response.
fn send(addr: SocketAddr, (path, body): (&str, &serde_json::Value)) -> String {
    let body = body.to_string();
    let mut socket = TcpStream::connect(addr).unwrap();
    write!(
        socket,
        "POST {path} HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut response = String::new();
    socket.read_to_string(&mut response).unwrap();
    response
}

/// Sends an `OpenAI` chat request.
fn openai(addr: SocketAddr, stream: bool) -> String {
    let body = serde_json::json!({
        "model": "any",
        "stream": stream,
        "messages": [{"role": "user", "content": "hi"}],
    });
    send(addr, ("/v1/chat/completions", &body))
}

/// Sends an Anthropic messages request.
fn anthropic(addr: SocketAddr, stream: bool) -> String {
    let body = serde_json::json!({
        "model": "any",
        "stream": stream,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    });
    send(addr, ("/v1/messages", &body))
}

/// Parses the JSON body of a response with a content length.
fn json_body(response: &str) -> serde_json::Value {
    let (head, body) = response.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("HTTP/1.1 200"), "{response}");
    serde_json::from_str(body).unwrap()
}

/// The `(name, arguments JSON)` of the calls a complete parse keeps.
fn whole_calls(name: &str) -> Vec<(String, String)> {
    let (tokens, config) = case(name);
    let parsed = ParsedResponse::parse(tokenizer(), (&tokens, config)).unwrap();
    parsed
        .tool_calls
        .into_iter()
        .map(|call| (call.name, call.arguments_json))
        .collect()
}

/// Whether the events void a call.
fn aborts(events: &[BackendEvent]) -> bool {
    events
        .iter()
        .any(|event| matches!(event, BackendEvent::ToolCallAbort { .. }))
}

#[test]
fn the_fixtures_show_the_difference_between_the_forms() {
    for name in REVISED {
        let (tokens, config) = case(name);
        assert!(aborts(&events((&tokens, &config), true)), "{name}");
        assert!(!aborts(&events((&tokens, &config), false)), "{name}");
        assert!(!whole_calls(name).is_empty(), "{name}");
    }
}

#[test]
fn openai_complete_responses_keep_calls_a_stream_voids() {
    for name in REVISED {
        let server = FixtureServer::start(name);
        let body = json_body(&openai(server.handle.addr(), false));
        let choice = &body["choices"][0];
        let calls: Vec<(String, String)> = choice["message"]["tool_calls"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: no tool calls in {body}"))
            .iter()
            .map(|call| {
                (
                    call["function"]["name"].as_str().unwrap().to_owned(),
                    call["function"]["arguments"].as_str().unwrap().to_owned(),
                )
            })
            .collect();
        assert_eq!(calls, whole_calls(name), "{name}");
        assert_eq!(choice["finish_reason"], "tool_calls", "{name}");
        assert_eq!(server.openai_aborts(), 0, "{name}");
    }
}

#[test]
fn anthropic_complete_responses_keep_calls_a_stream_voids() {
    for name in REVISED {
        let server = FixtureServer::start(name);
        let body = json_body(&anthropic(server.handle.addr(), false));
        let inputs: Vec<(String, serde_json::Value)> = body["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|block| block["type"] == "tool_use")
            .map(|block| {
                (
                    block["name"].as_str().unwrap().to_owned(),
                    block["input"].clone(),
                )
            })
            .collect();
        let expected: Vec<(String, serde_json::Value)> = whole_calls(name)
            .into_iter()
            .map(|(call, arguments)| (call, serde_json::from_str(&arguments).unwrap()))
            .collect();
        assert_eq!(inputs, expected, "{name}");
        assert_eq!(body["stop_reason"], "tool_use", "{name}");
    }
}

#[test]
fn streams_still_fail_a_call_whose_fragments_were_wrong() {
    for name in REVISED {
        let server = FixtureServer::start(name);
        let stream = openai(server.handle.addr(), true);
        assert!(stream.contains("tool_call_aborted"), "{name}: {stream}");
        assert!(!stream.contains("[DONE]"), "{name}: {stream}");
        let stream = anthropic(server.handle.addr(), true);
        assert!(stream.contains("api_error"), "{name}: {stream}");
        assert!(!stream.contains("message_stop"), "{name}: {stream}");
    }
}

#[test]
fn complete_responses_drop_and_count_malformed_calls_but_keep_good_ones() {
    let name = "stream_abort_then_good";
    let (tokens, config) = case(name);
    assert!(
        events((&tokens, &config), false)
            .iter()
            .any(|event| matches!(
                event,
                BackendEvent::ToolCallAbort {
                    reason: ToolCallAbortReason::Malformed,
                    ..
                }
            ))
    );
    let server = FixtureServer::start(name);
    let body = json_body(&openai(server.handle.addr(), false));
    let calls = body["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap();
    assert_ne!(calls.len(), 0);
    assert_eq!(calls.len(), whole_calls(name).len());
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(server.openai_aborts(), 1);
}
