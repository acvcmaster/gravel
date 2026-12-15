//! The HTTP layer over loopback: framing, limits, authentication, disconnects and metrics.

#![allow(clippy::unwrap_used, reason = "tests may panic on unexpected values")]

mod common;

use std::sync::mpsc;
use std::time::{Duration, Instant};

use common::{Client, TestServer, parse_sse, wait_for};
use gravel_metrics::{Api, Outcome, TokenKind};
use gravel_server::mock::MockStep;
use gravel_server::{ApiKey, BackendEvent, FinishReason, ServerConfig, Usage};
use serde_json::{Value, json};

/// A minimal chat body.
fn chat(stream: bool) -> Value {
    json!({"model": "m", "stream": stream, "messages": [{"role": "user", "content": "hi"}]})
}

/// A minimal messages body.
fn message(stream: bool) -> Value {
    json!({
        "model": "m",
        "max_tokens": 16,
        "stream": stream,
        "messages": [{"role": "user", "content": "hi"}],
    })
}

/// The path of chat completions.
const CHAT: &str = "/v1/chat/completions";

/// The path of messages.
const MESSAGES: &str = "/v1/messages";

#[test]
fn healthz_and_metrics_answer() {
    let server = TestServer::start();
    let mut client = server.client();
    client.get("/healthz");
    let health = client.read_response();
    assert_eq!(health.head.status, 200);
    assert_eq!(health.json()["status"], "ok");
    client.get("/metrics");
    let metrics = client.read_response();
    assert_eq!(metrics.head.status, 200);
    assert_eq!(
        metrics.head.header("content-type"),
        Some("text/plain; version=0.0.4; charset=utf-8")
    );
    assert!(
        metrics
            .text()
            .contains("# TYPE gravel_requests_total counter")
    );
}

/// Reads the history of the metrics after `since`, as JSON.
fn history((client, since): (&mut Client, &str)) -> Value {
    client.get(&format!("/metrics/history{since}"));
    let response = client.read_response();
    assert_eq!(response.head.status, 200);
    assert_eq!(
        response.head.header("content-type"),
        Some("application/json")
    );
    response.json()
}

#[test]
fn the_metrics_history_has_samples_that_the_server_took_on_its_own() {
    let server = TestServer::start();
    server.metrics.pipeline.decode_tokens.add(5);
    let mut client = server.client();
    // The first sample is taken as the server starts, and one more every second.
    let start = Instant::now();
    let found = loop {
        let found = history((&mut client, ""));
        if found["samples"].as_array().unwrap().len() >= 2 {
            break found;
        }

        assert!(start.elapsed() < Duration::from_secs(5), "{found}");
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(found["start"].as_f64().unwrap() > 1.7e9);
    assert_eq!(found["step"], 1);
    let series: Vec<&str> = found["series"]
        .as_array()
        .unwrap()
        .iter()
        .map(|key| key.as_str().unwrap())
        .collect();
    let decode = series
        .iter()
        .position(|key| *key == "gravel_decode_tokens_total")
        .unwrap();
    assert!(series.contains(&"gravel_requests_in_flight"));
    assert!(
        !series
            .iter()
            .any(|key| key.starts_with("gravel_requests_total"))
    );
    assert!(
        found["counters"]
            .as_array()
            .unwrap()
            .contains(&json!("gravel_decode_tokens_total"))
    );
    let samples = found["samples"].as_array().unwrap();
    let times: Vec<f64> = samples.iter().map(|row| row[0].as_f64().unwrap()).collect();
    assert!(
        times.windows(2).all(|pair| pair[1] - pair[0] > 0.5),
        "{times:?}"
    );
    assert!(times.last().unwrap() <= &found["now"].as_f64().unwrap());
    assert!(samples.iter().all(|row| row[decode + 1] == 5));

    // Without a time, also the sample taken at the start.
    assert!(times[0] < 0.5, "{times:?}");

    // Only what came after a time, and the same process.
    let since = times[0] + 0.5;
    let later = history((&mut client, &format!("?since={since}")));
    assert_eq!(later["start"], found["start"]);
    let later_times: Vec<f64> = later["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row[0].as_f64().unwrap())
        .collect();
    assert_ne!(later_times.len(), 0);
    assert!(later_times.iter().all(|at| *at > since), "{later_times:?}");
}

#[test]
fn the_metrics_history_refuses_a_time_that_is_not_one() {
    let server = TestServer::start();
    let mut client = server.client();
    for query in ["?since=x", "?since=-3", "?since=inf"] {
        client.get(&format!("/metrics/history{query}"));
        let response = client.read_response();
        assert_eq!(response.head.status, 400, "{query}");
        assert!(
            response.json()["error"]["message"]
                .as_str()
                .unwrap()
                .contains("since")
        );
    }
}

#[test]
fn head_has_the_length_but_no_body() {
    let server = TestServer::start();
    let mut client = server.client();
    client.send(b"HEAD /healthz HTTP/1.1\r\nHost: x\r\n\r\n");
    let head = client.read_head();
    assert_eq!(head.status, 200);
    assert_ne!(head.header("content-length"), Some("0"));
    client.get("/healthz");
    assert_eq!(client.read_response().head.status, 200);
}

#[test]
fn responses_have_a_date_and_a_request_id() {
    let server = TestServer::start();
    let mut client = server.client();
    let response = client.exchange((CHAT, &chat(false), ""));
    assert!(response.head.header("date").unwrap().ends_with(" GMT"));
    assert!(response.head.header("request-id").is_some());
    assert_eq!(response.head.header("connection"), Some("keep-alive"));
}

#[test]
fn a_connection_serves_many_requests() {
    let server = TestServer::start();
    let mut client = server.client();
    for _ in 0..3 {
        assert_eq!(client.exchange((CHAT, &chat(false), "")).head.status, 200);
        assert_eq!(client.exchange((CHAT, &chat(true), "")).head.status, 200);
        assert_eq!(
            client.exchange((MESSAGES, &message(true), "")).head.status,
            200
        );
    }
}

#[test]
fn pipelined_requests_are_answered_in_order() {
    let server = TestServer::start();
    let mut client = server.client();
    client.send(
        b"GET /healthz HTTP/1.1\r\nHost: x\r\n\r\nGET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n",
    );
    assert_eq!(client.read_response().json()["status"], "ok");
    assert_eq!(client.read_response().json()["object"], "list");
}

#[test]
fn connection_close_is_honoured() {
    let server = TestServer::start();
    let mut client = server.client();
    client.send(b"GET /healthz HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
    let response = client.read_response();
    assert_eq!(response.head.header("connection"), Some("close"));
    assert!(client.is_closed());
}

#[test]
fn http_1_0_closes_and_streams_without_chunks() {
    let server = TestServer::start();
    let mut client = server.client();
    let body = chat(true).to_string();
    client.send(
        format!(
            "POST {CHAT} HTTP/1.0\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .as_bytes(),
    );
    let response = client.read_response();
    assert_eq!(response.head.status, 200);
    assert_eq!(response.head.header("transfer-encoding"), None);
    assert_eq!(response.head.header("connection"), Some("close"));
    assert!(response.text().ends_with("data: [DONE]\n\n"));
}

#[test]
fn a_chunked_request_body_is_decoded() {
    let server = TestServer::start();
    let mut client = server.client();
    let body = chat(false).to_string();
    let (first, second) = body.split_at(10);
    client.send(format!("POST {CHAT} HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n").as_bytes());
    client.send(format!("{:x};ext=1\r\n{first}\r\n", first.len()).as_bytes());
    std::thread::sleep(Duration::from_millis(20));
    client.send(format!("{:X}\r\n{second}\r\n0\r\nTrailer: x\r\n\r\n", second.len()).as_bytes());
    let response = client.read_response();
    assert_eq!(response.head.status, 200, "{}", response.text());
    client.get("/healthz");
    assert_eq!(client.read_response().head.status, 200);
}

#[test]
fn a_body_split_across_writes_is_read_whole() {
    let server = TestServer::start();
    let mut client = server.client();
    let body = chat(false).to_string();
    let (first, second) = body.split_at(5);
    client.send(
        format!(
            "POST {CHAT} HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .as_bytes(),
    );
    client.send(first.as_bytes());
    std::thread::sleep(Duration::from_millis(20));
    client.send(second.as_bytes());
    assert_eq!(client.read_response().head.status, 200);
}

#[test]
fn expect_continue_gets_an_interim_response() {
    let server = TestServer::start();
    let mut client = server.client();
    let body = chat(false).to_string();
    client.send(
        format!(
            "POST {CHAT} HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .as_bytes(),
    );
    let mut interim = [0; 25];
    std::io::Read::read_exact(&mut client_reader(&mut client), &mut interim).unwrap();
    assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");
    client.send(body.as_bytes());
    assert_eq!(client.read_response().head.status, 200);
}

/// A reader over a client's next bytes.
fn client_reader(client: &mut Client) -> impl std::io::Read + '_ {
    ClientBytes(client)
}

/// Reads through a client by parsing nothing.
struct ClientBytes<'a>(&'a mut Client);

impl std::io::Read for ClientBytes<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        self.0.read_raw(out)
    }
}

#[test]
fn an_oversized_content_length_is_refused_in_the_shape_of_the_api() {
    let server = TestServer::with(ServerConfig {
        max_body_bytes: 1024,
        ..ServerConfig::default()
    });
    let mut client = server.client();
    client.send(format!("POST {CHAT} HTTP/1.1\r\nContent-Length: 2000\r\n\r\n").as_bytes());
    let response = client.read_response();
    assert_eq!(response.head.status, 413);
    assert_eq!(response.head.header("connection"), Some("close"));
    assert_eq!(response.json()["error"]["type"], "invalid_request_error");
    server.expect_count(((Api::OpenAiChat, Outcome::TooLarge), 1));

    let mut client = server.client();
    client.send(format!("POST {MESSAGES} HTTP/1.1\r\nContent-Length: 2000\r\n\r\n").as_bytes());
    let response = client.read_response();
    assert_eq!(response.head.status, 413);
    assert_eq!(response.json()["error"]["type"], "request_too_large");
}

#[test]
fn an_oversized_body_that_is_being_sent_still_gets_its_answer() {
    let server = TestServer::with(ServerConfig {
        max_body_bytes: 1024,
        ..ServerConfig::default()
    });
    let mut client = server.client();
    let padding = "x".repeat(200_000);
    let head = format!(
        "POST {CHAT} HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
        padding.len()
    );
    client.send(format!("{head}{padding}").as_bytes());
    assert_eq!(client.read_response().head.status, 413);
}

#[test]
fn an_oversized_chunked_body_is_refused() {
    let server = TestServer::with(ServerConfig {
        max_body_bytes: 10,
        ..ServerConfig::default()
    });
    let mut client = server.client();
    client.send(format!("POST {CHAT} HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n").as_bytes());
    client.send(b"6\r\naaaaaa\r\n6\r\nbbbbbb\r\n");
    assert_eq!(client.read_response().head.status, 413);
}

#[test]
fn an_oversized_head_is_refused() {
    let server = TestServer::with(ServerConfig {
        max_head_bytes: 256,
        ..ServerConfig::default()
    });
    let mut client = server.client();
    let padding = "a".repeat(1024);
    client.send(format!("GET /healthz HTTP/1.1\r\nX-Pad: {padding}").as_bytes());
    let response = client.read_response();
    assert_eq!(response.head.status, 431);
    server.expect_count(((Api::Other, Outcome::TooLarge), 1));
}

#[test]
fn an_oversized_head_that_arrives_whole_is_refused() {
    let server = TestServer::with(ServerConfig {
        max_head_bytes: 256,
        ..ServerConfig::default()
    });
    let mut client = server.client();
    let padding = "a".repeat(1024);
    client.send(format!("GET /healthz HTTP/1.1\r\nX-Pad: {padding}\r\n\r\n").as_bytes());
    assert_eq!(client.read_response().head.status, 431);
}

#[test]
fn malformed_requests_get_400_and_lose_the_connection() {
    let server = TestServer::start();
    for raw in [
        &b"\x01\x02\x03 garbage\r\n\r\n"[..],
        b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: abc\r\n\r\n",
        b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n",
        b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n",
        b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",
        b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1\r\nabc\r\n",
    ] {
        let mut client = server.client();
        client.send(raw);
        let response = client.read_response();
        assert_eq!(response.head.status, 400, "{}", String::from_utf8_lossy(raw));
        assert!(client.is_closed(), "{}", String::from_utf8_lossy(raw));
    }
}

#[test]
fn an_unknown_transfer_coding_is_501() {
    let server = TestServer::start();
    let mut client = server.client();
    client.send(format!("POST {CHAT} HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n").as_bytes());
    assert_eq!(client.read_response().head.status, 501);
}

#[test]
fn a_slow_request_times_out_with_408() {
    let server = TestServer::with(ServerConfig {
        request_timeout: Duration::from_millis(50),
        poll_interval: Duration::from_millis(5),
        ..ServerConfig::default()
    });
    let mut client = server.client();
    client.send(b"GET /healthz HTTP/1.1\r\nHost:");
    assert_eq!(client.read_response().head.status, 408);
}

#[test]
fn an_idle_connection_is_closed_quietly() {
    let server = TestServer::with(ServerConfig {
        idle_timeout: Duration::from_millis(30),
        poll_interval: Duration::from_millis(5),
        ..ServerConfig::default()
    });
    assert!(server.client().is_closed());
}

#[test]
fn wrong_methods_and_paths_have_their_statuses() {
    let server = TestServer::start();
    let mut client = server.client();
    client.get(CHAT);
    let response = client.read_response();
    assert_eq!(response.head.status, 405);
    assert_eq!(response.head.header("allow"), Some("POST"));
    client.get("/v1/nope");
    let response = client.read_response();
    assert_eq!(response.head.status, 404);
    assert_eq!(response.json()["error"]["type"], "invalid_request_error");
    client.get("/v1/messages/nope");
    let response = client.read_response();
    assert_eq!(response.head.status, 404);
    assert_eq!(response.json()["error"]["type"], "not_found_error");
    server.expect_count(((Api::Other, Outcome::Invalid), 3));
}

/// A server that requires a key.
fn with_key() -> TestServer {
    TestServer::with(ServerConfig {
        api_key: Some(ApiKey::new("s3cret")),
        ..ServerConfig::default()
    })
}

#[test]
fn a_missing_or_wrong_key_gets_401_in_the_shape_of_the_api() {
    let server = with_key();
    for headers in [
        "",
        "Authorization: Bearer nope\r\n",
        "x-api-key: nope\r\n",
        "Authorization: s3cret\r\n",
    ] {
        let response = server.client().exchange((CHAT, &chat(false), headers));
        assert_eq!(response.head.status, 401, "{headers}");
        assert_eq!(response.json()["error"]["code"], "invalid_api_key");
        assert!(!response.text().contains("s3cret"));
        let response = server
            .client()
            .exchange((MESSAGES, &message(false), headers));
        assert_eq!(response.head.status, 401);
        assert_eq!(response.json()["error"]["type"], "authentication_error");
    }

    server.expect_count(((Api::OpenAiChat, Outcome::Unauthorized), 4));
    server.expect_count(((Api::AnthropicMessages, Outcome::Unauthorized), 4));
    assert!(server.mock.last_chat().is_none());
}

#[test]
fn a_refused_get_keeps_the_connection_but_a_refused_post_does_not() {
    let server = with_key();
    let mut client = server.client();
    client.get("/v1/models");
    assert_eq!(client.read_response().head.status, 401);
    client.get("/healthz");
    assert_eq!(client.read_response().head.status, 200);
    let response = client.exchange((CHAT, &chat(false), ""));
    assert_eq!(response.head.header("connection"), Some("close"));
    assert!(client.is_closed());
}

#[test]
fn the_right_key_works_with_either_header() {
    let server = with_key();
    for headers in [
        "Authorization: Bearer s3cret\r\n",
        "authorization: bearer s3cret\r\n",
        "X-Api-Key: s3cret\r\n",
    ] {
        let mut client = server.client();
        assert_eq!(
            client.exchange((CHAT, &chat(false), headers)).head.status,
            200,
            "{headers}"
        );
    }
}

#[test]
fn health_metrics_and_their_history_stay_public_with_a_key() {
    let server = with_key();
    let mut client = server.client();
    client.get("/healthz");
    assert_eq!(client.read_response().head.status, 200);
    client.get("/metrics");
    assert_eq!(client.read_response().head.status, 200);
    client.get("/metrics/history");
    assert_eq!(client.read_response().head.status, 200);
}

#[test]
fn over_the_connection_limit_gets_503() {
    let server = TestServer::with(ServerConfig {
        max_connections: 1,
        ..ServerConfig::default()
    });
    let mut first = server.client();
    first.get("/healthz");
    assert_eq!(first.read_response().head.status, 200);
    let mut second = server.client();
    let refused = second.read_response();
    assert_eq!(refused.head.status, 503);
    assert_eq!(refused.json()["error"]["type"], "server_error");
    server.expect_count(((Api::Other, Outcome::Overloaded), 1));
    drop(first);
    wait_for("the slot to free up", || {
        let mut client = server.client();
        client.get("/healthz");
        client.read_response().head.status == 200
    });
}

/// Runs one disconnect case: asserts the backend was cancelled soon, with no write to detect it.
fn assert_cancelled_on_disconnect(request: (&str, &Value), api: Api) {
    let server = TestServer::start();
    let mut steps = vec![MockStep::Emit(BackendEvent::TextDelta("x".to_owned()))];
    steps.push(MockStep::WaitCancel);
    server.mock.push_script(steps);
    let mut client = server.client();
    client.post((request.0, request.1, ""));
    wait_for("the backend to start", || server.mock.last_chat().is_some());
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(server.mock.cancellations(), 0);
    let dropped = Instant::now();
    drop(client);
    wait_for("the cancellation", || server.mock.cancellations() == 1);
    assert!(
        dropped.elapsed() < Duration::from_secs(1),
        "{:?}",
        dropped.elapsed()
    );
    wait_for("the metric", || {
        server.count((api, Outcome::Cancelled)) == 1
    });
    assert_eq!(server.metrics.requests.in_flight.get(), 0);
}

#[test]
fn a_disconnect_cancels_an_openai_stream() {
    assert_cancelled_on_disconnect((CHAT, &chat(true)), Api::OpenAiChat);
}

#[test]
fn a_disconnect_cancels_an_openai_collection() {
    assert_cancelled_on_disconnect((CHAT, &chat(false)), Api::OpenAiChat);
}

#[test]
fn a_disconnect_cancels_an_anthropic_stream() {
    assert_cancelled_on_disconnect((MESSAGES, &message(true)), Api::AnthropicMessages);
}

#[test]
fn a_disconnect_cancels_an_anthropic_collection() {
    assert_cancelled_on_disconnect((MESSAGES, &message(false)), Api::AnthropicMessages);
}

#[test]
fn shutdown_cancels_what_is_generating() {
    let mut server = TestServer::start();
    server.mock.push_script(vec![MockStep::WaitCancel]);
    let mut client = server.client();
    client.post((CHAT, &chat(true), ""));
    wait_for("the backend to start", || server.mock.last_chat().is_some());
    let start = Instant::now();
    server.handle.shutdown();
    assert_eq!(server.mock.cancellations(), 1);
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "{:?}",
        start.elapsed()
    );
}

#[test]
fn every_event_is_flushed_before_the_next_one_exists() {
    let server = TestServer::start();
    let (gate_a, wait_a) = mpsc::channel();
    let (gate_b, wait_b) = mpsc::channel();
    server.mock.push_script(vec![
        MockStep::Emit(BackendEvent::TextDelta("one".to_owned())),
        MockStep::WaitGate(wait_a),
        MockStep::Emit(BackendEvent::TextDelta("two".to_owned())),
        MockStep::WaitGate(wait_b),
        MockStep::Emit(BackendEvent::Finish(FinishReason::Stop)),
    ]);
    let mut client = server.client();
    client.post((CHAT, &chat(true), ""));
    let head = client.read_head();
    assert_eq!(head.status, 200);
    assert_eq!(head.header("content-type"), Some("text/event-stream"));
    assert_eq!(head.header("transfer-encoding"), Some("chunked"));
    assert_eq!(head.header("cache-control"), Some("no-cache"));
    let role = String::from_utf8(client.read_chunk().unwrap()).unwrap();
    assert!(role.contains(r#""role":"assistant""#), "{role}");
    let first = String::from_utf8(client.read_chunk().unwrap()).unwrap();
    assert!(first.contains("one"), "{first}");
    gate_a.send(()).unwrap();
    let second = String::from_utf8(client.read_chunk().unwrap()).unwrap();
    assert!(second.contains("two"), "{second}");
    gate_b.send(()).unwrap();
    let finish = String::from_utf8(client.read_chunk().unwrap()).unwrap();
    assert!(finish.contains(r#""finish_reason":"stop""#), "{finish}");
    assert_eq!(client.read_chunk().unwrap(), b"data: [DONE]\n\n");
    assert_eq!(client.read_chunk(), None);
}

/// A server with fast keep-alive frames.
fn fast_keepalive() -> TestServer {
    TestServer::with(ServerConfig {
        keepalive_interval: Duration::from_millis(10),
        poll_interval: Duration::from_millis(2),
        ..ServerConfig::default()
    })
}

#[test]
fn a_silent_openai_stream_gets_comments() {
    let server = fast_keepalive();
    let (gate, wait) = mpsc::channel();
    server.mock.push_script(vec![
        MockStep::WaitGate(wait),
        MockStep::Emit(BackendEvent::Finish(FinishReason::Stop)),
    ]);
    let mut client = server.client();
    client.post((CHAT, &chat(true), ""));
    client.read_head();
    client.read_chunk().unwrap();
    assert_eq!(client.read_chunk().unwrap(), b": keep-alive\n\n");
    gate.send(()).unwrap();
    let mut rest = Vec::new();
    while let Some(chunk) = client.read_chunk() {
        rest.extend(chunk);
    }
    let rest = String::from_utf8(rest).unwrap();
    assert_eq!(parse_sse(&rest).last().unwrap().data, "[DONE]");
}

#[test]
fn a_silent_anthropic_stream_pings_only_after_message_start() {
    let server = fast_keepalive();
    let (gate_a, wait_a) = mpsc::channel();
    let (gate_b, wait_b) = mpsc::channel();
    server.mock.push_script(vec![
        MockStep::WaitGate(wait_a),
        MockStep::Emit(BackendEvent::Usage(Usage::default())),
        MockStep::WaitGate(wait_b),
        MockStep::Emit(BackendEvent::Finish(FinishReason::Stop)),
    ]);
    let mut client = server.client();
    client.post((MESSAGES, &message(true), ""));
    client.read_head();
    std::thread::sleep(Duration::from_millis(50));
    gate_a.send(()).unwrap();
    let first = String::from_utf8(client.read_chunk().unwrap()).unwrap();
    assert!(first.starts_with("event: message_start\n"), "{first}");
    let later = String::from_utf8(client.read_chunk().unwrap()).unwrap();
    assert_eq!(later, "event: ping\ndata: {\"type\":\"ping\"}\n\n");
    gate_b.send(()).unwrap();
}

#[test]
fn requests_count_by_api_and_outcome_with_tokens_and_latency() {
    let server = TestServer::start();
    let mut client = server.client();
    assert_eq!(client.exchange((CHAT, &chat(false), "")).head.status, 200);
    assert_eq!(client.exchange((CHAT, &chat(true), "")).head.status, 200);
    let bad = json!({"model": "m", "messages": []});
    assert_eq!(client.exchange((CHAT, &bad, "")).head.status, 400);
    assert_eq!(
        client.exchange((MESSAGES, &message(false), "")).head.status,
        200
    );
    client.get("/v1/models");
    client.read_response();
    server.expect_count(((Api::OpenAiChat, Outcome::Ok), 2));
    server.expect_count(((Api::OpenAiChat, Outcome::Invalid), 1));
    server.expect_count(((Api::AnthropicMessages, Outcome::Ok), 1));
    server.expect_count(((Api::OpenAiModels, Outcome::Ok), 1));
    let tokens = &server.metrics.requests.tokens;
    assert_eq!(tokens.get((Api::OpenAiChat, TokenKind::Prompt)).get(), 4);
    assert!(tokens.get((Api::OpenAiChat, TokenKind::Completion)).get() > 0);
    // Only the stream: a whole response has no first output to time.
    assert_eq!(server.metrics.requests.ttft.snapshot().count(), 1);
    assert!(server.metrics.requests.inter_token.snapshot().count() > 0);
    assert_eq!(server.metrics.requests.duration.snapshot().count(), 5);
    assert_eq!(server.metrics.requests.in_flight.get(), 0);
    client.get("/metrics");
    let text = client.read_response().text();
    assert!(
        text.contains(r#"gravel_requests_total{api="openai_chat",outcome="ok"} 2"#),
        "{text}"
    );
}

#[test]
fn a_stream_without_a_finish_reason_ends_with_an_error() {
    let server = TestServer::start();
    server
        .mock
        .push_script(vec![MockStep::Emit(BackendEvent::TextDelta(
            "x".to_owned(),
        ))]);
    let mut client = server.client();
    let response = client.exchange((CHAT, &chat(true), ""));
    let frames = parse_sse(&response.text());
    let failure = frames.last().unwrap();
    assert_eq!(failure.json()["error"]["type"], "server_error");
    server.expect_count(((Api::OpenAiChat, Outcome::Error), 1));
    client.get("/healthz");
    assert_eq!(client.read_response().head.status, 200);
}

#[test]
fn a_collection_without_a_finish_reason_is_a_500() {
    let server = TestServer::start();
    server.mock.push_script(vec![]);
    let response = server.client().exchange((CHAT, &chat(false), ""));
    assert_eq!(response.head.status, 500);
}
