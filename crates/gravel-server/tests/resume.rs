//! Streams that outlive their connection: coming back, catching up, stopping and expiring.

#![allow(clippy::unwrap_used, reason = "a test should panic on failure")]

mod common;

use std::sync::mpsc::{Sender, channel};
use std::time::Duration;

use common::{Client, Sse, TestServer, parse_sse, wait_for};
use gravel_metrics::{Api, Outcome};
use gravel_server::mock::MockStep;
use gravel_server::{ApiKey, BackendEvent, FinishReason, ServerConfig, Usage};
use serde_json::{Value, json};

/// The path of `OpenAI` chats.
const CHAT: &str = "/v1/chat/completions";
/// The path of Anthropic messages.
const MESSAGES: &str = "/v1/messages";
/// Asks for a resumable stream.
const RESUMABLE: &str = "x-gravel-resumable: true\r\n";

/// A request either API takes.
fn body(stream: bool) -> Value {
    json!({
        "model": "m",
        "stream": stream,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    })
}

/// Queues an answer of `one`, then a wait for the returned sender, then `two` and the end.
fn gated_answer(server: &TestServer) -> Sender<()> {
    let (gate, wait) = channel();
    let text = |text: &str| MockStep::Emit(BackendEvent::TextDelta(text.to_owned()));
    server.mock.push_script(vec![
        MockStep::Emit(BackendEvent::Usage(Usage::default())),
        text("one "),
        MockStep::WaitGate(wait),
        text("two"),
        MockStep::Emit(BackendEvent::Finish(FinishReason::Stop)),
    ]);
    gate
}

/// Starts a resumable stream and reads until the text `one`. Returns the stream's id and what was read.
fn start((server, path): (&TestServer, &str)) -> (Client, String, String) {
    let mut client = server.client();
    client.post((path, &body(true), RESUMABLE));
    let head = client.read_head();
    assert_eq!(head.status, 200);
    let id = head.header("x-gravel-stream").unwrap().to_owned();
    let mut text = String::new();
    while !text.contains("one ") {
        text.push_str(&String::from_utf8(client.read_chunk().unwrap()).unwrap());
    }

    (client, id, text)
}

/// Asks for a stream on a new connection.
fn come_back((server, id, headers): (&TestServer, &str, &str)) -> Client {
    let mut client = server.client();
    client.send(format!("GET /v1/streams/{id} HTTP/1.1\r\nHost: x\r\n{headers}\r\n").as_bytes());
    client
}

/// The numbers of events.
fn numbers(events: &[Sse]) -> Vec<usize> {
    events.iter().map(|event| event.id.unwrap()).collect()
}

#[test]
fn a_client_that_comes_back_gets_exactly_what_it_missed() {
    for path in [CHAT, MESSAGES] {
        let server = TestServer::start();
        let gate = gated_answer(&server);
        let (client, id, text) = start((&server, path));
        let before = parse_sse(&text);
        let last = before.last().unwrap().id.unwrap();
        drop(client);
        std::thread::sleep(Duration::from_millis(150));
        assert_eq!(server.mock.cancellations(), 0, "{path}");

        // It generates on while nobody listens.
        gate.send(()).unwrap();
        wait_for("the end of the generation", || {
            server.metrics.requests.in_flight.get() == 0
        });
        let after = come_back((&server, &id, &format!("Last-Event-ID: {last}\r\n")))
            .read_response()
            .text();
        assert!(after.contains("two") && !after.contains("one "), "{after}");
        let joined = [before, parse_sse(&after)].concat();
        assert_eq!(numbers(&joined), (1..=joined.len()).collect::<Vec<_>>());

        // Without the header it is the whole stream, as often as asked.
        for _ in 0..2 {
            let whole = come_back((&server, &id, "")).read_response().text();
            assert_eq!(parse_sse(&whole), joined, "{path}");
        }
    }
}

#[test]
fn a_client_that_comes_back_early_follows_the_stream_live() {
    let server = TestServer::start();
    let gate = gated_answer(&server);
    let (client, id, _) = start((&server, CHAT));
    drop(client);
    let mut client = come_back((&server, &id, ""));
    assert_eq!(client.read_head().status, 200);
    let caught_up = String::from_utf8(client.read_chunk().unwrap()).unwrap();
    assert!(caught_up.contains("one "), "{caught_up}");
    gate.send(()).unwrap();
    let mut rest = String::new();
    while let Some(chunk) = client.read_chunk() {
        rest.push_str(&String::from_utf8(chunk).unwrap());
    }

    assert!(
        rest.contains("two") && rest.ends_with("data: [DONE]\n\n"),
        "{rest}"
    );
    server.expect_count(((Api::OpenAiChat, Outcome::Ok), 1));
}

#[test]
fn deleting_a_stream_stops_its_generation() {
    let server = TestServer::start();
    let _gate = gated_answer(&server);
    let (_client, id, _) = start((&server, CHAT));
    let mut client = server.client();
    client.send(format!("DELETE /v1/streams/{id} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes());
    assert_eq!(client.read_response().head.status, 200);
    wait_for("the cancellation", || server.mock.cancellations() == 1);
    let status = come_back((&server, &id, "")).read_response().head.status;
    assert_eq!(status, 404);
}

#[test]
fn a_stream_nobody_comes_back_for_is_cancelled_and_forgotten() {
    let server = TestServer::with(ServerConfig {
        resume_window: Duration::from_millis(200),
        ..ServerConfig::default()
    });
    let _gate = gated_answer(&server);
    let (client, id, _) = start((&server, CHAT));
    std::thread::sleep(Duration::from_millis(400));
    assert_eq!(server.mock.cancellations(), 0, "the client is still there");
    drop(client);
    wait_for("the cancellation", || server.mock.cancellations() == 1);
    server.expect_count(((Api::OpenAiChat, Outcome::Cancelled), 1));
    let status = come_back((&server, &id, "")).read_response().head.status;
    assert_eq!(status, 404);
}

#[test]
fn shutdown_ends_a_stream_without_a_client() {
    let mut server = TestServer::start();
    let _gate = gated_answer(&server);
    let (client, _, _) = start((&server, CHAT));
    drop(client);
    std::thread::sleep(Duration::from_millis(100));
    server.handle.shutdown();
    assert_eq!(server.mock.cancellations(), 1);
}

#[test]
fn refuses_what_makes_no_sense() {
    let server = TestServer::start();
    let mut client = server.client();
    let whole = client.exchange((CHAT, &body(false), RESUMABLE));
    assert_eq!(whole.head.status, 400);
    let odd = client.exchange((CHAT, &body(true), "x-gravel-resumable: maybe\r\n"));
    assert_eq!(odd.head.status, 400);

    let plain = client.exchange((CHAT, &body(true), ""));
    assert_eq!(plain.head.header("x-gravel-stream"), None);
    assert!(!plain.text().contains("id: 1\n"));

    let answer = client.exchange((CHAT, &body(true), RESUMABLE));
    let id = answer.head.header("x-gravel-stream").unwrap();
    for last in ["x", "-1", "9999"] {
        let header = format!("Last-Event-ID: {last}\r\n");
        let refused = come_back((&server, id, &header)).read_response();
        assert_eq!(refused.head.status, 400, "{last}");
    }
}

#[test]
fn needs_the_api_key_like_any_other_request() {
    let server = TestServer::with(ServerConfig {
        api_key: Some(ApiKey::new("k")),
        ..ServerConfig::default()
    });
    let status = come_back((&server, "a", "")).read_response().head.status;
    assert_eq!(status, 401);
    let with_key = come_back((&server, "a", "x-api-key: k\r\n")).read_response();
    assert_eq!(with_key.head.status, 404);
}
