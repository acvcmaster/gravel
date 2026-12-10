//! Tests of the client against the real server over the mock backend, on loopback.

use std::io::{Read as _, Write as _};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gravel_metrics::Registry;
use gravel_server::mock::{MOCK_MODEL, MockBackend, MockStep};
use gravel_server::{
    ApiKey, ContentPart, FinishReason, ImageSource, Message, ReasoningEffort, ResponseFormat, Role,
    Sampling, Server, ServerConfig, ServerHandle, ServerParts, ToolChoice, ToolDefinition, Usage,
};

use super::*;

/// The token counts that the scripts report.
const USAGE: Usage = Usage {
    prompt_tokens: 11,
    cached_prompt_tokens: 4,
    completion_tokens: 9,
    reasoning_tokens: 3,
};

/// Starts a server over a mock.
fn serve(key: Option<&str>) -> (ServerHandle, MockBackend) {
    let mock = MockBackend::new();
    let server = Server::bind(ServerParts {
        config: ServerConfig {
            addr: "127.0.0.1:0".parse().unwrap(),
            api_key: key.map(ApiKey::new),
            ..ServerConfig::default()
        },
        backend: Arc::new(mock.clone()),
        metrics: Arc::new(Registry::new()),
    })
    .unwrap();
    (server.spawn().unwrap(), mock)
}

/// The endpoint of a local server.
fn endpoint(addr: SocketAddr) -> Endpoint {
    Endpoint::parse(&format!("http://{addr}")).unwrap()
}

/// Connects to a server without a key.
fn connect(addr: SocketAddr) -> RemoteBackend {
    RemoteBackend::connect((endpoint(addr), None)).unwrap()
}

/// A client for a server that is not asked for its model first.
fn unchecked(addr: SocketAddr) -> RemoteBackend {
    RemoteBackend {
        endpoint: endpoint(addr),
        key: None,
        info: wire::model_info(br#"{"data": [{"id": "m"}]}"#).unwrap(),
        link: Link::default(),
    }
}

/// A streaming chat request with one user message.
fn ask(text: &str) -> ChatRequest {
    ChatRequest {
        messages: vec![Message::new(
            Role::User,
            vec![ContentPart::Text(text.to_owned())],
        )],
        tools: Vec::new(),
        tool_choice: ToolChoice::Auto,
        parallel_tool_calls: true,
        sampling: Sampling::default(),
        stop: Vec::new(),
        max_tokens: None,
        reasoning: None,
        reasoning_budget_tokens: None,
        response_format: ResponseFormat::Text,
        stream: true,
        cancel: CancelToken::new(),
    }
}

/// A text event.
fn text(text: &str) -> BackendEvent {
    BackendEvent::TextDelta(text.to_owned())
}

/// A script with reasoning, wide characters, escapes and line ends.
fn rich_script() -> Vec<BackendEvent> {
    vec![
        BackendEvent::ReasoningDelta("hm, 東".to_owned()),
        text("né 😀"),
        text("\u{1b}[31m\r\n\"data: x\"\n\n"),
        BackendEvent::Usage(USAGE),
        BackendEvent::Finish(FinishReason::Length),
    ]
}

/// Queues events on a mock.
fn script(mock: &MockBackend, events: Vec<BackendEvent>) {
    mock.push_script(events.into_iter().map(MockStep::Emit).collect());
}

/// Waits for a condition.
fn wait_for(condition: impl Fn() -> bool) {
    let start = Instant::now();
    while !condition() {
        assert!(start.elapsed() < Duration::from_secs(5), "timed out");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Reads one request from a socket, as far as its head and a small body.
fn read_request(stream: &mut TcpStream) {
    let mut seen = Vec::new();
    let mut block = [0; 4096];
    loop {
        let read = stream.read(&mut block).unwrap();
        seen.extend_from_slice(&block[..read]);
        let text = String::from_utf8_lossy(&seen);
        let Some((head, body)) = text.split_once("\r\n\r\n") else {
            continue;
        };
        let length = head
            .lines()
            .find_map(|line| line.strip_prefix("Content-Length: "))
            .map_or(0, |value| value.parse().unwrap());
        if body.len() >= length {
            return;
        }
    }
}

/// Serves canned responses, one per connection, each in the given pieces.
fn replay(responses: Vec<Vec<Vec<u8>>>) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for pieces in responses {
            let (mut stream, _) = listener.accept().unwrap();
            stream.set_nodelay(true).unwrap();
            read_request(&mut stream);
            for piece in pieces {
                stream.write_all(&piece).unwrap();
                std::thread::sleep(Duration::from_micros(300));
            }
            let _ = stream.shutdown(Shutdown::Write);
        }
    });
    addr
}

/// Serves one event stream with the given body, which ends with the connection.
fn replay_body(body: &str) -> SocketAddr {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
    replay(vec![vec![format!("{head}{body}").into_bytes()]])
}

mod connect {
    use super::*;

    #[test]
    fn learns_the_model() {
        let (server, _) = serve(None);
        assert_eq!(connect(server.addr()).model_info().id, MOCK_MODEL);
    }

    #[test]
    fn sends_the_key_and_explains_a_wrong_one() {
        let (server, _) = serve(Some("right"));
        let with = |key: Option<&str>| {
            let key = key.map(|key| Key::new(key.to_owned()).unwrap());
            RemoteBackend::connect((endpoint(server.addr()), key))
        };
        assert!(with(Some("right")).is_ok());
        for (key, hint) in [
            (None, "set GRAVEL_API_KEY"),
            (Some("wrong"), "check GRAVEL"),
        ] {
            let message = with(key).unwrap_err().to_string();
            assert!(
                message.contains("401") && message.contains(hint),
                "{message}"
            );
            assert!(!message.contains("wrong"), "{message}");
        }
    }

    #[test]
    fn reports_a_server_that_is_not_there() {
        let addr = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        let error = RemoteBackend::connect((endpoint(addr), None)).unwrap_err();
        assert!(matches!(error, RemoteError::Connection(_)), "{error:?}");
    }
}

mod chat {
    use super::*;

    #[test]
    fn yields_the_events_in_contract_order() {
        let (server, mock) = serve(None);
        let backend = connect(server.addr());
        script(&mock, rich_script());
        let events: Vec<_> = backend.chat(ask("hi")).unwrap().collect();
        assert_eq!(events, rich_script());
    }

    #[test]
    fn gives_the_same_events_split_at_every_byte() {
        let (server, mock) = serve(None);
        script(&mock, rich_script());
        // The real server's bytes, recorded.
        let mut stream = TcpStream::connect(server.addr()).unwrap();
        let body = wire::chat_body(&ask("hi"), "m").unwrap();
        let length = body.len();
        write!(
            stream,
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        stream.write_all(&body).unwrap();
        let mut bytes = Vec::new();
        stream.read_to_end(&mut bytes).unwrap();

        let split = |at: usize| vec![bytes[..at].to_vec(), bytes[at..].to_vec()];
        let mut responses: Vec<_> = (1..bytes.len()).map(split).collect();
        responses.push(bytes.iter().map(|byte| vec![*byte]).collect());
        let count = responses.len();
        let backend = unchecked(replay(responses));
        for at in 0..count {
            let events: Vec<_> = backend.chat(ask("hi")).unwrap().collect();
            assert_eq!(events, rich_script(), "response {at}");
        }
    }

    #[test]
    fn carries_every_parameter() {
        let (server, mock) = serve(None);
        let image = |source| ContentPart::Image(source);
        let mut request = ask("look");
        request.messages[0].content.splice(
            0..0,
            [
                image(ImageSource::Url("https://h/cat.png".to_owned())),
                image(ImageSource::Base64 {
                    media_type: "image/png".to_owned(),
                    data: "iVBORw0KGgo=".to_owned(),
                }),
            ],
        );
        let mut earlier = Message::new(Role::Assistant, vec![ContentPart::Text("a".to_owned())]);
        earlier.reasoning = Some("r".to_owned());
        request.messages.insert(0, earlier);
        let system = Message::new(Role::System, vec![ContentPart::Text("s".to_owned())]);
        request.messages.insert(0, system);
        request.sampling = Sampling {
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(20),
            seed: Some(u64::MAX),
        };
        request.stop = vec!["\n\n".to_owned(), "END".to_owned()];
        request.max_tokens = Some(64);
        request.reasoning = Some(ReasoningEffort::XHigh);
        connect(server.addr())
            .chat(request.clone())
            .unwrap()
            .for_each(drop);
        let seen = mock.last_chat().unwrap();
        assert_eq!(seen.messages, request.messages);
        assert_eq!(seen.sampling, request.sampling);
        assert_eq!(seen.stop, request.stop);
        assert_eq!(seen.max_tokens, request.max_tokens);
        assert_eq!(seen.reasoning, request.reasoning);
        assert!(seen.stream);
    }

    #[test]
    fn leaves_unset_parameters_to_the_server() {
        let (server, mock) = serve(None);
        connect(server.addr())
            .chat(ask("hi"))
            .unwrap()
            .for_each(drop);
        let seen = mock.last_chat().unwrap();
        assert_eq!(seen.sampling, Sampling::default());
        assert_eq!((seen.reasoning, seen.max_tokens), (None, None));
    }

    #[test]
    fn refuses_what_it_cannot_carry() {
        let (server, mock) = serve(None);
        let backend = connect(server.addr());
        let tool = ToolDefinition {
            name: "t".to_owned(),
            description: None,
            parameters: serde_json::json!({}),
            strict: false,
            raw: serde_json::json!({}),
        };
        let changes: [fn(&mut ChatRequest, ToolDefinition); 4] = [
            |request, tool| request.tools = vec![tool],
            |request, _| request.reasoning_budget_tokens = Some(1),
            |request, _| request.response_format = ResponseFormat::JsonObject,
            |request, _| request.messages[0].role = Role::Tool,
        ];
        for change in changes {
            let mut request = ask("hi");
            change(&mut request, tool.clone());
            let error = backend.chat(request).err();
            assert!(
                matches!(error, Some(BackendError::InvalidRequest { .. })),
                "{error:?}"
            );
        }
        assert!(mock.last_chat().is_none());
    }

    #[test]
    fn gives_the_same_events_without_streaming() {
        let (server, mock) = serve(None);
        script(&mock, rich_script());
        let mut request = ask("hi");
        request.stream = false;
        let events: Vec<_> = connect(server.addr()).chat(request).unwrap().collect();
        let want = [
            BackendEvent::ReasoningDelta("hm, 東".to_owned()),
            text("né 😀\u{1b}[31m\r\n\"data: x\"\n\n"),
            BackendEvent::Usage(USAGE),
            BackendEvent::Finish(FinishReason::Length),
        ];
        assert_eq!(events, want);
        assert!(!mock.last_chat().unwrap().stream);
    }

    #[test]
    fn reports_a_refusal_and_an_overload() {
        let (server, _) = serve(None);
        let backend = connect(server.addr());
        let error = backend.chat(ask("__reject__")).err().unwrap();
        assert!(
            matches!(&error, BackendError::InvalidRequest { param: Some(p), .. } if p == "messages")
        );
        assert!(error.to_string().contains("the mock rejects this request"));
        let error = backend.chat(ask("__overload__")).err();
        assert!(
            matches!(error, Some(BackendError::Overloaded(_))),
            "{error:?}"
        );
        assert!(!backend.link().is_lost());
    }

    #[test]
    fn passes_on_an_error_in_mid_stream() {
        let (server, _) = serve(None);
        let backend = connect(server.addr());
        let events: Vec<_> = backend.chat(ask("__stream_error__")).unwrap().collect();
        let failure = BackendError::Internal("the mock failed in mid-stream".to_owned());
        assert_eq!(events, [text("partial"), BackendEvent::Error(failure)]);
        assert!(!backend.link().is_lost());
    }

    #[test]
    fn cancels_by_closing_the_connection() {
        let (server, mock) = serve(None);
        let request = ask("__wait_cancel__");
        let cancel = request.cancel.clone();
        let mut events = connect(server.addr()).chat(request).unwrap();
        assert_eq!(events.next(), Some(text("waiting")));
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            cancel.cancel();
        });
        assert_eq!(events.next(), None);
        wait_for(|| mock.cancellations() == 1);
    }

    #[test]
    fn cancels_when_the_events_are_dropped() {
        let (server, mock) = serve(None);
        let mut events = connect(server.addr()).chat(ask("__wait_cancel__")).unwrap();
        events.next();
        drop(events);
        wait_for(|| mock.cancellations() == 1);
    }

    #[test]
    fn cancels_while_waiting_for_the_response() {
        let (server, mock) = serve(None);
        mock.push_script(vec![MockStep::WaitCancel]);
        let mut request = ask("hi");
        request.stream = false;
        let cancel = request.cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            cancel.cancel();
        });
        let error = connect(server.addr()).chat(request).err();
        assert_eq!(error, Some(BackendError::Cancelled));
        wait_for(|| mock.cancellations() == 1);
    }

    #[test]
    fn fails_if_the_stream_ends_without_a_finish_reason() {
        let delta = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n";
        for body in [delta.to_owned(), format!("{delta}data: [DONE]\n\n")] {
            let backend = unchecked(replay_body(&body));
            let events: Vec<_> = backend.chat(ask("hi")).unwrap().collect();
            assert_eq!(events[0], text("a"));
            assert!(
                matches!(&events[1..], [BackendEvent::Error(BackendError::Internal(message))]
                    if message.contains("without a finish reason")),
                "{events:?}"
            );
        }
    }

    #[test]
    fn reports_a_connection_lost_in_mid_stream() {
        let response = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                         Transfer-Encoding: chunked\r\n\r\n\
                         30\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n";
        let backend = unchecked(replay(vec![vec![response.to_vec()]]));
        let events: Vec<_> = backend.chat(ask("hi")).unwrap().collect();
        assert!(
            matches!(events.last(), Some(BackendEvent::Error(_))),
            "{events:?}"
        );
        assert!(backend.link().is_lost());
    }

    #[test]
    fn accepts_a_stream_cut_after_its_finish_reason() {
        let body = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n";
        let backend = unchecked(replay_body(body));
        let events: Vec<_> = backend.chat(ask("hi")).unwrap().collect();
        assert_eq!(events, [BackendEvent::Finish(FinishReason::Stop)]);
    }

    #[test]
    fn explains_a_request_that_is_too_large() {
        let mock = MockBackend::new();
        let server = Server::bind(ServerParts {
            config: ServerConfig {
                addr: "127.0.0.1:0".parse().unwrap(),
                max_body_bytes: 1024,
                ..ServerConfig::default()
            },
            backend: Arc::new(mock),
            metrics: Arc::new(Registry::new()),
        })
        .unwrap()
        .spawn()
        .unwrap();
        let error = connect(server.addr())
            .chat(ask(&"x".repeat(8 << 20)))
            .err()
            .unwrap();
        assert!(error.to_string().contains("413"), "{error}");
    }
}

mod complete {
    use super::*;

    #[test]
    fn sends_the_prompt_raw() {
        let (server, mock) = serve(None);
        let events: Vec<_> = connect(server.addr())
            .complete(CompletionRequest {
                prompt: "<|im_start|>é".to_owned(),
                sampling: Sampling {
                    seed: Some(3),
                    ..Sampling::default()
                },
                stop: vec!["x".to_owned()],
                max_tokens: Some(50),
                stream: true,
                cancel: CancelToken::new(),
            })
            .unwrap()
            .collect();
        assert!(
            matches!(events[0], BackendEvent::TextDelta(_)),
            "{events:?}"
        );
        assert!(
            matches!(events.last(), Some(BackendEvent::Finish(_))),
            "{events:?}"
        );
        let seen = mock.last_completion().unwrap();
        assert_eq!(seen.prompt, "<|im_start|>é");
        assert_eq!((seen.sampling.seed, seen.max_tokens), (Some(3), Some(50)));
        assert_eq!(seen.stop, ["x"]);
    }
}
