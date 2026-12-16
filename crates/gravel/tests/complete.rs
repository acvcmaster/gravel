//! Runs the real `gravel` binary against the real server over the mock backend, on loopback.

#![allow(
    clippy::unwrap_used,
    reason = "a failed unwrap is a failed test, and the helpers are outside the test functions"
)]

use std::io::{Read as _, Write as _};
use std::process::{Child, Command, Output, Stdio};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use gravel_metrics::Registry;
use gravel_server::mock::{MOCK_MODEL, MockBackend, MockStep};
use gravel_server::{
    ApiKey, BackendError, BackendEvent, ContentPart, FinishReason, ImageSource, ReasoningEffort,
    Role, Server, ServerConfig, ServerHandle, ServerParts, Usage,
};
use serde_json::{Value, json};

/// What the mock answers.
const ANSWER: &str = "Hello from the mock backend.";

/// A server over a mock.
struct Fixture {
    /// The server.
    server: ServerHandle,
    /// The backend.
    mock: MockBackend,
}

impl Fixture {
    /// Starts a server, with an API key if given.
    fn start(key: Option<&str>) -> Self {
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
        Self {
            server: server.spawn().unwrap(),
            mock,
        }
    }

    /// A `gravel complete` command for this server.
    fn complete(&self, args: &[&str]) -> Command {
        let mut command = gravel(&["complete"]);
        command
            .env("GRAVEL_URL", format!("http://{}", self.server.addr()))
            .args(args);
        command
    }

    /// Queues events for the next generation.
    fn script(&self, events: Vec<BackendEvent>) {
        self.mock
            .push_script(events.into_iter().map(MockStep::Emit).collect());
    }
}

/// A `gravel` command without any of the caller's settings, and nothing on stdin.
fn gravel(args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_gravel"));
    command
        .env_remove("GRAVEL_URL")
        .env_remove("GRAVEL_API_KEY")
        .stdin(Stdio::null())
        .args(args);
    command
}

/// Runs a command with text on stdin.
fn with_stdin(mut command: Command, input: &[u8]) -> Output {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    child.wait_with_output().unwrap()
}

/// What was written to stdout.
fn stdout(output: &Output) -> &str {
    std::str::from_utf8(&output.stdout).unwrap()
}

/// What was written to stderr.
fn stderr(output: &Output) -> &str {
    std::str::from_utf8(&output.stderr).unwrap()
}

/// A text event.
fn text(text: &str) -> BackendEvent {
    BackendEvent::TextDelta(text.to_owned())
}

/// Waits for a child, failing if it takes too long.
fn wait(child: &mut Child) -> i32 {
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status.code().unwrap();
        }

        assert!(start.elapsed() < Duration::from_secs(10), "still running");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Waits until the mock saw a cancellation.
fn wait_for_cancellation(mock: &MockBackend) {
    let start = Instant::now();
    while mock.cancellations() == 0 {
        assert!(start.elapsed() < Duration::from_secs(5), "not cancelled");
        std::thread::sleep(Duration::from_millis(5));
    }
}

mod output {
    use super::*;

    #[test]
    fn puts_only_the_answer_on_stdout() {
        let fixture = Fixture::start(None);
        for extra in [&[][..], &["--no-stream"]] {
            let args = [&["--effort", "low", "hi"], extra].concat();
            let output = fixture.complete(&args).output().unwrap();
            assert_eq!(output.status.code(), Some(0));
            assert_eq!(stdout(&output), ANSWER);
            assert_eq!(stderr(&output), "");
        }
    }

    #[test]
    fn shows_reasoning_on_stderr_only() {
        let fixture = Fixture::start(None);
        let output = fixture
            .complete(&["--effort", "low", "--show-reasoning", "hi"])
            .output()
            .unwrap();
        assert_eq!(stdout(&output), ANSWER);
        assert_eq!(stderr(&output), "Let me think about it.\n");
    }

    #[test]
    fn passes_bytes_unchanged_to_a_pipe() {
        let fixture = Fixture::start(None);
        let raw = "\u{1b}[31m東京\r\n\u{9b}0m 😀\u{0}\n\n";
        fixture.script(vec![text(raw), BackendEvent::Finish(FinishReason::Stop)]);
        let output = fixture.complete(&["hi"]).output().unwrap();
        assert_eq!(stdout(&output), raw);
    }

    #[test]
    fn appears_as_it_is_generated() {
        let fixture = Fixture::start(None);
        let (gate, wait_gate) = mpsc::channel();
        fixture.mock.push_script(vec![
            MockStep::Emit(text("first")),
            MockStep::WaitGate(wait_gate),
            MockStep::Emit(text(" second")),
            MockStep::Emit(BackendEvent::Finish(FinishReason::Stop)),
        ]);
        let mut child = fixture
            .complete(&["hi"])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut first = [0; 5];
        let mut pipe = child.stdout.take().unwrap();
        pipe.read_exact(&mut first).unwrap();
        assert_eq!(&first, b"first");
        gate.send(()).unwrap();
        let mut rest = String::new();
        pipe.read_to_string(&mut rest).unwrap();
        assert_eq!(rest, " second");
        assert_eq!(wait(&mut child), 0);
    }

    #[test]
    fn says_so_if_the_answer_was_cut() {
        let fixture = Fixture::start(None);
        let output = fixture
            .complete(&["--max-tokens", "2", "hi"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(0));
        assert_eq!(stdout(&output), "Hello from ");
        assert!(stderr(&output).contains("token limit"));
    }
}

mod json {
    use super::*;

    #[test]
    fn prints_one_object() {
        let fixture = Fixture::start(None);
        let usage = Usage {
            prompt_tokens: 5,
            cached_prompt_tokens: 2,
            completion_tokens: 7,
            reasoning_tokens: 3,
            prompt_time: None,
        };
        let want = json!({
            "model": MOCK_MODEL,
            "text": "a\u{1b}é",
            "reasoning": "r",
            "finish_reason": "length",
            "usage": {
                "prompt_tokens": 5,
                "cached_prompt_tokens": 2,
                "completion_tokens": 7,
                "reasoning_tokens": 3,
            },
        });
        for extra in [&[][..], &["--no-stream"]] {
            fixture.script(vec![
                BackendEvent::ReasoningDelta("r".to_owned()),
                text("a\u{1b}"),
                text("é"),
                BackendEvent::Usage(usage),
                BackendEvent::Finish(FinishReason::Length),
            ]);
            let args = [&["--json", "hi"], extra].concat();
            let output = fixture.complete(&args).output().unwrap();
            assert_eq!(output.status.code(), Some(0));
            assert_eq!(stdout(&output).lines().count(), 1);
            let got: Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn prints_nothing_on_failure() {
        let fixture = Fixture::start(None);
        let output = fixture
            .complete(&["--json", "__stream_error__"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(5));
        assert_eq!(stdout(&output), "");
    }
}

mod prompt {
    use super::*;

    /// The text of the last user message.
    fn seen(fixture: &Fixture) -> String {
        let request = fixture.mock.last_chat().unwrap();
        match &request.messages.last().unwrap().content[..] {
            [ContentPart::Text(text)] => text.clone(),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn comes_from_stdin_exactly_as_it_is() {
        let fixture = Fixture::start(None);
        for args in [&[][..], &["-"]] {
            let input = format!("line é\n\n  {args:?}\n");
            let output = with_stdin(fixture.complete(args), input.as_bytes());
            assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
            assert_eq!(seen(&fixture), input);
        }
    }

    #[test]
    fn comes_from_the_argument_even_with_a_pipe() {
        let fixture = Fixture::start(None);
        with_stdin(fixture.complete(&["from the argument"]), b"");
        assert_eq!(seen(&fixture), "from the argument");
    }

    #[test]
    fn must_be_text_and_not_empty() {
        let fixture = Fixture::start(None);
        for input in [&b""[..], b"\xff"] {
            let output = with_stdin(fixture.complete(&["-"]), input);
            assert_eq!(output.status.code(), Some(2));
        }
        assert!(fixture.mock.last_chat().is_none());
    }
}

mod request {
    use super::*;

    #[test]
    fn carries_every_option() {
        let fixture = Fixture::start(None);
        let path = std::env::temp_dir().join(format!("gravel-{}.png", std::process::id()));
        std::fs::write(&path, b"\x89PNG\r\n\x1a\n").unwrap();
        let output = fixture
            .complete(&[
                "--system",
                "s",
                "--max-tokens",
                "9",
                "--temperature",
                "0.5",
                "--top-p",
                "0.9",
                "--top-k",
                "40",
                "--seed",
                "7",
                "--stop",
                "X",
                "--stop",
                "Y",
                "--effort",
                "xhigh",
                "--image",
                "https://h/a.png",
                "--image",
                path.to_str().unwrap(),
                "hi",
            ])
            .output()
            .unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
        let request = fixture.mock.last_chat().unwrap();
        assert_eq!(request.messages[0].role, Role::System);
        assert_eq!(request.messages[0].content, [ContentPart::Text("s".into())]);
        let file = ImageSource::Base64 {
            media_type: "image/png".to_owned(),
            data: "iVBORw0KGgo=".to_owned(),
        };
        assert_eq!(
            request.messages[1].content,
            [
                ContentPart::Image(ImageSource::Url("https://h/a.png".to_owned())),
                ContentPart::Image(file),
                ContentPart::Text("hi".to_owned()),
            ]
        );
        let sampling = request.sampling;
        assert_eq!(
            (sampling.temperature, sampling.top_p),
            (Some(0.5), Some(0.9))
        );
        assert_eq!((sampling.top_k, sampling.seed), (Some(40), Some(7)));
        assert_eq!(request.stop, ["X", "Y"]);
        assert_eq!(request.max_tokens, Some(9));
        assert_eq!(request.reasoning, Some(ReasoningEffort::XHigh));
    }

    #[test]
    fn is_a_plain_completion_with_raw() {
        let fixture = Fixture::start(None);
        let output = fixture
            .complete(&["--raw", "--seed", "3", "Once"])
            .output()
            .unwrap();
        assert_eq!(stdout(&output), " upon a time in a mock");
        let request = fixture.mock.last_completion().unwrap();
        assert_eq!(request.prompt, "Once");
        assert_eq!(request.sampling.seed, Some(3));
        assert!(fixture.mock.last_chat().is_none());
    }

    #[test]
    fn takes_the_key_from_the_environment() {
        let fixture = Fixture::start(Some("SECRET"));
        let output = fixture
            .complete(&["hi"])
            .env("GRAVEL_API_KEY", "SECRET")
            .output()
            .unwrap();
        assert_eq!(stdout(&output), ANSWER);
    }
}

mod exit_code {
    use super::*;

    /// Runs a command that must fail, and returns its code and messages.
    fn failure(mut command: Command) -> (i32, String) {
        let output = command.output().unwrap();
        (output.status.code().unwrap(), stderr(&output).to_owned())
    }

    #[test]
    fn is_1_for_a_local_failure() {
        let fixture = Fixture::start(None);
        let (code, message) = failure(fixture.complete(&["--image", "/nonexistent.png", "hi"]));
        assert_eq!(code, 1);
        assert!(message.contains("/nonexistent.png"), "{message}");
    }

    #[test]
    fn is_2_for_wrong_usage() {
        let (code, message) = failure(gravel(&["complete", "hi"]));
        assert_eq!(code, 2);
        assert!(message.contains("--url"), "{message}");
        let url = "https://127.0.0.1:1";
        assert_eq!(failure(gravel(&["complete", "--url", url, "hi"])).0, 2);
        assert_eq!(
            failure(gravel(&["complete", "--raw", "--effort", "low", "x"])).0,
            2
        );
    }

    #[test]
    fn is_3_without_a_connection() {
        // Port 1 is outside the range the other tests' servers get. A port that was free a moment ago
        // is not: one of those servers can take it first.
        let url = "http://127.0.0.1:1";
        let (code, message) = failure(gravel(&["complete", "--url", url, "hi"]));
        assert_eq!(code, 3);
        assert!(message.contains("cannot connect"), "{message}");
    }

    #[test]
    fn is_4_for_a_refused_request() {
        let fixture = Fixture::start(Some("RIGHT"));
        let (code, message) = failure(fixture.complete(&["hi"]));
        assert_eq!(code, 4);
        assert!(message.contains("GRAVEL_API_KEY"), "{message}");
        let mut rejected = fixture.complete(&["__reject__"]);
        rejected.env("GRAVEL_API_KEY", "RIGHT");
        let (code, message) = failure(rejected);
        assert_eq!(code, 4);
        assert!(
            message.contains("the mock rejects this request"),
            "{message}"
        );
        assert!(!message.contains("RIGHT"), "{message}");
    }

    #[test]
    fn is_5_for_a_failing_server() {
        let fixture = Fixture::start(None);
        assert_eq!(failure(fixture.complete(&["__overload__"])).0, 5);
        let output = fixture.complete(&["__stream_error__"]).output().unwrap();
        assert_eq!(output.status.code(), Some(5));
        assert_eq!(stdout(&output), "partial");
        fixture.script(vec![
            text("cut"),
            BackendEvent::Error(BackendError::Internal("\u{1b}[2J!".into())),
        ]);
        let (code, message) = failure(fixture.complete(&["hi"]));
        assert_eq!(code, 5);
        assert!(!message.contains('\u{1b}'), "{message:?}");
    }

    #[test]
    #[cfg_attr(not(target_os = "linux"), ignore = "sends SIGINT with kill")]
    fn is_130_when_interrupted() {
        let fixture = Fixture::start(None);
        let mut child = fixture
            .complete(&["__wait_cancel__"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut partial = [0; 7];
        child
            .stdout
            .as_mut()
            .unwrap()
            .read_exact(&mut partial)
            .unwrap();
        let killed = Command::new("kill")
            .args(["-INT", &child.id().to_string()])
            .status()
            .unwrap();
        assert!(killed.success());
        assert_eq!(wait(&mut child), 130);
        let mut messages = String::new();
        child.stderr.unwrap().read_to_string(&mut messages).unwrap();
        assert_eq!(messages, "");
        wait_for_cancellation(&fixture.mock);
    }

    #[test]
    fn is_0_and_quiet_when_the_reader_leaves() {
        let fixture = Fixture::start(None);
        let (gate, wait_gate) = mpsc::channel();
        fixture.mock.push_script(vec![
            MockStep::Emit(text("first\n")),
            MockStep::WaitGate(wait_gate),
            MockStep::Emit(text("second\n")),
            MockStep::WaitCancel,
        ]);
        let mut child = fixture
            .complete(&["hi"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut pipe = child.stdout.take().unwrap();
        pipe.read_exact(&mut [0; 6]).unwrap();
        drop(pipe);
        gate.send(()).unwrap();
        assert_eq!(wait(&mut child), 0);
        let mut messages = String::new();
        child.stderr.unwrap().read_to_string(&mut messages).unwrap();
        assert_eq!(messages, "");
        wait_for_cancellation(&fixture.mock);
    }

    #[test]
    #[cfg_attr(
        not(target_os = "linux"),
        ignore = "Windows cannot wait for the reader of a pipe to leave, see docs/spec/windows.md"
    )]
    fn is_0_when_the_reader_leaves_and_nothing_more_is_written() {
        let fixture = Fixture::start(None);
        fixture
            .mock
            .push_script(vec![MockStep::Emit(text("first\n")), MockStep::WaitCancel]);
        let mut child = fixture
            .complete(&["hi"])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut pipe = child.stdout.take().unwrap();
        pipe.read_exact(&mut [0; 6]).unwrap();
        drop(pipe);
        assert_eq!(wait(&mut child), 0);
        wait_for_cancellation(&fixture.mock);
    }
}

mod convert {
    use super::*;

    #[test]
    fn fails_on_a_missing_checkpoint_without_writing() {
        let output = gravel(&[
            "convert",
            "--checkpoint",
            "/nonexistent",
            "--dflash",
            "/nonexistent",
            "--check",
        ])
        .output()
        .unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert_eq!(stdout(&output), "");
        assert!(
            stderr(&output).contains("/nonexistent"),
            "{}",
            stderr(&output)
        );
    }
}
