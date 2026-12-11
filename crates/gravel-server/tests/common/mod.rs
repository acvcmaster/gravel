//! A loopback harness: a server over the mock backend and a raw HTTP client.

#![allow(
    dead_code,
    reason = "each test binary uses a different part of this module"
)]

use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gravel_metrics::{Api, Outcome, Registry};
use gravel_server::mock::MockBackend;
use gravel_server::{Server, ServerConfig, ServerHandle, ServerParts};
use serde_json::Value;

/// A running server and what the tests inspect.
pub struct TestServer {
    /// The server.
    pub handle: ServerHandle,
    /// The backend.
    pub mock: MockBackend,
    /// The metrics.
    pub metrics: Arc<Registry>,
}

impl TestServer {
    /// Starts a server on a free loopback port.
    pub fn start() -> Self {
        Self::with(ServerConfig::default())
    }

    /// Starts a server with these settings on a free loopback port.
    pub fn with(config: ServerConfig) -> Self {
        let mock = MockBackend::new();
        let metrics = Arc::new(Registry::new());
        let server = Server::bind(ServerParts {
            config: ServerConfig {
                addr: "127.0.0.1:0".parse().unwrap(),
                ..config
            },
            backend: Arc::new(mock.clone()),
            metrics: Arc::clone(&metrics),
        })
        .unwrap();
        Self {
            handle: server.spawn().unwrap(),
            mock,
            metrics,
        }
    }

    /// Opens a connection.
    pub fn client(&self) -> Client {
        Client::connect(self.handle.addr())
    }

    /// Reads a request counter.
    pub fn count(&self, labels: (Api, Outcome)) -> u64 {
        self.metrics.requests.total.get(labels).get()
    }

    /// Waits for a request counter to reach a value. The server counts a request after it has sent the
    /// response, so a client can be here first.
    pub fn expect_count(&self, (labels, expected): ((Api, Outcome), u64)) {
        wait_for("the request count", || self.count(labels) >= expected);
        assert_eq!(self.count(labels), expected);
    }
}

/// Waits for a condition, failing after a few seconds.
pub fn wait_for(what: &str, condition: impl Fn() -> bool) {
    let start = Instant::now();
    while !condition() {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "timed out: {what}"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// A parsed response head.
#[derive(Debug)]
pub struct Head {
    /// The status.
    pub status: u16,
    /// The headers, with lower-case names.
    pub headers: Vec<(String, String)>,
}

impl Head {
    /// The value of a header.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }
}

/// A whole response.
#[derive(Debug)]
pub struct Response {
    /// The head.
    pub head: Head,
    /// The decoded body.
    pub body: Vec<u8>,
}

impl Response {
    /// The body as JSON.
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap()
    }

    /// The body as text.
    pub fn text(&self) -> String {
        String::from_utf8(self.body.clone()).unwrap()
    }
}

/// A raw HTTP client on one connection.
pub struct Client {
    /// The buffered socket.
    reader: BufReader<TcpStream>,
}

impl Client {
    /// Connects, with a read timeout that fails a stuck test.
    pub fn connect(addr: SocketAddr) -> Self {
        let stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        stream.set_nodelay(true).unwrap();
        Self {
            reader: BufReader::new(stream),
        }
    }

    /// Sends raw bytes.
    pub fn send(&mut self, bytes: &[u8]) {
        self.reader.get_mut().write_all(bytes).unwrap();
    }

    /// Sends a `POST` with a JSON body and extra header lines.
    pub fn post(&mut self, (path, body, headers): (&str, &Value, &str)) {
        let body = body.to_string();
        let head = format!(
            "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n{headers}\
             Content-Length: {}\r\n\r\n",
            body.len()
        );
        self.send(head.as_bytes());
        self.send(body.as_bytes());
    }

    /// Sends a `GET`.
    pub fn get(&mut self, path: &str) {
        self.send(format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes());
    }

    /// Reads raw bytes.
    pub fn read_raw(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        self.reader.read(out)
    }

    /// Reads a line without its terminator.
    fn line(&mut self) -> String {
        let mut line = String::new();
        self.reader.read_line(&mut line).unwrap();
        line.trim_end_matches(['\r', '\n']).to_owned()
    }

    /// Reads a response head, skipping interim responses.
    pub fn read_head(&mut self) -> Head {
        loop {
            let status_line = self.line();
            let status = status_line
                .split(' ')
                .nth(1)
                .unwrap_or_else(|| panic!("bad status line {status_line:?}"))
                .parse()
                .unwrap();
            let mut headers = Vec::new();
            loop {
                let line = self.line();
                if line.is_empty() {
                    break;
                }

                let (name, value) = line.split_once(':').unwrap();
                headers.push((name.to_ascii_lowercase(), value.trim().to_owned()));
            }
            if status != 100 {
                return Head { status, headers };
            }
        }
    }

    /// Reads one chunk; `None` at the last one.
    pub fn read_chunk(&mut self) -> Option<Vec<u8>> {
        let size = usize::from_str_radix(&self.line(), 16).unwrap();
        let mut chunk = vec![0; size];
        self.reader.read_exact(&mut chunk).unwrap();
        self.line();
        (size > 0).then_some(chunk)
    }

    /// Reads a whole response.
    pub fn read_response(&mut self) -> Response {
        let head = self.read_head();
        let mut body = Vec::new();
        let length = head
            .header("content-length")
            .map(str::parse)
            .transpose()
            .unwrap();
        match (head.header("transfer-encoding"), length) {
            (Some("chunked"), _) => {
                while let Some(chunk) = self.read_chunk() {
                    body.extend(chunk);
                }
            }
            (_, Some(length)) => {
                body = vec![0; length];
                self.reader.read_exact(&mut body).unwrap();
            }
            _ => {
                self.reader.read_to_end(&mut body).unwrap();
            }
        }
        Response { head, body }
    }

    /// Whether the server closed the connection, with nothing more to read.
    pub fn is_closed(&mut self) -> bool {
        let mut byte = [0];
        matches!(self.reader.read(&mut byte), Ok(0) | Err(_))
    }

    /// Posts and reads the response.
    pub fn exchange(&mut self, request: (&str, &Value, &str)) -> Response {
        self.post(request);
        self.read_response()
    }
}

/// One server-sent event.
#[derive(Debug, Clone, PartialEq)]
pub struct Sse {
    /// The `event:` field.
    pub event: Option<String>,
    /// The `id:` field.
    pub id: Option<usize>,
    /// The `data:` field as text.
    pub data: String,
}

impl Sse {
    /// The data as JSON.
    pub fn json(&self) -> Value {
        serde_json::from_str(&self.data).unwrap_or_else(|_| panic!("not JSON: {}", self.data))
    }
}

/// Parses SSE text, checking the framing. Comment-only frames are dropped.
pub fn parse_sse(text: &str) -> Vec<Sse> {
    assert!(
        text.is_empty() || text.ends_with("\n\n"),
        "unterminated: {text:?}"
    );
    text.split("\n\n")
        .filter(|frame| !frame.is_empty() && !frame.starts_with(':'))
        .map(|frame| {
            let mut event = None;
            let mut data = None;
            let mut id = None;
            for line in frame.lines() {
                match line.split_once(": ") {
                    Some(("id", value)) => id = Some(value.parse().unwrap()),
                    Some(("event", value)) => event = Some(value.to_owned()),
                    Some(("data", value)) => {
                        assert!(data.replace(value.to_owned()).is_none(), "two data lines");
                    }
                    _ => panic!("bad line {line:?}"),
                }
            }
            Sse {
                event,
                id,
                data: data.unwrap_or_else(|| panic!("no data in {frame:?}")),
            }
        })
        .collect()
}
