//! An HTTP/1.1 client for one request per connection.
//!
//! Every wait polls the request's cancel token. Dropping the connection cancels a generation, as the server
//! watches for it, unless the stream is resumable.

use std::fmt;
use std::io::{self, Read as _, Write as _};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs as _};
use std::time::{Duration, Instant};

use gravel_server::CancelToken;

use super::RemoteError;
use super::body::{Chunked, Framing};
use super::endpoint::Endpoint;

/// How long to try each address of the server, normally.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// How often a wait looks at the cancel token.
const POLL: Duration = Duration::from_millis(50);

/// How long the server may stop reading the request before it counts as gone.
const WRITE_STALL: Duration = Duration::from_secs(60);

/// How long to look for an answer after the server stopped reading the request.
const REFUSAL_PATIENCE: Duration = Duration::from_secs(2);

/// How long a body may be silent. An event stream has a keep-alive frame every 15 seconds.
const READ_STALL: Duration = Duration::from_secs(120);

/// The most headers in a response.
const MAX_HEADERS: usize = 128;

/// The most bytes in a response head.
const MAX_HEAD: usize = 256 * 1024;

/// The server's API key. It is never shown: `Debug` is redacted, and there is no `Display`.
#[derive(Clone)]
pub struct Key(String);

impl Key {
    /// Wraps a key, refusing one that could not be sent in a header.
    pub fn new(key: String) -> Result<Self, String> {
        if key.is_empty() || !key.bytes().all(|byte| byte.is_ascii_graphic()) {
            return Err("GRAVEL_API_KEY has characters that an API key cannot have".to_owned());
        }

        Ok(Self(key))
    }

    /// Removes the key from text that came from the server.
    pub fn redact(&self, text: &str) -> String {
        text.replace(&self.0, "<redacted>")
    }
}

impl fmt::Debug for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Key(<redacted>)")
    }
}

/// A request to send.
#[derive(Debug)]
pub struct Request<'a> {
    /// The method.
    pub method: &'static str,
    /// The path after the endpoint's base.
    pub path: &'a str,
    /// The JSON body.
    pub body: &'a [u8],
    /// The API key.
    pub key: Option<&'a Key>,
    /// More headers, as whole lines.
    pub headers: &'a str,
    /// How long to try each address of the server.
    pub connect: Duration,
    /// How long to wait for the response head. No limit for a generation, which may queue, and
    /// which may be complete before the head is sent.
    pub patience: Option<Duration>,
}

/// A response whose body is still to be read.
#[derive(Debug)]
pub struct Response {
    /// The status.
    pub status: u16,
    /// The content type, in lower case.
    pub content_type: String,
    /// The id to resume this stream with.
    pub stream_id: Option<String>,
    /// The body.
    pub body: Body,
}

/// A response body on its socket.
#[derive(Debug)]
pub struct Body {
    /// The connection.
    wire: Wire,
    /// How the body is delimited.
    framing: Framing,
    /// Bytes that came with the head.
    pending: Vec<u8>,
    /// How long it may be silent.
    stall: Duration,
}

/// A connection, its name for messages, and its cancel token.
#[derive(Debug)]
struct Wire {
    /// The socket.
    stream: TcpStream,
    /// The server's host and port.
    name: String,
    /// The request's token.
    cancel: CancelToken,
}

/// Connects to the first address that answers.
fn connect((endpoint, timeout): (&Endpoint, Duration)) -> Result<TcpStream, RemoteError> {
    let name = endpoint.authority();
    let failed =
        |error: io::Error| RemoteError::Connection(format!("cannot connect to {name}: {error}"));
    let addresses: Vec<SocketAddr> = (endpoint.host.as_str(), endpoint.port)
        .to_socket_addrs()
        .map_err(failed)?
        .collect();
    let mut last = io::Error::new(io::ErrorKind::NotFound, "the host has no address");
    for address in addresses {
        match TcpStream::connect_timeout(&address, timeout) {
            Ok(stream) => return Ok(stream),
            Err(error) => last = error,
        }
    }

    Err(failed(last))
}

/// Whether an error is the expiry of a socket timeout, or a signal.
fn is_poll(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted
    )
}

impl Wire {
    /// The error for a connection that broke.
    fn lost(&self, why: impl fmt::Display) -> RemoteError {
        RemoteError::Connection(format!("lost the connection to {}: {why}", self.name))
    }

    /// Fails if the request was cancelled.
    fn check(&self) -> Result<(), RemoteError> {
        if self.cancel.is_cancelled() {
            return Err(RemoteError::Backend(gravel_server::BackendError::Cancelled));
        }

        Ok(())
    }

    /// Sends all bytes.
    fn write(&mut self, bytes: &[u8]) -> Result<(), RemoteError> {
        let mut rest = bytes;
        let mut progress = Instant::now();
        while !rest.is_empty() {
            self.check()?;
            match self.stream.write(rest) {
                Ok(0) => return Err(self.lost("it was closed")),
                Ok(written) => {
                    rest = &rest[written..];
                    progress = Instant::now();
                }
                Err(error) if is_poll(&error) && progress.elapsed() < WRITE_STALL => {}
                Err(error) => return Err(self.lost(error)),
            }
        }

        Ok(())
    }

    /// Reads some bytes, waiting at most `limit` if there is one. Nothing means the end.
    fn read(&mut self, limit: Option<Duration>) -> Result<Vec<u8>, RemoteError> {
        let start = Instant::now();
        let mut block = vec![0; 16 * 1024];
        loop {
            self.check()?;
            match self.stream.read(&mut block) {
                Ok(read) => {
                    block.truncate(read);
                    return Ok(block);
                }
                Err(error) if is_poll(&error) => {
                    if limit.is_some_and(|limit| start.elapsed() >= limit) {
                        return Err(self.lost("it went silent"));
                    }
                }
                Err(error) => return Err(self.lost(error)),
            }
        }
    }

    /// Reads the response head, skipping interim ones. Each wait is at most `patience`.
    fn read_response(mut self, patience: Option<Duration>) -> Result<Response, RemoteError> {
        let mut buffer = Vec::new();
        loop {
            match parse_head(&buffer).map_err(protocol)? {
                Some(head) if (100..200).contains(&head.status) => {
                    buffer.drain(..head.used);
                }
                Some(head) => {
                    buffer.drain(..head.used);
                    return Ok(Response {
                        status: head.status,
                        content_type: head.content_type,
                        stream_id: head.stream_id,
                        body: Body {
                            wire: self,
                            framing: head.framing,
                            pending: buffer,
                            stall: READ_STALL,
                        },
                    });
                }
                None if buffer.len() > MAX_HEAD => {
                    return Err(protocol("the response head is too large".to_owned()));
                }
                None => {
                    let bytes = self.read(patience)?;
                    if bytes.is_empty() {
                        return Err(self.lost("it was closed before the response"));
                    }

                    buffer.extend_from_slice(&bytes);
                }
            }
        }
    }
}

/// The error for a server that does not speak HTTP properly.
fn protocol(message: String) -> RemoteError {
    RemoteError::Backend(gravel_server::BackendError::Internal(message))
}

impl Body {
    /// Sets how long the body may be silent before the connection counts as lost.
    pub fn set_stall(&mut self, stall: Duration) {
        self.stall = stall;
    }

    /// Reads the next decoded bytes, which can be none while a chunk header arrives. `Ok(None)`
    /// means the body is complete.
    pub fn read(&mut self) -> Result<Option<Vec<u8>>, RemoteError> {
        if self.framing.is_done() {
            return Ok(None);
        }

        let mut bytes = std::mem::take(&mut self.pending);
        if bytes.is_empty() {
            bytes = self.wire.read(Some(self.stall))?;
        }

        if !bytes.is_empty() {
            return self.framing.decode(&bytes).map(Some).map_err(protocol);
        }

        if self.framing.may_close() {
            return Ok(None);
        }

        Err(self
            .wire
            .lost("it was closed in the middle of the response"))
    }

    /// Reads the whole body, refusing one over `limit` bytes.
    pub fn read_all(&mut self, limit: usize) -> Result<Vec<u8>, RemoteError> {
        let mut all = Vec::new();
        while let Some(bytes) = self.read()? {
            all.extend_from_slice(&bytes);
            if all.len() > limit {
                return Err(protocol("the response is over the size limit".to_owned()));
            }
        }

        Ok(all)
    }
}

/// What matters of a response head.
#[derive(Debug)]
struct Head {
    /// The status.
    status: u16,
    /// The content type, in lower case.
    content_type: String,
    /// The id of a resumable stream.
    stream_id: Option<String>,
    /// How the body is delimited.
    framing: Framing,
    /// The bytes the head took.
    used: usize,
}

/// Tries to parse a head from the bytes so far.
fn parse_head(buffer: &[u8]) -> Result<Option<Head>, String> {
    let mut storage = [httparse::EMPTY_HEADER; MAX_HEADERS];
    let mut response = httparse::Response::new(&mut storage);
    let used = match response.parse(buffer) {
        Ok(httparse::Status::Complete(used)) => used,
        Ok(httparse::Status::Partial) => return Ok(None),
        Err(error) => return Err(format!("the server did not answer with HTTP: {error}")),
    };
    let header = |name: &str| {
        response
            .headers
            .iter()
            .find(|header| header.name.eq_ignore_ascii_case(name))
            .map(|header| String::from_utf8_lossy(header.value).to_ascii_lowercase())
    };
    let status = response.code.unwrap_or_default();
    let framing = match (header("transfer-encoding"), header("content-length")) {
        _ if status == 204 || status == 304 => Framing::Length(0),
        (Some(coding), _) if coding.trim() == "chunked" => {
            Framing::Chunked(Chunked::Size(Vec::new()))
        }
        (Some(_), _) => return Err("the server used an unknown transfer coding".to_owned()),
        (None, Some(length)) => Framing::Length(
            length
                .trim()
                .parse()
                .map_err(|_| "the server sent an invalid Content-Length".to_owned())?,
        ),
        (None, None) => Framing::UntilClose,
    };
    Ok(Some(Head {
        status,
        content_type: header("content-type").unwrap_or_default(),
        // It goes into a path later, so nothing but a plain id may pass.
        stream_id: header("x-gravel-stream")
            .filter(|id| !id.is_empty() && id.bytes().all(|byte| byte.is_ascii_alphanumeric())),
        framing,
        used,
    }))
}

/// Sends a request on a new connection and reads the response head.
pub fn send(
    endpoint: &Endpoint,
    (request, cancel): (&Request<'_>, &CancelToken),
) -> Result<Response, RemoteError> {
    let mut wire = Wire {
        stream: connect((endpoint, request.connect))?,
        name: endpoint.authority(),
        cancel: cancel.clone(),
    };
    wire.stream
        .set_nodelay(true)
        .and_then(|()| wire.stream.set_read_timeout(Some(POLL)))
        .and_then(|()| wire.stream.set_write_timeout(Some(POLL)))
        .map_err(|error| wire.lost(error))?;
    let authorization = request
        .key
        .map_or_default(|key| format!("Authorization: Bearer {}\r\n", key.0));
    let head = format!(
        "{} {}{} HTTP/1.1\r\nHost: {}\r\nUser-Agent: gravel/{}\r\nAccept: application/json, \
         text/event-stream\r\n{authorization}Content-Type: application/json\r\nContent-Length: \
         {}\r\n{}Connection: close\r\n\r\n",
        request.method,
        endpoint.base,
        request.path,
        wire.name,
        env!("CARGO_PKG_VERSION"),
        request.body.len(),
        request.headers,
    );
    let mut bytes = head.into_bytes();
    bytes.extend_from_slice(request.body);
    let Err(error) = wire.write(&bytes) else {
        return wire.read_response(request.patience);
    };
    // A server may refuse a request before reading all of it, and then its answer says why.
    wire.read_response(Some(REFUSAL_PATIENCE))
        .map_err(|_| error)
}

#[cfg(test)]
mod tests {
    use super::*;

    mod key {
        use super::*;

        #[test]
        fn is_never_shown() {
            let key = Key::new("SECRET".to_owned()).unwrap();
            assert!(!format!("{key:?}").contains("SECRET"));
            assert_eq!(key.redact("bad key SECRET!"), "bad key <redacted>!");
        }

        #[test]
        fn cannot_inject_a_header() {
            for bad in ["", "a\r\nX: y", "a b", "é"] {
                assert!(Key::new(bad.to_owned()).is_err(), "{bad:?}");
            }
        }
    }

    mod parse_head {
        use super::*;

        #[test]
        fn decides_the_framing() {
            let framing = |headers: &str| {
                let head = format!("HTTP/1.1 200 OK\r\n{headers}\r\n");
                parse_head(head.as_bytes()).map(|head| head.unwrap().framing)
            };
            assert_eq!(framing(""), Ok(Framing::UntilClose));
            assert_eq!(framing("content-length: 5\r\n"), Ok(Framing::Length(5)));
            assert!(matches!(
                framing("Transfer-Encoding: Chunked\r\n"),
                Ok(Framing::Chunked(_))
            ));
            assert!(framing("Transfer-Encoding: gzip\r\n").is_err());
            assert!(framing("Content-Length: x\r\n").is_err());
        }

        #[test]
        fn takes_only_a_plain_stream_id() {
            let id = |value: &str| {
                let head = format!("HTTP/1.1 200 OK\r\nX-Gravel-Stream: {value}\r\n\r\n");
                parse_head(head.as_bytes()).unwrap().unwrap().stream_id
            };
            assert_eq!(id("0a1b"), Some("0a1b".to_owned()));
            assert_eq!((id(""), id("a/../b"), id("a b")), (None, None, None));
        }

        #[test]
        fn waits_for_the_whole_head() {
            assert!(parse_head(b"HTTP/1.1 200 OK\r\nA: b").unwrap().is_none());
            assert!(parse_head(b"SSH-2.0-OpenSSH\r\n").is_err());
        }
    }
}
