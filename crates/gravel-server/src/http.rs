//! HTTP/1.1 on a `TcpStream`: request parsing, bodies, and response and event writing.

use std::io::{self, Read as _, Write as _};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use gravel_metrics::units;

use crate::error::{ApiError, ErrorKind};

/// The most headers a request can have.
const MAX_HEADERS: usize = 128;

/// The most bytes in a chunk-size line.
const MAX_CHUNK_LINE: usize = 4096;

/// Why reading a request stopped.
#[derive(Debug, thiserror::Error)]
pub(crate) enum ReadError {
    /// The peer closed the connection, or it failed.
    #[error("the connection closed")]
    Closed,
    /// The server is shutting down.
    #[error("the server is shutting down")]
    ShuttingDown,
    /// A response is due to the client.
    #[error(transparent)]
    Respond(#[from] ApiError),
}

/// The limits on reading a request.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReadLimits {
    /// The most bytes in a request head.
    pub max_head: usize,
    /// The most bytes in a decoded body.
    pub max_body: usize,
    /// How long a connection may wait for the first byte of a request.
    pub idle: Duration,
    /// How long a client may take to send a whole request.
    pub request: Duration,
}

/// A parsed request head.
#[derive(Debug)]
pub(crate) struct Head {
    /// The method.
    pub method: String,
    /// The path without the query, the one part of the target that may be logged.
    pub path: String,
    /// The query, after the `?` and without any fragment. Empty without one. It is never logged.
    pub query: String,
    /// The minor HTTP version: 0 or 1.
    pub minor: u8,
    /// The headers, with lower-case names.
    pub headers: Vec<(String, Vec<u8>)>,
    /// Whether the connection may serve another request after this one.
    pub keep_alive: bool,
}

impl Head {
    /// The value of the first header with this lower-case name.
    pub fn header(&self, name: &str) -> Option<&[u8]> {
        self.headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_slice())
    }

    /// Whether a body follows the head.
    pub fn has_body(&self) -> bool {
        self.header("transfer-encoding").is_some()
            || self
                .header("content-length")
                .is_some_and(|value| value != b"0")
    }

    /// Decides how the body is delimited, refusing what could smuggle a request.
    fn framing(&self) -> Result<Framing, ApiError> {
        let lengths: Vec<&[u8]> = self
            .headers
            .iter()
            .filter(|(key, _)| key == "content-length")
            .map(|(_, value)| value.as_slice())
            .collect();
        let codings = self
            .headers
            .iter()
            .filter(|(key, _)| key == "transfer-encoding")
            .count();
        if codings > 1 {
            return Err(malformed("more than one Transfer-Encoding header"));
        }

        if let Some(coding) = self.header("transfer-encoding") {
            if !lengths.is_empty() {
                return Err(malformed(
                    "both Transfer-Encoding and Content-Length are set",
                ));
            }

            if self.minor == 0 {
                return Err(malformed("Transfer-Encoding is not valid in HTTP/1.0"));
            }

            if !coding.eq_ignore_ascii_case(b"chunked") {
                return Err(ApiError::new(
                    ErrorKind::NotImplemented,
                    "only the chunked transfer coding is implemented",
                ));
            }

            return Ok(Framing::Chunked);
        }

        let Some(first) = lengths.first() else {
            return Ok(Framing::Length(0));
        };
        if lengths.iter().any(|value| value != first) {
            return Err(malformed("conflicting Content-Length headers"));
        }

        parse_length(first).map(Framing::Length)
    }
}

/// How a body is delimited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Framing {
    /// A known number of bytes.
    Length(u64),
    /// The chunked coding.
    Chunked,
}

/// Creates a malformed request error.
fn malformed(message: &str) -> ApiError {
    ApiError::new(ErrorKind::Invalid, message)
}

/// Parses a `Content-Length`: digits only, so `+5` and `5, 5` are refused.
fn parse_length(value: &[u8]) -> Result<u64, ApiError> {
    if value.is_empty() || !value.iter().all(u8::is_ascii_digit) {
        return Err(malformed("invalid Content-Length"));
    }

    std::str::from_utf8(value)
        .ok()
        .and_then(|text| text.parse().ok())
        .ok_or_else(|| malformed("invalid Content-Length"))
}

/// Whether a comma-separated header value holds a token, ignoring case.
fn has_token(value: &[u8], token: &str) -> bool {
    value
        .split(|byte| *byte == b',')
        .any(|part| part.trim_ascii().eq_ignore_ascii_case(token.as_bytes()))
}

/// The reading side of a connection.
///
/// The socket always has a short read timeout, shared with the disconnect watcher that uses the
/// same socket, and reads poll on it. So the shutdown flag is noticed quickly and neither side ever
/// changes a timeout under the other.
pub(crate) struct Conn<'a> {
    /// The socket.
    stream: &'a TcpStream,
    /// Bytes read and not yet consumed. Pipelined requests wait here.
    buffer: Vec<u8>,
    /// Raised when the server shuts down.
    shutdown: &'a AtomicBool,
}

impl<'a> Conn<'a> {
    /// Wraps a socket whose read timeout is set.
    pub fn new(stream: &'a TcpStream, shutdown: &'a AtomicBool) -> Self {
        Self {
            stream,
            buffer: Vec::new(),
            shutdown,
        }
    }

    /// Reads more bytes into the buffer, waiting no later than `deadline`. On timeout, returns
    /// `Ok(false)`.
    fn fill(&mut self, deadline: Instant) -> Result<bool, ReadError> {
        let mut block = [0u8; 16 * 1024];
        loop {
            if self.shutdown.load(Ordering::Relaxed) {
                return Err(ReadError::ShuttingDown);
            }

            match (&mut &*self.stream).read(&mut block) {
                Ok(0) => return Err(ReadError::Closed),
                Ok(read) => {
                    self.buffer.extend_from_slice(&block[..read]);
                    return Ok(true);
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) if is_timeout(&error) => {
                    if Instant::now() >= deadline {
                        return Ok(false);
                    }
                }
                Err(_) => return Err(ReadError::Closed),
            }
        }
    }

    /// Fills the buffer, turning a timeout into a 408.
    fn fill_or_timeout(&mut self, deadline: Instant) -> Result<(), ReadError> {
        if self.fill(deadline)? {
            return Ok(());
        }

        Err(ReadError::Respond(ApiError::new(
            ErrorKind::Timeout,
            "the client took too long to send the request",
        )))
    }

    /// Reads the next request head. `Ok(None)` means the connection ended cleanly: closed or idle
    /// between requests.
    pub fn read_head(&mut self, limits: &ReadLimits) -> Result<Option<Head>, ReadError> {
        if self.buffer.is_empty() {
            match self.fill(Instant::now() + limits.idle) {
                Ok(true) => {}
                Ok(false) | Err(ReadError::Closed | ReadError::ShuttingDown) => return Ok(None),
                Err(error) => return Err(error),
            }
        }

        let deadline = Instant::now() + limits.request;
        loop {
            if let Some((head, used)) = parse_head(&self.buffer)? {
                if used > limits.max_head {
                    return Err(ReadError::Respond(head_too_large()));
                }

                self.buffer.drain(..used);
                return Ok(Some(head));
            }

            if self.buffer.len() > limits.max_head {
                return Err(ReadError::Respond(head_too_large()));
            }

            self.fill_or_timeout(deadline)?;
        }
    }

    /// Reads the body of a request whose head was just read, answering `Expect: 100-continue`.
    pub fn read_body(
        &mut self,
        (head, limits): (&Head, &ReadLimits),
    ) -> Result<Vec<u8>, ReadError> {
        let framing = head.framing()?;
        if let Framing::Length(length) = framing
            && length > limits.max_body as u64
        {
            return Err(ReadError::Respond(body_too_large(limits.max_body)));
        }

        let expects = head
            .header("expect")
            .is_some_and(|value| value.eq_ignore_ascii_case(b"100-continue"));
        if expects && framing != Framing::Length(0) {
            (&mut &*self.stream)
                .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
                .map_err(|_| ReadError::Closed)?;
        }

        let deadline = Instant::now() + limits.request;
        match framing {
            Framing::Length(length) => self.read_exact_body((length, deadline)),
            Framing::Chunked => self.read_chunked((limits, deadline)),
        }
    }

    /// Reads exactly `length` bytes. The caller checked the limit.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the length was checked against a usize limit"
    )]
    fn read_exact_body(
        &mut self,
        (length, deadline): (u64, Instant),
    ) -> Result<Vec<u8>, ReadError> {
        let length = length as usize;
        self.buffer
            .reserve(length.saturating_sub(self.buffer.len()));
        while self.buffer.len() < length {
            self.fill_or_timeout(deadline)?;
        }

        Ok(self.buffer.drain(..length).collect())
    }

    /// Reads a CRLF-terminated line of at most `limit` bytes, without its terminator.
    fn read_line(&mut self, (limit, deadline): (usize, Instant)) -> Result<Vec<u8>, ReadError> {
        loop {
            if let Some(end) = self.buffer.windows(2).position(|pair| pair == b"\r\n") {
                if end > limit {
                    return Err(ReadError::Respond(malformed("a chunk line is too long")));
                }

                let line = self.buffer[..end].to_vec();
                self.buffer.drain(..end + 2);
                return Ok(line);
            }

            if self.buffer.len() > limit + 2 {
                return Err(ReadError::Respond(malformed("a chunk line is too long")));
            }

            self.fill_or_timeout(deadline)?;
        }
    }

    /// Decodes a chunked body and discards its trailers.
    fn read_chunked(
        &mut self,
        (limits, deadline): (&ReadLimits, Instant),
    ) -> Result<Vec<u8>, ReadError> {
        let mut body = Vec::new();
        loop {
            let line = self.read_line((MAX_CHUNK_LINE, deadline))?;
            let size = parse_chunk_size(&line)?;
            if size == 0 {
                break;
            }

            if size > (limits.max_body - body.len()) as u64 {
                return Err(ReadError::Respond(body_too_large(limits.max_body)));
            }

            let size = usize::try_from(size).map_err(|_| body_too_large(limits.max_body))?;
            while self.buffer.len() < size + 2 {
                self.fill_or_timeout(deadline)?;
            }

            body.extend_from_slice(&self.buffer[..size]);
            if &self.buffer[size..size + 2] != b"\r\n" {
                return Err(ReadError::Respond(malformed(
                    "a chunk lacks its line ending",
                )));
            }

            self.buffer.drain(..size + 2);
        }

        let mut trailers = 0;
        loop {
            let line = self.read_line((limits.max_head, deadline))?;
            if line.is_empty() {
                return Ok(body);
            }

            trailers += line.len();
            if trailers > limits.max_head {
                return Err(ReadError::Respond(head_too_large()));
            }
        }
    }
}

/// Whether a read error is the expiry of the socket's timeout.
fn is_timeout(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    )
}

/// The error for a head over the limit.
fn head_too_large() -> ApiError {
    ApiError::new(ErrorKind::HeadTooLarge, "the request headers are too large")
}

/// The error for a body over the limit.
fn body_too_large(limit: usize) -> ApiError {
    ApiError::new(
        ErrorKind::TooLarge,
        format!(
            "the request body is over the limit of {}",
            units::bytes(limit as u64)
        ),
    )
}

/// Parses a chunk-size line, ignoring chunk extensions.
fn parse_chunk_size(line: &[u8]) -> Result<u64, ApiError> {
    let size = line.split(|byte| *byte == b';').next().unwrap_or(line);
    let size = size.trim_ascii_end();
    if size.is_empty() || !size.iter().all(u8::is_ascii_hexdigit) {
        return Err(malformed("invalid chunk size"));
    }

    std::str::from_utf8(size)
        .ok()
        .and_then(|text| u64::from_str_radix(text, 16).ok())
        .ok_or_else(|| malformed("invalid chunk size"))
}

/// Tries to parse a head from the bytes so far. Returns it and the bytes it took.
fn parse_head(buffer: &[u8]) -> Result<Option<(Head, usize)>, ApiError> {
    let mut storage = [httparse::EMPTY_HEADER; MAX_HEADERS];
    let mut request = httparse::Request::new(&mut storage);
    let used = match request.parse(buffer) {
        Ok(httparse::Status::Complete(used)) => used,
        Ok(httparse::Status::Partial) => return Ok(None),
        Err(httparse::Error::TooManyHeaders) => return Err(head_too_large()),
        Err(error) => return Err(malformed(&format!("malformed HTTP request: {error}"))),
    };
    let method = request.method.unwrap_or_default().to_owned();
    let target = request.path.unwrap_or_default();
    let without_fragment = target.split('#').next().unwrap_or(target);
    let (path, query) = without_fragment
        .split_once('?')
        .unwrap_or((without_fragment, ""));
    let (path, query) = (path.to_owned(), query.to_owned());
    let minor = request.version.unwrap_or(1);
    let headers: Vec<(String, Vec<u8>)> = request
        .headers
        .iter()
        .map(|header| (header.name.to_ascii_lowercase(), header.value.to_vec()))
        .collect();
    let mut head = Head {
        method,
        path,
        query,
        minor,
        headers,
        keep_alive: false,
    };
    let connection_has = |token: &str| {
        head.headers
            .iter()
            .any(|(key, value)| key == "connection" && has_token(value, token))
    };
    head.keep_alive = match minor {
        0 => connection_has("keep-alive"),
        _ => !connection_has("close"),
    };
    Ok(Some((head, used)))
}

/// The reason phrase of a status.
fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        304 => "Not Modified",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Content Too Large",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        529 => "Overloaded",
        _ => "Unknown",
    }
}

/// Formats a time as an HTTP date, such as `Sun, 06 Nov 1994 08:49:37 GMT`.
fn http_date(now: SystemTime) -> String {
    const DAYS: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let seconds = now.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    // The civil-from-days algorithm, on eras of 400 years that start on March 1.
    let shifted = days + 719_468;
    let era = shifted / 146_097;
    let day_of_era = shifted % 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 2
    } else {
        shifted_month - 10
    };
    let year = year_of_era + era * 400 + u64::from(month < 2);
    format!(
        "{}, {day:02} {} {year} {:02}:{:02}:{:02} GMT",
        DAYS[usize::try_from(days % 7).unwrap_or(0)],
        MONTHS[usize::try_from(month).unwrap_or(0)],
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

/// The response header with the id of a resumable stream.
const STREAM_HEADER: &str = "x-gravel-stream";

/// The head of a response.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResponseHead<'a> {
    /// The status.
    pub status: u16,
    /// The content type.
    pub content_type: &'a str,
    /// Whether the connection closes after the response.
    pub close: bool,
    /// The request id.
    pub request_id: &'a str,
    /// The `Allow` header of a 405.
    pub allow: Option<&'a str>,
    /// The id to resume this stream with.
    pub stream_id: Option<&'a str>,
    /// More header lines, each with its line ending.
    pub extra: &'a str,
}

impl ResponseHead<'_> {
    /// Renders the head with the given framing header line.
    fn render(&self, framing: &str) -> Vec<u8> {
        let connection = if self.close { "close" } else { "keep-alive" };
        let allow = self
            .allow
            .map_or_default(|methods| format!("Allow: {methods}\r\n"));
        let stream_id = self
            .stream_id
            .map_or_default(|id| format!("{STREAM_HEADER}: {id}\r\n"));
        format!(
            "HTTP/1.1 {} {}\r\nDate: {}\r\nServer: gravel\r\nContent-Type: {}\r\nX-Content-Type-Options: nosniff\r\n{framing}\
             Connection: {connection}\r\nrequest-id: {}\r\nx-request-id: {}\r\n{allow}{stream_id}{}\r\n",
            self.status,
            reason(self.status),
            http_date(SystemTime::now()),
            self.content_type,
            self.request_id,
            self.request_id,
            self.extra,
        )
        .into_bytes()
    }

    /// Writes a whole response in one write. With `head_only` the body is left out, as for `HEAD`.
    pub fn write_full(
        &self,
        (mut stream, body, head_only): (&TcpStream, &[u8], bool),
    ) -> io::Result<()> {
        let mut bytes = self.render(&format!("Content-Length: {}\r\n", body.len()));
        if !head_only {
            bytes.extend_from_slice(body);
        }
        stream.write_all(&bytes)
    }
}

/// The state of an event stream, shared with the watcher thread that sends keep-alive frames.
#[derive(Debug)]
struct EventState {
    /// The socket.
    stream: TcpStream,
    /// When the last bytes went out.
    last_write: Instant,
    /// The keep-alive frame, once the stream is in a state that allows one.
    keepalive: Option<&'static [u8]>,
    /// Whether frames use the chunked coding. HTTP/1.0 clients get raw bytes until close.
    chunked: bool,
    /// Whether the response headers were sent.
    started: bool,
}

impl EventState {
    /// Writes one frame in one write, so that it leaves at once with `TCP_NODELAY`.
    fn write_frame(&mut self, frame: &[u8]) -> io::Result<()> {
        self.last_write = Instant::now();
        if !self.chunked {
            return self.stream.write_all(frame);
        }

        let mut bytes = Vec::with_capacity(frame.len() + 16);
        bytes.extend_from_slice(format!("{:x}\r\n", frame.len()).as_bytes());
        bytes.extend_from_slice(frame);
        bytes.extend_from_slice(b"\r\n");
        self.stream.write_all(&bytes)
    }
}

/// Writes an SSE response. Thread-safe, as the watcher thread sends keep-alive frames.
#[derive(Debug)]
pub(crate) struct EventWriter(Mutex<EventState>);

impl EventWriter {
    /// Prepares a writer on a clone of the socket. `chunked` is false for HTTP/1.0 clients.
    pub fn new(stream: &TcpStream, chunked: bool) -> io::Result<Self> {
        Ok(Self(Mutex::new(EventState {
            stream: stream.try_clone()?,
            last_write: Instant::now(),
            keepalive: None,
            chunked,
            started: false,
        })))
    }

    /// Locks the state, surviving a panic on the other thread.
    fn state(&self) -> std::sync::MutexGuard<'_, EventState> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Sends the response headers.
    pub fn start(&self, head: &ResponseHead<'_>) -> io::Result<()> {
        let mut state = self.state();
        let framing = if state.chunked {
            "Transfer-Encoding: chunked\r\n"
        } else {
            ""
        };
        let bytes = head.render(&format!(
            "Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\n{framing}"
        ));
        state.last_write = Instant::now();
        state.started = true;
        state.stream.write_all(&bytes)
    }

    /// Sends bytes now. Empty input sends nothing, as an empty chunk would end the body.
    pub fn send(&self, frame: &[u8]) -> io::Result<()> {
        if frame.is_empty() {
            return Ok(());
        }

        self.state().write_frame(frame)
    }

    /// Sets the frame to send while the stream is silent.
    pub fn set_keepalive(&self, frame: Option<&'static [u8]>) {
        self.state().keepalive = frame;
    }

    /// Sends the keep-alive frame if the stream was silent for `interval`.
    pub fn keepalive_if_due(&self, interval: Duration) -> io::Result<()> {
        let mut state = self.state();
        let Some(frame) = state.keepalive else {
            return Ok(());
        };
        if !state.started || state.last_write.elapsed() < interval {
            return Ok(());
        }

        state.write_frame(frame)
    }

    /// Ends the body and stops the keep-alive frames.
    pub fn end(&self) -> io::Result<()> {
        let mut state = self.state();
        state.keepalive = None;
        if !state.chunked {
            return Ok(());
        }

        state.stream.write_all(b"0\r\n\r\n")
    }

    /// Stops keep-alive frames, for a stream that will end by closing the connection.
    pub fn abandon(&self) {
        self.state().keepalive = None;
    }
}

/// Closes a connection so that the client can still read what was sent: sends FIN, then discards
/// what the client is still sending, for a bounded time, as closing with unread bytes would reset
/// the connection and could destroy the response.
pub(crate) fn linger_close(mut stream: &TcpStream) {
    /// How long to discard for.
    const LIMIT: Duration = Duration::from_secs(1);
    /// How many bytes to discard at most.
    const MAX_DRAIN: usize = 1 << 20;

    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Write);
    let start = Instant::now();
    let mut block = [0u8; 8192];
    let mut drained = 0;
    while start.elapsed() < LIMIT && drained < MAX_DRAIN {
        match stream.read(&mut block) {
            Ok(0) => break,
            Ok(read) => drained += read,
            Err(error) if is_timeout(&error) || error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }

    let _ = stream.shutdown(Shutdown::Both);
}

#[cfg(test)]
mod tests {
    use super::*;

    mod parse_head {
        use super::*;

        #[test]
        fn parses_and_strips_the_query_from_the_path() {
            let raw =
                b"POST /v1/messages?beta=true HTTP/1.1\r\nHost: x\r\nX-Api-Key: k\r\n\r\nrest";
            let (head, used) = parse_head(raw).unwrap().unwrap();
            assert_eq!(head.method, "POST");
            assert_eq!(head.path, "/v1/messages");
            assert_eq!(head.query, "beta=true");
            assert_eq!(head.header("x-api-key"), Some(&b"k"[..]));
            assert_eq!(&raw[used..], b"rest");
            assert!(head.keep_alive);
        }

        #[test]
        fn is_none_for_a_partial_head() {
            assert!(parse_head(b"GET / HTTP/1.1\r\nHost:").unwrap().is_none());
        }

        #[test]
        fn honours_connection_tokens_by_version() {
            let keep = |raw: &[u8]| parse_head(raw).unwrap().unwrap().0.keep_alive;
            assert!(!keep(b"GET / HTTP/1.1\r\nConnection: foo, Close\r\n\r\n"));
            assert!(!keep(b"GET / HTTP/1.0\r\n\r\n"));
            assert!(keep(b"GET / HTTP/1.0\r\nConnection: keep-alive\r\n\r\n"));
            assert!(!keep(
                b"GET / HTTP/1.1\r\nConnection: foo\r\nConnection: close\r\n\r\n"
            ));
        }

        #[test]
        fn refuses_garbage() {
            assert!(parse_head(b"\x00\x01\x02 nonsense\r\n\r\n").is_err());
        }

        #[test]
        fn refuses_too_many_headers_as_too_large() {
            let mut raw = b"GET / HTTP/1.1\r\n".to_vec();
            (0..=MAX_HEADERS).for_each(|i| raw.extend(format!("a{i}: b\r\n").bytes()));
            raw.extend(b"\r\n");
            assert_eq!(parse_head(&raw).unwrap_err().kind, ErrorKind::HeadTooLarge);
        }
    }

    mod framing {
        use super::*;

        /// Parses the framing of a head with the given header lines.
        fn framing_of(lines: &str) -> Result<Framing, ApiError> {
            let raw = format!("POST / HTTP/1.1\r\n{lines}\r\n");
            parse_head(raw.as_bytes()).unwrap().unwrap().0.framing()
        }

        #[test]
        fn reads_a_length_and_defaults_to_none() {
            assert_eq!(
                framing_of("Content-Length: 5\r\n").unwrap(),
                Framing::Length(5)
            );
            assert_eq!(framing_of("").unwrap(), Framing::Length(0));
            assert_eq!(
                framing_of("Content-Length: 5\r\nContent-Length: 5\r\n").unwrap(),
                Framing::Length(5)
            );
        }

        #[test]
        fn refuses_what_could_smuggle_a_request() {
            ["Content-Length: 5\r\nTransfer-Encoding: chunked\r\n"]
                .iter()
                .chain(&["Content-Length: 5\r\nContent-Length: 6\r\n"])
                .chain(&["Content-Length: +5\r\n", "Content-Length: 5, 5\r\n"])
                .chain(&["Transfer-Encoding: chunked\r\nTransfer-Encoding: gzip\r\n"])
                .chain(&["Content-Length: 99999999999999999999999\r\n"])
                .for_each(|lines| {
                    assert_eq!(
                        framing_of(lines).unwrap_err().kind,
                        ErrorKind::Invalid,
                        "{lines}"
                    );
                });
        }

        #[test]
        fn reports_other_codings_as_not_implemented() {
            assert_eq!(
                framing_of("Transfer-Encoding: gzip, chunked\r\n")
                    .unwrap_err()
                    .kind,
                ErrorKind::NotImplemented
            );
            assert_eq!(
                framing_of("Transfer-Encoding: CHUNKED\r\n").unwrap(),
                Framing::Chunked
            );
        }
    }

    mod parse_chunk_size {
        use super::*;

        #[test]
        fn reads_hex_and_ignores_extensions() {
            assert_eq!(parse_chunk_size(b"1F").unwrap(), 31);
            assert_eq!(parse_chunk_size(b"a;ext=1").unwrap(), 10);
        }

        #[test]
        fn refuses_signs_overflow_and_empty() {
            for line in [&b""[..], b"+5", b"-5", b"xyz", b"11111111111111111"] {
                assert!(parse_chunk_size(line).is_err());
            }
        }
    }

    mod http_date {
        use super::*;

        #[test]
        fn matches_known_dates() {
            let at = |seconds| http_date(UNIX_EPOCH + Duration::from_secs(seconds));
            assert_eq!(at(784_111_777), "Sun, 06 Nov 1994 08:49:37 GMT");
            assert_eq!(at(0), "Thu, 01 Jan 1970 00:00:00 GMT");
            assert_eq!(at(1_709_164_800), "Thu, 29 Feb 2024 00:00:00 GMT");
        }
    }
}
