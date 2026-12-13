//! Asks `DuckDuckGo`, through its page for browsers without JavaScript.
//!
//! There is no official interface for full results. `docs/spec/web-search.md` says what this relies on and how
//! `DuckDuckGo` refuses. The host is fixed, only HTTPS is used, and no redirect is followed. A refusal is reported and
//! nothing is done to get around it.

use std::io::{BufRead, BufReader, Error, ErrorKind, Read, Result as IoResult, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs as _};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};

use super::page::{self, Page};
use super::{SearchError, SearchProvider, SearchQuery, SearchResult, WebSearch};

/// The only host that is ever asked.
const HOST: &str = "html.duckduckgo.com";

/// The port of HTTPS.
const PORT: u16 = 443;

/// Who asks: the program and its version, and nothing about its user.
const USER_AGENT: &str = concat!("Gravel/", env!("CARGO_PKG_VERSION"));

/// How long connecting, asking and reading may take together.
const TIME: Duration = Duration::from_secs(10);

/// The most addresses of the host that are tried.
const MAX_ADDRESSES: usize = 4;

/// The most bytes of an answer's head.
const MAX_HEAD: u64 = 64 * 1024;

/// The most headers of an answer.
const MAX_HEADERS: usize = 64;

/// The most bytes of an answer's body. A page of results has about 30 KB.
const MAX_BODY: u64 = 2 * 1024 * 1024;

/// A web search through `DuckDuckGo`.
#[derive(Debug)]
pub struct DuckDuckGo {
    /// The TLS settings, with the usual certificate authorities.
    tls: Arc<ClientConfig>,
}

/// A connection whose reads and writes all end by the same time.
#[derive(Debug)]
struct Timed {
    /// The socket.
    stream: TcpStream,
    /// When it has to be over.
    deadline: Instant,
}

/// The time left until a deadline, or an error if there is none.
fn left(deadline: Instant) -> IoResult<Duration> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(Error::from(ErrorKind::TimedOut));
    }

    Ok(left)
}

impl Read for Timed {
    fn read(&mut self, buffer: &mut [u8]) -> IoResult<usize> {
        self.stream.set_read_timeout(Some(left(self.deadline)?))?;
        self.stream.read(buffer)
    }
}

impl Write for Timed {
    fn write(&mut self, bytes: &[u8]) -> IoResult<usize> {
        self.stream.set_write_timeout(Some(left(self.deadline)?))?;
        self.stream.write(bytes)
    }

    fn flush(&mut self) -> IoResult<()> {
        self.stream.flush()
    }
}

/// Connects to the first address that answers.
fn connect((addresses, deadline): (&[SocketAddr], Instant)) -> IoResult<Timed> {
    let mut last = Error::from(ErrorKind::NotFound);
    for address in addresses.iter().take(MAX_ADDRESSES) {
        // Half of what is left, so that one dead address is not the end.
        match TcpStream::connect_timeout(address, left(deadline)? / 2) {
            Ok(stream) => {
                stream.set_nodelay(true)?;
                return Ok(Timed { stream, deadline });
            }
            Err(error) => last = error,
        }
    }

    Err(last)
}

/// An answer.
#[derive(Debug, PartialEq, Eq)]
struct Answer {
    /// The status.
    status: u16,
    /// The body. It is only read if the status is 200.
    body: Vec<u8>,
}

/// An error for an answer that breaks the protocol or a limit.
fn malformed(what: &'static str) -> Error {
    Error::new(ErrorKind::InvalidData, what)
}

/// Encodes a text for the body of a form.
fn form_encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 3);
    for byte in text.bytes() {
        match byte {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'*' => {
                out.push(char::from(byte));
            }
            b' ' => out.push('+'),
            _ => {
                let digit = |value: u8| char::from(b"0123456789ABCDEF"[usize::from(value & 15)]);
                out.extend(['%', digit(byte >> 4), digit(byte)]);
            }
        }
    }
    out
}

/// The request for a query. It is a `POST`, so that the query is in no address.
fn request(query: &str) -> String {
    let form = format!("q={}", form_encode(query));
    format!(
        "POST /html/ HTTP/1.1\r\nHost: {HOST}\r\nUser-Agent: {USER_AGENT}\r\nAccept: text/html\r\n\
         Accept-Encoding: identity\r\nContent-Type: application/x-www-form-urlencoded\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{form}",
        form.len()
    )
}

/// Reads a line of at most so many bytes, without its ending.
fn read_line((reader, limit): (&mut impl BufRead, u64)) -> IoResult<Vec<u8>> {
    let mut line = Vec::new();
    reader.take(limit).read_until(b'\n', &mut line)?;
    if line.pop() != Some(b'\n') {
        return Err(malformed("a line is too long or does not end"));
    }

    if line.last() == Some(&b'\r') {
        line.pop();
    }
    Ok(line)
}

/// Reads exactly so many bytes of a body.
fn read_exactly((reader, length): (&mut impl BufRead, u64), body: &mut Vec<u8>) -> IoResult<()> {
    if length > MAX_BODY.saturating_sub(body.len() as u64) {
        return Err(malformed("the answer is too large"));
    }

    if reader.take(length).read_to_end(body)? as u64 != length {
        return Err(Error::from(ErrorKind::UnexpectedEof));
    }

    Ok(())
}

/// Reads a chunked body.
fn read_chunked(reader: &mut impl BufRead) -> IoResult<Vec<u8>> {
    let mut body = Vec::new();
    loop {
        let line = read_line((reader, 1024))?;
        let size = line.split(|byte| *byte == b';').next().unwrap_or_default();
        let size = std::str::from_utf8(size.trim_ascii())
            .ok()
            .filter(|size| size.bytes().all(|byte| byte.is_ascii_hexdigit()))
            .and_then(|size| u64::from_str_radix(size, 16).ok())
            .ok_or_else(|| malformed("a chunk has no size"))?;
        if size == 0 {
            return Ok(body);
        }

        read_exactly((reader, size), &mut body)?;
        if !read_line((reader, 2))?.is_empty() {
            return Err(malformed("a chunk does not end"));
        }
    }
}

/// Reads an answer.
fn read_answer(reader: &mut impl BufRead) -> IoResult<Answer> {
    let mut head = Vec::new();
    loop {
        let line = read_line((reader, MAX_HEAD.saturating_sub(head.len() as u64)))?;
        head.extend_from_slice(&line);
        head.extend_from_slice(b"\r\n");
        if line.is_empty() {
            break;
        }
    }

    let mut storage = [httparse::EMPTY_HEADER; MAX_HEADERS];
    let mut response = httparse::Response::new(&mut storage);
    let parsed = response.parse(&head);
    let status = parsed
        .ok()
        .filter(httparse::Status::is_complete)
        .and(response.code)
        .ok_or_else(|| malformed("the head is not HTTP"))?;
    if status != 200 {
        return Ok(Answer {
            status,
            body: Vec::new(),
        });
    }

    let header = |name: &str| {
        response
            .headers
            .iter()
            .find(|header| header.name.eq_ignore_ascii_case(name))
            .map(|header| header.value.trim_ascii())
    };
    let body = match (header("transfer-encoding"), header("content-length")) {
        (Some(coding), _) if coding.eq_ignore_ascii_case(b"chunked") => read_chunked(reader)?,
        (Some(_), _) => return Err(malformed("the coding is unknown")),
        (None, Some(length)) => {
            let length = std::str::from_utf8(length)
                .ok()
                .and_then(|length| length.parse().ok())
                .ok_or_else(|| malformed("the length is not a number"))?;
            let mut body = Vec::new();
            read_exactly((reader, length), &mut body)?;
            body
        }
        // TLS says whether the end is the real one.
        (None, None) => {
            let mut body = Vec::new();
            reader.take(MAX_BODY + 1).read_to_end(&mut body)?;
            if body.len() as u64 > MAX_BODY {
                return Err(malformed("the answer is too large"));
            }
            body
        }
    };
    Ok(Answer { status, body })
}

/// Asks a query on a connection.
fn ask((mut stream, query): (impl Read + Write, &str)) -> IoResult<Answer> {
    stream.write_all(request(query).as_bytes())?;
    stream.flush()?;
    read_answer(&mut BufReader::new(stream))
}

/// The error for an answer without results.
fn failed(message: impl Into<String>) -> SearchError {
    SearchError::Failed(message.into())
}

/// The results in an answer.
fn results((answer, max_results): (&Answer, usize)) -> Result<Vec<SearchResult>, SearchError> {
    match answer.status {
        200 => {}
        // 202 is the page with the captcha.
        202 | 403 | 418 | 429 => {
            return Err(SearchError::Blocked(format!(
                "DuckDuckGo refused the search (status {})",
                answer.status
            )));
        }
        300..=399 => {
            return Err(failed(
                "DuckDuckGo sent the search to another place, as it does for words like !w, and it was not followed",
            ));
        }
        status => {
            return Err(failed(format!(
                "DuckDuckGo could not search (status {status})"
            )));
        }
    }

    match page::read((&String::from_utf8_lossy(&answer.body), max_results)) {
        Page::Results(results) => Ok(results),
        Page::Blocked => Err(SearchError::Blocked(
            "DuckDuckGo asked for a captcha, which only a person may answer".to_owned(),
        )),
        Page::Unknown => Err(failed("DuckDuckGo's answer has an unknown form")),
    }
}

impl DuckDuckGo {
    /// Prepares the search. Nothing is sent yet.
    ///
    /// # Errors
    ///
    /// Fails if the TLS library refuses its own settings.
    pub fn new() -> Result<Self, SearchError> {
        let roots: RootCertStore = webpki_roots::TLS_SERVER_ROOTS.iter().cloned().collect();
        #[expect(
            deprecated,
            reason = "ring has no post-quantum key exchange, and the library that has one is much larger to build"
        )]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let config = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|error| failed(format!("TLS is not available: {error}")))?
            .with_root_certificates(roots)
            .with_no_client_auth();
        Ok(Self {
            tls: Arc::new(config),
        })
    }

    /// Puts TLS for the host over a connection.
    fn secure(&self, stream: Timed) -> IoResult<StreamOwned<ClientConnection, Timed>> {
        let name = ServerName::try_from(HOST).map_err(Error::other)?;
        let connection =
            ClientConnection::new(Arc::clone(&self.tls), name).map_err(Error::other)?;
        Ok(StreamOwned::new(connection, stream))
    }

    /// Asks a query at these addresses.
    fn ask_at(&self, (addresses, query): (&[SocketAddr], &str)) -> IoResult<Answer> {
        let stream = connect((addresses, Instant::now() + TIME))?;
        ask((self.secure(stream)?, query))
    }
}

impl WebSearch for DuckDuckGo {
    fn provider(&self) -> SearchProvider {
        SearchProvider::Ddg
    }

    fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>, SearchError> {
        let answer = (HOST, PORT)
            .to_socket_addrs()
            .and_then(|addresses| {
                let addresses: Vec<SocketAddr> = addresses.collect();
                self.ask_at((&addresses, &query.text))
            })
            .map_err(|error| {
                tracing::debug!(%error, "cannot ask DuckDuckGo");
                failed(match error.kind() {
                    ErrorKind::TimedOut | ErrorKind::WouldBlock => "DuckDuckGo took too long",
                    ErrorKind::InvalidData => "DuckDuckGo's answer is not usable",
                    _ => "DuckDuckGo cannot be reached",
                })
            })?;
        results((&answer, query.max_results))
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::thread::JoinHandle;

    use super::*;

    /// A page with results.
    const RESULTS: &str = include_str!("pages/results.html");

    /// Serves these bytes once on this machine, without TLS, and returns what it was asked.
    fn serve(answer: Vec<u8>) -> (SocketAddr, JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut asked = [0; 4096];
            let length = stream.read(&mut asked).unwrap();
            // The client may hang up early.
            let _ = stream.write_all(&answer);
            String::from_utf8_lossy(&asked[..length]).into_owned()
        });
        (address, server)
    }

    /// Asks a fake server that answers with these bytes.
    fn exchange(answer: &[u8]) -> (IoResult<Answer>, String) {
        let (address, server) = serve(answer.to_vec());
        let stream = connect((&[address], Instant::now() + Duration::from_secs(5))).unwrap();
        let got = ask((stream, "a b&c=é"));
        (got, server.join().unwrap())
    }

    mod ask {
        use super::*;

        #[test]
        fn sends_an_honest_request_with_the_query_in_its_body() {
            let (_, asked) = exchange(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
            let (head, body) = asked.split_once("\r\n\r\n").unwrap();
            assert_eq!(body, "q=a+b%26c%3D%C3%A9");
            let lines: Vec<&str> = head.lines().collect();
            assert_eq!(
                lines,
                [
                    "POST /html/ HTTP/1.1",
                    "Host: html.duckduckgo.com",
                    "User-Agent: Gravel/0.1.0",
                    "Accept: text/html",
                    "Accept-Encoding: identity",
                    "Content-Type: application/x-www-form-urlencoded",
                    "Content-Length: 18",
                    "Connection: close",
                ]
            );
        }

        #[test]
        fn reads_each_kind_of_body() {
            for answer in [
                "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello, and more",
                "HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n2\r\nhe\r\n3;x=y\r\nllo\r\n0\r\n\r\n",
                "HTTP/1.1 200 OK\r\nServer: x\r\n\r\nhello",
            ] {
                let got = exchange(answer.as_bytes()).0.unwrap();
                assert_eq!((got.status, got.body.as_slice()), (200, &b"hello"[..]));
            }
        }

        #[test]
        fn refuses_broken_and_oversized_answers() {
            let huge = |head: &str| {
                let mut answer = format!("HTTP/1.1 200 OK\r\n{head}\r\n").into_bytes();
                answer.resize(answer.len() + 3 * 1024 * 1024, b'a');
                answer
            };
            for answer in [
                Vec::new(),
                b"hello\r\n\r\n".to_vec(),
                b"HTTP/1.1 200 OK\r\n".to_vec(),
                b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nshort".to_vec(),
                b"HTTP/1.1 200 OK\r\nContent-Length: -1\r\n\r\n".to_vec(),
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\n\r\n".to_vec(),
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n+5\r\nhello\r\n0\r\n\r\n"
                    .to_vec(),
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffff\r\na"
                    .to_vec(),
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1\r\nabc\r\n0\r\n\r\n"
                    .to_vec(),
                huge("X: "),
                huge("\r\n"),
                huge("Content-Length: 3145728\r\n"),
            ] {
                assert!(exchange(&answer).0.is_err());
            }
        }
    }

    mod connect {
        use super::*;

        #[test]
        fn gives_up_on_a_server_that_says_nothing_and_on_one_that_trickles() {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let start = Instant::now();
            let stream = connect((&[address], start + Duration::from_millis(100))).unwrap();
            let error = super::ask((stream, "a")).unwrap_err();
            assert!(matches!(
                error.kind(),
                ErrorKind::TimedOut | ErrorKind::WouldBlock
            ));

            let trickle = std::thread::spawn(move || {
                let _silent = listener.accept().unwrap();
                let (mut stream, _) = listener.accept().unwrap();
                while stream.write_all(b"H").is_ok() {
                    std::thread::sleep(Duration::from_millis(10));
                }
            });
            let start = Instant::now();
            let stream = connect((&[address], start + Duration::from_millis(100))).unwrap();
            assert!(super::ask((stream, "a")).is_err());
            assert!(start.elapsed() < Duration::from_secs(2));
            trickle.join().unwrap();
        }
    }

    mod secure {
        use super::*;

        #[test]
        fn never_sends_the_query_to_a_server_without_tls() {
            let (address, server) = serve(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n".to_vec());
            let got = DuckDuckGo::new().unwrap().ask_at((&[address], "hunter2"));
            assert!(got.is_err());
            let asked = server.join().unwrap();
            assert!(!asked.contains("hunter2"), "{asked}");
            assert!(asked.contains(HOST), "the greeting names the host");
        }
    }

    mod results {
        use super::*;

        /// The outcome of a status and a page.
        fn of((status, body): (u16, &str)) -> Result<Vec<SearchResult>, SearchError> {
            let answer = Answer {
                status,
                body: body.as_bytes().to_vec(),
            };
            super::results((&answer, 8))
        }

        #[test]
        fn tells_results_refusals_and_failures_apart() {
            assert_eq!(of((200, RESULTS)).unwrap().len(), 3);
            assert_eq!(
                of((200, include_str!("pages/nothing.html"))),
                Ok(Vec::new())
            );
            let captcha = include_str!("pages/captcha.html");
            for refused in [(200, captcha), (202, ""), (403, ""), (429, "")] {
                assert!(matches!(of(refused), Err(SearchError::Blocked(_))));
            }

            for broken in [(200, "<html>"), (302, ""), (500, ""), (404, "")] {
                assert!(matches!(of(broken), Err(SearchError::Failed(_))));
            }
        }

        #[test]
        fn takes_bytes_that_are_not_text() {
            let mut body = b"\xff\xfe".to_vec();
            body.extend_from_slice(RESULTS.as_bytes());
            let answer = Answer { status: 200, body };
            assert_eq!(super::results((&answer, 8)).unwrap().len(), 3);
        }
    }
}
