//! Asks one fixed host one question over HTTPS.
//!
//! The host is a constant of whoever searches. No redirect is followed, no proxy is used and a connection carries one
//! request, so that neither a query nor a key can go elsewhere. What comes back is bounded in size and time.

use std::io::{BufRead, BufReader, Error, ErrorKind, Read, Result as IoResult, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs as _};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};

use super::SearchError;

/// The port of HTTPS.
const PORT: u16 = 443;

/// Who asks: the program and its version, and nothing about its user.
pub(super) const USER_AGENT: &str = concat!("Gravel/", env!("CARGO_PKG_VERSION"));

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

/// A client for one host.
#[derive(Debug)]
pub(super) struct Https {
    /// The host.
    host: &'static str,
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
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Answer {
    /// The status.
    pub status: u16,
    /// How long to wait before asking again, if the answer says so.
    pub retry_after: Option<Duration>,
    /// The body. If the status is not 200, it is empty when it could not be read.
    pub body: Vec<u8>,
}

/// An error for an answer that breaks the protocol or a limit.
fn malformed(what: &'static str) -> Error {
    Error::new(ErrorKind::InvalidData, what)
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

/// Reads a body.
fn read_body((reader, headers): (&mut impl BufRead, &[httparse::Header<'_>])) -> IoResult<Vec<u8>> {
    match (
        header(headers, "transfer-encoding"),
        header(headers, "content-length"),
    ) {
        (Some(coding), _) if coding.eq_ignore_ascii_case(b"chunked") => read_chunked(reader),
        (Some(_), _) => Err(malformed("the coding is unknown")),
        (None, Some(length)) => {
            let length = number(length).ok_or_else(|| malformed("the length is not a number"))?;
            let mut body = Vec::new();
            read_exactly((reader, length), &mut body)?;
            Ok(body)
        }
        // TLS says whether the end is the real one.
        (None, None) => {
            let mut body = Vec::new();
            reader.take(MAX_BODY + 1).read_to_end(&mut body)?;
            if body.len() as u64 > MAX_BODY {
                return Err(malformed("the answer is too large"));
            }
            Ok(body)
        }
    }
}

/// The value of a header.
fn header<'a>(headers: &[httparse::Header<'a>], name: &str) -> Option<&'a [u8]> {
    headers
        .iter()
        .find(|header| header.name.eq_ignore_ascii_case(name))
        .map(|header| header.value.trim_ascii())
}

/// Reads a number of digits only.
fn number(text: &[u8]) -> Option<u64> {
    std::str::from_utf8(text)
        .ok()
        .filter(|text| text.bytes().all(|byte| byte.is_ascii_digit()))?
        .parse()
        .ok()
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
    let body = read_body((reader, response.headers));
    Ok(Answer {
        status,
        retry_after: header(response.headers, "retry-after")
            .and_then(number)
            .map(Duration::from_secs),
        // Without a result, the status says enough.
        body: if status == 200 {
            body?
        } else {
            body.unwrap_or_default()
        },
    })
}

/// Sends a request on a connection and reads the answer.
fn ask((mut stream, request): (impl Read + Write, &[u8])) -> IoResult<Answer> {
    stream.write_all(request)?;
    stream.flush()?;
    read_answer(&mut BufReader::new(stream))
}

impl Https {
    /// Prepares a client. Nothing is sent yet.
    pub fn new(host: &'static str) -> Result<Self, SearchError> {
        let roots: RootCertStore = webpki_roots::TLS_SERVER_ROOTS.iter().cloned().collect();
        #[expect(
            deprecated,
            reason = "ring has no post-quantum key exchange, and the library that has one is much larger to build"
        )]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let config = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|error| SearchError::Failed(format!("TLS is not available: {error}")))?
            .with_root_certificates(roots)
            .with_no_client_auth();
        Ok(Self {
            host,
            tls: Arc::new(config),
        })
    }

    /// Puts TLS for the host over a connection.
    fn secure(&self, stream: Timed) -> IoResult<StreamOwned<ClientConnection, Timed>> {
        let name = ServerName::try_from(self.host).map_err(Error::other)?;
        let connection =
            ClientConnection::new(Arc::clone(&self.tls), name).map_err(Error::other)?;
        Ok(StreamOwned::new(connection, stream))
    }

    /// Sends a request to these addresses.
    fn ask_at(&self, (addresses, request): (&[SocketAddr], &[u8])) -> IoResult<Answer> {
        let stream = connect((addresses, Instant::now() + TIME))?;
        ask((self.secure(stream)?, request))
    }

    /// Sends a request to the host. `name` is who that is, for the error. The request is in no error and no log.
    pub fn ask(&self, (name, request): (&str, &[u8])) -> Result<Answer, SearchError> {
        (self.host, PORT)
            .to_socket_addrs()
            .and_then(|addresses| {
                let addresses: Vec<SocketAddr> = addresses.collect();
                self.ask_at((&addresses, request))
            })
            .map_err(|error| {
                tracing::debug!(%error, host = self.host, "cannot ask");
                SearchError::Failed(match error.kind() {
                    ErrorKind::TimedOut | ErrorKind::WouldBlock => format!("{name} took too long"),
                    ErrorKind::InvalidData => format!("{name}'s answer is not usable"),
                    _ => format!("{name} cannot be reached"),
                })
            })
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::thread::JoinHandle;

    use super::*;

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
        let got = ask((stream, b"hello"));
        (got, server.join().unwrap())
    }

    mod ask {
        use super::*;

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
        #[cfg_attr(
            windows,
            ignore = "under Wine the stand-in server's write of 3 MiB never ends after the client closes; unverified on Windows"
        )]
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

        #[test]
        fn keeps_the_body_of_an_error_if_it_can_and_the_time_to_wait() {
            let body = "HTTP/1.1 429 X\r\nRetry-After: 7\r\nContent-Length: 2\r\n\r\n{}";
            let want = Answer {
                status: 429,
                retry_after: Some(Duration::from_secs(7)),
                body: b"{}".to_vec(),
            };
            assert_eq!(exchange(body.as_bytes()).0.unwrap(), want);
            for wait in ["-1", "soon", "Sun, 13 Dec 2026 00:00:00 GMT", ""] {
                let cut =
                    format!("HTTP/1.1 503 X\r\nRetry-After: {wait}\r\nContent-Length: 9\r\n\r\n{{");
                let got = exchange(cut.as_bytes()).0.unwrap();
                assert_eq!(
                    (got.status, got.retry_after, got.body),
                    (503, None, Vec::new())
                );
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
            let error = super::ask((stream, b"a")).unwrap_err();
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
            assert!(super::ask((stream, b"a")).is_err());
            assert!(start.elapsed() < Duration::from_secs(2));
            trickle.join().unwrap();
        }
    }

    mod secure {
        use super::*;

        #[test]
        fn never_sends_the_request_to_a_server_without_tls() {
            let (address, server) = serve(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n".to_vec());
            let client = Https::new("search.example").unwrap();
            let got = client.ask_at((&[address], b"hunter2"));
            assert!(got.is_err());
            let asked = server.join().unwrap();
            assert!(!asked.contains("hunter2"), "{asked}");
            assert!(
                asked.contains("search.example"),
                "the greeting names the host"
            );
        }
    }
}
