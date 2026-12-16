//! The listener: configuration, the accept loop, the connection limit and shutdown.

use std::fmt;
use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use gravel_metrics::{Api, HISTORY_STEP, History, Outcome, Registry};

use crate::backend::Backend;
use crate::connection;
use crate::error::{ApiError, Dialect, ErrorKind};
use crate::http::{ResponseHead, linger_close};
use crate::replay::Replays;
use crate::search::{Gate, WebSearch};

/// The most connection-refusing threads at once. Further refused connections are just closed.
const MAX_REFUSERS: usize = 16;

/// An API key. Its `Debug` output is redacted, so no log can print it.
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKey(String);

impl ApiKey {
    /// Wraps a key.
    #[must_use]
    pub fn new(key: impl Into<String>) -> Self {
        Self(key.into())
    }

    /// Compares with a candidate in time that does not depend on where they differ.
    pub(crate) fn matches(&self, candidate: &[u8]) -> bool {
        let expected = self.0.as_bytes();
        let difference = expected.iter().enumerate().fold(
            expected.len() ^ candidate.len(),
            |so_far, (index, byte)| {
                so_far | usize::from(byte ^ candidate.get(index).copied().unwrap_or(0))
            },
        );
        difference == 0
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey(<redacted>)")
    }
}

/// The server's settings.
#[derive(Clone, Debug)]
pub struct ServerConfig {
    /// The address to bind. Defaults to loopback only.
    pub addr: SocketAddr,
    /// If set, every `/v1/*` request needs this key, as a bearer token or in `x-api-key`.
    /// `/healthz`, `/metrics`, `/metrics/history` and the web page stay public.
    pub api_key: Option<ApiKey>,
    /// Whether to serve the web page at `/`.
    pub web_ui: bool,
    /// Who searches the web for the page. `None` means that there is no search, and nothing leaves the machine.
    pub web_search: Option<Arc<dyn WebSearch>>,
    /// The most connections at once. Further ones get a 503.
    pub max_connections: usize,
    /// The most bytes in a request head.
    pub max_head_bytes: usize,
    /// The most bytes in a decoded request body.
    pub max_body_bytes: usize,
    /// How long an idle connection stays open between requests.
    pub idle_timeout: Duration,
    /// How long a client may take to send one request.
    pub request_timeout: Duration,
    /// How long one write may block before the client counts as gone.
    pub write_timeout: Duration,
    /// How often a silent event stream gets a keep-alive frame.
    pub keepalive_interval: Duration,
    /// The socket read timeout, which bounds how late the shutdown flag and the end of a request
    /// are noticed. A disconnect is noticed at once regardless.
    pub poll_interval: Duration,
    /// How long a client may stay away from a resumable stream. After that its generation is cancelled, or
    /// its answer forgotten.
    pub resume_window: Duration,
    /// The most bytes of finished resumable streams to keep. The oldest go first.
    pub resume_bytes: usize,
    /// How long [`ServerHandle::shutdown`] waits for connections to end.
    pub shutdown_timeout: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080),
            api_key: None,
            web_ui: true,
            web_search: None,
            max_connections: 256,
            max_head_bytes: 64 * 1024,
            max_body_bytes: 64 * 1024 * 1024,
            idle_timeout: Duration::from_secs(75),
            request_timeout: Duration::from_secs(60),
            write_timeout: Duration::from_secs(30),
            keepalive_interval: Duration::from_secs(15),
            poll_interval: Duration::from_millis(50),
            resume_window: Duration::from_secs(300),
            resume_bytes: 64 << 20,
            shutdown_timeout: Duration::from_secs(5),
        }
    }
}

/// A failure to start the server.
#[derive(Debug, thiserror::Error)]
pub enum ServerError {
    /// The address could not be bound.
    #[error("cannot bind {addr}: {source}")]
    Bind {
        /// The address.
        addr: SocketAddr,
        /// The cause.
        source: io::Error,
    },
    /// A setting cannot be honoured.
    #[error("invalid server configuration: {0}")]
    Config(String),
    /// A socket or thread operation failed.
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// What a server needs to start.
#[derive(Clone)]
pub struct ServerParts {
    /// The settings.
    pub config: ServerConfig,
    /// The engine.
    pub backend: Arc<dyn Backend>,
    /// The metrics, shared with the engine.
    pub metrics: Arc<Registry>,
}

/// The state every connection thread shares.
pub(crate) struct Shared {
    /// The settings.
    pub config: ServerConfig,
    /// The engine.
    pub backend: Arc<dyn Backend>,
    /// The metrics.
    pub metrics: Arc<Registry>,
    /// The samples of the metrics that the web page draws, for the life of the process.
    pub history: History,
    /// When the server was bound. The times of the history count from here.
    pub started: Instant,
    /// The streams that clients can come back to.
    pub replays: Replays,
    /// The web search, if there is one.
    pub search: Option<Arc<Gate>>,
    /// Raised when the server shuts down.
    pub shutdown: AtomicBool,
    /// The open connections.
    active: AtomicUsize,
    /// The threads refusing connections.
    refusers: AtomicUsize,
    /// The next request sequence number.
    next_id: AtomicU64,
    /// Separates the ids of this run from those of earlier ones.
    boot: u64,
}

impl Shared {
    /// A new id, unique across restarts, for correlation rather than secrecy.
    pub fn new_id(&self) -> String {
        let sequence = self.next_id.fetch_add(1, Ordering::Relaxed);
        format!("{:012x}{sequence:08x}", self.boot & 0xffff_ffff_ffff)
    }

    /// When the server was bound, in seconds since 1970, to the microsecond. It tells this process from the next.
    #[allow(
        clippy::cast_precision_loss,
        reason = "microseconds since 1970 stay below 2^53 until the year 2255"
    )]
    pub fn boot_seconds(&self) -> f64 {
        self.boot as f64 / 1e6
    }
}

/// Decrements a counter when dropped, even if the thread panics.
struct CountGuard(Arc<Shared>, fn(&Shared) -> &AtomicUsize);

impl Drop for CountGuard {
    fn drop(&mut self) {
        (self.1)(&self.0).fetch_sub(1, Ordering::Relaxed);
    }
}

/// A bound, not yet serving server.
pub struct Server {
    /// The listening socket.
    listener: TcpListener,
    /// The shared state.
    shared: Arc<Shared>,
}

impl Server {
    /// Binds the configured address.
    ///
    /// # Errors
    /// Returns an error if a limit is zero or the address cannot be bound.
    pub fn bind(parts: ServerParts) -> Result<Self, ServerError> {
        let ServerParts {
            config,
            backend,
            metrics,
        } = parts;
        if config.max_connections == 0 {
            return Err(ServerError::Config(
                "max_connections must be at least 1".to_owned(),
            ));
        }

        if config.poll_interval.is_zero() {
            return Err(ServerError::Config(
                "poll_interval must not be zero".to_owned(),
            ));
        }

        let listener = TcpListener::bind(config.addr).map_err(|source| ServerError::Bind {
            addr: config.addr,
            source,
        })?;
        if !config.addr.ip().is_loopback() && config.api_key.is_none() {
            tracing::warn!(
                addr = %config.addr,
                "listening beyond loopback without an API key"
            );
        }

        let boot = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| {
                u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX)
            });
        Ok(Self {
            listener,
            shared: Arc::new(Shared {
                search: config.web_search.clone().map(Gate::new),
                config,
                backend,
                metrics,
                history: History::new(),
                started: Instant::now(),
                replays: Replays::default(),
                shutdown: AtomicBool::new(false),
                active: AtomicUsize::new(0),
                refusers: AtomicUsize::new(0),
                next_id: AtomicU64::new(0),
                boot,
            }),
        })
    }

    /// The bound address, which tells the port when the configured one was 0.
    ///
    /// # Errors
    /// Returns an error if the socket cannot report it.
    pub fn local_addr(&self) -> Result<SocketAddr, ServerError> {
        Ok(self.listener.local_addr()?)
    }

    /// Serves on the current thread until the handle of [`Self::spawn`] shuts it down, which for a
    /// server started with this method means forever.
    pub fn run(self) {
        let history = keep_history(&self.shared);
        accept_loop(&self.listener, &self.shared);
        // The history thread holds the shared state, and so the engine: it ends before this does.
        if let Some(history) = history {
            history.thread().unpark();
            if history.join().is_err() {
                tracing::warn!("the thread of the metrics history panicked");
            }
        }
    }

    /// Serves on a new thread.
    ///
    /// # Errors
    /// Returns an error if the thread cannot start or the address cannot be read.
    pub fn spawn(self) -> Result<ServerHandle, ServerError> {
        let addr = self.local_addr()?;
        let shared = Arc::clone(&self.shared);
        let thread = std::thread::Builder::new()
            .name("gravel-accept".to_owned())
            .spawn(move || self.run())?;
        Ok(ServerHandle {
            addr,
            running: Some((thread, shared)),
        })
    }
}

/// Controls a running server. Dropping it shuts the server down.
pub struct ServerHandle {
    /// The bound address.
    addr: SocketAddr,
    /// The accept thread and the shared state, until shutdown.
    running: Option<(JoinHandle<()>, Arc<Shared>)>,
}

impl ServerHandle {
    /// The bound address.
    #[must_use]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Stops accepting, cancels what is generating and waits for connections to end, for a bounded
    /// time. The accept and history threads have ended when it returns, so the engine is dropped then
    /// unless a connection outlives the wait.
    pub fn shutdown(&mut self) {
        let Some((thread, shared)) = self.running.take() else {
            return;
        };
        shared.shutdown.store(true, Ordering::Relaxed);
        // The accept call only returns for a connection, so make one.
        let wake = if self.addr.ip().is_unspecified() {
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), self.addr.port())
        } else {
            self.addr
        };
        let _ = TcpStream::connect_timeout(&wake, Duration::from_secs(1));
        let _ = thread.join();
        let start = Instant::now();
        let limit = shared.config.shutdown_timeout;
        while shared.active.load(Ordering::Relaxed) > 0 && start.elapsed() < limit {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Starts the thread that samples the metrics for the web page every [`HISTORY_STEP`], whether a page is open or not.
/// A sample takes well under a millisecond (about 180 µs with two cards, measured 2026-12-14), and the thread sleeps
/// between them, parked, so that shutdown can wake it: it ends when it is unparked after shutdown.
fn keep_history(shared: &Arc<Shared>) -> Option<JoinHandle<()>> {
    let shared = Arc::clone(shared);
    let spawned = std::thread::Builder::new()
        .name("gravel-history".to_owned())
        .spawn(move || {
            let mut due = Instant::now();
            while !shared.shutdown.load(Ordering::Relaxed) {
                let at = shared.started.elapsed().as_secs_f64();
                shared.history.record((&shared.metrics, at));
                // A late sample is not made up for.
                let now = Instant::now();
                due += HISTORY_STEP;
                if due <= now {
                    due = now + HISTORY_STEP;
                }

                // Parking may end early, so it waits again until the step is due or shutdown.
                std::iter::repeat_with(Instant::now)
                    .take_while(|now| *now < due && !shared.shutdown.load(Ordering::Relaxed))
                    .for_each(|now| std::thread::park_timeout(due - now));
            }
        });
    spawned
        .inspect_err(|error| {
            tracing::warn!(%error, "cannot start the thread of the metrics history");
        })
        .ok()
}

/// Accepts connections until shutdown.
fn accept_loop(listener: &TcpListener, shared: &Arc<Shared>) {
    for accepted in listener.incoming() {
        if shared.shutdown.load(Ordering::Relaxed) {
            return;
        }

        match accepted {
            Ok(stream) => admit(stream, shared),
            Err(error) => {
                // Usually out of file descriptors: back off rather than spin.
                tracing::warn!(%error, "accept failed");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

/// Starts a thread for a connection, or refuses the connection at the limit.
fn admit(stream: TcpStream, shared: &Arc<Shared>) {
    let previous = shared.active.fetch_add(1, Ordering::Relaxed);
    let guard = CountGuard(Arc::clone(shared), |shared| &shared.active);
    if previous >= shared.config.max_connections {
        drop(guard);
        refuse(stream, shared);
        return;
    }

    let thread_shared = Arc::clone(shared);
    let spawned = std::thread::Builder::new()
        .name("gravel-conn".to_owned())
        .spawn(move || {
            let _guard = guard;
            connection::serve(&thread_shared, &stream);
        });
    if let Err(error) = spawned {
        tracing::warn!(%error, "cannot start a connection thread");
    }
}

/// Answers a connection over the limit with a 503 from a short-lived thread, as closing right away
/// could reset the connection before the client reads the answer.
fn refuse(stream: TcpStream, shared: &Arc<Shared>) {
    shared
        .metrics
        .count_request((Api::Other, Outcome::Overloaded));
    if shared.refusers.fetch_add(1, Ordering::Relaxed) >= MAX_REFUSERS {
        shared.refusers.fetch_sub(1, Ordering::Relaxed);
        return;
    }

    let guard = CountGuard(Arc::clone(shared), |shared| &shared.refusers);
    let id = shared.new_id();
    let poll = shared.config.poll_interval;
    let spawned = std::thread::Builder::new()
        .name("gravel-refuse".to_owned())
        .spawn(move || {
            let _guard = guard;
            let _ = stream.set_read_timeout(Some(poll));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
            let error = ApiError::new(ErrorKind::Overloaded, "too many open connections");
            let body = error.body((Dialect::OpenAi, &id)).to_string();
            let head = ResponseHead {
                status: error.status(Dialect::OpenAi),
                content_type: "application/json",
                close: true,
                request_id: &id,
                allow: None,
                stream_id: None,
                extra: "",
            };
            let _ = head.write_full((&stream, body.as_bytes(), false));
            linger_close(&stream);
        });
    if let Err(error) = spawned {
        tracing::warn!(%error, "cannot start a refusing thread");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod matches {
        use super::*;

        #[test]
        fn accepts_only_the_exact_key() {
            let key = ApiKey::new("secret");
            assert!(key.matches(b"secret"));
            assert!(!key.matches(b"secre"));
            assert!(!key.matches(b"secret1"));
            assert!(!key.matches(b"Secret"));
            assert!(!key.matches(b""));
        }

        #[test]
        fn does_not_match_a_prefix_padded_with_zeros() {
            assert!(!ApiKey::new("a\0").matches(b"a"));
        }
    }

    mod debug {
        use super::*;

        #[test]
        fn never_prints_the_key() {
            let config = ServerConfig {
                api_key: Some(ApiKey::new("hunter2")),
                ..ServerConfig::default()
            };
            let text = format!("{config:?}");
            assert!(!text.contains("hunter2"), "{text}");
            assert!(text.contains("<redacted>"));
        }
    }

    mod default {
        use super::*;

        #[test]
        fn binds_loopback_only() {
            assert!(ServerConfig::default().addr.ip().is_loopback());
        }
    }

    mod shutdown {
        use super::*;
        use crate::mock::MockBackend;

        #[test]
        fn has_dropped_the_backend_when_it_returns() {
            let backend = Arc::new(MockBackend::new());
            let weak = Arc::downgrade(&backend);
            let server = Server::bind(ServerParts {
                config: ServerConfig {
                    addr: "127.0.0.1:0".parse().unwrap(),
                    ..ServerConfig::default()
                },
                backend,
                metrics: Arc::new(Registry::new()),
            })
            .unwrap();
            let mut handle = server.spawn().unwrap();
            // The history thread has taken its first sample and waits for the next, a second away.
            std::thread::sleep(Duration::from_millis(100));
            let start = Instant::now();
            handle.shutdown();
            assert!(weak.upgrade().is_none(), "the backend outlived shutdown");
            assert!(start.elapsed() < HISTORY_STEP / 2, "{:?}", start.elapsed());
        }
    }
}
