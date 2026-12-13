//! Serves the mock backend, for the end-to-end checks with the official SDKs.
//!
//! Usage: `mock_server [PORT] [--web-search exa | --no-web-search]`. `GRAVEL_API_KEY`, if set, turns on authentication. Prints
//! `listening on ADDR`, flushed, once it accepts connections. It generates nothing real, and its
//! GPU metrics are made-up values to exercise the exposition. The web search is made up too and uses no network. It
//! claims to be `ddg`, or `exa` with the option.

use std::io::Write as _;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;

use gravel_metrics::{GpuSnapshot, Registry};
use gravel_server::mock::{MockBackend, MockSearch};
use gravel_server::{
    ApiKey, SearchProvider, Server, ServerConfig, ServerError, ServerParts, WebSearch,
};

fn main() -> Result<(), ServerError> {
    let port = std::env::args()
        .nth(1)
        .and_then(|port| port.parse().ok())
        .unwrap_or(0);
    let has = |wanted: &str| std::env::args().any(|argument| argument == wanted);
    let provider = if has("exa") {
        SearchProvider::Exa
    } else {
        SearchProvider::Ddg
    };
    let metrics = Arc::new(Registry::new());
    metrics.record_gpu(&GpuSnapshot {
        gpu: 0,
        utilization_percent: 12.5,
        power_watts: 42.0,
        ..GpuSnapshot::default()
    });
    let server = Server::bind(ServerParts {
        config: ServerConfig {
            addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port),
            web_search: (!has("--no-web-search"))
                .then(|| Arc::new(MockSearch { provider }) as Arc<dyn WebSearch>),
            api_key: std::env::var("GRAVEL_API_KEY").ok().map(ApiKey::new),
            ..ServerConfig::default()
        },
        backend: Arc::new(MockBackend::new()),
        metrics,
    })?;
    let addr = server.local_addr()?;
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "listening on {addr}")?;
    stdout.flush()?;
    drop(stdout);
    server.run();
    Ok(())
}
