//! Logs to stderr.

use std::io::{self, IsTerminal as _};

/// Starts logging.
pub fn init() {
    let color = io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    tracing_subscriber::fmt()
        .with_writer(io::stderr)
        .with_ansi(color)
        .with_target(false)
        .without_time()
        .init();
}
