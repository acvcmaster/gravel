//! Logs to stderr, except while the terminal UI owns the screen.

use std::io::{self, IsTerminal as _, Write};
use std::sync::atomic::{AtomicBool, Ordering};

/// Whether the terminal UI owns the screen.
static MUTED: AtomicBool = AtomicBool::new(false);

/// Starts logging.
pub fn init() {
    let color = io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    tracing_subscriber::fmt()
        .with_writer(writer)
        .with_ansi(color)
        .with_target(false)
        .without_time()
        .init();
}

/// Where the next line goes. A log on the UI's screen would garble it, so it is dropped then, unless
/// stderr goes elsewhere.
fn writer() -> Box<dyn Write> {
    if MUTED.load(Ordering::Relaxed) && io::stderr().is_terminal() {
        return Box::new(io::sink());
    }

    Box::new(io::stderr())
}

/// Stops or resumes logging to the terminal.
pub fn mute(muted: bool) {
    MUTED.store(muted, Ordering::Relaxed);
}
