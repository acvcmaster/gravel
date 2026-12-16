//! Signals, through `signal-hook`.

use std::io;

/// `SIGHUP`.
pub(crate) const HANG_UP: i32 = libc::SIGHUP;
/// `SIGINT`.
pub(crate) const INTERRUPT: i32 = libc::SIGINT;
/// `SIGTERM`.
pub(crate) const TERMINATE: i32 = libc::SIGTERM;

/// Signals that are delivered to [`Self::wait`] instead of ending the process.
pub(crate) struct Signals(signal_hook::iterator::Signals);

impl Signals {
    /// Catches these signals from now on.
    pub(crate) fn new(signals: &[i32]) -> io::Result<Self> {
        signal_hook::iterator::Signals::new(signals).map(Self)
    }

    /// Blocks until one of them arrives, and returns it. `None` if no more can arrive.
    pub(crate) fn wait(&mut self) -> Option<i32> {
        self.0.forever().next()
    }
}
