//! The signals that end a command: `SIGINT`, `SIGTERM` and `SIGHUP` on Linux, and on Windows the console's events
//! that stand for them.
//!
//! On Windows, Ctrl+C and Ctrl+Break are [`INTERRUPT`], closing the console window is [`HANG_UP`], and logging off or
//! shutting down is [`TERMINATE`]. Windows ends the process a few seconds after the last three in any case. The
//! numbers are those of Linux on both, so that exit codes (`128 + signal`) are the same.

use std::io;

use crate::platform;

/// `SIGHUP`: the terminal went away.
pub const HANG_UP: i32 = platform::signals::HANG_UP;
/// `SIGINT`: Ctrl+C.
pub const INTERRUPT: i32 = platform::signals::INTERRUPT;
/// `SIGTERM`: a request to end.
pub const TERMINATE: i32 = platform::signals::TERMINATE;

/// Signals that are caught and delivered to [`Self::wait`] instead of ending the process.
pub struct Signals(platform::signals::Signals);

impl Signals {
    /// Catches these signals from now on.
    ///
    /// # Errors
    ///
    /// The system's error, also for a number that is none of the three above on Windows.
    pub fn new(signals: &[i32]) -> io::Result<Self> {
        platform::signals::Signals::new(signals).map(Self)
    }

    /// Blocks until one of them arrives, and returns its number. `None` if no more can arrive.
    pub fn wait(&mut self) -> Option<i32> {
        self.0.wait()
    }
}
