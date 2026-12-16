//! Whether the reader of stdout is gone: not found out on macOS.
//!
//! `poll` on the writing end of a pipe whose reader closed does not report a hang-up on every macOS version, and a
//! wrong answer would stop an answer that someone still reads. So, as on Windows, this says it cannot tell, and a
//! closed pipe is noticed at the next write.

/// Returns false at once: macOS cannot tell reliably.
pub(crate) fn wait_until_reader_gone() -> bool {
    false
}
