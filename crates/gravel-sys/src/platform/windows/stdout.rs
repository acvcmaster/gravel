//! Whether the reader of stdout is gone: Windows cannot wait for that on a pipe without writing to it.

/// Returns false at once: this cannot be found out on Windows. A write to a pipe whose reader is gone still fails, so
/// a command notices at its next write.
pub(crate) fn wait_until_reader_gone() -> bool {
    false
}
