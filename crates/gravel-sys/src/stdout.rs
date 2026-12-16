//! Whether anything still reads stdout.

use crate::platform;

/// Blocks until nothing reads stdout any more, as when `head` has enough. Returns false if that cannot be found out:
/// for a file, which this waits on until the process ends, and always on Windows, which has no such wait for a pipe.
#[must_use]
pub fn wait_until_reader_gone() -> bool {
    platform::stdout::wait_until_reader_gone()
}
