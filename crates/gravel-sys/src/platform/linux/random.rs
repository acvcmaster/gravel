//! Random bytes from `/dev/urandom`.

use std::io::Read;

/// Fills `buffer` from `/dev/urandom`.
pub(crate) fn fill(buffer: &mut [u8]) -> std::io::Result<()> {
    std::fs::File::open("/dev/urandom")?.read_exact(buffer)
}
