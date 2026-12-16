//! macOS on Apple Silicon: `pread` with `F_NOCACHE` from a pool of reader threads, `diskutil`, `host_statistics64`,
//! `mmap` and signals. See `docs/spec/macos.md`.

pub(crate) mod disk;
pub(crate) mod file;
pub(crate) mod library;
pub(crate) mod machine;
pub(crate) mod memory;
pub(crate) mod ring;
pub(crate) mod stdout;

/// Random bytes from `/dev/urandom`, which macOS has, as Linux does.
#[path = "../linux/random.rs"]
pub(crate) mod random;

/// Signals through `signal-hook`, with the same numbers as Linux.
#[path = "../linux/signals.rs"]
pub(crate) mod signals;
