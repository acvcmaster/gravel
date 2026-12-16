//! Linux: `io_uring`, `O_DIRECT`, sysfs, `/proc`, `mmap` and signals.

pub(crate) mod disk;
pub(crate) mod file;
pub(crate) mod library;
pub(crate) mod memory;
pub(crate) mod random;
pub(crate) mod ring;
pub(crate) mod signals;
pub(crate) mod stdout;
