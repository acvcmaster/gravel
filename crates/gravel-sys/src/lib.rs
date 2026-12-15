//! Safe wrappers over the CUDA driver API, NVML, pinned memory, and direct file I/O.

#![allow(
    unsafe_code,
    reason = "this crate is one of the two allowed to hold unsafe code"
)]

pub mod cuda;
pub mod direct_io;
mod dynamic;
pub mod host_memory;
pub mod nvml;
pub mod pinned;
pub mod staging;
