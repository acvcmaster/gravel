//! Safe wrappers over the CUDA driver API and AMD's HIP runtime, NVML, pinned memory, direct file I/O, and the operating system.

#![allow(
    unsafe_code,
    reason = "this crate is one of the two allowed to hold unsafe code"
)]

pub mod code_object;
pub mod cuda;
pub mod direct_io;
mod dynamic;
pub mod hip;
pub mod host_memory;
pub mod machine;
#[cfg(all(target_os = "macos", feature = "mlx"))]
pub mod mlx;
pub mod nvml;
pub mod pinned;
pub mod staging;

pub mod file;
mod platform;
pub mod random;
pub mod signals;
pub mod stdout;
