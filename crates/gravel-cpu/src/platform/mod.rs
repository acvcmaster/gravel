//! The operating system under [`crate::topology`] and [`crate::pool`]: Linux, Windows or macOS, chosen when compiling.
//! All sides have the same items with the same signatures.

#[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
compile_error!("Gravel runs on Linux, Windows and macOS only");

pub(crate) mod perf_levels;
pub(crate) mod records;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub(crate) use linux::*;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub(crate) use windows::*;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
pub(crate) use macos::*;
