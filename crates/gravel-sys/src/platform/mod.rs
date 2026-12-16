//! The operating system under the safe modules of this crate: Linux, Windows or macOS, chosen when compiling.
//!
//! Each side has the same items with the same signatures, so the modules above call `platform::...` and grow no
//! branches of their own. What each item does differently on each side is said where the item is.

#[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
compile_error!("Gravel runs on Linux, Windows and macOS only");

pub(crate) mod apple_records;
mod records;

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
