//! The operating system under [`crate::topology`] and [`crate::pool`]: Linux or Windows, chosen when compiling. Both
//! sides have the same items with the same signatures.

#[cfg(not(any(target_os = "linux", windows)))]
compile_error!("Gravel runs on Linux and Windows only");

pub(crate) mod records;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub(crate) use linux::*;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub(crate) use windows::*;
