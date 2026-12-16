//! Sessions, decode and prompt pipelines, expert tiers, drafters, sampling, and slots.

#![forbid(unsafe_code)]

#[cfg(all(target_os = "macos", feature = "mlx"))]
pub mod apple;
pub mod backend;
pub mod cpu;
pub mod decode;
pub mod doctor;
pub mod draft;
pub mod experts;
pub mod ngram;
pub mod ram;
pub mod response;
pub mod vision;
