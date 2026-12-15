//! The CPU mode, `--gpu none`: the whole model on the CPU, from the same pack, behind the same [`crate::backend::Runner`].
//!
//! The owner decided on 2026-12-14 that Gravel has a CPU-only mode, for the same single model. See
//! `docs/spec/cpu-mode.md`.
//!
//! - [`CpuRunner`]: loads the model into RAM and runs one sequence at a time, with prefix reuse.
//! - [`CpuPlan`]: what it takes of the RAM, checked before anything is read.
//!
//! Everything runs on the engine's thread and the pool of `gravel_cpu`, whose CPUs come from `gravel_cpu::topology`:
//! performance cores only, and never the core of CPU 0. The kernels with `unsafe` code are in `gravel_cpu`
//! (`dense`, `vector` and the expert tier's `partial`).

mod experts;
mod model;
mod plan;
mod routed;
mod runner;
mod sample;
mod state;
mod weights;

pub use model::CpuTimes;
pub use plan::{CpuError, CpuPlan, CpuRequest};
pub use runner::{CpuRunner, plan, request};
