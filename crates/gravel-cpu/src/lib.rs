//! The CPU tier of the routed experts: AVX2 and AVX-VNNI kernels on x86-64, NEON kernels on arm64, on tile-major NVFP4
//! weights, and their worker pool.
//!
//! - [`partial`]: the safe, checked API. One call runs a layer's missed experts and returns the weighted
//!   partial sum of each row.
//! - [`pool`]: the fixed worker pool, in which the caller joins the work.
//! - [`topology`]: the P-core and E-core layout, and which CPUs the engine's threads may use, on Linux and Windows.
//! - [`dense`] and [`vector`]: the dense layers and small kernels of the CPU mode, which runs the whole model here.

#![allow(
    unsafe_code,
    reason = "this crate is one of the two allowed to hold unsafe code"
)]

mod choice;
mod chunks;
pub mod dense;
mod error;
mod format;
pub mod partial;
mod platform;
pub mod pool;
mod tiled;
pub mod topology;
pub mod vector;

pub use choice::{ChoiceError, CpuChoice};
pub use dense::{DenseFormat, DenseMatrix, Product};
pub use error::ExpertError;
pub use partial::{
    ExpertRows, KernelVariant, PartialExecutor, PartialJob, TiledExpert, TokenInputs, tile_payload,
};
pub use pool::{Item, PoolConfig, PoolError, WorkerPool};
pub use topology::{Census, EngineCpus, Topology, TopologyError};
pub use vector::{DeltaStep, Simd};
