//! AVX2 and AVX-VNNI kernels for routed experts held in system RAM, and their worker pool.
//!
//! - [`expert`]: the safe, checked batch API for `out = down·(silu(gate·x) * (up·x))`.
//! - [`Kernel`]: the variant picked once at startup, with a scalar reference.
//! - [`pool`]: the fixed worker pool, in which the caller joins the work.
//! - [`topology`]: the P-core and E-core layout and the pinning policy.

#![allow(
    unsafe_code,
    reason = "this crate is one of the two allowed to hold unsafe code"
)]

mod avx2;
pub mod expert;
pub mod format;
pub mod partial;
pub mod pool;
mod scalar;
mod tiled;
pub mod topology;

pub use expert::{
    Executor, ExpertError, ExpertJob, ExpertParts, ExpertScratch, ExpertTask, ExpertWeights,
    Kernel, KernelVariant, LayerJob, SplitJob, TokenInputs,
};
pub use partial::{ExpertRows, PartialExecutor, PartialJob, TiledExpert, tile_payload};
pub use pool::{Item, PoolConfig, PoolError, WorkerPool};
pub use topology::{CoreOrder, Topology, TopologyError};
