//! AVX2 and AVX-VNNI kernels for routed experts held in system RAM, and their worker pool.
//!
//! - [`pool`]: the fixed worker pool, in which the caller joins the work.
//! - [`topology`]: the P-core and E-core layout and the pinning policy.

#![allow(
    unsafe_code,
    reason = "this crate is one of the two allowed to hold unsafe code"
)]

pub mod pool;
pub mod topology;

pub use pool::{Item, PoolConfig, PoolError, WorkerPool};
pub use topology::{CoreOrder, Topology, TopologyError};
