//! AVX2 and AVX-VNNI kernels for routed experts held in system RAM, and their worker pool.

#![allow(
    unsafe_code,
    reason = "this crate is one of the two allowed to hold unsafe code"
)]
