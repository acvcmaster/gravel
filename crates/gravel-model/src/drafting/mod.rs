//! Scalar CPU references of the two drafters; see `docs/spec/drafting.md`.
//!
//! They are for comparing kernels with and follow the style and the rounding of [`crate::reference`], whose blocks
//! the MTP layer is made of. Nothing but tests and tools should use them, except for [`quantize`], which the engine
//! loads the MTP layer's experts with.

mod dflash;
mod mtp;
pub mod quantize;

#[cfg(test)]
mod real_tests;

pub use dflash::{
    BLOCK_ROWS, CANDIDATES, Candidates, ContextState, Dflash, FEATURE_WIDTH, MASK_TOKEN,
    TAPPED_LAYERS, WINDOW_CELLS,
};
pub use mtp::{ExpertFormat, Mtp, MtpState, MtpStep};
