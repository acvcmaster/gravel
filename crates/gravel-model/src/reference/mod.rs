//! The scalar CPU reference model; see `docs/spec/text-decoder.md`.
//!
//! A slow, scalar, safe text decoder that later GPU and CPU kernels are compared against. It is
//! the one place where dimensions are runtime values ([`Shape`]), so that it also runs the tiny
//! random models under `tests/golden/`. Tokens are fed one at a time through a [`State`]: no
//! batching, MTP or vision.
//!
//! The blocks and their states are public, so that each kernel can be compared with its own block on
//! identical inputs. Nothing but tests and tools should use this module.
//!
//! # Rounding
//!
//! Hugging Face runs this model in BF16, and on CPU every BF16 operation behaves as "compute in
//! fp32, then round to BF16" (measured, see `tools/golden/README.md`). Each operation here mirrors
//! that through [`Precision`]: values are carried as `f32` and rounded wherever the Hugging Face
//! graph produces a BF16 tensor. Sums accumulate in `f64`, so a result does not depend on the
//! order of its terms.
//!
//! The one deliberate difference is the softmax, which here is exact and then rounded once. torch
//! rounds to fp32 first, in a way that depends on input order, and so can pick either side of a
//! BF16 midpoint. See "Where HF and the reference may differ" in the spec.

mod attention;
mod error;
mod hyper;
mod math;
mod model;
mod moe;
mod ngram;
mod ple;
mod shape;
mod variation;
mod weights;

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod real_tests;

pub use attention::{Gdn, GdnState, Qsa, QsaState};
pub use error::Error;
pub use hyper::{GatedResidual, Mixed};
pub use math::{Precision, RmsNorm, Rope, Rotation, bf16_round};
pub use model::{ReferenceModel, State, StepRow, Trace};
pub use moe::{Moe, Routing};
pub use ngram::NgramHash;
pub use ple::{Ple, PleState};
pub use shape::{ExpertActivations, Shape};
pub use variation::Variation;
pub use weights::{ExpertWeights, Matrix, Nvfp4Weights, PlainWeights, Tensor, Weights};
