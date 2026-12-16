//! The model on the Mac's GPU through MLX, from a pack of `mlx-affine4` (`docs/spec/macos.md`). macOS with the `mlx`
//! feature only.
//!
//! [`MlxModel`] runs one token at a time at short context: all 40 layers, the n-gram block, GDN's recurrence, QSA over
//! every cell (no indexer selection, which only matters past 2,048 cells), and the routed experts read from the pack for
//! each token after the router's choice is read back. It is the forward pass that the KL and top-1 checks run
//! (milestone M-b); the decode loop, the prompt path and the expert cache come after.

mod model;

pub use model::{AppleError, MlxModel, SHORT_CONTEXT};
