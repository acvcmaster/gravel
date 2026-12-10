//! Errors of the reference model.

use crate::safetensors;

/// What can go wrong while loading or running the reference model.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Reading the checkpoint failed.
    #[error(transparent)]
    Safetensors(#[from] safetensors::Error),
    /// The config file is missing, unreadable or lacks a field.
    #[error("invalid model config: {0}")]
    Config(String),
    /// A tensor differs from what the config implies.
    #[error("tensor {name}: {reason}")]
    Tensor {
        /// The tensor's name.
        name: String,
        /// What is wrong with it.
        reason: String,
    },
    /// A value derived from the config disagrees with the checkpoint's copy.
    #[error("{name} computed from the config is {computed:?}, the checkpoint has {stored:?}")]
    Derived {
        /// The buffer's name.
        name: String,
        /// The value computed here.
        computed: Vec<i64>,
        /// The value stored in the checkpoint.
        stored: Vec<i64>,
    },
    /// A saved state does not fit the model.
    #[error("saved state does not fit the model: {0}")]
    SavedState(String),
    /// A token is outside the vocabulary.
    #[error("token {token} is outside the vocabulary of {vocab}")]
    Token {
        /// The token.
        token: u32,
        /// The vocabulary size.
        vocab: usize,
    },
}
