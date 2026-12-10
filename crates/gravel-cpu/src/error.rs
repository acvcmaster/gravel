//! The failures of the expert API.

use crate::partial::KernelVariant;

/// A failure of the expert API.
#[derive(Clone, Debug, thiserror::Error, PartialEq, Eq)]
pub enum ExpertError {
    /// A tensor or buffer does not have the size its shape requires.
    #[error("{what} has {actual} elements, expected {expected}")]
    BadLength {
        /// The buffer that is wrong.
        what: &'static str,
        /// Its length.
        actual: usize,
        /// The required length.
        expected: usize,
    },
    /// A job has more tokens than its scratch was built for.
    #[error("{tokens} tokens exceed the scratch capacity of {capacity}")]
    TooManyTokens {
        /// Tokens in the job.
        tokens: usize,
        /// The capacity of the scratch.
        capacity: usize,
    },
    /// A job has no tokens.
    #[error("a job needs at least one token")]
    NoTokens,
    /// A token index or expert index is outside its table.
    #[error("{what} index {index} is outside a table of {len}")]
    BadIndex {
        /// Which index is wrong.
        what: &'static str,
        /// The index.
        index: usize,
        /// The size of the table.
        len: usize,
    },
    /// An input token, or the intermediate state of one, holds a NaN or an infinity.
    #[error("token {token} has a non-finite {stage} value")]
    NonFinite {
        /// The position of the token in the job.
        token: usize,
        /// `input` or `hidden`.
        stage: &'static str,
    },
    /// The requested kernel variant cannot run on this CPU.
    #[error("the {0:?} kernel needs CPU features this machine lacks")]
    Unsupported(KernelVariant),
}

/// Returns [`ExpertError::BadLength`] unless a length is the expected one.
pub(crate) fn check_len(
    (what, actual): (&'static str, usize),
    expected: usize,
) -> Result<(), ExpertError> {
    if actual != expected {
        return Err(ExpertError::BadLength {
            what,
            actual,
            expected,
        });
    }

    Ok(())
}
