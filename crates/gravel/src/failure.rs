//! Failures with their own exit code.

use gravel_server::BackendError;

/// A failure that the exit code tells apart. Any other error exits with 1.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum Failure {
    /// The command line asks for something that cannot be done.
    #[error("{0}")]
    Usage(String),
    /// The server could not be reached, or the connection was lost.
    #[error("{0}")]
    Connection(String),
    /// The server refused the request.
    #[error("{0}")]
    Request(String),
    /// The server failed.
    #[error("{0}")]
    Server(String),
    /// The user interrupted the command.
    #[error("interrupted")]
    Interrupted,
    /// A signal other than Ctrl+C ended the command; holds its number.
    #[error("ended by signal {0}")]
    Terminated(u8),
}

impl Failure {
    /// The exit code, as documented in the help of `gravel complete`.
    pub const fn code(&self) -> u8 {
        match self {
            Self::Usage(_) => 2,
            Self::Connection(_) => 3,
            Self::Request(_) => 4,
            Self::Server(_) => 5,
            Self::Interrupted => 130,
            Self::Terminated(signal) => 128_u8.saturating_add(*signal),
        }
    }

    /// Classifies a backend's error. `lost` tells that the connection failed, which the error itself
    /// cannot say.
    pub fn from_backend(error: &BackendError, lost: bool) -> Self {
        let message = error.to_string();
        match error {
            _ if lost => Self::Connection(message),
            BackendError::InvalidRequest { .. } | BackendError::ContextLengthExceeded(_) => {
                Self::Request(message)
            }
            BackendError::Cancelled => Self::Interrupted,
            BackendError::Overloaded(_) | BackendError::Internal(_) => Self::Server(message),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod from_backend {
        use super::*;

        #[test]
        fn keeps_the_classes_apart() {
            let internal = BackendError::Internal("x".to_owned());
            let codes = [
                Failure::from_backend(&internal, true).code(),
                Failure::from_backend(&BackendError::ContextLengthExceeded("x".into()), false)
                    .code(),
                Failure::from_backend(&internal, false).code(),
                Failure::from_backend(&BackendError::Overloaded("x".into()), false).code(),
                Failure::from_backend(&BackendError::Cancelled, false).code(),
            ];
            assert_eq!(codes, [3, 4, 5, 5, 130]);
        }
    }
}
