//! Errors as the client sees them, in the shape of each API.

use gravel_metrics::Outcome;
use serde_json::{Value, json};

use crate::backend::BackendError;

/// The API whose conventions a response follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dialect {
    /// `OpenAI`.
    OpenAi,
    /// Anthropic.
    Anthropic,
}

/// The class of an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ErrorKind {
    /// A malformed or unsupported request.
    Invalid,
    /// A missing or wrong API key.
    Authentication,
    /// A request that a website made.
    Forbidden,
    /// An unknown path.
    NotFound,
    /// A known path with the wrong method.
    MethodNotAllowed,
    /// The client took too long to send the request.
    Timeout,
    /// A body over the limit.
    TooLarge,
    /// A head over the limit.
    HeadTooLarge,
    /// A transfer coding the server does not implement.
    NotImplemented,
    /// No capacity now.
    Overloaded,
    /// Too many requests in a short time.
    RateLimited,
    /// A server that this one asked gave no usable answer.
    Upstream,
    /// A failure of the server or backend.
    Internal,
}

/// An error to send to the client.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ApiError {
    /// The class.
    pub kind: ErrorKind,
    /// The message, which never holds a secret.
    pub message: String,
    /// The request field at fault.
    pub param: Option<String>,
    /// `OpenAI`'s machine-readable code.
    pub code: Option<&'static str>,
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ApiError {}

impl ApiError {
    /// Creates an error of a kind.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            param: None,
            code: None,
        }
    }

    /// Creates an invalid request error about a field.
    pub fn invalid(param: &str, message: impl Into<String>) -> Self {
        Self {
            param: Some(param.to_owned()),
            ..Self::new(ErrorKind::Invalid, message)
        }
    }

    /// Creates an invalid request error about a field that the server does not support.
    pub fn unsupported(param: &str, message: impl Into<String>) -> Self {
        Self {
            code: Some("unsupported_parameter"),
            ..Self::invalid(param, message)
        }
    }

    /// The HTTP status in a dialect.
    pub fn status(&self, dialect: Dialect) -> u16 {
        match (self.kind, dialect) {
            (ErrorKind::Invalid, _) => 400,
            (ErrorKind::Authentication, _) => 401,
            (ErrorKind::Forbidden, _) => 403,
            (ErrorKind::NotFound, _) => 404,
            (ErrorKind::MethodNotAllowed, _) => 405,
            (ErrorKind::Timeout, _) => 408,
            (ErrorKind::TooLarge, _) => 413,
            (ErrorKind::RateLimited, _) => 429,
            (ErrorKind::HeadTooLarge, _) => 431,
            (ErrorKind::Internal, _) => 500,
            (ErrorKind::NotImplemented, _) => 501,
            (ErrorKind::Upstream, _) => 502,
            (ErrorKind::Overloaded, Dialect::OpenAi) => 503,
            (ErrorKind::Overloaded, Dialect::Anthropic) => 529,
        }
    }

    /// The metric outcome.
    pub fn outcome(&self) -> Outcome {
        match self.kind {
            ErrorKind::Invalid
            | ErrorKind::NotFound
            | ErrorKind::MethodNotAllowed
            | ErrorKind::Timeout
            | ErrorKind::NotImplemented => Outcome::Invalid,
            ErrorKind::Authentication | ErrorKind::Forbidden => Outcome::Unauthorized,
            ErrorKind::TooLarge | ErrorKind::HeadTooLarge => Outcome::TooLarge,
            ErrorKind::Overloaded | ErrorKind::RateLimited => Outcome::Overloaded,
            ErrorKind::Internal | ErrorKind::Upstream => Outcome::Error,
        }
    }

    /// The error's `type` string in a dialect.
    fn type_name(&self, dialect: Dialect) -> &'static str {
        match (self.kind, dialect) {
            (ErrorKind::Authentication, _) => "authentication_error",
            (ErrorKind::Forbidden, Dialect::Anthropic) => "permission_error",
            (ErrorKind::NotFound, Dialect::Anthropic) => "not_found_error",
            (ErrorKind::TooLarge | ErrorKind::HeadTooLarge, Dialect::Anthropic) => {
                "request_too_large"
            }
            (ErrorKind::Timeout, Dialect::Anthropic) => "timeout_error",
            (ErrorKind::Overloaded, Dialect::Anthropic) => "overloaded_error",
            (ErrorKind::RateLimited, _) => "rate_limit_error",
            (
                ErrorKind::Internal | ErrorKind::NotImplemented | ErrorKind::Upstream,
                Dialect::Anthropic,
            ) => "api_error",
            (
                ErrorKind::Overloaded | ErrorKind::Internal | ErrorKind::Upstream,
                Dialect::OpenAi,
            ) => "server_error",
            _ => "invalid_request_error",
        }
    }

    /// The error body in a dialect.
    pub fn body(&self, (dialect, request_id): (Dialect, &str)) -> Value {
        let kind = self.type_name(dialect);
        match dialect {
            Dialect::OpenAi => json!({
                "error": {
                    "message": self.message,
                    "type": kind,
                    "param": self.param,
                    "code": self.code,
                }
            }),
            Dialect::Anthropic => json!({
                "type": "error",
                "error": {"type": kind, "message": self.message},
                "request_id": request_id,
            }),
        }
    }
}

impl From<&BackendError> for ApiError {
    fn from(error: &BackendError) -> Self {
        let message = error.to_string();
        match error {
            BackendError::InvalidRequest { param, .. } => Self {
                param: param.clone(),
                ..Self::new(ErrorKind::Invalid, message)
            },
            BackendError::ContextLengthExceeded(_) => Self {
                code: Some("context_length_exceeded"),
                ..Self::new(ErrorKind::Invalid, message)
            },
            BackendError::Overloaded(_) => Self::new(ErrorKind::Overloaded, message),
            BackendError::Cancelled | BackendError::Internal(_) => {
                Self::new(ErrorKind::Internal, message)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod body {
        use super::*;

        #[test]
        fn has_the_openai_shape() {
            let error = ApiError::unsupported("n", "n must be 1");
            assert_eq!(
                error.body((Dialect::OpenAi, "req")),
                json!({"error": {
                    "message": "n must be 1",
                    "type": "invalid_request_error",
                    "param": "n",
                    "code": "unsupported_parameter",
                }})
            );
        }

        #[test]
        fn has_the_anthropic_shape() {
            let error = ApiError::new(ErrorKind::Overloaded, "busy");
            assert_eq!(
                error.body((Dialect::Anthropic, "req")),
                json!({
                    "type": "error",
                    "error": {"type": "overloaded_error", "message": "busy"},
                    "request_id": "req",
                })
            );
        }
    }

    mod status {
        use super::*;

        #[test]
        fn overload_differs_by_dialect() {
            let error = ApiError::new(ErrorKind::Overloaded, "busy");
            assert_eq!(error.status(Dialect::OpenAi), 503);
            assert_eq!(error.status(Dialect::Anthropic), 529);
        }
    }

    mod from {
        use super::*;

        #[test]
        fn context_overflow_keeps_the_openai_code() {
            let error = ApiError::from(&BackendError::ContextLengthExceeded("too long".into()));
            assert_eq!(error.kind, ErrorKind::Invalid);
            assert_eq!(error.code, Some("context_length_exceeded"));
        }

        #[test]
        fn invalid_request_keeps_the_param() {
            let error = ApiError::from(&BackendError::InvalidRequest {
                message: "bad".into(),
                param: Some("tools".into()),
            });
            assert_eq!(error.param.as_deref(), Some("tools"));
        }
    }
}
