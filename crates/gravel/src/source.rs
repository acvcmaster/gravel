//! Chooses where the model runs. This is the one place that knows there is more than one answer.

use std::sync::Arc;

use gravel_server::Backend;

use crate::cli::ServerArgs;
use crate::failure::Failure;
use crate::remote::{Endpoint, Key, Link, RemoteBackend, RemoteError};

/// The environment variable with the server's API key.
const KEY_VARIABLE: &str = "GRAVEL_API_KEY";

/// A choice that was checked, but not acted on yet.
#[derive(Debug)]
pub enum Selection {
    /// A running server. The in-process engine becomes another variant once it exists.
    Remote(Endpoint, Option<Key>),
}

/// A backend that is ready.
#[derive(Clone)]
pub struct Source {
    /// The backend.
    pub backend: Arc<dyn Backend>,
    /// Tells connection failures from others.
    pub link: Link,
}

impl Selection {
    /// Chooses from the arguments and the environment.
    pub fn from_args(args: &ServerArgs) -> Result<Self, Failure> {
        let Some(url) = &args.url else {
            return Err(Failure::Usage(
                "no server given, and running the model in this process is not available yet: \
                 pass --url or set GRAVEL_URL to use a running server"
                    .to_owned(),
            ));
        };
        let endpoint = Endpoint::parse(url).map_err(Failure::Usage)?;
        let key = match std::env::var(KEY_VARIABLE) {
            Ok(key) if key.is_empty() => None,
            Ok(key) => Some(Key::new(key).map_err(Failure::Usage)?),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err(Failure::Usage(format!("{KEY_VARIABLE} is not valid text")));
            }
        };
        Ok(Self::Remote(endpoint, key))
    }

    /// Makes the backend ready.
    pub fn open(self) -> Result<Source, Failure> {
        let Self::Remote(endpoint, key) = self;
        if key.is_some() && !is_loopback(&endpoint.host) {
            tracing::warn!(
                "sending the API key to {} over plain HTTP, which others on the network can read",
                endpoint.authority()
            );
        }

        let backend = RemoteBackend::connect((endpoint, key)).map_err(|error| match error {
            RemoteError::Connection(message) => Failure::Connection(message),
            RemoteError::Backend(error) => Failure::from_backend(&error, false),
        })?;
        Ok(Source {
            link: backend.link(),
            backend: Arc::new(backend),
        })
    }
}

/// Whether a host is this machine by its name or address.
fn is_loopback(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|address| address.is_loopback())
}

#[cfg(test)]
mod tests {
    use super::*;

    mod from_args {
        use super::*;

        #[test]
        fn refuses_to_run_without_a_server() {
            let failure = Selection::from_args(&ServerArgs { url: None }).unwrap_err();
            assert_eq!(failure.code(), 2);
            assert!(failure.to_string().contains("not available yet"));
        }
    }

    mod is_loopback {
        #[test]
        fn knows_this_machine() {
            let of = super::super::is_loopback;
            assert!(of("localhost") && of("127.0.0.1") && of("127.1.2.3") && of("::1"));
            assert!(!of("192.168.0.2") && !of("example.com"));
        }
    }
}
