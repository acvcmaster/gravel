//! Chooses where the model runs. This is the one place that knows there is more than one answer.

use std::sync::Arc;

use anyhow::Context as _;
use gravel_core::backend::{CardOptions, EngineBackend};
use gravel_metrics::Registry;
use gravel_server::Backend;
use gravel_settings::{Options, Resolved, SettingsError, Use};

use crate::cli::ServerArgs;
use crate::failure::Failure;
use crate::remote::{Endpoint, Key, Link, RemoteBackend, RemoteError};

/// What is said when a card's sensors cannot be read, which is the first thing that needs the driver.
pub const NO_SENSORS: &str = "cannot read the card's sensors. Without a usable card the model can run on the CPU alone, \
                              much more slowly: --gpu none (docs/spec/cpu-mode.md)";

/// The environment variable with the server's API key.
const KEY_VARIABLE: &str = "GRAVEL_API_KEY";

/// A choice that was checked, but not acted on yet.
#[derive(Debug)]
pub enum Selection {
    /// A running server, and whether to resume its streams.
    Remote(Endpoint, Option<Key>, bool),
    /// The engine in this process.
    Local(Box<CardOptions>),
}

/// A backend that is ready.
#[derive(Clone)]
pub struct Source {
    /// The backend.
    pub backend: Arc<dyn Backend>,
    /// Tells connection failures from others.
    pub link: Link,
}

/// The settings in effect, if they can work together.
pub fn resolve<const SERVER: bool>(
    (options, by_whom): (&Options<SERVER>, Use),
) -> Result<Resolved, Failure> {
    let usage = |error: SettingsError| Failure::Usage(error.to_string());
    let resolved = options.resolve().map_err(usage)?;
    resolved.check(by_whom).map_err(usage)?;
    Ok(resolved)
}

/// Loads the engine into this process.
pub fn load_engine(
    (options, metrics): (CardOptions, Arc<Registry>),
) -> anyhow::Result<Arc<dyn Backend>> {
    let engine = EngineBackend::load((options, metrics)).context("cannot load the model")?;
    Ok(Arc::new(engine))
}

/// The API key in the environment, if one is set.
pub fn api_key() -> Result<Option<String>, Failure> {
    secret(KEY_VARIABLE)
}

/// The value of an environment variable that holds a secret, if it is set. Without it there is no way to pass one, so
/// that it is in no list of processes.
pub fn secret(variable: &str) -> Result<Option<String>, Failure> {
    match std::env::var(variable) {
        Ok(key) => Ok(Some(key).filter(|key| !key.is_empty())),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(Failure::Usage(format!("{variable} is not valid text")))
        }
    }
}

impl Selection {
    /// Chooses from the arguments and the environment.
    pub fn from_args(args: &ServerArgs) -> Result<Self, Failure> {
        if let Some(pack) = &args.pack {
            let resolved = resolve((&args.settings, Use::Alone))?;
            let options = resolved.settings.card((pack, 1));
            return Ok(Self::Local(Box::new(options)));
        }

        if args.settings.is_given() {
            let mut names: Vec<_> = args.settings.given.names().collect();
            names.extend(args.settings.config.is_some().then_some("config"));
            return Err(Failure::Usage(format!(
                "--{} needs --pack: a running server has its own settings",
                names.join(", --")
            )));
        }

        let Some(url) = &args.url else {
            return Err(Failure::Usage(
                "no model given: pass --url or set GRAVEL_URL to use a running server, or pass --pack \
                 to run the model in this process"
                    .to_owned(),
            ));
        };
        let endpoint = Endpoint::parse(url).map_err(Failure::Usage)?;
        let key = api_key()?
            .map(Key::new)
            .transpose()
            .map_err(Failure::Usage)?;
        Ok(Self::Remote(endpoint, key, args.resumable))
    }

    /// Makes the backend ready.
    pub fn open(self) -> anyhow::Result<Source> {
        let (endpoint, key, resumable) = match self {
            Self::Remote(endpoint, key, resumable) => (endpoint, key, resumable),
            Self::Local(options) => {
                return Ok(Source {
                    backend: load_engine((*options, Arc::new(Registry::new())))?,
                    link: Link::default(),
                });
            }
        };
        if key.is_some() && !is_loopback(&endpoint.host) {
            tracing::warn!(
                "sending the API key to {} over plain HTTP, which others on the network can read",
                endpoint.authority()
            );
        }

        let backend = RemoteBackend::connect((endpoint, key))
            .map_err(|error| match error {
                RemoteError::Connection(message) => Failure::Connection(message),
                RemoteError::Backend(error) => Failure::from_backend(&error, false),
            })?
            .resumable(resumable);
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
        use clap::Parser as _;

        use crate::cli::{Cli, Command};

        /// What a command line chooses. The environment may name a server, which then has to give way.
        fn choose(line: &[&str]) -> Result<Selection, Failure> {
            let line = ["gravel", "complete", "hi"].iter().chain(line);
            let Command::Complete(args) = Cli::try_parse_from(line).unwrap().command else {
                panic!("parsed as another command");
            };
            Selection::from_args(&args.server)
        }

        /// Why a command line is refused.
        fn refusal(line: &[&str]) -> String {
            let failure = choose(line).unwrap_err();
            assert_eq!(failure.code(), 2);
            failure.to_string()
        }

        #[test]
        fn needs_a_server_or_a_pack() {
            let none = Selection::from_args(&ServerArgs {
                url: None,
                pack: None,
                resumable: false,
                settings: gravel_settings::EngineOptions::default(),
            });
            assert!(none.unwrap_err().to_string().contains("--pack"));
        }

        #[test]
        fn takes_settings_only_for_the_engine_in_this_process() {
            for url in [&[][..], &["--url", "http://127.0.0.1:1"]] {
                let line = [url, &["--gpu", "1", "--config", "c", "--context", "9"]].concat();
                let refused = refusal(&line);
                let want = "--context, --gpu, --config needs --pack";
                assert!(refused.contains(want), "{refused}");
            }

            let line = ["--pack", "p", "--gpu", "1,0", "--context", "4096"];
            let Ok(Selection::Local(options)) = choose(&line) else {
                panic!("not the engine in this process");
            };
            assert_eq!((options.card, options.engine.context), (Some(1), 4096));
            assert_eq!(options.peer.map(|peer| peer.card), Some(0));
            assert_eq!(options.engine.sequences, 1);
        }

        #[test]
        fn refuses_settings_that_cannot_work_before_it_opens_the_pack() {
            let refused = refusal(&["--pack", "p", "--peer-alloc", "35,65"]);
            assert!(refused.contains("--gpu MAIN,PEER"), "{refused}");
            let missing = refusal(&["--pack", "p", "--config", "/nowhere/gravel.toml"]);
            assert!(missing.contains("/nowhere/gravel.toml"), "{missing}");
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
