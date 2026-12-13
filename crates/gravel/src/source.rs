//! Chooses where the model runs. This is the one place that knows there is more than one answer.

use std::path::Path;
use std::sync::Arc;

use anyhow::Context as _;
use gravel_core::backend::{CardOptions, EngineBackend, PeerOptions};
use gravel_core::draft::DrafterKind;
use gravel_kernels::dense::WeightFormat;
use gravel_metrics::Registry;
use gravel_server::Backend;

use crate::cli::{CardArgs, Dense, DrafterChoice, ServerArgs};
use crate::failure::Failure;
use crate::remote::{Endpoint, Key, Link, RemoteBackend, RemoteError};

/// Tokens of context, unless set.
const DEFAULT_CONTEXT: u32 = 32_768;

/// The environment variable with the server's API key.
const KEY_VARIABLE: &str = "GRAVEL_API_KEY";

/// A choice that was checked, but not acted on yet.
#[derive(Debug)]
pub enum Selection {
    /// A running server, and whether to resume its streams.
    Remote(Endpoint, Option<Key>, bool),
    /// The engine in this process.
    Local(CardOptions),
}

/// A backend that is ready.
#[derive(Clone)]
pub struct Source {
    /// The backend.
    pub backend: Arc<dyn Backend>,
    /// Tells connection failures from others.
    pub link: Link,
}

/// How to run the model, from the arguments.
pub fn card_options((pack, card): (&Path, &CardArgs)) -> Result<CardOptions, Failure> {
    let peer = card.gpu.and_then(|gpus| gpus.peer);
    if card.peer_alloc.is_some() && peer.is_none() {
        return Err(Failure::Usage(
            "--peer-alloc splits the experts over two cards, so it needs --gpu MAIN,PEER"
                .to_owned(),
        ));
    }

    Ok(CardOptions {
        pack: pack.to_owned(),
        card: card.gpu.map_or(0, |gpus| gpus.main),
        peer: peer.map(|peer| PeerOptions {
            card: peer,
            shares: card.peer_alloc,
        }),
        context: usize::try_from(card.context.unwrap_or(DEFAULT_CONTEXT)).unwrap_or(usize::MAX),
        slots: 1,
        format: match card.dense.unwrap_or(Dense::Bf16) {
            Dense::Bf16 => WeightFormat::Bf16,
            Dense::Int8 => WeightFormat::Int8Rows,
        },
        drafter: match card.drafter.unwrap_or(DrafterChoice::Off) {
            DrafterChoice::Off => None,
            DrafterChoice::Dflash2 => Some(DrafterKind::Dflash2),
            DrafterChoice::Mtp => Some(DrafterKind::Mtp),
        },
    })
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
            return card_options((pack, &args.card)).map(Self::Local);
        }

        let Some(url) = &args.url else {
            return Err(Failure::Usage(
                "no model given: pass --url or set GRAVEL_URL to use a running server, or pass --pack \
                 to run the model in this process"
                    .to_owned(),
            ));
        };
        // clap waives what an option requires when that conflicts with another one that is there.
        if args.card.is_given() {
            return Err(Failure::Usage(
                "--gpu, --peer-alloc, --context, --dense and --drafter need --pack: a running server has its own settings"
                    .to_owned(),
            ));
        }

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
                    backend: load_engine((options, Arc::new(Registry::new())))?,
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
        use crate::cli::Gpus;

        #[test]
        fn needs_a_server_or_a_pack() {
            let mut args = ServerArgs {
                url: None,
                pack: None,
                resumable: false,
                card: CardArgs {
                    gpu: Some(Gpus {
                        main: 1,
                        peer: None,
                    }),
                    peer_alloc: None,
                    context: Some(4096),
                    dense: Some(Dense::Int8),
                    drafter: Some(DrafterChoice::Mtp),
                },
            };
            let failure = Selection::from_args(&args).unwrap_err();
            assert_eq!(failure.code(), 2);
            assert!(failure.to_string().contains("--pack"));

            args.url = Some("http://127.0.0.1:1".to_owned());
            let failure = Selection::from_args(&args).unwrap_err();
            assert!(failure.to_string().contains("--gpu"), "{failure}");

            args.pack = Some("p".into());
            let Ok(Selection::Local(options)) = Selection::from_args(&args) else {
                panic!("not the engine in this process");
            };
            assert_eq!((options.card, options.context), (1, 4096));
            assert_eq!(options.format, WeightFormat::Int8Rows);
            assert_eq!(options.drafter, Some(DrafterKind::Mtp));
            args.card.drafter = Some(DrafterChoice::Off);
            let Ok(Selection::Local(options)) = Selection::from_args(&args) else {
                panic!("not the engine in this process");
            };
            assert_eq!(options.drafter, None);
            assert_eq!(options.peer, None);

            args.card.peer_alloc = "35,65".parse().ok();
            let failure = Selection::from_args(&args).unwrap_err();
            assert!(failure.to_string().contains("--gpu MAIN,PEER"));
            args.card.gpu = Some(Gpus {
                main: 1,
                peer: Some(0),
            });
            let Ok(Selection::Local(options)) = Selection::from_args(&args) else {
                panic!("not the engine in this process");
            };
            assert_eq!(options.card, 1);
            assert_eq!(options.peer.map(|peer| peer.card), Some(0));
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
