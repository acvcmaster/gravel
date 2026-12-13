//! What a benchmark runs the engine with, and how a second setting differs from the first.

use std::fmt;

use clap::ValueEnum as _;

use gravel_core::experts::placement::Shares;

use crate::cli::{CardArgs, Dense, DrafterChoice, Gpus};

/// The default context, which holds the long prompt of about 64K tokens.
const CONTEXT: u32 = 69_632;

/// The text form of no configured shares.
const DEFAULT_SHARES: &str = "default";

/// How to run the engine. A new option of the engine goes here, in [`Self::with`] and in the [`fmt::Display`]
/// form, and is then shown in every report and can be compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Setting {
    /// The card, or the main card and the second one, as CUDA numbers them.
    pub gpu: Gpus,
    /// The share of the experts on each of two cards. `None` fills the main card first.
    pub peer_alloc: Option<Shares>,
    /// Tokens of context.
    pub context: u32,
    /// How the weights outside the experts are stored.
    pub dense: Dense,
    /// How tokens are drafted.
    pub drafter: DrafterChoice,
}

impl Setting {
    /// The setting of the command line.
    pub fn new(card: &CardArgs) -> Self {
        Self {
            gpu: card.gpu.unwrap_or(Gpus {
                main: 0,
                peer: None,
            }),
            peer_alloc: card.peer_alloc,
            context: card.context.unwrap_or(CONTEXT),
            dense: card.dense.unwrap_or(Dense::Bf16),
            drafter: card.drafter.unwrap_or(DrafterChoice::Off),
        }
    }

    /// This setting with one option changed, given as `NAME=VALUE` like the options of the command line.
    pub fn with(self, change: &str) -> Result<Self, String> {
        let (name, value) = change
            .split_once('=')
            .ok_or_else(|| format!("{change:?} is not NAME=VALUE"))?;
        let number = || {
            value
                .parse::<u32>()
                .map_err(|_| format!("{name} needs a number, not {value:?}"))
        };
        match name {
            "gpu" => {
                let gpu: Gpus = value.parse()?;
                Ok(Self {
                    gpu,
                    // One card has nothing to share.
                    peer_alloc: self.peer_alloc.filter(|_| gpu.peer.is_some()),
                    ..self
                })
            }
            "peer-alloc" if value == DEFAULT_SHARES => Ok(Self {
                peer_alloc: None,
                ..self
            }),
            "peer-alloc" => Ok(Self {
                peer_alloc: Some(value.parse().map_err(|error| format!("{error}"))?),
                ..self
            }),
            "context" => Ok(Self {
                context: number()?,
                ..self
            }),
            "dense" => Ok(Self {
                dense: Dense::from_str(value, false)?,
                ..self
            }),
            "drafter" => Ok(Self {
                drafter: DrafterChoice::from_str(value, false)?,
                ..self
            }),
            _ => Err(format!(
                "unknown option {name:?}: gpu, peer-alloc, context, dense and drafter can be compared"
            )),
        }
    }

    /// The options in the form of the other commands.
    pub fn card(self) -> CardArgs {
        CardArgs {
            gpu: Some(self.gpu),
            peer_alloc: self.peer_alloc,
            context: Some(self.context),
            dense: Some(self.dense),
            drafter: Some(self.drafter),
        }
    }
}

impl fmt::Display for Setting {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dense = match self.dense {
            Dense::Bf16 => "bf16",
            Dense::Int8 => "int8",
        };
        let drafter = match self.drafter {
            DrafterChoice::Off => "off",
            DrafterChoice::Dflash2 => "dflash2",
            DrafterChoice::Mtp => "mtp",
        };
        write!(formatter, "gpu={}", self.gpu)?;
        match (self.peer_alloc, self.gpu.peer) {
            (Some(shares), _) => write!(formatter, " peer-alloc={shares}")?,
            (None, Some(_)) => write!(formatter, " peer-alloc={DEFAULT_SHARES}")?,
            (None, None) => {}
        }

        write!(
            formatter,
            " context={} dense={dense} drafter={drafter}",
            self.context
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod with {
        use super::*;

        #[test]
        fn changes_every_option_that_the_text_form_shows() {
            let start = Setting::new(&CardArgs::default());
            for other in [
                "gpu=3 context=77 dense=int8 drafter=dflash2",
                "gpu=1,0 peer-alloc=35,65 context=77 dense=int8 drafter=off",
                "gpu=1,0 peer-alloc=default context=77 dense=int8 drafter=mtp",
            ] {
                let changed = other.split(' ').try_fold(start, Setting::with).unwrap();
                assert_eq!(changed.to_string(), other);
                assert_ne!(start, changed);
            }
        }

        #[test]
        fn drops_the_shares_when_the_second_card_goes() {
            let start = Setting::new(&CardArgs::default());
            let two = start.with("gpu=0,1").unwrap().with("peer-alloc=35,65");
            assert_eq!(two.unwrap().with("gpu=0").unwrap(), start);
        }

        #[test]
        fn refuses_what_it_does_not_know() {
            let start = Setting::new(&CardArgs::default());
            for bad in [
                "dense",
                "dense=fp4",
                "gpu=x",
                "gpu=0,0",
                "peer-alloc=90,20",
                "speed=9",
                "=1",
            ] {
                assert!(start.with(bad).is_err(), "{bad}");
            }
        }
    }
}
