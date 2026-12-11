//! What a benchmark runs the engine with, and how a second setting differs from the first.

use std::fmt;

use clap::ValueEnum as _;

use crate::cli::{CardArgs, Dense};

/// The default context, which holds the long prompt of about 64K tokens.
const CONTEXT: u32 = 69_632;

/// How to run the engine. A new option of the engine goes here, in [`Self::with`] and in the [`fmt::Display`]
/// form, and is then shown in every report and can be compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Setting {
    /// The card, as CUDA numbers them.
    pub gpu: u32,
    /// Tokens of context.
    pub context: u32,
    /// How the weights outside the experts are stored.
    pub dense: Dense,
}

impl Setting {
    /// The setting of the command line.
    pub fn new(card: &CardArgs) -> Self {
        Self {
            gpu: card.gpu.unwrap_or(0),
            context: card.context.unwrap_or(CONTEXT),
            dense: card.dense.unwrap_or(Dense::Bf16),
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
            "gpu" => Ok(Self {
                gpu: number()?,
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
            _ => Err(format!(
                "unknown option {name:?}: gpu, context and dense can be compared"
            )),
        }
    }

    /// The options in the form of the other commands.
    pub fn card(self) -> CardArgs {
        CardArgs {
            gpu: Some(self.gpu),
            context: Some(self.context),
            dense: Some(self.dense),
        }
    }
}

impl fmt::Display for Setting {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dense = match self.dense {
            Dense::Bf16 => "bf16",
            Dense::Int8 => "int8",
        };
        write!(
            formatter,
            "gpu={} context={} dense={dense}",
            self.gpu, self.context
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
            let other = "gpu=3 context=77 dense=int8";
            let changed = other.split(' ').try_fold(start, Setting::with).unwrap();
            assert_eq!(changed.to_string(), other);
            assert_ne!(start, changed);
        }

        #[test]
        fn refuses_what_it_does_not_know() {
            let start = Setting::new(&CardArgs::default());
            for bad in ["dense", "dense=fp4", "gpu=x", "speed=9", "=1"] {
                assert!(start.with(bad).is_err(), "{bad}");
            }
        }
    }
}
