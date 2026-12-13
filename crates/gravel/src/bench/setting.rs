//! What a benchmark runs the engine with, and how a second setting differs from the first.

use std::fmt;

use gravel_settings::{
    EngineOptions, Given, Origin, Resolved, Setting as Definition, SettingsError,
};

/// The default context, which holds the long prompt of about 64K tokens.
const CONTEXT: &str = "69632";

/// What stands for the default value of any setting.
const DEFAULT: &str = "default";

/// The settings that every report shows. Others are only shown where they are not at their default.
const ALWAYS: [&str; 4] = ["gpu", "context", "dense", "drafter"];

/// How to run the engine.
#[derive(Clone, Debug)]
pub struct Setting {
    /// The settings in effect.
    pub resolved: Resolved,
    /// Those of this command, where they differ from other commands.
    own: Given,
    /// Those of the config file.
    file: Given,
    /// Those of the command line.
    line: Given,
    /// Those that `--against` changed.
    against: Given,
}

impl PartialEq for Setting {
    /// Whether both run the same engine.
    fn eq(&self, other: &Self) -> bool {
        self.to_string() == other.to_string()
    }
}

/// Finds a setting of the engine.
fn find(name: &str) -> Option<&'static Definition> {
    Definition::find(name).filter(|setting| !setting.group.is_for_the_server())
}

impl Setting {
    /// The settings of the command line and its config file.
    pub fn new(options: &EngineOptions) -> Result<Self, SettingsError> {
        let mut own = Given::default();
        if let Some(context) = find("context") {
            own.set((context, CONTEXT))?;
        }

        let file = options.file()?;
        Self::resolve((own, file, options.given.clone(), Given::default()))
    }

    /// Puts the sources together.
    fn resolve(
        (own, file, line, against): (Given, Given, Given, Given),
    ) -> Result<Self, SettingsError> {
        let resolved = Resolved::from_sources(&[
            (&own, Origin::Default),
            (&file, Origin::File),
            (&line, Origin::CommandLine),
            (&against, Origin::Comparison),
        ])?;
        Ok(Self {
            resolved,
            own,
            file,
            line,
            against,
        })
    }

    /// These settings with one changed, given as `NAME=VALUE` like the options of the command line.
    pub fn with(self, change: &str) -> Result<Self, String> {
        let (name, value) = change
            .split_once('=')
            .ok_or_else(|| format!("{change:?} is not NAME=VALUE"))?;
        let setting = find(name).ok_or_else(|| {
            format!("there is no option {name:?} of the engine, see `gravel bench --help`")
        })?;
        let value = match value {
            DEFAULT => setting.default,
            _ => value,
        };
        let mut against = self.against;
        against
            .set((setting, value))
            .map_err(|error| error.to_string())?;
        Self::resolve((self.own, self.file, self.line, against)).map_err(|error| error.to_string())
    }
}

impl fmt::Display for Setting {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shown = self.resolved.iter().filter(|(setting, text, _)| {
            let counts = *text != setting.default && !setting.group.is_for_the_server();
            ALWAYS.contains(&setting.name)
                || counts && !self.resolved.is_without_effect(setting.name)
        });
        for (index, (setting, text, _)) in shown.enumerate() {
            let space = if index > 0 { " " } else { "" };
            write!(formatter, "{space}{}={text}", setting.name)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The settings of a command line with these options.
    fn start(pairs: &[(&str, &str)]) -> Setting {
        let mut options = EngineOptions::default();
        for (name, value) in pairs {
            options.given.set((find(name).unwrap(), value)).unwrap();
        }

        Setting::new(&options).unwrap()
    }

    mod with {
        use super::*;

        #[test]
        fn changes_every_option_that_the_text_form_shows() {
            let start = start(&[]);
            assert_eq!(
                start.to_string(),
                "gpu=0 context=69632 dense=bf16 drafter=off"
            );
            for other in [
                "gpu=3 context=77 dense=int8 drafter=dflash2",
                "gpu=1,0 context=77 dense=int8 drafter=off peer-alloc=35,65",
                "gpu=0 context=77 dense=bf16 drafter=mtp ngram-table=ram prompt-chunk-tokens=256",
            ] {
                let changed = other.split(' ').try_fold(start.clone(), Setting::with);
                let changed = changed.unwrap();
                assert_eq!(changed.to_string(), other);
                assert_ne!(start, changed);
            }
        }

        #[test]
        fn drops_the_shares_when_the_second_card_goes() {
            let two = start(&[("gpu", "0,1"), ("peer-alloc", "35,65")]);
            let one = two.with("gpu=0").unwrap();
            assert_eq!(one, start(&[]));
            one.resolved.check(gravel_settings::Use::Alone).unwrap();
        }

        #[test]
        fn goes_back_to_the_default_value() {
            let shares = start(&[("gpu", "0,1"), ("peer-alloc", "35,65")]);
            let without = shares.with("peer-alloc=default").unwrap();
            assert_eq!(without, start(&[("gpu", "0,1")]));
        }

        #[test]
        fn refuses_what_it_does_not_know() {
            for bad in [
                "dense",
                "dense=fp4",
                "gpu=x",
                "gpu=0,0",
                "peer-alloc=90,20",
                "speed=9",
                "slots=2",
                "=1",
            ] {
                assert!(start(&[]).with(bad).is_err(), "{bad}");
            }
        }
    }
}
