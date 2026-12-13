//! The options of the command line, made from [`SETTINGS`], for `#[command(flatten)]`.

use std::path::PathBuf;

use clap::builder::ValueParser;
use clap::{Arg, ArgAction, ArgMatches, Args, Command, Error, FromArgMatches};

use super::{Given, Resolved, SETTINGS, Setting, SettingsError};

/// Options without a value that set another one, with its name and the value: those that were released before it had one.
const FLAGS: [(&str, &str, &str); 1] = [("no-web-ui", "web-ui", "off")];

/// The options of the settings and `--config`. With `SERVER`, those that only `gravel serve` needs are among them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options<const SERVER: bool> {
    /// The config file, if one is named. No file is read otherwise.
    pub config: Option<PathBuf>,
    /// What the options give.
    pub given: Given,
}

/// The options of a command that runs the engine for itself.
pub type EngineOptions = Options<false>;
/// The options of `gravel serve`, and of commands that check its settings.
pub type ServerOptions = Options<true>;

impl<const SERVER: bool> Options<SERVER> {
    /// The settings that have an option here.
    fn settings() -> impl Iterator<Item = &'static Setting> {
        SETTINGS
            .iter()
            .filter(|setting| SERVER || !setting.group.is_for_the_server())
    }

    /// Reads the config file, or gives nothing if none is named.
    ///
    /// # Errors
    ///
    /// Reports anything wrong with the file.
    pub fn file(&self) -> Result<Given, SettingsError> {
        self.config
            .as_deref()
            .map_or_else(|| Ok(Given::default()), Given::from_file)
    }

    /// Reads the config file, if there is one, and puts everything together.
    ///
    /// # Errors
    ///
    /// As [`Self::file`].
    pub fn resolve(&self) -> Result<Resolved, SettingsError> {
        Resolved::new((&self.file()?, &self.given))
    }

    /// Whether any of the options was given.
    #[must_use]
    pub fn is_given(&self) -> bool {
        self.config.is_some() || !self.given.is_empty()
    }
}

impl<const SERVER: bool> Args for Options<SERVER> {
    fn augment_args(command: Command) -> Command {
        let config = Arg::new("config")
            .long("config")
            .value_name("FILE")
            .value_parser(ValueParser::path_buf())
            .help("A TOML file with settings. They have the names of the options, and the options win over them")
            .long_help(
                "A TOML file with settings, such as `context = 65536`.\n\nThe keys are the names of the options without \
                 the dashes in front. An option given here wins over the file. Unknown keys are errors. No file is read \
                 unless it is named here, and the API key does not belong in it: set GRAVEL_API_KEY.",
            );
        let options = Self::settings().map(|setting| {
            Arg::new(setting.name)
                .long(setting.name)
                .value_name(setting.form)
                .value_parser(setting.canonical)
                .help(setting.short_help())
                .long_help(setting.long_help())
                .help_heading(setting.group.heading())
        });
        let flags = FLAGS
            .iter()
            .filter(|(_, name, _)| Self::settings().any(|setting| setting.name == *name))
            .map(|(flag, name, value)| {
                Arg::new(*flag)
                    .long(*flag)
                    .action(ArgAction::SetTrue)
                    .conflicts_with(*name)
                    .help(format!("The same as --{name} {value}"))
            });
        command.arg(config).args(options).args(flags)
    }

    fn augment_args_for_update(command: Command) -> Command {
        Self::augment_args(command)
    }
}

impl<const SERVER: bool> FromArgMatches for Options<SERVER> {
    fn from_arg_matches(matches: &ArgMatches) -> Result<Self, Error> {
        let mut options = Self::default();
        options.update_from_arg_matches(matches)?;
        Ok(options)
    }

    fn update_from_arg_matches(&mut self, matches: &ArgMatches) -> Result<(), Error> {
        if let Some(path) = matches.get_one::<PathBuf>("config") {
            self.config = Some(path.clone());
        }

        for setting in Self::settings() {
            if let Some(text) = matches.get_one::<String>(setting.name) {
                self.given
                    .set((setting, text))
                    .map_err(|error| Error::raw(clap::error::ErrorKind::ValueValidation, error))?;
            }
        }

        for (flag, name, value) in FLAGS {
            // A command without the option does not know the flag either.
            let is_set = matches!(matches.try_get_one::<bool>(flag), Ok(Some(true)));
            if let Some(setting) = Setting::find(name).filter(|_| is_set) {
                self.given
                    .set((setting, value))
                    .map_err(|error| Error::raw(clap::error::ErrorKind::ValueValidation, error))?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use clap::error::ErrorKind;

    use super::*;
    use crate::Origin;

    /// A command with the options.
    fn command<const SERVER: bool>() -> Command {
        Options::<SERVER>::augment_args(Command::new("gravel"))
    }

    /// Parses a command line.
    fn parse<const SERVER: bool>(line: &[&str]) -> Result<Options<SERVER>, Error> {
        let line = ["gravel"].iter().chain(line);
        let matches = command::<SERVER>().try_get_matches_from(line)?;
        Options::from_arg_matches(&matches)
    }

    mod augment_args {
        use super::*;

        #[test]
        fn makes_a_consistent_command_with_an_option_for_each_setting() {
            command::<true>().debug_assert();
            command::<false>().debug_assert();
            for setting in SETTINGS {
                let long = command::<true>().render_long_help().to_string();
                assert!(long.contains(&format!("--{} ", setting.name)), "{long}");
                let has = command::<false>()
                    .get_arguments()
                    .any(|arg| arg.get_long() == Some(setting.name));
                assert_eq!(has, !setting.group.is_for_the_server(), "{}", setting.name);
            }
        }

        #[test]
        fn says_the_default_in_both_helps_and_starts_with_the_common_options() {
            let short = command::<true>().render_help().to_string();
            let long = command::<true>().render_long_help().to_string();
            for help in [&short, &long] {
                assert!(help.contains("[default: 32768]"), "{help}");
                let at = |text: &str| help.find(text).unwrap_or_else(|| panic!("{text}: {help}"));
                assert!(at("--context") < at("--slots"));
                assert!(at("--slots") < at("\nMemory:"));
                assert!(at("\nServer limits:") < at("\nTuning"));
            }

            assert!(long.contains("[allowed: 1 to 262144]"), "{long}");
        }
    }

    mod from_arg_matches {
        use super::*;

        #[test]
        fn keeps_only_what_is_given() {
            let none = parse::<true>(&[]).unwrap();
            assert!(!none.is_given());
            let some = parse::<true>(&["--context", "1000", "--ngram-table=ram"]).unwrap();
            assert!(some.is_given());
            let names: Vec<_> = some.given.names().collect();
            assert_eq!(names, ["context", "ngram-table"]);
            assert_eq!(some.given.get("context"), Some("1000"));
        }

        #[test]
        fn still_takes_the_flag_that_was_there_first() {
            let flag = parse::<true>(&["--no-web-ui"]).unwrap();
            assert_eq!(flag.given.get("web-ui"), Some("off"));
            let both = parse::<true>(&["--no-web-ui", "--web-ui", "on"]).unwrap_err();
            assert_eq!(both.kind(), ErrorKind::ArgumentConflict);
            assert_eq!(parse::<true>(&[]).unwrap().given.get("web-ui"), None);
            assert!(parse::<false>(&["--no-web-ui"]).is_err());
        }

        #[test]
        fn refuses_a_bad_value_and_what_the_command_does_not_have() {
            let bad = parse::<true>(&["--slots", "9"]).unwrap_err();
            assert_eq!(bad.kind(), ErrorKind::ValueValidation);
            assert!(bad.to_string().contains("'9' is not 1 to 8"), "{bad}");
            let other = parse::<false>(&["--slots", "2"]).unwrap_err();
            assert_eq!(other.kind(), ErrorKind::UnknownArgument);
            let twice = parse::<true>(&["--slots", "2", "--slots", "3"]).unwrap_err();
            assert_eq!(twice.kind(), ErrorKind::ArgumentConflict);
        }
    }

    mod resolve {
        use super::*;

        #[test]
        fn reads_the_named_file_under_the_options_also_what_only_the_server_needs() {
            let path = std::env::temp_dir().join(format!("gravel-args-{}", std::process::id()));
            std::fs::write(&path, "slots = 3\ncontext = 1000").unwrap();
            let file = path.to_str().unwrap();
            let options = parse::<false>(&["--config", file, "--context", "2000"]).unwrap();
            let resolved = options.resolve().unwrap();
            std::fs::remove_file(&path).unwrap();
            assert_eq!(resolved.settings.slots.get(), 3);
            assert_eq!(resolved.settings.context.get(), 2000);
            assert_eq!(resolved.origin("slots"), Origin::File);
            assert!(options.resolve().is_err(), "the file is gone");
        }
    }
}
