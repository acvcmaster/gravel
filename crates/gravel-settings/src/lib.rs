//! Every setting of the engine and of the server: the options of the command line, the config file, the defaults and the
//! checks. `docs/spec/settings.md` describes them.
//!
//! - [`SETTINGS`] is the one definition. [`Options`] makes the options of it, and [`Given::from_toml`] the keys of the
//!   config file, so the two cannot drift apart.
//! - [`Resolved`] puts them together: the command line wins over the file, and the file over the defaults. It knows where
//!   each value came from.
//! - [`Resolved::check`] refuses what cannot work together, and [`Resolved::check_machine`] what this machine cannot do.
//!   Both run before anything is loaded. Nothing is ever adjusted to fit.
//! - The methods of [`Settings`] translate the values into what the engine and the server take.

#![forbid(unsafe_code)]

mod apply;
mod args;
mod check;
mod file;
mod table;
pub mod value;

use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;

use gravel_metrics::{Align, Table};

pub use args::{EngineOptions, Options, ServerOptions};
pub use check::{Use, is_for_cards};
pub use table::{Group, SETTINGS, Setting, Settings};

/// Why settings cannot be used.
#[derive(Debug, thiserror::Error)]
pub enum SettingsError {
    /// The config file could not be read.
    #[error("cannot read the config file {path}: {source}")]
    Read {
        /// The file.
        path: PathBuf,
        /// The cause.
        source: std::io::Error,
    },
    /// Something in the config file is wrong.
    #[error("{path}, line {line}: {problem}")]
    File {
        /// The file.
        path: PathBuf,
        /// The line, from 1.
        line: usize,
        /// What is wrong.
        problem: String,
    },
    /// A value is not allowed.
    #[error("--{name}: {problem}")]
    Value {
        /// The setting.
        name: &'static str,
        /// What is wrong.
        problem: String,
    },
    /// Values that are allowed by themselves cannot be honoured, each with the reason and the numbers.
    #[error("these settings cannot work:{}", list(.0))]
    Refused(Vec<String>),
}

/// Puts each text on a line of its own.
fn list(texts: &[String]) -> String {
    let lines: Vec<String> = texts.iter().map(|text| format!("\n- {text}")).collect();
    lines.concat()
}

/// Where a value comes from. A later one wins over the earlier ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Origin {
    /// Nobody set it.
    Default,
    /// The config file.
    File,
    /// The command line.
    CommandLine,
    /// The second side of a comparison, `gravel bench --against`.
    Comparison,
}

impl fmt::Display for Origin {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Default => "default",
            Self::File => "config file",
            Self::CommandLine => "command line",
            Self::Comparison => "--against",
        })
    }
}

/// Settings that one source gives. Every value is an allowed one, in the form in which it is printed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Given(BTreeMap<&'static str, String>);

impl Given {
    /// Adds a setting.
    ///
    /// # Errors
    ///
    /// Fails if the value is not allowed.
    pub fn set(&mut self, (setting, text): (&'static Setting, &str)) -> Result<(), SettingsError> {
        let value = (setting.canonical)(text).map_err(|problem| SettingsError::Value {
            name: setting.name,
            problem,
        })?;
        self.0.insert(setting.name, value);
        Ok(())
    }

    /// The value of a setting, if it is given.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&str> {
        self.0.get(name).map(String::as_str)
    }

    /// Whether nothing is given.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The names of what is given.
    pub fn names(&self) -> impl Iterator<Item = &'static str> {
        self.0.keys().copied()
    }
}

/// The settings in effect.
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    /// The values.
    pub settings: Settings,
    /// The text and the origin of each, in the order of [`SETTINGS`].
    values: Vec<(String, Origin)>,
}

impl Resolved {
    /// Puts the config file and the command line together.
    ///
    /// # Errors
    ///
    /// As [`Self::from_sources`].
    pub fn new((file, command_line): (&Given, &Given)) -> Result<Self, SettingsError> {
        Self::from_sources(&[(file, Origin::File), (command_line, Origin::CommandLine)])
    }

    /// Puts sources together. Later ones win over earlier ones, and all of them over the defaults.
    ///
    /// # Errors
    ///
    /// Fails if a value is not allowed, which a [`Given`] rules out.
    pub fn from_sources(sources: &[(&Given, Origin)]) -> Result<Self, SettingsError> {
        let values: Vec<(String, Origin)> = SETTINGS
            .iter()
            .map(|setting| {
                let given = sources
                    .iter()
                    .rev()
                    .find_map(|(given, origin)| Some((given.get(setting.name)?, *origin)));
                let (text, origin) = given.unwrap_or((setting.default, Origin::Default));
                (text.to_owned(), origin)
            })
            .collect();
        let position = |name| SETTINGS.iter().position(|setting| setting.name == name);
        let settings = Settings::from_texts(|name| {
            position(name).map_or("", |index| values[index].0.as_str())
        })?;
        Ok(Self { settings, values })
    }

    /// Every setting with its value, as text, and its origin.
    pub fn iter(&self) -> impl Iterator<Item = (&'static Setting, &str, Origin)> {
        SETTINGS
            .iter()
            .zip(&self.values)
            .map(|(setting, (text, origin))| (setting, text.as_str(), *origin))
    }

    /// Where the value of a setting comes from.
    #[must_use]
    pub fn origin(&self, name: &str) -> Origin {
        self.iter()
            .find(|(setting, ..)| setting.name == name)
            .map_or(Origin::Default, |(_, _, origin)| origin)
    }

    /// The settings whose values are not the default ones, such as `context = 65536 (config file)`.
    #[must_use]
    pub fn differences(&self) -> Vec<String> {
        self.changed()
            .map(|(line, origin)| format!("{line} ({origin})"))
            .collect()
    }

    /// The settings whose values are not the default ones, as lines of a config file with their origins in comments
    /// lined up under a heading, or `None` if there are none.
    #[must_use]
    pub fn differences_table(&self) -> Option<Table> {
        let mut table = Table::new((
            "Settings that differ from the defaults".to_owned(),
            &[Align::Left, Align::Left],
        ));
        let mut changed = self.changed().peekable();
        changed.peek()?;
        for (line, origin) in changed {
            table.row([line, format!("# {origin}")]);
        }

        Some(table)
    }

    /// Each setting whose value is not the default one, as a line of a config file, with its origin.
    fn changed(&self) -> impl Iterator<Item = (String, Origin)> {
        self.iter()
            .filter(|(setting, text, _)| *text != setting.default)
            .map(|(setting, text, origin)| {
                (
                    format!("{} = {}", setting.name, file::literal(text)),
                    origin,
                )
            })
    }
}

impl fmt::Display for Resolved {
    /// Every setting with its value and origin, as a config file that gives the same. A value of the file that the command
    /// line made meaningless is commented out, because it would be refused without that command line.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut heading = None;
        for (setting, text, origin) in self.iter() {
            let title = setting.group.heading().unwrap_or("Model and server");
            if heading != Some(title) {
                let gap = if heading.is_some() { "\n" } else { "" };
                writeln!(formatter, "{gap}# {title}")?;
                heading = Some(title);
            }

            let line = format!("{} = {}", setting.name, file::literal(text));
            if self.is_without_effect(setting.name) {
                writeln!(formatter, "# {line:<38} # {origin}, without effect")?;
            } else {
                writeln!(formatter, "{line:<40} # {origin}")?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Settings given by one source.
    pub fn given(pairs: &[(&str, &str)]) -> Given {
        let mut given = Given::default();
        for (name, text) in pairs {
            given.set((Setting::find(name).unwrap(), text)).unwrap();
        }

        given
    }

    /// Settings in effect, from the command line alone.
    pub fn resolve(pairs: &[(&str, &str)]) -> Resolved {
        Resolved::new((&Given::default(), &given(pairs))).unwrap()
    }

    mod table {
        use super::*;

        #[test]
        fn has_canonical_defaults_and_unique_plain_names() {
            for (index, setting) in SETTINGS.iter().enumerate() {
                let name = setting.name;
                let found = SETTINGS.iter().position(|other| other.name == name);
                assert_eq!(found, Some(index), "{name}");
                let plain = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-';
                assert!(name.chars().all(plain), "{name}");
                assert!(name.starts_with(|c: char| c.is_ascii_lowercase()), "{name}");
                let canonical = (setting.canonical)(setting.default);
                assert_eq!(canonical.as_deref(), Ok(setting.default), "{name}");
            }
        }

        #[test]
        fn keeps_the_groups_together() {
            let groups: Vec<Group> = SETTINGS.iter().map(|setting| setting.group).collect();
            let mut seen: Vec<Group> = Vec::new();
            for run in groups.chunk_by(|one, next| one == next) {
                assert!(!seen.contains(&run[0]), "{:?} is in two places", run[0]);
                seen.push(run[0]);
            }
        }

        #[test]
        fn names_the_unit_of_every_size_and_time() {
            for setting in SETTINGS {
                let unit = match setting.form {
                    "MIB" => "-mib",
                    "KIB" => "-kib",
                    "SECONDS" => "-secs",
                    "MS" => "-ms",
                    _ => "",
                };
                assert!(setting.name.ends_with(unit), "{}", setting.name);
            }
        }

        #[test]
        fn is_in_the_document_with_its_default_and_its_limits() {
            let document = include_str!("../../../docs/spec/settings.md");
            for setting in SETTINGS {
                let start = format!("| `--{}` |", setting.name);
                let row = document
                    .lines()
                    .find(|line| line.starts_with(&start))
                    .unwrap_or_else(|| panic!("--{} is not in the document", setting.name));
                let default = format!("| `{}` |", setting.default);
                assert!(row.contains(&default), "{row}");
                let allowed = (setting.allowed)();
                assert!(row.contains(&format!("| {allowed}")), "{allowed}: {row}");
            }
        }

        #[test]
        fn has_everything_that_the_document_has() {
            let document = include_str!("../../../docs/spec/settings.md");
            let rows = document.lines().filter_map(|line| {
                let (name, _) = line.strip_prefix("| `--")?.split_once('`')?;
                Some(name)
            });
            let mut count = 0;
            for name in rows {
                assert!(Setting::find(name).is_some(), "--{name} is no setting");
                count += 1;
            }

            assert_eq!(count, SETTINGS.len());
        }
    }

    mod resolved {
        use super::*;

        #[test]
        fn prefers_the_command_line_to_the_file_and_the_file_to_the_defaults() {
            let file = given(&[("context", "1000"), ("slots", "2"), ("dense", "bf16")]);
            let line = given(&[("context", "2000")]);
            let resolved = Resolved::new((&file, &line)).unwrap();
            assert_eq!(resolved.settings.context.get(), 2000);
            assert_eq!(resolved.settings.slots.get(), 2);
            assert_eq!(resolved.settings.queue_requests.get(), 32);
            assert_eq!(resolved.origin("context"), Origin::CommandLine);
            assert_eq!(resolved.origin("slots"), Origin::File);
            assert_eq!(resolved.origin("queue-requests"), Origin::Default);
            // The format was given, but it is the default one.
            assert_eq!(
                resolved.differences(),
                ["context = 2000 (command line)", "slots = 2 (config file)"]
            );
        }

        #[test]
        fn differs_in_nothing_by_default() {
            assert_eq!(resolve(&[]).differences(), Vec::<String>::new());
            assert_eq!(resolve(&[]).differences_table(), None);
        }

        #[test]
        fn lines_up_the_differences_as_a_config_file() {
            let file = given(&[("context", "65536"), ("slots", "2")]);
            let line = given(&[("gpu", "0,1")]);
            let table = Resolved::new((&file, &line))
                .unwrap()
                .differences_table()
                .unwrap();
            println!("{table}");
            let lines = table.lines();
            assert_eq!(lines[0], "Settings that differ from the defaults");
            assert!(lines.len() > 2, "{table}");
            let column = |line: &String| line.find('#');
            assert!(lines[1..].iter().all(|line| line.starts_with("  ")));
            assert!(
                lines[2..]
                    .iter()
                    .all(|line| column(line) == column(&lines[1]))
            );
            assert!(table.to_string().contains("context = 65536"), "{table}");
        }

        #[test]
        fn prints_a_config_file_that_gives_the_same_settings() {
            let before = resolve(&[
                ("context", "1000"),
                ("gpu", "1,0"),
                ("peer-alloc", "35,65"),
                ("cpus", "2-4,8"),
                ("prompt-path", "off"),
                ("default-top-p", "0.5"),
            ]);
            let text = before.to_string();
            let file = Given::from_toml(&text).unwrap();
            assert_eq!(file.names().count(), SETTINGS.len());
            let after = Resolved::new((&file, &Given::default())).unwrap();
            assert_eq!(after.settings, before.settings);
            assert_eq!(after.origin("context"), Origin::File);
            assert!(text.contains("peer-alloc = \"35,65\""), "{text}");
            assert!(text.contains("# command line\n"), "{text}");
        }
    }

    mod given {
        use super::*;

        #[test]
        fn refuses_values_by_the_name_of_the_option() {
            let setting = Setting::find("slots").unwrap();
            let error = Given::default().set((setting, "9")).unwrap_err();
            assert_eq!(error.to_string(), "--slots: '9' is not 1 to 8");
        }
    }
}
