//! The config file: TOML with the names of the options as keys.

use std::path::Path;

use toml::Spanned;
use toml::de::{DeTable, DeValue};

use super::{Given, Setting, SettingsError};

/// A problem in a file, with the place where it is.
type Problem = (usize, String);

/// The form of a value in a file: a number as it is, and anything else as a string. No value has a character that a
/// string would have to escape.
pub fn literal(text: &str) -> String {
    let is_number = text.starts_with(|c: char| c.is_ascii_digit()) && text.parse::<f64>().is_ok();
    if is_number {
        return text.to_owned();
    }

    format!("\"{text}\"")
}

/// The text of a value, or what is wrong with it.
fn text(value: &DeValue<'_>) -> Result<String, String> {
    match value {
        DeValue::String(text) => Ok(text.to_string()),
        DeValue::Integer(number) if number.radix() == 10 => Ok(number.as_str().to_owned()),
        DeValue::Float(number) => Ok(number.as_str().to_owned()),
        DeValue::Boolean(true) => Ok("on".to_owned()),
        DeValue::Boolean(false) => Ok("off".to_owned()),
        _ => Err("has to be a decimal number, a string, true or false".to_owned()),
    }
}

/// What to say about a key that is no setting. Its value may be a secret and is never repeated.
fn unknown(name: &str) -> String {
    let dashes = name.replace('_', "-").to_ascii_lowercase();
    match dashes.as_str() {
        "api-key" | "gravel-api-key" => {
            "the API key is no setting: put it into the environment variable GRAVEL_API_KEY"
                .to_owned()
        }
        "exa-api-key" | "exa-key" | "gravel-exa-api-key" => {
            "the key for Exa is no setting: put it into the environment variable GRAVEL_EXA_API_KEY"
                .to_owned()
        }
        "no-web-ui" => "there is no setting no-web-ui: write web-ui = false".to_owned(),
        "pack" | "url" | "config" => {
            format!("{dashes} is no setting of the engine: give it on the command line")
        }
        _ if Setting::find(&dashes).is_some() => {
            format!("there is no setting {name}: it is called {dashes}")
        }
        _ => format!(
            "there is no setting {name}: they have the names of the options, see `gravel serve --help`"
        ),
    }
}

/// Reads one entry into what is given.
fn entry(given: &mut Given, (key, value): (&str, &Spanned<DeValue<'_>>)) -> Result<(), String> {
    if matches!(value.get_ref(), DeValue::Table(_)) {
        return Err(format!("{key} is a table, but settings are not grouped"));
    }

    let setting = Setting::find(key).ok_or_else(|| unknown(key))?;
    let text = text(value.get_ref()).map_err(|problem| format!("{key} {problem}"))?;
    given.set((setting, &text)).map_err(|error| match error {
        SettingsError::Value { problem, .. } => format!("{key}: {problem}"),
        other => other.to_string(),
    })
}

/// Reads the text of a file.
fn parse(text: &str) -> Result<Given, Problem> {
    // The message of the parser does not quote the file, which its `Display` form does.
    let table = DeTable::parse(text).map_err(|error| {
        let start = error.span().map_or(0, |span| span.start);
        (start, error.message().to_owned())
    })?;
    let mut entries: Vec<_> = table.get_ref().iter().collect();
    // So that the first problem is reported that a reader would find.
    entries.sort_by_key(|(key, _)| key.span().start);
    let mut given = Given::default();
    for (key, value) in entries {
        entry(&mut given, (key.get_ref(), value)).map_err(|problem| (key.span().start, problem))?;
    }

    Ok(given)
}

/// The line of a place in a text, from 1.
fn line((text, place): (&str, usize)) -> usize {
    let before = &text.as_bytes()[..place.min(text.len())];
    before.split(|byte| *byte == b'\n').count()
}

impl Given {
    /// Reads the text of a config file.
    ///
    /// # Errors
    ///
    /// Fails with the line if it is no TOML, has a key that is no setting, or a value that is not allowed.
    pub fn from_toml(text: &str) -> Result<Self, SettingsError> {
        Self::from_text((Path::new("the config file"), text))
    }

    /// Reads a config file.
    ///
    /// # Errors
    ///
    /// Fails if it cannot be read, and as [`Self::from_toml`].
    pub fn from_file(path: &Path) -> Result<Self, SettingsError> {
        let text = std::fs::read_to_string(path).map_err(|source| SettingsError::Read {
            path: path.to_owned(),
            source,
        })?;
        Self::from_text((path, &text))
    }

    /// Reads the text of a file with a name for the errors.
    fn from_text((path, text): (&Path, &str)) -> Result<Self, SettingsError> {
        parse(text).map_err(|(place, problem)| SettingsError::File {
            path: path.to_owned(),
            line: line((text, place)),
            problem,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The error for the text of a file.
    fn error(text: &str) -> String {
        Given::from_toml(text).unwrap_err().to_string()
    }

    mod from_toml {
        use super::*;

        #[test]
        fn reads_numbers_strings_and_switches() {
            let given = Given::from_toml(
                "# a comment\ncontext = 65_536\ngpu = 1\npeer-alloc = \"35,65\"\ndefault-top-p = 0.9\n\
                 prompt-path = false\ndefault-temperature = 1.0\nlisten = '127.0.0.1:1'",
            )
            .unwrap();
            let expected = [
                ("context", "65536"),
                ("gpu", "1"),
                ("peer-alloc", "35,65"),
                ("default-top-p", "0.9"),
                ("prompt-path", "off"),
                ("default-temperature", "1"),
                ("listen", "127.0.0.1:1"),
            ];
            assert_eq!(given.names().count(), expected.len());
            for (name, text) in expected {
                assert_eq!(given.get(name), Some(text), "{name}");
            }

            assert!(Given::from_toml("").unwrap().is_empty());
        }

        #[test]
        fn names_the_line_and_the_key_of_what_is_wrong() {
            for (text, line, parts) in [
                (
                    "context = 1\nslots = 9",
                    2,
                    &["slots", "'9' is not 1 to 8"][..],
                ),
                ("\n\nnonsense = 1", 3, &["nonsense", "--help"]),
                ("ngram_table = \"ram\"", 1, &["it is called ngram-table"]),
                ("context = 1\ncontext = 2", 2, &["duplicate"]),
                (
                    "cpus = [2, 3]",
                    1,
                    &["cpus has to be a decimal number, a string"],
                ),
                ("slots = 0x2", 1, &["slots has to be a decimal number"]),
                ("context = 1.5", 1, &["context", "'1.5'"]),
                ("[memory]\nram-free-mib = 1", 1, &["memory is a table"]),
                ("pack = \"p\"", 1, &["on the command line"]),
                ("no-web-ui = true", 1, &["web-ui = false"]),
                ("context =", 1, &[]),
            ] {
                let found = error(text);
                let start = format!("the config file, line {line}: ");
                assert!(found.starts_with(&start), "{text}: {found}");
                for part in parts {
                    assert!(found.contains(part), "{text}: {found}");
                }
            }
        }

        #[test]
        fn never_repeats_a_secret() {
            for text in [
                "api-key = \"hunter2\"",
                "api_key = \"hunter2\"",
                "token = \"hunter2\"",
                "api-key = hunter2",
                "api-key = \"hunter2",
            ] {
                let found = error(text);
                assert!(!found.contains("hunter2"), "{found}");
            }

            assert!(error("api-key = \"x\"").contains("GRAVEL_API_KEY"));
            for name in ["exa-api-key", "GRAVEL_EXA_API_KEY", "exa_key"] {
                let found = error(&format!("{name} = \"hunter2\""));
                assert!(found.contains("variable GRAVEL_EXA_API_KEY"), "{found}");
                assert!(!found.contains("hunter2"), "{found}");
            }
        }
    }

    mod example {
        use super::*;
        use crate::{Resolved, Use};

        /// The file in the documentation.
        const EXAMPLE: &str = include_str!("../../../docs/gravel.example.toml");

        /// The settings of an example.
        fn settings(text: &str) -> Resolved {
            let given = Given::from_toml(text).unwrap();
            let resolved = Resolved::new((&given, &Given::default())).unwrap();
            resolved.check(Use::Server).unwrap();
            resolved
        }

        #[test]
        fn has_only_default_values_as_it_is() {
            assert_eq!(settings(EXAMPLE).differences(), Vec::<String>::new());
        }

        #[test]
        fn says_the_truth_about_what_is_commented_out() {
            // Every line that is a setting once the mark is gone.
            let is_setting = |line: &str| {
                let name = line.split(" = ").next().unwrap_or_default();
                Setting::find(name).is_some() && line.contains(" = ")
            };
            let lines = EXAMPLE
                .lines()
                .map(|line| line.trim_start_matches("# "))
                .filter(|line| is_setting(line));
            let lines: Vec<&str> = lines.collect();
            assert!(lines.len() > 15, "{lines:?}");
            let changed = settings(&lines.join("\n")).differences();
            assert_eq!(changed, ["cpu-threads = 4 (config file)"]);
        }
    }

    mod from_file {
        use super::*;

        #[test]
        fn names_the_file() {
            let path = std::env::temp_dir().join(format!("gravel-{}.toml", std::process::id()));
            let missing = Given::from_file(&path).unwrap_err().to_string();
            assert!(missing.contains(&path.display().to_string()), "{missing}");
            std::fs::write(&path, "slots = 3\nx = 1").unwrap();
            let wrong = Given::from_file(&path).unwrap_err().to_string();
            assert!(
                wrong.starts_with(&format!("{}, line 2: ", path.display())),
                "{wrong}"
            );
            std::fs::write(&path, "slots = 3").unwrap();
            let given = Given::from_file(&path).unwrap();
            assert_eq!(given.get("slots"), Some("3"));
            std::fs::remove_file(path).unwrap();
        }
    }
}
