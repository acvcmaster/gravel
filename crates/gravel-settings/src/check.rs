//! Refuses settings that are allowed one by one and cannot be honoured together, or not on this machine.
//!
//! Everything here runs before the weights are read. What depends on the free memory of a card is for the engine's own
//! plan, which comes next.

use gravel_core::ngram::{NgramStore, TablePlace};
use gravel_core::ram::RamPlan;
use gravel_model::pack::Pack;

use super::value::{Ranking, Switch};
use super::{Origin, Resolved, SettingsError};

/// Settings that mean nothing because of another one.
struct Moot {
    /// Whether that is so.
    applies: bool,
    /// The setting that makes the others meaningless.
    by: &'static str,
    /// What to say about it.
    why: &'static str,
    /// The others.
    names: &'static [&'static str],
}

/// Turns what was found into a result.
fn refuse(problems: Vec<String>) -> Result<(), SettingsError> {
    if problems.is_empty() {
        return Ok(());
    }

    Err(SettingsError::Refused(problems))
}

impl Resolved {
    /// What makes other settings meaningless.
    fn moot(&self) -> [Moot; 6] {
        let settings = &self.settings;
        [
            Moot {
                applies: settings.prompt_path == Switch::Off,
                by: "prompt-path",
                why: "has no effect with --prompt-path off",
                names: &[
                    "prompt-pass-tokens",
                    "prompt-chunk-tokens",
                    "prompt-ring-experts",
                    "prompt-min-tokens",
                    "prompt-slice-tokens",
                    "prompt-timeout-secs",
                ],
            },
            Moot {
                applies: settings.ngram_table == TablePlace::Ram,
                by: "ngram-table",
                why: "has no effect with --ngram-table ram, which has no cache and no reads",
                names: &["ngram-cache-mib", "ngram-queue-depth"],
            },
            Moot {
                applies: settings.gpu.peer.is_none(),
                by: "gpu",
                why: "is about a second card, so it needs --gpu MAIN,PEER",
                names: &[
                    "peer-alloc",
                    "peer-vram-free-mib",
                    "peer-deadline-ms",
                    "peer-reply",
                ],
            },
            Moot {
                applies: settings.gpu.peer.is_some(),
                by: "gpu",
                why: "is for one card: with two, --peer-alloc says how many experts each of them holds",
                names: &["gpu-experts"],
            },
            Moot {
                applies: settings.swap_policy == Ranking::Lru,
                by: "swap-policy",
                why: "has no effect with --swap-policy lru",
                names: &["swap-half-life-tokens"],
            },
            Moot {
                applies: settings.slots.get() == 1,
                by: "slots",
                why: "has no effect with one slot",
                names: &["batch-rows", "prompt-slice-tokens"],
            },
        ]
    }

    /// The settings that mean nothing and have another value than the default one, each with what to say about it. The
    /// default value asks for nothing, so nobody misses it.
    fn without_effect(&self) -> Vec<(&'static str, &'static str, Origin)> {
        let differs = |name: &str| {
            self.iter()
                .any(|(setting, text, _)| setting.name == name && text != setting.default)
        };
        self.moot()
            .iter()
            .filter(|moot| moot.applies)
            .flat_map(|moot| {
                moot.names
                    .iter()
                    .map(|name| (*name, moot.why, self.origin(moot.by)))
            })
            .filter(|(name, ..)| differs(name))
            .collect()
    }

    /// Whether a setting has a value of its own that means nothing.
    pub(crate) fn is_without_effect(&self, name: &str) -> bool {
        self.without_effect().iter().any(|(moot, ..)| *moot == name)
    }

    /// What was asked for and cannot happen. A setting of the config file is left alone if the command line made it
    /// meaningless: the command line wins, and the file is still right without it.
    fn unheard(&self) -> Vec<String> {
        self.without_effect()
            .into_iter()
            .filter(|(name, _, by)| self.origin(name) >= *by)
            .map(|(name, why, _)| format!("--{name} {why}"))
            .collect()
    }

    /// The numbers that do not go together.
    fn mismatches(&self) -> Vec<String> {
        let settings = &self.settings;
        let chunk = settings.prompt_chunk_tokens.get();
        let pass = settings.prompt_pass_tokens.get();
        let slice = settings.prompt_slice_tokens.get();
        let (slots, rows) = (settings.slots.get(), settings.batch_rows.get());
        let context = settings.context.get();
        let runs_passes = settings.prompt_path == Switch::On;
        let mut problems = Vec::new();
        if runs_passes && !pass.is_multiple_of(chunk) {
            problems.push(format!(
                "--prompt-pass-tokens {pass} is no multiple of --prompt-chunk-tokens {chunk}"
            ));
        }

        if runs_passes && slots > 1 && !slice.is_multiple_of(chunk) {
            problems.push(format!(
                "--prompt-slice-tokens {slice} is no multiple of --prompt-chunk-tokens {chunk}"
            ));
        }

        if slots > rows {
            problems.push(format!(
                "--batch-rows {rows} has no room for a token of each of --slots {slots}"
            ));
        }

        if let Some(most) = settings.default_max_tokens.get()
            && most.get() > context
        {
            problems.push(format!(
                "--default-max-tokens {most} is more than --context {context}"
            ));
        }

        problems
    }

    /// Refuses settings that cannot be honoured together, whatever the machine.
    ///
    /// # Errors
    ///
    /// Fails with every problem there is, not only the first.
    pub fn check(&self) -> Result<(), SettingsError> {
        refuse([self.unheard(), self.mismatches()].concat())
    }

    /// Refuses what this machine cannot do: too little RAM, CPUs that the engine's threads must not use, and a pack that
    /// the n-gram rows cannot be read from. Nothing is loaded. `slots` are those the command uses.
    ///
    /// # Errors
    ///
    /// Fails with every problem there is, not only the first.
    pub fn check_machine(&self, (pack, slots): (&Pack, usize)) -> Result<(), SettingsError> {
        let cpus = self.settings.cpu_choice().resolve();
        let ram = RamPlan::new(&self.settings.ram(slots)).check();
        let ngram = NgramStore::probe((pack, self.settings.ngram()));
        let problems = [
            cpus.err().map(|error| error.to_string()),
            ram.err().map(|error| error.to_string()),
            ngram.err().map(|error| error.to_string()),
        ];
        refuse(problems.into_iter().flatten().collect())
    }
}

#[cfg(test)]
mod tests {
    use crate::tests::{given, resolve};
    use crate::{Given, Resolved, SETTINGS};

    /// What is wrong with settings of the command line.
    fn problems(pairs: &[(&str, &str)]) -> String {
        resolve(pairs)
            .check()
            .map_or_else(|error| error.to_string(), |()| String::new())
    }

    mod check {
        use super::*;

        #[test]
        fn accepts_the_defaults_and_each_setting_by_itself_at_its_default() {
            assert_eq!(problems(&[]), "");
            let two = resolve(&[("gpu", "0,1"), ("slots", "8")]);
            assert!(two.check().is_ok());
        }

        #[test]
        fn names_only_settings_that_exist() {
            for moot in resolve(&[]).moot() {
                for name in moot.names.iter().chain([&moot.by]) {
                    assert!(
                        SETTINGS.iter().any(|setting| setting.name == *name),
                        "{name}"
                    );
                }
            }
        }

        #[test]
        fn refuses_a_setting_without_an_effect() {
            for (pairs, name) in [
                (
                    &[("prompt-path", "off"), ("prompt-min-tokens", "9")][..],
                    "--prompt-min-tokens",
                ),
                (
                    &[("ngram-table", "ram"), ("ngram-cache-mib", "9")],
                    "--ngram-cache-mib",
                ),
                (
                    &[("ngram-table", "ram"), ("ngram-queue-depth", "8")],
                    "--ngram-queue-depth",
                ),
                (&[("peer-alloc", "35,65")], "--gpu MAIN,PEER"),
                (&[("peer-deadline-ms", "9")], "--peer-deadline-ms"),
                (&[("gpu", "0,1"), ("gpu-experts", "9")], "--gpu-experts"),
                (
                    &[("swap-policy", "lru"), ("swap-half-life-tokens", "9")],
                    "--swap-half-life-tokens",
                ),
                (&[("batch-rows", "8")], "--batch-rows"),
                (&[("prompt-slice-tokens", "512")], "--prompt-slice-tokens"),
            ] {
                let found = problems(pairs);
                assert!(found.contains(name), "{pairs:?}: {found}");
            }
        }

        #[test]
        fn accepts_settings_of_the_file_that_the_command_line_makes_meaningless() {
            let file = given(&[("prompt-min-tokens", "9"), ("prompt-path", "on")]);
            let off = given(&[("prompt-path", "off")]);
            assert!(Resolved::new((&file, &off)).unwrap().check().is_ok());
            // The other way round the user asks for something that will not happen.
            let min = given(&[("prompt-min-tokens", "9")]);
            assert!(Resolved::new((&off, &min)).unwrap().check().is_err());
            let both = given(&[("prompt-path", "off"), ("prompt-min-tokens", "9")]);
            let none = Given::default();
            assert!(Resolved::new((&both, &none)).unwrap().check().is_err());
        }

        #[test]
        fn accepts_a_default_value_that_means_nothing() {
            assert_eq!(
                problems(&[("ngram-table", "ram"), ("ngram-cache-mib", "256")]),
                ""
            );
        }

        #[test]
        fn accepts_what_is_printed_of_settings_that_it_accepts() {
            let file = given(&[("prompt-min-tokens", "9"), ("slots", "3")]);
            let line = given(&[("prompt-path", "off"), ("ngram-table", "ram")]);
            let before = Resolved::new((&file, &line)).unwrap();
            before.check().unwrap();
            let text = before.to_string();
            assert!(text.contains("\n# prompt-min-tokens = 9 "), "{text}");
            let printed = Given::from_toml(&text).unwrap();
            let after = Resolved::new((&printed, &Given::default())).unwrap();
            after.check().unwrap();
            assert_eq!(after.settings.slots, before.settings.slots);
            assert_eq!(after.settings.prompt(), None);
        }

        #[test]
        fn refuses_numbers_that_do_not_go_together_with_both() {
            let pass = problems(&[("prompt-chunk-tokens", "500")]);
            assert!(pass.contains("4096") && pass.contains("500"), "{pass}");
            assert!(!pass.contains("slice"), "one slot never slices: {pass}");
            let slice = problems(&[
                ("slots", "2"),
                ("prompt-chunk-tokens", "768"),
                ("prompt-pass-tokens", "7680"),
            ]);
            assert!(slice.contains("--prompt-slice-tokens 1024"), "{slice}");
            let rows = problems(&[("slots", "8"), ("batch-rows", "7")]);
            assert!(
                rows.contains("--batch-rows 7") && rows.contains("--slots 8"),
                "{rows}"
            );
            let most = problems(&[("context", "1000"), ("default-max-tokens", "1001")]);
            assert!(most.contains("1001") && most.contains("1000"), "{most}");
            let off = problems(&[("prompt-path", "off"), ("slots", "2")]);
            assert_eq!(off, "");
        }

        #[test]
        fn lists_every_problem() {
            let found = problems(&[
                ("context", "10"),
                ("default-max-tokens", "11"),
                ("peer-alloc", "1,1"),
            ]);
            assert_eq!(found.lines().count(), 3, "{found}");
        }
    }
}
