//! Refuses settings that are allowed one by one and cannot be honoured together, whatever the machine. What this machine
//! cannot do is for the engine, which finds out before it reads the weights: see `CardRunner::load`.

use gravel_core::ngram::TablePlace;

use super::value::{Drafter, Guessing, Ranking, Switch, WebSearch};
use super::{Origin, Resolved, SettingsError};

/// The most drafts of the MTP layer.
const MTP_DRAFTS: usize = 3;

/// Who uses the settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Use {
    /// `gravel serve`.
    Server,
    /// A command that runs one request at a time for itself. The slots and the settings of the server come from a file that is
    /// made for `gravel serve` too, and mean nothing here.
    Alone,
}

/// Settings that mean something only with several slots.
const FOR_SLOTS: &[&str] = &["batch-rows", "prompt-slice-tokens"];

/// Settings of the cards, which mean nothing in the CPU mode. `prompt-chunk-tokens` is not one: the CPU mode runs prompts
/// in chunks of that size too.
const FOR_CARDS: &[&str] = &[
    "gpu-experts",
    // The CPU mode keeps all experts in RAM for now (`ssd-experts.md`).
    "expert-ram",
    "vram-free-mib",
    "prompt-path",
    "prompt-pass-tokens",
    "prompt-ring-experts",
    "prompt-min-tokens",
    "prompt-fp4",
    "prompt-timeout-secs",
    "window-rows",
    "batch-rows",
    "swap-policy",
    "swap-half-life-tokens",
    "swap-copies-per-window",
    "expert-prediction",
    "expert-prediction-percent",
    "expert-prediction-experts",
    "expert-prediction-spares",
    "expert-prediction-margin-us",
    "max-images",
    "max-image-mib",
    "max-image-megapixels",
    "image-memory-mib",
    "image-timeout-secs",
];

/// Settings that the CPU mode, `--gpu none`, refuses with another value than the default: those of the cards, and what
/// it does not do.
const NOT_IN_CPU_MODE: &[&str] = &[
    "slots",
    "drafter",
    "draft-tokens",
    "vision",
    "prompt-slice-tokens",
    "peer-alloc",
    "peer-vram-free-mib",
    "peer-deadline-ms",
    "peer-reply",
];

/// Whether the CPU mode refuses a setting with another value than its default.
#[must_use]
pub fn is_for_cards(name: &str) -> bool {
    FOR_CARDS.contains(&name) || NOT_IN_CPU_MODE.contains(&name)
}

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
    /// Whether they are refused from any source. Otherwise a setting of the config file is left alone if the command
    /// line made it meaningless. The CPU mode refuses the settings of the cards wherever they come from: a file made
    /// for a card would otherwise be honoured in part without a word.
    any_source: bool,
}

/// Turns what was found into a result.
fn refuse(problems: Vec<String>) -> Result<(), SettingsError> {
    if problems.is_empty() {
        return Ok(());
    }

    Err(SettingsError::Refused(problems))
}

impl Resolved {
    /// What makes the settings of the cards meaningless: the CPU mode, and one card.
    fn moot_of_cards(&self) -> [Moot; 2] {
        let settings = &self.settings;
        [
            Moot {
                applies: settings.gpu.is_cpu(),
                by: "gpu",
                why: "is for a card, and has no effect in the CPU mode, --gpu none",
                names: FOR_CARDS,
                any_source: true,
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
                any_source: settings.gpu.is_cpu(),
            },
        ]
    }

    /// What makes other settings meaningless.
    fn moot(&self) -> Vec<Moot> {
        let settings = &self.settings;
        let others = [
            Moot {
                applies: settings.prompt_path == Switch::Off,
                by: "prompt-path",
                why: "has no effect with --prompt-path off",
                names: &[
                    "prompt-pass-tokens",
                    "prompt-chunk-tokens",
                    "prompt-ring-experts",
                    "prompt-min-tokens",
                    "prompt-fp4",
                    "prompt-slice-tokens",
                    "prompt-timeout-secs",
                ],
                any_source: false,
            },
            Moot {
                applies: settings.ngram_table == TablePlace::Ram,
                by: "ngram-table",
                why: "has no effect with --ngram-table ram, which has no cache and no reads",
                names: &["ngram-cache-mib", "ngram-queue-depth"],
                any_source: false,
            },
            Moot {
                applies: settings.gpu.peer.is_some(),
                by: "gpu",
                why: "is for one card: with two, --peer-alloc says how many experts each of them holds",
                names: &["gpu-experts"],
                any_source: false,
            },
            Moot {
                applies: settings.swap_policy == Ranking::Lru,
                by: "swap-policy",
                why: "has no effect with --swap-policy lru",
                names: &["swap-half-life-tokens"],
                any_source: false,
            },
            Moot {
                applies: settings.vision == Switch::Off,
                by: "vision",
                why: "has no effect with --vision off",
                names: &[
                    "max-images",
                    "max-image-mib",
                    "max-image-megapixels",
                    "image-memory-mib",
                    "image-timeout-secs",
                ],
                any_source: false,
            },
            Moot {
                applies: settings.expert_prediction != Guessing::TokenId,
                by: "expert-prediction",
                why: "has no effect without --expert-prediction token-id",
                names: &["expert-prediction-percent"],
                any_source: false,
            },
            Moot {
                applies: settings.expert_prediction != Guessing::Router,
                by: "expert-prediction",
                why: "has no effect without --expert-prediction router",
                names: &[
                    "expert-prediction-experts",
                    "expert-prediction-spares",
                    "expert-prediction-margin-us",
                ],
                any_source: false,
            },
            Moot {
                applies: settings.drafter == Drafter::Off,
                by: "drafter",
                why: "has no effect without a --drafter",
                names: &["draft-tokens"],
                any_source: false,
            },
            Moot {
                applies: settings.web_ui == Switch::Off,
                by: "web-ui",
                why: "is for the web page, which --no-web-ui turns off, so it would do nothing",
                names: &["web-search"],
                any_source: false,
            },
            Moot {
                applies: settings.slots.get() == 1,
                by: "slots",
                why: "has no effect with one slot",
                names: FOR_SLOTS,
                any_source: false,
            },
        ];
        self.moot_of_cards().into_iter().chain(others).collect()
    }

    /// The settings that mean nothing and have another value than the default one, each with what to say about it and
    /// the origin of the setting that makes it meaningless, or [`Origin::Default`] if it is refused from any source.
    /// The default value asks for nothing, so nobody misses it.
    fn without_effect(&self) -> Vec<(&'static str, &'static str, Origin)> {
        let differs = |name: &str| {
            self.iter()
                .any(|(setting, text, _)| setting.name == name && text != setting.default)
        };
        self.moot()
            .iter()
            .filter(|moot| moot.applies)
            .flat_map(|moot| {
                let by = if moot.any_source {
                    Origin::Default
                } else {
                    self.origin(moot.by)
                };
                moot.names.iter().map(move |name| (*name, moot.why, by))
            })
            .filter(|(name, ..)| differs(name))
            .collect()
    }

    /// Whether a setting has a value of its own that means nothing.
    #[must_use]
    pub fn is_without_effect(&self, name: &str) -> bool {
        self.without_effect().iter().any(|(moot, ..)| *moot == name)
    }

    /// What was asked for and cannot happen. A setting of the config file is left alone if the command line made it
    /// meaningless: the command line wins, and the file is still right without it. The settings of the cards in the CPU
    /// mode are the exception (see [`Moot::any_source`]).
    fn unheard(&self, by_whom: Use) -> Vec<String> {
        let is_used =
            |name| by_whom == Use::Server || !FOR_SLOTS.contains(&name) && name != "web-search";
        self.without_effect()
            .into_iter()
            .filter(|(name, _, by)| is_used(*name) && self.origin(name) >= *by)
            .map(|(name, why, _)| format!("--{name} {why}"))
            .collect()
    }

    /// The numbers that do not go together.
    fn mismatches(&self, by_whom: Use) -> Vec<String> {
        let settings = &self.settings;
        let chunk = settings.prompt_chunk_tokens.get();
        let pass = settings.prompt_pass_tokens.get();
        let slice = settings.prompt_slice_tokens.get();
        let slots = match by_whom {
            Use::Server => settings.slots.get(),
            Use::Alone => 1,
        };
        let rows = settings.batch_rows.get();
        let context = settings.context.get();
        let is_cpu = settings.gpu.is_cpu();
        let runs_passes = settings.prompt_path == Switch::On && !is_cpu;
        let mut problems = self.cpu_mismatches(by_whom);
        if settings.prompt_path == Switch::Off && !is_cpu && settings.vision == Switch::On {
            problems.push(
                "--prompt-path off does not work with images, which need it: give --vision off too"
                    .to_owned(),
            );
        }

        if settings.drafter != Drafter::Off && slots > 1 {
            problems.push(format!(
                "--drafter {} works with one slot only, not with --slots {slots}",
                settings.drafter
            ));
        }

        if let Some(drafts) = settings.draft_tokens.get()
            && settings.drafter == Drafter::Mtp
            && drafts.get() > MTP_DRAFTS
        {
            problems.push(format!(
                "--draft-tokens {drafts} is more than the {MTP_DRAFTS} that --drafter mtp drafts"
            ));
        }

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

    /// What the CPU mode, `--gpu none`, does not do. See `docs/spec/cpu-mode.md`.
    fn cpu_mismatches(&self, by_whom: Use) -> Vec<String> {
        let settings = &self.settings;
        if !settings.gpu.is_cpu() {
            return Vec::new();
        }

        let mut problems = Vec::new();
        if settings.drafter != Drafter::Off {
            problems.push(format!(
                "--drafter {} needs a card: the CPU mode, --gpu none, does not draft",
                settings.drafter
            ));
        }

        let slots = settings.slots.get();
        if by_whom == Use::Server && slots > 1 {
            problems.push(format!(
                "--slots {slots} needs a card: the CPU mode, --gpu none, runs one request at a time"
            ));
        }

        if settings.vision == Switch::On && self.origin("vision") != Origin::Default {
            problems.push(
                "--vision on needs a card: the CPU mode, --gpu none, takes no images".to_owned(),
            );
        }

        problems
    }

    /// Refuses settings that cannot be honoured together, whatever the machine.
    ///
    /// # Errors
    ///
    /// Fails with every problem there is, not only the first.
    pub fn check(&self, by_whom: Use) -> Result<(), SettingsError> {
        refuse([self.unheard(by_whom), self.mismatches(by_whom)].concat())
    }

    /// Who searches the web for the page, as far as there is a page.
    #[must_use]
    pub fn web_search(&self) -> WebSearch {
        match self.settings.web_ui {
            Switch::On => self.settings.web_search,
            Switch::Off => WebSearch::Off,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::tests::{given, resolve};
    use crate::{Given, Resolved, SETTINGS, Use};

    /// What is wrong with settings of the command line.
    fn problems(pairs: &[(&str, &str)]) -> String {
        resolve(pairs)
            .check(Use::Server)
            .map_or_else(|error| error.to_string(), |()| String::new())
    }

    mod check {
        use super::*;

        #[test]
        fn accepts_the_defaults_and_each_setting_by_itself_at_its_default() {
            assert_eq!(problems(&[]), "");
            let two = resolve(&[("gpu", "0,1"), ("slots", "8")]);
            assert!(two.check(Use::Server).is_ok());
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
                    &[("prompt-path", "off"), ("prompt-fp4", "on")],
                    "--prompt-fp4",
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
            let off = given(&[("prompt-path", "off"), ("vision", "off")]);
            assert!(
                Resolved::new((&file, &off))
                    .unwrap()
                    .check(Use::Server)
                    .is_ok()
            );
            // The other way round the user asks for something that will not happen.
            let min = given(&[("prompt-min-tokens", "9")]);
            assert!(
                Resolved::new((&off, &min))
                    .unwrap()
                    .check(Use::Server)
                    .is_err()
            );
            let both = given(&[("prompt-path", "off"), ("prompt-min-tokens", "9")]);
            let none = Given::default();
            assert!(
                Resolved::new((&both, &none))
                    .unwrap()
                    .check(Use::Server)
                    .is_err()
            );
        }

        #[test]
        fn refuses_settings_of_the_cards_in_the_file_when_the_command_line_asks_for_the_cpu_mode() {
            let file = given(&[
                ("gpu", "0,1"),
                ("gpu-experts", "9"),
                ("peer-alloc", "1,1"),
                ("prompt-fp4", "on"),
            ]);
            let line = given(&[("gpu", "none")]);
            let refused = Resolved::new((&file, &line))
                .unwrap()
                .check(Use::Server)
                .unwrap_err()
                .to_string();
            for part in ["--gpu-experts", "--peer-alloc", "--prompt-fp4"] {
                assert!(refused.contains(part), "{part}: {refused}");
            }

            // A second card that the command line drops is still the user's to decide without the CPU mode.
            let one = given(&[("gpu", "0")]);
            let file = given(&[("gpu", "0,1"), ("peer-alloc", "1,1")]);
            assert!(
                Resolved::new((&file, &one))
                    .unwrap()
                    .check(Use::Server)
                    .is_ok()
            );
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
            let line = given(&[
                ("prompt-path", "off"),
                ("vision", "off"),
                ("ngram-table", "ram"),
            ]);
            let before = Resolved::new((&file, &line)).unwrap();
            before.check(Use::Server).unwrap();
            let text = before.to_string();
            assert!(text.contains("\n# prompt-min-tokens = 9 "), "{text}");
            let printed = Given::from_toml(&text).unwrap();
            let after = Resolved::new((&printed, &Given::default())).unwrap();
            after.check(Use::Server).unwrap();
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
            let off = problems(&[("prompt-path", "off"), ("vision", "off"), ("slots", "2")]);
            assert_eq!(off, "");
        }

        #[test]
        fn refuses_what_drafting_and_images_cannot_do() {
            for (pairs, parts) in [
                (
                    &[("drafter", "mtp"), ("slots", "2")][..],
                    ["mtp works with one slot", "--slots 2"],
                ),
                (
                    &[("drafter", "mtp"), ("draft-tokens", "4")],
                    ["--draft-tokens 4", "the 3 that"],
                ),
                (
                    &[("draft-tokens", "4")],
                    ["--draft-tokens", "without a --drafter"],
                ),
                (
                    &[("prompt-path", "off")],
                    ["--prompt-path off", "--vision off"],
                ),
                (
                    &[("vision", "off"), ("max-images", "4")],
                    ["--max-images", "--vision off"],
                ),
                (
                    &[("web-ui", "off"), ("web-search", "ddg")],
                    ["--web-search", "--no-web-ui"],
                ),
            ] {
                let found = problems(pairs);
                for part in parts {
                    assert!(found.contains(part), "{pairs:?}: {found}");
                }
            }

            assert_eq!(
                problems(&[("drafter", "dflash2"), ("draft-tokens", "7")]),
                ""
            );
        }

        #[test]
        fn refuses_what_the_cpu_mode_cannot_do() {
            assert_eq!(problems(&[("gpu", "none")]), "");
            assert_eq!(problems(&[("gpu", "none"), ("vision", "off")]), "");
            assert_eq!(
                problems(&[("gpu", "none"), ("prompt-chunk-tokens", "500")]),
                ""
            );
            for (pairs, parts) in [
                (
                    &[("gpu", "none"), ("drafter", "mtp")][..],
                    ["--drafter mtp needs a card", "--gpu none"],
                ),
                (
                    &[("gpu", "none"), ("slots", "2")],
                    ["--slots 2 needs a card", "one request at a time"],
                ),
                (
                    &[("gpu", "none"), ("vision", "on")],
                    ["--vision on needs a card", "no images"],
                ),
                (
                    &[("gpu", "none"), ("gpu-experts", "9")],
                    ["--gpu-experts", "the CPU mode"],
                ),
                (
                    &[("gpu", "none"), ("prompt-path", "off")],
                    ["--prompt-path", "the CPU mode"],
                ),
            ] {
                let found = problems(pairs);
                for part in parts {
                    assert!(found.contains(part), "{pairs:?}: {found}");
                }
            }

            let alone = resolve(&[("gpu", "none"), ("slots", "2")]);
            assert!(alone.check(Use::Alone).is_ok());
        }

        #[test]
        fn leaves_the_settings_of_the_server_alone_in_other_commands() {
            let file = given(&[
                ("slots", "4"),
                ("batch-rows", "3"),
                ("web-ui", "off"),
                ("web-search", "exa"),
            ]);
            let line = given(&[("drafter", "mtp")]);
            let resolved = Resolved::new((&file, &line)).unwrap();
            resolved.check(Use::Alone).unwrap();
            let refused = resolved.check(Use::Server).unwrap_err().to_string();
            assert_eq!(refused.lines().count(), 4, "{refused}");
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
