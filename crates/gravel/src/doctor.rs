//! `gravel doctor`: prints what the engine would meet on this machine, and commands that run on it.

use std::io::{self, Write as _};
use std::path::Path;

use gravel_core::backend::CardOptions;
use gravel_core::doctor::{
    Asked, Choice, CpuCheck, CpuSetup, CpuSuggestion, DoctorRequest, Finding, Suggestion, Verdict,
    Wish, examine, examine_cpu, format_name,
};
use gravel_settings::{Given, Origin, Resolved, SETTINGS, ServerOptions, Use, is_for_cards};

use crate::cli::DoctorArgs;
use crate::failure::Failure;
use crate::source::resolve;

/// What stands for the pack if there is none.
const PLACEHOLDER: &str = "/REPLACE/WITH/YOUR/PACK.gravel";

/// The line of a finding.
fn line(finding: &Finding) -> String {
    let mark = match finding.verdict {
        Verdict::Good => "ok",
        Verdict::Note => "note",
        Verdict::Bad => "BAD",
    };
    format!("{mark:<5} {:<18} {}", finding.subject, finding.detail)
}

/// A word for a POSIX shell, in quotes only if it needs them.
fn quote(text: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || "/._-+,:=@%".contains(c);
    if !text.is_empty() && text.chars().all(plain) {
        return text.to_owned();
    }

    format!("'{}'", text.replace('\'', r"'\''"))
}

/// A path that works from any directory, quoted. `None` if a terminal cannot show it as it is.
fn shell_path(path: &Path) -> Option<String> {
    let path = std::path::absolute(path).ok()?;
    let text = path.to_str()?;
    (!text.chars().any(char::is_control)).then(|| quote(text))
}

/// What to call this program: `gravel` if a shell finds it by that name, and its path otherwise.
fn program() -> String {
    let Ok(this) = std::env::current_exe().and_then(std::fs::canonicalize) else {
        return "gravel".to_owned();
    };
    let found = std::env::var_os("PATH").is_some_and(|path| {
        let first = std::env::split_paths(&path)
            .map(|directory| directory.join("gravel"))
            .find(|file| file.is_file());
        first.and_then(|file| file.canonicalize().ok()) == Some(this.clone())
    });
    if found {
        return "gravel".to_owned();
    }

    shell_path(&this).unwrap_or_else(|| "gravel".to_owned())
}

/// The options that were given and are no part of a [`Choice`], for the commands that are printed.
#[derive(Debug, Default)]
struct Kept {
    /// The second card.
    peer: Option<u32>,
    /// Options that every command has, each with a space in front.
    common: String,
    /// Those of `gravel serve` alone.
    server: String,
    /// Those of [`Self::common`] that the CPU mode takes.
    cpu_common: String,
    /// Those of [`Self::server`] that the CPU mode takes.
    cpu_server: String,
}

impl Kept {
    /// Keeps the options of a command line.
    fn new((options, peer): (&ServerOptions, Option<u32>)) -> Result<Self, Failure> {
        let mut kept = Self {
            peer,
            ..Self::default()
        };
        if let Some(path) = &options.config {
            let path = shell_path(path).ok_or_else(|| {
                Failure::Usage("the path of the config file cannot be printed".to_owned())
            })?;
            kept.common = format!(" --config {path}");
            kept.cpu_common.clone_from(&kept.common);
            kept.cover_the_file(
                &options
                    .file()
                    .map_err(|error| Failure::Usage(error.to_string()))?,
            );
        }

        for setting in SETTINGS {
            // A choice has these.
            if ["gpu", "context", "dense"].contains(&setting.name) {
                continue;
            }

            if let Some(value) = options.given.get(setting.name) {
                let words = [" --", setting.name, " ", &quote(value)].concat();
                let (place, cpu) = if setting.group.is_for_the_server() {
                    (&mut kept.server, &mut kept.cpu_server)
                } else {
                    (&mut kept.common, &mut kept.cpu_common)
                };
                place.push_str(&words);
                if !is_for_cards(setting.name) {
                    cpu.push_str(&words);
                }
            }
        }

        Ok(kept)
    }

    /// Gives the CPU mode's commands the value that it takes of each setting of the cards that the config file sets
    /// otherwise, as the CPU mode refuses those wherever they come from: the default, and `off` for `vision`.
    fn cover_the_file(&mut self, file: &Given) {
        SETTINGS
            .iter()
            .filter(|setting| is_for_cards(setting.name))
            .filter_map(|setting| {
                let value = match setting.name {
                    "vision" => "off",
                    _ => setting.default,
                };
                file.get(setting.name)
                    .is_some_and(|written| written != value)
                    .then_some((setting, value))
            })
            .for_each(|(setting, value)| {
                let place = if setting.group.is_for_the_server() {
                    &mut self.cpu_server
                } else {
                    &mut self.cpu_common
                };
                place.push_str(&[" --", setting.name, " ", &quote(value)].concat());
            });
    }
}

/// The commands that run a choice. An option that a [`Choice`] gets later is written here.
fn commands((program, pack, choice): (&str, &str, &Choice), kept: &Kept) -> Vec<String> {
    let peer = kept
        .peer
        .map_or_else(String::new, |peer| format!(",{peer}"));
    [("chat", ""), ("serve", kept.server.as_str())]
        .map(|(command, more)| {
            format!(
                "{program} {command} --pack {pack} --gpu {}{peer} --context {} --dense {}{}{more}",
                choice.card,
                choice.context,
                format_name(choice.format),
                kept.common
            )
        })
        .to_vec()
}

/// The commands that run the CPU mode.
fn cpu_commands((program, pack, setup): (&str, &str, &CpuSetup), kept: &Kept) -> Vec<String> {
    [("chat", ""), ("serve", kept.cpu_server.as_str())]
        .map(|(command, more)| {
            format!(
                "{program} {command} --pack {pack} --gpu none --context {} --dense {}{}{more}",
                setup.context,
                format_name(setup.format),
                kept.cpu_common
            )
        })
        .to_vec()
}

/// The path of the pack for a command, and a line about it if there is none to print.
fn printed_pack(pack: Option<&Path>) -> (String, Option<String>) {
    let path = pack.and_then(shell_path);
    let missing = match (pack, &path) {
        (None, _) => Some("no --pack was given"),
        (Some(_), None) => Some("the path of the pack cannot be printed"),
        _ => None,
    };
    let note = missing.map(|why| format!("- {why}: replace {PLACEHOLDER} with the path of yours"));
    (path.unwrap_or_else(|| PLACEHOLDER.to_owned()), note)
}

/// The section with the commands of the CPU mode.
fn cpu_section(
    (suggestion, program, pack): (&CpuSuggestion, &str, Option<&Path>),
    kept: &Kept,
) -> String {
    let (setup, reasons) = match suggestion {
        CpuSuggestion::Nothing { fix } => {
            let mut lines = vec!["The CPU mode cannot work yet. Fix this first:".to_owned()];
            lines.extend(fix.iter().map(|text| format!("- {text}")));
            return lines.join("\n");
        }
        CpuSuggestion::Fits { setup, reasons } => (setup, reasons),
    };
    let mut lines = vec![
        "CPU mode (experimental; one request at a time, far slower than a card, no drafting and no images):"
            .to_owned(),
    ];
    lines.extend(reasons.iter().map(|text| format!("- {text}")));
    let (path, note) = printed_pack(pack);
    lines.extend(note);
    lines.push(String::new());
    lines.extend(cpu_commands((program, &path, setup), kept));
    lines.join("\n")
}

/// Checks the CPU mode and prints what it found and how to run it. Returns how many checks failed.
fn report_cpu(
    (args, resolved, options): (&DoctorArgs, &Resolved, &CardOptions),
    (kept, pack_checks): (&Kept, bool),
) -> anyhow::Result<usize> {
    let options = CardOptions {
        card: None,
        peer: None,
        ..options.clone()
    };
    let check = CpuCheck {
        options: &options,
        format_fixed: resolved.origin("dense") != Origin::Default,
        pack: args
            .pack
            .as_deref()
            .filter(|_| pack_checks)
            .map(|path| (path, args.checksums)),
    };
    let mut bad = 0;
    let mut written = Ok(());
    let suggestion = examine_cpu(&check, &mut |finding| {
        bad += usize::from(finding.verdict == Verdict::Bad);
        let result = writeln!(io::stdout().lock(), "{}", line(&finding));
        written = std::mem::replace(&mut written, Ok(())).and(result);
    });
    written?;
    let section = cpu_section((&suggestion, &program(), args.pack.as_deref()), kept);
    writeln!(io::stdout().lock(), "\n{section}")?;
    Ok(bad)
}

/// The section with the commands.
fn section((suggestion, program, pack): (&Suggestion, &str, Option<&Path>), kept: &Kept) -> String {
    let (choice, reasons, mut lines) = match suggestion {
        Suggestion::Nothing { fix } => {
            let mut lines = vec!["No configuration can work yet. Fix this first:".to_owned()];
            lines.extend(fix.iter().map(|text| format!("- {text}")));
            return lines.join("\n");
        }
        Suggestion::AsAsked { choice, reasons } => {
            (choice, reasons, vec!["Suggested configuration:".to_owned()])
        }
        Suggestion::Different {
            choice,
            change,
            reasons,
        } => (
            choice,
            reasons,
            vec![
                "Alternative configuration, different from what was checked:".to_owned(),
                format!("- {change}"),
            ],
        ),
    };
    lines.extend(reasons.iter().map(|text| format!("- {text}")));
    let (path, note) = printed_pack(pack);
    lines.extend(note);
    lines.push(String::new());
    lines.extend(commands((program, &path, choice), kept));
    lines.join("\n")
}

/// What to check, from the settings and what they make of the engine.
fn wish<'a>((resolved, options): (&Resolved, &'a CardOptions)) -> Wish<'a> {
    let is_set = |name| resolved.origin(name) != Origin::Default;
    let engine = &options.engine;
    Wish {
        card: options.card.filter(|_| is_set("gpu")),
        context: Asked {
            value: engine.context,
            fixed: is_set("context"),
        },
        format: Asked {
            value: engine.format,
            fixed: is_set("dense"),
        },
        base: engine,
        peer: options.peer.as_ref(),
    }
}

/// Runs the command. It fails if anything is in the engine's way.
pub fn run(args: &DoctorArgs) -> anyhow::Result<()> {
    if args.print {
        // Also if they cannot work together: they are what one wants to see then.
        let resolved = args
            .settings
            .resolve()
            .map_err(|error| Failure::Usage(error.to_string()))?;
        write!(io::stdout().lock(), "{resolved}")?;
    }

    let resolved = resolve((&args.settings, Use::Server))?;
    if args.print {
        return Ok(());
    }

    let settings = &resolved.settings;
    let pack = args.pack.clone().unwrap_or_default();
    let options = settings.card((&pack, settings.slots.get()));
    let kept = Kept::new((&args.settings, settings.gpu.peer))?;
    if settings.gpu.is_cpu() {
        let bad = report_cpu((args, &resolved, &options), (&kept, true))?;
        anyhow::ensure!(bad == 0, "{bad} of the checks failed");
        return Ok(());
    }

    let request = DoctorRequest {
        pack: args.pack.as_deref(),
        checksums: args.checksums,
        ram: options.ram(),
        wish: wish((&resolved, &options)),
    };
    let mut bad = 0;
    let mut written = Ok(());
    let suggestion = examine(&request, &mut |finding| {
        bad += usize::from(finding.verdict == Verdict::Bad);
        let result = writeln!(io::stdout().lock(), "{}", line(&finding));
        written = std::mem::replace(&mut written, Ok(())).and(result);
    });
    written?;
    let section = section((&suggestion, &program(), request.pack), &kept);
    writeln!(io::stdout().lock(), "\n{section}")?;
    writeln!(
        io::stdout().lock(),
        "\nWithout a card, the CPU mode, --gpu none (docs/spec/cpu-mode.md):"
    )?;
    // Only a note here: a card was asked for.
    report_cpu((args, &resolved, &options), (&kept, false))?;
    anyhow::ensure!(bad == 0, "{bad} of the checks failed");
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser as _;
    use gravel_kernels::dense::WeightFormat;

    use super::*;
    use crate::cli::{Cli, Command};

    /// A configuration that differs from every default.
    const CHOICE: Choice = Choice {
        card: 3,
        context: 5000,
        format: WeightFormat::Int8Rows,
        experts: 7,
    };

    /// Splits a line as a POSIX shell does, as far as [`quote`] goes.
    fn split(line: &str) -> Vec<String> {
        let mut words = vec![String::new()];
        let (mut quoted, mut escaped) = (false, false);
        for c in line.chars() {
            let word = words.last_mut().unwrap();
            match c {
                _ if escaped => {
                    word.push(c);
                    escaped = false;
                }
                '\'' => quoted = !quoted,
                '\\' if !quoted => escaped = true,
                ' ' if !quoted => words.push(String::new()),
                _ => word.push(c),
            }
        }

        words
    }

    /// A file in the temporary directory, removed when dropped.
    struct TestFile(std::path::PathBuf);

    impl TestFile {
        /// Writes a file of this name, which is made unique, and text.
        fn new((name, text): (&str, &str)) -> Self {
            let directory = std::env::temp_dir().join(format!(
                "gravel-doctor-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            std::fs::create_dir_all(&directory).unwrap();
            let path = directory.join(name);
            std::fs::write(&path, text).unwrap();
            Self(path)
        }

        /// The path, which has to be text.
        fn text(&self) -> &str {
            self.0.to_str().unwrap()
        }
    }

    impl Drop for TestFile {
        fn drop(&mut self) {
            drop(std::fs::remove_file(&self.0));
            if let Some(directory) = self.0.parent() {
                drop(std::fs::remove_dir(directory));
            }
        }
    }

    /// The commands of a section, which are the lines after the empty one.
    fn commands_of(section: &str) -> Vec<&str> {
        section.split_once("\n\n").unwrap().1.lines().collect()
    }

    mod line {
        use super::*;

        #[test]
        fn puts_the_verdict_first() {
            let finding = |verdict| Finding {
                subject: "ram".to_owned(),
                verdict,
                detail: "31 GiB".to_owned(),
            };
            let lines = [Verdict::Good, Verdict::Note, Verdict::Bad].map(|v| line(&finding(v)));
            for (line, start) in lines.iter().zip(["ok ", "note ", "BAD "]) {
                assert!(
                    line.starts_with(start) && line.ends_with("31 GiB"),
                    "{line}"
                );
            }
        }
    }

    mod section {
        use super::*;

        /// Both kinds of suggestion that have commands.
        fn suggestions() -> [Suggestion; 2] {
            let reasons = vec!["why".to_owned()];
            [
                Suggestion::AsAsked {
                    choice: CHOICE,
                    reasons: reasons.clone(),
                },
                Suggestion::Different {
                    choice: CHOICE,
                    change: "what".to_owned(),
                    reasons,
                },
            ]
        }

        #[test]
        fn gives_commands_that_the_command_line_accepts() {
            for pack in [
                "/a/b.gravel",
                "/with a space/it's $HOME/b;c.gravel",
                "rel.gravel",
            ] {
                let path = Path::new(pack);
                for suggestion in suggestions() {
                    let text = section((&suggestion, "gravel", Some(path)), &Kept::default());
                    let lines = commands_of(&text);
                    assert_eq!(lines.len(), 2, "{text}");
                    for line in lines {
                        let cli = Cli::try_parse_from(split(line)).unwrap();
                        let (found, given) = match cli.command {
                            Command::Chat(args) => {
                                (args.server.pack.unwrap(), args.server.settings.given)
                            }
                            Command::Serve(args) => (args.pack, args.settings.given),
                            other => panic!("{other:?}"),
                        };
                        assert_eq!(found, std::path::absolute(path).unwrap());
                        let names = ["gpu", "context", "dense"];
                        let values = names.map(|name| given.get(name));
                        assert_eq!(values, [Some("3"), Some("5000"), Some("int8")]);
                    }
                }
            }
        }

        #[test]
        #[cfg_attr(
            not(target_os = "linux"),
            ignore = "the paths of the test are Unix paths, which Windows makes absolute with a drive"
        )]
        fn keeps_the_other_options_where_they_exist() {
            let config = TestFile::new(("a b.toml", "context = 9000\n"));
            let line = [
                "gravel",
                "doctor",
                "--gpu",
                "3,1",
                "--config",
                config.text(),
                "--cpus",
                "2-4",
                "--context",
                "9",
                "--slots",
                "2",
            ];
            let Command::Doctor(args) = Cli::try_parse_from(line).unwrap().command else {
                panic!("parsed as another command");
            };
            let kept = Kept::new((&args.settings, Some(1))).unwrap();
            let text = section((&suggestions()[0], "gravel", None), &kept);
            let [chat, serve] = commands_of(&text)[..] else {
                panic!("{text}");
            };
            let common = format!(
                "--gpu 3,1 --context 5000 --dense int8 --config '{}' --cpus 2-4",
                config.text()
            );
            assert!(chat.ends_with(&common), "{chat}");
            assert!(serve.ends_with(&format!("{common} --slots 2")), "{serve}");
            for line in [chat, serve] {
                Cli::try_parse_from(split(line)).unwrap();
            }
        }

        #[test]
        #[cfg_attr(
            not(target_os = "linux"),
            ignore = "the paths of the test are Unix paths, which Windows makes absolute with a drive"
        )]
        fn quotes_only_what_needs_it() {
            let text = |pack: &str| {
                section(
                    (&suggestions()[0], "gravel", Some(Path::new(pack))),
                    &Kept::default(),
                )
            };
            assert!(text("/a/b.gravel").contains("--pack /a/b.gravel "));
            assert!(text("/a b/c.gravel").contains("--pack '/a b/c.gravel' "));
        }

        #[test]
        fn says_that_a_placeholder_has_to_be_replaced() {
            for pack in [None, Some(Path::new("/a\nb"))] {
                let text = section((&suggestions()[0], "gravel", pack), &Kept::default());
                assert!(text.contains("replace /REPLACE/"), "{text}");
                assert!(
                    commands_of(&text)
                        .iter()
                        .all(|line| line.contains(PLACEHOLDER))
                );
            }
        }

        #[test]
        fn labels_an_alternative() {
            let [asked, different] =
                suggestions().map(|found| section((&found, "gravel", None), &Kept::default()));
            assert!(!asked.contains("different from"), "{asked}");
            assert!(
                different.starts_with("Alternative") && different.contains("different from"),
                "{different}"
            );
        }

        #[test]
        fn gives_no_command_if_nothing_can_work() {
            let nothing = Suggestion::Nothing {
                fix: vec!["the RAM".to_owned()],
            };
            let text = section(
                (&nothing, "gravel", Some(Path::new("/p"))),
                &Kept::default(),
            );
            assert!(
                text.contains("the RAM") && !text.contains("--pack"),
                "{text}"
            );
        }
    }

    mod wish {
        use super::*;

        #[test]
        fn tells_the_users_options_from_the_defaults() {
            let options = |line: &[&str]| {
                let line = ["gravel", "doctor"].iter().chain(line);
                match Cli::try_parse_from(line).unwrap().command {
                    Command::Doctor(args) => {
                        let resolved = resolve((&args.settings, Use::Server)).unwrap();
                        let options = resolved.settings.card((Path::new("p"), 1));
                        (resolved, options)
                    }
                    other => panic!("{other:?}"),
                }
            };
            let (resolved, card) = options(&[]);
            let default = wish((&resolved, &card));
            assert_eq!(default.card, None);
            assert_eq!(
                (default.context.value, default.context.fixed),
                (32_768, false)
            );
            assert_eq!(
                (default.format.value, default.format.fixed),
                (WeightFormat::Bf16, false)
            );
            let (resolved, card) =
                options(&["--gpu", "1", "--context", "32768", "--dense", "int8"]);
            let given = wish((&resolved, &card));
            assert_eq!(given.card, Some(1));
            assert!(given.context.fixed && given.format.fixed);
            assert_eq!(given.format.value, WeightFormat::Int8Rows);
        }
    }

    mod cpu_section {
        use super::*;

        #[test]
        fn gives_commands_of_the_cpu_mode_without_the_options_of_cards() {
            let line = [
                "gravel",
                "doctor",
                "--gpu-experts",
                "50%",
                "--cpus",
                "2-4",
                "--slots",
                "2",
                "--listen",
                "127.0.0.1:9000",
            ];
            let Command::Doctor(args) = Cli::try_parse_from(line).unwrap().command else {
                panic!("parsed as another command");
            };
            let kept = Kept::new((&args.settings, None)).unwrap();
            let fits = CpuSuggestion::Fits {
                setup: CpuSetup {
                    context: 4096,
                    format: WeightFormat::Int8Rows,
                },
                reasons: vec!["why".to_owned()],
            };
            let text = cpu_section((&fits, "gravel", Some(Path::new("/a/b.gravel"))), &kept);
            let [chat, serve] = commands_of(&text)[..] else {
                panic!("{text}");
            };
            let common = "--gpu none --context 4096 --dense int8 --cpus 2-4";
            assert!(chat.ends_with(common), "{chat}");
            assert!(
                serve.ends_with(&format!("{common} --listen 127.0.0.1:9000")),
                "{serve}"
            );
            for line in [chat, serve] {
                let words = split(line);
                let cli = Cli::try_parse_from(&words).unwrap();
                match cli.command {
                    Command::Chat(args) => {
                        resolve((&args.server.settings, Use::Alone)).unwrap();
                    }
                    Command::Serve(args) => {
                        resolve((&args.settings, Use::Server)).unwrap();
                    }
                    other => panic!("{other:?}"),
                }
            }

            let nothing = CpuSuggestion::Nothing {
                fix: vec!["the RAM".to_owned()],
            };
            let text = cpu_section((&nothing, "gravel", None), &kept);
            assert!(
                text.contains("the RAM") && !text.contains("--pack"),
                "{text}"
            );
        }

        #[test]
        fn gives_commands_that_the_cpu_mode_accepts_with_a_config_file_made_for_a_card() {
            let config = TestFile::new((
                "card.toml",
                "gpu = \"0\"\ngpu-experts = \"50%\"\ndrafter = \"mtp\"\nslots = 2\nvision = \"on\"\n\
                 prompt-fp4 = \"on\"\ncpus = \"2-4\"\n",
            ));
            let line = ["gravel", "doctor", "--config", config.text()];
            let Command::Doctor(args) = Cli::try_parse_from(line).unwrap().command else {
                panic!("parsed as another command");
            };
            let kept = Kept::new((&args.settings, None)).unwrap();
            let fits = CpuSuggestion::Fits {
                setup: CpuSetup {
                    context: 4096,
                    format: WeightFormat::Int8Rows,
                },
                reasons: vec!["why".to_owned()],
            };
            let text = cpu_section((&fits, "gravel", Some(Path::new("/a/b.gravel"))), &kept);
            let [chat, serve] = commands_of(&text)[..] else {
                panic!("{text}");
            };
            assert!(serve.contains(" --slots 1"), "{serve}");
            assert!(!chat.contains(" --slots"), "{chat}");
            for line in [chat, serve] {
                for part in [" --drafter off", " --vision off", " --gpu-experts auto"] {
                    assert!(line.contains(part), "{part}: {line}");
                }

                assert!(!line.contains("--cpus"), "the file has it: {line}");
                let cli = Cli::try_parse_from(split(line)).unwrap();
                match cli.command {
                    Command::Chat(args) => {
                        resolve((&args.server.settings, Use::Alone)).unwrap();
                    }
                    Command::Serve(args) => {
                        resolve((&args.settings, Use::Server)).unwrap();
                    }
                    other => panic!("{other:?}"),
                }
            }
        }
    }
}
