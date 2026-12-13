//! `gravel doctor`: prints what the engine would meet on this machine, and commands that run on it.

use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use gravel_core::doctor::{
    Asked, Choice, DoctorRequest, Finding, Suggestion, Verdict, Wish, examine, format_name,
};
use gravel_core::ngram::NgramConfig;

use crate::cli::{CardArgs, DoctorArgs, Gpus};
use crate::failure::Failure;
use crate::source::card_options;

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

/// The commands that run a choice. An option that a [`Choice`] gets later is written here.
fn commands((program, pack, choice): (&str, &str, &Choice)) -> Vec<String> {
    ["chat", "serve"]
        .map(|command| {
            format!(
                "{program} {command} --pack {pack} --gpu {} --context {} --dense {}",
                choice.card,
                choice.context,
                format_name(choice.format)
            )
        })
        .to_vec()
}

/// The section with the commands.
fn section((suggestion, program, pack): (&Suggestion, &str, Option<&Path>)) -> String {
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
    let path = pack.and_then(shell_path);
    let missing = match (pack, &path) {
        (None, _) => Some("no --pack was given"),
        (Some(_), None) => Some("the path of the pack cannot be printed"),
        _ => None,
    };
    if let Some(why) = missing {
        lines.push(format!(
            "- {why}: replace {PLACEHOLDER} with the path of yours"
        ));
    }

    lines.push(String::new());
    let path = path.as_deref().unwrap_or(PLACEHOLDER);
    lines.extend(commands((program, path, choice)));
    lines.join("\n")
}

/// What to check, from the arguments.
fn wish(args: &DoctorArgs) -> Result<Wish, Failure> {
    let defaults = card_options((&PathBuf::new(), &CardArgs::default()))?;
    let given = card_options((
        &PathBuf::new(),
        &CardArgs {
            gpu: args.gpu.map(|main| Gpus { main, peer: None }),
            peer_alloc: None,
            context: args.context,
            dense: args.dense,
            drafter: None,
        },
    ))?;
    Ok(Wish {
        card: args.gpu,
        context: Asked::or_default((args.context.map(|_| given.context), defaults.context)),
        format: Asked::or_default((args.dense.map(|_| given.format), defaults.format)),
    })
}

/// Runs the command. It fails if anything is in the engine's way.
pub fn run(args: &DoctorArgs) -> anyhow::Result<()> {
    let request = DoctorRequest {
        pack: args.pack.as_deref(),
        checksums: args.checksums,
        ngram: NgramConfig::DEFAULT,
        wish: wish(args)?,
    };
    let mut bad = 0;
    let mut written = Ok(());
    let suggestion = examine(&request, &mut |finding| {
        bad += usize::from(finding.verdict == Verdict::Bad);
        let result = writeln!(io::stdout().lock(), "{}", line(&finding));
        written = std::mem::replace(&mut written, Ok(())).and(result);
    });
    written?;
    let section = section((&suggestion, &program(), request.pack));
    writeln!(io::stdout().lock(), "\n{section}")?;
    anyhow::ensure!(bad == 0, "{bad} of the checks failed");
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser as _;
    use gravel_kernels::dense::WeightFormat;

    use super::*;
    use crate::cli::{Cli, Command, Dense};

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
                    let text = section((&suggestion, "gravel", Some(path)));
                    let lines = commands_of(&text);
                    assert_eq!(lines.len(), 2, "{text}");
                    for line in lines {
                        let cli = Cli::try_parse_from(split(line)).unwrap();
                        let (found, card) = match cli.command {
                            Command::Chat(args) => (args.server.pack.unwrap(), args.server.card),
                            Command::Serve(args) => (args.pack, args.card),
                            other => panic!("{other:?}"),
                        };
                        assert_eq!(found, std::path::absolute(path).unwrap());
                        let gpu = Gpus {
                            main: 3,
                            peer: None,
                        };
                        assert_eq!((card.gpu, card.context), (Some(gpu), Some(5000)));
                        assert_eq!(card.dense, Some(Dense::Int8));
                    }
                }
            }
        }

        #[test]
        fn quotes_only_what_needs_it() {
            let text = |pack: &str| section((&suggestions()[0], "gravel", Some(Path::new(pack))));
            assert!(text("/a/b.gravel").contains("--pack /a/b.gravel "));
            assert!(text("/a b/c.gravel").contains("--pack '/a b/c.gravel' "));
        }

        #[test]
        fn says_that_a_placeholder_has_to_be_replaced() {
            for pack in [None, Some(Path::new("/a\nb"))] {
                let text = section((&suggestions()[0], "gravel", pack));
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
            let [asked, different] = suggestions().map(|found| section((&found, "gravel", None)));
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
            let text = section((&nothing, "gravel", Some(Path::new("/p"))));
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
            let of = |line: &[&str]| {
                let line = ["gravel", "doctor"].iter().chain(line);
                match Cli::try_parse_from(line).unwrap().command {
                    Command::Doctor(args) => wish(&args).unwrap(),
                    other => panic!("{other:?}"),
                }
            };
            let default = of(&[]);
            assert_eq!(default.card, None);
            assert_eq!(
                (default.context.value, default.context.fixed),
                (32_768, false)
            );
            assert_eq!(
                (default.format.value, default.format.fixed),
                (WeightFormat::Bf16, false)
            );
            let given = of(&["--gpu", "1", "--context", "32768", "--dense", "int8"]);
            assert_eq!(given.card, Some(1));
            assert!(given.context.fixed && given.format.fixed);
            assert_eq!(given.format.value, WeightFormat::Int8Rows);
        }
    }
}
