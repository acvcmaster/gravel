//! The command line. The doc comments here are the `--help` text.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use gravel_server::{ReasoningEffort, Sampling};
use gravel_settings::{EngineOptions, ServerOptions};

/// A block of gravel, drawn in the top-level help. Dense characters are the lit face, which suits a
/// dark terminal.
const GRAVEL_BLOCK: &str = include_str!("gravel_block.txt");

/// The top-level help: the header, then the block (`before-help`), then the usage.
const HELP_TEMPLATE: &str = "\
{name} {version}
{about-with-newline}
{before-help}{usage-heading} {usage}

{all-args}{after-help}";

/// The header's text, in the short and the long help alike. clap does not wrap here, so the lines
/// are broken by hand.
const DESCRIPTION: &str = "\
An inference engine built for one model: Qwen4-35B-A3B on NVIDIA GPUs.

Gravel runs the NVFP4 checkpoint and fine-tunes of exactly its shape, so every
kernel is written for that shape. The model doesn't have to fit in one card:
the most used experts stay in VRAM, the others go to a second card or to system
RAM, and the n-gram table is read from the SSD, or held in RAM.";

/// What `serve` and `chat` show when they start: the header of the top-level help and the block, without the usage.
#[must_use]
pub fn banner() -> String {
    format!(
        "gravel {}\n{DESCRIPTION}\n\n{GRAVEL_BLOCK}",
        env!("CARGO_PKG_VERSION")
    )
}

/// The command line.
#[derive(Debug, Parser)]
#[command(
    name = "gravel",
    version,
    about = DESCRIPTION,
    long_about = DESCRIPTION,
    arg_required_else_help = true,
    before_help = GRAVEL_BLOCK,
    help_template = HELP_TEMPLATE
)]
pub struct Cli {
    /// What to do.
    #[command(subcommand)]
    pub command: Command,
}

/// The commands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Chat with the model in a terminal UI.
    ///
    /// Type a message and press Enter. Type /help inside for the commands and keys. It needs a
    /// terminal: for scripts and pipes use `gravel complete`, which never opens a UI. The exit codes
    /// are those of `gravel complete`.
    Chat(Box<ChatArgs>),

    /// Request one completion and print it, without a UI.
    ///
    /// Only the answer goes to stdout, as the model produces it. Everything else goes to stderr.
    /// When stdout is a terminal, control and escape sequences are removed from the answer; a pipe
    /// or file gets the text unchanged, with no newline added.
    ///
    /// Examples:
    ///   gravel complete --pack models/qwen4-35b-a3b.gravel 'Why is the sky blue?'
    ///   gravel complete --url http://127.0.0.1:8080 'Why is the sky blue?'
    ///   git diff | gravel complete --system 'Write a commit title.'
    ///   gravel complete --json --effort low --image cat.png 'What is this?'
    ///
    /// Exit codes:
    ///   0    success, also when the reader of stdout closed the pipe early
    ///   1    a local failure, such as an unreadable file or a full disk
    ///   2    wrong usage, including options that cannot be carried and neither --url nor --pack
    ///   3    the server could not be reached, or the connection was lost
    ///   4    the server refused the request, for example a wrong API key or a prompt too long
    ///   5    the server failed, was overloaded, or ended the answer without a finish reason
    ///   130  interrupted with Ctrl+C
    #[command(verbatim_doc_comment)]
    #[allow(
        clippy::doc_markdown,
        reason = "this is help text, where link markup would show"
    )]
    Complete(Box<CompleteArgs>),

    /// Serve the model over HTTP, with the OpenAI and Anthropic APIs and Prometheus metrics.
    ///
    /// It runs on one card, with the experts that don't fit there in RAM, which takes 18 GB of it. One
    /// request runs at a time and the others wait, unless --slots allows more. To require an API key, set
    /// `GRAVEL_API_KEY`.
    ///
    /// A client that disconnects cancels its request. One that sends `x-gravel-resumable: true` with a
    /// streaming request can come back within --resume-window-secs instead: GET /v1/streams/ID, with the ID from the
    /// response's `x-gravel-stream` header, sends the events after the one in `Last-Event-ID`, and DELETE
    /// stops the generation.
    #[allow(
        clippy::doc_markdown,
        reason = "this is help text, where link markup would show"
    )]
    Serve(ServeArgs),

    /// Time fixed prompts on the engine in this process, next to the project's targets.
    ///
    /// Every engine runs each workload once without measuring it. The report has the medians, the spread and all the
    /// conditions: the commit, the clocks and the power under load, the context and the prompts. With --against, two
    /// settings run in the order A, B, B, A, with a new engine each time, which takes 18 GB of RAM and some minutes.
    ///
    /// Examples:
    ///   gravel bench --pack models/qwen4-35b-a3b.gravel --dense int8
    ///   gravel bench --pack models/qwen4-35b-a3b.gravel --against dense=int8 --workloads prose,code
    #[command(verbatim_doc_comment)]
    Bench(BenchArgs),

    /// Check that this machine can run the model, without changing anything.
    ///
    /// It looks at the CPU, the RAM, the limit on locked memory, the driver, the cards and, with --pack, the pack and
    /// its drive. A running engine holds its card and 18 GB of RAM, so stop it first.
    ///
    /// It ends with commands that run the model on this machine, to copy as they are. Options given here are kept in
    /// them.
    ///
    /// Exit codes:
    ///   0    the engine can run
    ///   1    something is in its way: see the lines marked BAD
    #[command(verbatim_doc_comment)]
    Doctor(DoctorArgs),

    /// Build a .gravel pack from the two checkpoints, or check them.
    ///
    /// Without --check this writes the pack, about 47.7 GB, with progress on stderr. It refuses to start
    /// if the disk has no room for the whole pack, or if another conversion to the same output is
    /// running. An interrupted conversion leaves OUTPUT.partial behind, which the next one overwrites.
    Convert(ConvertArgs),
}

/// The arguments of `gravel serve`.
#[derive(Debug, Args)]
pub struct ServeArgs {
    /// The pack made by `gravel convert`. It must be on an SSD, unless --ngram-table is ram.
    #[arg(long, value_name = "FILE")]
    pub pack: PathBuf,

    /// How to run the model and the server.
    #[command(flatten)]
    pub settings: ServerOptions,
}

/// The arguments of `gravel bench`.
#[derive(Debug, Args)]
pub struct BenchArgs {
    /// The pack made by `gravel convert`. It must be on an SSD, unless --ngram-table is ram.
    #[arg(long, value_name = "FILE")]
    pub pack: PathBuf,

    /// How to run the model. The default context is 69632 here, which the long prompt needs.
    #[command(flatten)]
    pub settings: EngineOptions,

    /// Compare with the same settings and this one changed, such as dense=int8. Any option of the engine can be given, with
    /// `default` for its default value. Can be repeated.
    #[arg(long, value_name = "NAME=VALUE")]
    pub against: Vec<String>,

    /// What to time.
    #[arg(
        long,
        value_name = "NAMES",
        value_delimiter = ',',
        default_value = "prose,code,structured,prefill"
    )]
    pub workloads: Vec<Workload>,

    /// Measured requests of each workload per engine.
    #[arg(long, value_name = "N", default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..=1000))]
    pub runs: u32,

    /// The most tokens of an answer.
    #[arg(long, value_name = "N", default_value_t = 512, value_parser = clap::value_parser!(u32).range(2..))]
    pub tokens: u32,
}

/// What `gravel bench` can time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Workload {
    /// Decoding a story.
    Prose,
    /// Decoding a Rust module.
    Code,
    /// Decoding a JSON array.
    Structured,
    /// Reading a prompt of about 64K tokens.
    Prefill,
}

/// The arguments of `gravel doctor`.
#[derive(Debug, Args)]
pub struct DoctorArgs {
    /// The pack made by `gravel convert`.
    #[arg(long, value_name = "FILE")]
    pub pack: Option<PathBuf>,

    /// Read the whole pack and compare every checksum, which is 48 GB.
    #[arg(long, requires = "pack")]
    pub checksums: bool,

    /// Print every setting in effect and where it comes from, as a config file, and check nothing else.
    #[arg(long = "settings")]
    pub print: bool,

    /// What should work. Without --gpu, every card is looked at and one has to.
    #[command(flatten)]
    pub settings: ServerOptions,
}

/// Where the model is.
#[derive(Debug, Args)]
pub struct ServerArgs {
    /// The running server to use, such as `http://127.0.0.1:8080`.
    ///
    /// Only plain HTTP. If the server needs an API key, set `GRAVEL_API_KEY`: there is no option for
    /// it, so that it cannot end up in the shell history.
    #[arg(long, env = "GRAVEL_URL", hide_env_values = true, value_name = "URL")]
    pub url: Option<String>,

    /// Run the model in this process, from the pack made by `gravel convert`, instead of using a
    /// server. Loading it takes 18 GB of RAM. The options that say how to run it need this one.
    #[arg(long, value_name = "FILE", conflicts_with = "url")]
    pub pack: Option<PathBuf>,

    /// Pick an answer up again if the connection to the server is lost.
    ///
    /// The server then goes on generating without a client for up to 5 minutes, which keeps others waiting
    /// if this command is killed. Servers that cannot do this ignore it.
    #[arg(long, conflicts_with = "pack")]
    pub resumable: bool,

    /// How to run it.
    #[command(flatten)]
    pub settings: EngineOptions,
}

/// How to generate. What is not set is the server's default.
#[derive(Clone, Debug, Args)]
pub struct GenerationArgs {
    /// The system prompt.
    #[arg(long, value_name = "TEXT")]
    pub system: Option<String>,

    /// The most tokens to generate, reasoning included.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub max_tokens: Option<u32>,

    /// The sampling temperature, from 0 to 2.
    #[arg(long, value_name = "T", value_parser = parse_temperature)]
    pub temperature: Option<f64>,

    /// The nucleus sampling probability, from 0 to 1.
    #[arg(long, value_name = "P", value_parser = parse_probability)]
    pub top_p: Option<f64>,

    /// How many of the most likely tokens to sample from.
    #[arg(long, value_name = "K")]
    pub top_k: Option<u32>,

    /// The random seed.
    #[arg(long, value_name = "N")]
    pub seed: Option<u64>,

    /// Text that ends the answer and is left out of it. Can be repeated.
    #[arg(long, value_name = "TEXT", value_parser = clap::builder::NonEmptyStringValueParser::new())]
    pub stop: Vec<String>,

    /// How much the model reasons before it answers.
    #[arg(long, value_name = "LEVEL")]
    pub effort: Option<Effort>,
}

impl GenerationArgs {
    /// The sampling parameters.
    pub fn sampling(&self) -> Sampling {
        Sampling {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            seed: self.seed,
        }
    }
}

/// The arguments of `gravel chat`.
#[derive(Debug, Args)]
pub struct ChatArgs {
    /// Where the model is.
    #[command(flatten)]
    pub server: ServerArgs,
    /// How to generate.
    #[command(flatten)]
    pub generation: GenerationArgs,
}

/// The arguments of `gravel complete`.
#[derive(Debug, Args)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "each is an independent command line switch"
)]
pub struct CompleteArgs {
    /// The prompt. `-`, or no prompt with a pipe on stdin, reads it from stdin, exactly as it is.
    #[arg(value_name = "PROMPT")]
    pub prompt: Option<String>,

    /// Where the model is.
    #[command(flatten)]
    pub server: ServerArgs,

    /// How to generate.
    #[command(flatten)]
    pub generation: GenerationArgs,

    /// An image to send ahead of the prompt: a PNG, JPEG, GIF or WebP file. Can be repeated. An http(s) URL is passed on
    /// as it is, and the engine and `gravel serve` refuse it, because they fetch nothing.
    #[arg(long = "image", value_name = "FILE|URL")]
    pub images: Vec<String>,

    /// Send the prompt to the model as it is, without the chat format.
    ///
    /// Raw completions carry no system prompt, effort, images or reasoning, so those options are
    /// refused.
    #[arg(long, conflicts_with_all = ["system", "effort", "images", "show_reasoning"])]
    pub raw: bool,

    /// Ask for the whole answer at once instead of a stream.
    #[arg(long, conflicts_with = "resumable")]
    pub no_stream: bool,

    /// Print one JSON object at the end instead of text.
    ///
    /// Its members are `model`, `text`, `reasoning`, `finish_reason` (`stop`, `length` or
    /// `tool_calls`) and `usage`, which is null if the server reported none. Nothing is printed on
    /// stdout if the request fails.
    #[arg(long)]
    pub json: bool,

    /// Print the model's reasoning on stderr.
    #[arg(long)]
    pub show_reasoning: bool,
}

/// The arguments of `gravel convert`.
#[derive(Debug, Args)]
pub struct ConvertArgs {
    /// How the pack's weights are encoded, which decides the checkpoint it is made from and the platforms that run it:
    /// nvfp4 (`RadixArk/Qwen4-35B-A3B-NVFP4`, NVIDIA cards and the CPU mode on Linux and Windows) or mlx-affine4
    /// (`mlx-community/Qwen4-35B-A3B-4bit`, Apple Silicon).
    #[arg(long, value_name = "RECIPE", default_value = "nvfp4")]
    pub recipe: ConvertRecipe,

    /// The directory of the checkpoint: `RadixArk/Qwen4-35B-A3B-NVFP4`, or `mlx-community/Qwen4-35B-A3B-4bit` with
    /// --recipe mlx-affine4.
    #[arg(long, value_name = "DIR")]
    pub checkpoint: PathBuf,

    /// The directory of the `RadixArk/Qwen4-35B-A3B-Dflash2` checkpoint, for --recipe nvfp4.
    #[arg(long, value_name = "DIR", required_if_eq("recipe", "nvfp4"))]
    pub dflash: Option<PathBuf>,

    /// The pack to create. It must not exist.
    #[arg(
        long,
        value_name = "FILE",
        required_unless_present = "check",
        conflicts_with = "check"
    )]
    pub output: Option<PathBuf>,

    /// Only check the checkpoints' configuration and headers, without writing anything.
    #[arg(long)]
    pub check: bool,

    /// With --check, also read every expert scale and n-gram value, which is about 23 GB.
    #[arg(long, requires = "check", conflicts_with = "output")]
    pub full: bool,

    /// The id that the pack gives the model, and that the APIs report: lowercase letters, digits, '-', '.' and '_'.
    ///
    /// Name a fine-tune of the same shape here, such as swift-qwen4-35b-a3b.
    #[arg(long, value_name = "ID", default_value = gravel_model::identity::DEFAULT_ID, conflicts_with = "check")]
    pub model_id: String,

    /// Who owns the model, as `/v1/models` reports it.
    #[arg(long, value_name = "NAME", default_value = gravel_model::identity::DEFAULT_OWNER, conflicts_with = "check")]
    pub owned_by: String,
}

/// The recipes that `gravel convert` makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ConvertRecipe {
    /// NVFP4 experts, BF16 dense tensors, the FP8 n-gram table.
    Nvfp4,
    /// MLX's affine 4-bit with groups of 64.
    #[value(name = "mlx-affine4")]
    MlxAffine4,
}

/// The reasoning levels of the API.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Effort {
    /// No reasoning.
    None,
    /// Short reasoning.
    Low,
    /// The model has no such level: the engine uses high.
    Medium,
    /// Long reasoning, the engine's default.
    High,
    /// The longest reasoning.
    Xhigh,
}

impl Effort {
    /// The name on the command line, which is also the one in the API.
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }
}

impl From<Effort> for ReasoningEffort {
    fn from(effort: Effort) -> Self {
        match effort {
            Effort::None => Self::Off,
            Effort::Low => Self::Low,
            Effort::Medium => Self::Medium,
            Effort::High => Self::High,
            Effort::Xhigh => Self::XHigh,
        }
    }
}

/// Parses a number within an inclusive range, the same one the server enforces.
fn parse_range(text: &str, (low, high): (f64, f64)) -> Result<f64, String> {
    text.parse::<f64>()
        .ok()
        .filter(|number| (low..=high).contains(number))
        .ok_or_else(|| format!("must be a number from {low} to {high}"))
}

/// Parses a temperature.
fn parse_temperature(text: &str) -> Result<f64, String> {
    parse_range(text, (0.0, 2.0))
}

/// Parses a probability.
fn parse_probability(text: &str) -> Result<f64, String> {
    parse_range(text, (0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory as _;
    use clap::error::ErrorKind;

    /// Parses a command line that must be refused.
    fn refusal(line: &[&str]) -> ErrorKind {
        Cli::try_parse_from(line).unwrap_err().kind()
    }

    /// Parses a `complete` command line.
    fn complete(line: &[&str]) -> CompleteArgs {
        let line = ["gravel", "complete"].iter().chain(line);
        let Command::Complete(args) = Cli::try_parse_from(line).unwrap().command else {
            panic!("parsed as another command");
        };
        *args
    }

    mod banner {
        use super::*;

        #[test]
        fn is_the_help_up_to_the_usage() {
            let help = Cli::command().render_help().to_string();
            let usage = help.find("Usage:").unwrap();
            assert_eq!(help[..usage].trim_end(), banner().trim_end());
        }
    }

    mod gravel_block {
        use super::*;

        #[test]
        fn sits_between_the_header_and_the_usage() {
            let first = GRAVEL_BLOCK.lines().next().unwrap();
            for help in [
                Cli::command().render_help().to_string(),
                Cli::command().render_long_help().to_string(),
            ] {
                let at = |text: &str| {
                    help.find(text)
                        .unwrap_or_else(|| panic!("no {text}: {help}"))
                };
                assert!(help.starts_with("gravel "), "{help}");
                assert!(at(DESCRIPTION) < at(first), "{help}");
                assert!(at(first) < at("Usage:"), "{help}");
            }
        }

        #[test]
        fn is_left_out_of_the_commands_help() {
            let first = GRAVEL_BLOCK.lines().next().unwrap();
            let mut command = Cli::command();
            for name in ["chat", "complete", "serve", "bench", "doctor", "convert"] {
                let sub = command.find_subcommand_mut(name).unwrap();
                assert!(
                    !sub.render_long_help().to_string().contains(first),
                    "{name}"
                );
            }
        }

        #[test]
        fn is_plain_ascii_that_fits_a_narrow_terminal() {
            assert!(GRAVEL_BLOCK.is_ascii());
            assert!(GRAVEL_BLOCK.lines().all(|line| line.len() <= 40));
            assert!(DESCRIPTION.lines().all(|line| line.len() <= 80));
        }
    }

    mod parse {
        use super::*;

        #[test]
        fn accepts_a_consistent_definition() {
            Cli::command().debug_assert();
        }

        #[test]
        fn reads_every_generation_option() {
            let args = complete(&[
                "--url",
                "http://x",
                "--system",
                "s",
                "--max-tokens",
                "7",
                "--temperature",
                "0.5",
                "--top-p",
                "0.9",
                "--top-k",
                "40",
                "--seed",
                "18446744073709551615",
                "--stop",
                "a",
                "--stop",
                "b",
                "--effort",
                "xhigh",
                "--image",
                "i.png",
                "--image",
                "http://i/j",
                "--no-stream",
                "--json",
                "--show-reasoning",
                "hello",
            ]);
            assert_eq!(args.prompt.as_deref(), Some("hello"));
            assert_eq!(args.server.url.as_deref(), Some("http://x"));
            assert_eq!(args.generation.system.as_deref(), Some("s"));
            assert_eq!(args.generation.max_tokens, Some(7));
            assert_eq!(args.generation.stop, ["a", "b"]);
            assert_eq!(args.generation.effort, Some(Effort::Xhigh));
            assert_eq!(args.images, ["i.png", "http://i/j"]);
            assert!(args.no_stream && args.json && args.show_reasoning && !args.raw);
            let sampling = Sampling {
                temperature: Some(0.5),
                top_p: Some(0.9),
                top_k: Some(40),
                seed: Some(u64::MAX),
            };
            assert_eq!(args.generation.sampling(), sampling);
        }

        #[test]
        fn accepts_a_dash_as_the_prompt() {
            assert_eq!(complete(&["-"]).prompt.as_deref(), Some("-"));
        }

        #[test]
        fn refuses_values_the_server_would_refuse() {
            for bad in [
                ["--temperature", "2.1"],
                ["--temperature", "NaN"],
                ["--top-p", "1.5"],
                ["--max-tokens", "0"],
                ["--top-k", "x"],
                ["--stop", ""],
                ["--effort", "extreme"],
            ] {
                let kind = refusal(&["gravel", "complete", bad[0], bad[1], "p"]);
                assert!(
                    matches!(kind, ErrorKind::ValueValidation | ErrorKind::InvalidValue),
                    "{bad:?}: {kind:?}"
                );
            }
        }

        #[test]
        fn refuses_what_a_raw_completion_cannot_carry() {
            for extra in [
                &["--system", "s"][..],
                &["--effort", "low"],
                &["--image", "i.png"],
                &["--show-reasoning"],
            ] {
                let line = [&["gravel", "complete", "--raw", "p"], extra].concat();
                assert_eq!(refusal(&line), ErrorKind::ArgumentConflict, "{extra:?}");
            }
        }

        #[test]
        fn takes_the_model_from_one_place() {
            let local = complete(&["--pack", "p", "--gpu", "1,0", "--dense", "int8", "hi"]);
            let given = &local.server.settings.given;
            assert_eq!(given.get("gpu"), Some("1,0"));
            assert_eq!(given.get("dense"), Some("int8"));
            assert_eq!(given.get("drafter"), None);
            for (option, value) in [
                ("--gpu", "0,0"),
                ("--gpu", "0,1,2"),
                ("--gpu", "x"),
                ("--peer-alloc", "60,50"),
                ("--peer-alloc", "35"),
            ] {
                assert_eq!(
                    refusal(&["gravel", "complete", "--pack", "p", option, value, "hi"]),
                    ErrorKind::ValueValidation,
                    "{option} {value}"
                );
            }

            assert_eq!(
                refusal(&[
                    "gravel", "complete", "--url", "http://x", "--pack", "p", "hi"
                ]),
                ErrorKind::ArgumentConflict
            );
        }

        #[test]
        fn resumes_only_when_asked_and_only_from_a_server() {
            assert!(!complete(&["--url", "http://x", "hi"]).server.resumable);
            assert!(
                complete(&["--url", "http://x", "--resumable", "hi"])
                    .server
                    .resumable
            );
            assert_eq!(
                refusal(&["gravel", "complete", "--pack", "p", "--resumable", "hi"]),
                ErrorKind::ArgumentConflict
            );
            assert_eq!(
                refusal(&["gravel", "complete", "--no-stream", "--resumable", "hi"]),
                ErrorKind::ArgumentConflict
            );
        }

        #[test]
        fn serves_one_request_at_a_time_unless_told_otherwise() {
            let slots = |extra: &[&str]| {
                let line = [&["gravel", "serve", "--pack", "p"][..], extra].concat();
                Cli::try_parse_from(line).map(|cli| match cli.command {
                    Command::Serve(args) => args.settings.resolve().unwrap().settings.slots.get(),
                    _ => 0,
                })
            };
            assert_eq!(slots(&[]).unwrap(), 1);
            assert_eq!(slots(&["--slots", "8"]).unwrap(), 8);
            for refused in ["0", "9", "-1", "many"] {
                assert!(slots(&["--slots", refused]).is_err(), "{refused}");
            }
        }

        #[test]
        fn serves_only_this_machine_unless_told_otherwise() {
            let line = ["gravel", "serve", "--pack", "p"];
            let Command::Serve(args) = Cli::try_parse_from(line).unwrap().command else {
                panic!("parsed as another command");
            };
            let settings = args.settings.resolve().unwrap().settings;
            assert!(settings.listen.ip().is_loopback());
            assert!(!args.settings.is_given());
            assert_eq!(
                refusal(&["gravel", "serve"]),
                ErrorKind::MissingRequiredArgument
            );
        }

        #[test]
        fn has_the_same_settings_in_every_command_that_runs_the_engine() {
            let command = Cli::command();
            for setting in gravel_settings::SETTINGS {
                for name in ["serve", "doctor", "chat", "complete", "bench"] {
                    let sub = command.find_subcommand(name).unwrap();
                    let has = sub
                        .get_arguments()
                        .any(|arg| arg.get_long() == Some(setting.name));
                    let only_server = setting.group.is_for_the_server();
                    let want = !only_server || ["serve", "doctor"].contains(&name);
                    assert_eq!(has, want, "{name} --{}", setting.name);
                }
            }
        }

        #[test]
        fn has_no_option_for_the_api_key() {
            let line = ["gravel", "complete", "--api-key", "k", "p"];
            assert_eq!(refusal(&line), ErrorKind::UnknownArgument);
        }

        #[test]
        fn needs_an_output_exactly_when_converting() {
            let base = ["gravel", "convert", "--checkpoint", "c", "--dflash", "d"];
            let with = |extra: &[&'static str]| [&base[..], extra].concat();
            assert_eq!(refusal(&with(&[])), ErrorKind::MissingRequiredArgument);
            for option in ["--check", "--full"] {
                assert_eq!(
                    refusal(&with(&["--output", "o", option])),
                    ErrorKind::ArgumentConflict
                );
            }
            assert_eq!(
                refusal(&with(&["--full"])),
                ErrorKind::MissingRequiredArgument
            );
            assert!(Cli::try_parse_from(with(&["--output", "o"])).is_ok());
            assert!(Cli::try_parse_from(with(&["--check", "--full"])).is_ok());
        }

        #[test]
        fn names_the_model_by_default_as_the_radixark_checkpoint() {
            let line = [
                "gravel",
                "convert",
                "--checkpoint",
                "c",
                "--dflash",
                "d",
                "--output",
                "o",
            ];
            let Command::Convert(args) = Cli::try_parse_from(line).unwrap().command else {
                panic!("parsed as another command");
            };
            assert_eq!(
                (args.model_id.as_str(), args.owned_by.as_str()),
                ("qwen4-35b-a3b", "Qwen")
            );
        }

        #[test]
        fn takes_a_model_name_only_when_converting() {
            let base = ["gravel", "convert", "--checkpoint", "c", "--dflash", "d"];
            let with = |extra: &[&'static str]| [&base[..], extra].concat();
            let named = with(&[
                "--output",
                "o",
                "--model-id",
                "swift-qwen4-35b-a3b",
                "--owned-by",
                "UkisAI",
            ]);
            let Command::Convert(args) = Cli::try_parse_from(named).unwrap().command else {
                panic!("parsed as another command");
            };
            assert_eq!(
                (args.model_id.as_str(), args.owned_by.as_str()),
                ("swift-qwen4-35b-a3b", "UkisAI")
            );
            assert_eq!(
                refusal(&with(&["--check", "--model-id", "x"])),
                ErrorKind::ArgumentConflict
            );
        }
    }

    mod effort_name {
        use super::*;

        #[test]
        fn is_what_the_command_line_accepts() {
            for effort in Effort::value_variants() {
                assert_eq!(Effort::from_str(effort.name(), false), Ok(*effort));
            }
        }
    }
}
