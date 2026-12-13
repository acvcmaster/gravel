//! The command line. The doc comments here are the `--help` text.

use std::fmt;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::str::FromStr;

use clap::{Args, Parser, Subcommand, ValueEnum};
use gravel_core::experts::placement::Shares;
use gravel_server::{ReasoningEffort, Sampling};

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
An inference engine built for one model: Qwen4-35B-A3B on NVIDIA Blackwell GPUs.

Gravel runs the NVFP4 checkpoint and nothing else, so every kernel is written
for its exact shape. The model doesn't have to fit in one card: the most used
experts stay in VRAM, the others go to a second card or to system RAM, and the
n-gram table is read from the SSD.";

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
    /// streaming request can come back within 5 minutes instead: GET /v1/streams/ID, with the ID from the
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

/// How to run the model on a card. The options have no defaults here, so that one given together with a
/// server can be told from none, and refused.
#[derive(Clone, Debug, Default, Args)]
pub struct CardArgs {
    /// The card to use, as CUDA numbers them, or two: MAIN,PEER. 0 by default.
    ///
    /// The first card runs the model. A second one runs experts that the first has no room for. Both orders work.
    #[arg(long, value_name = "N[,M]", requires = "pack")]
    pub gpu: Option<Gpus>,

    /// The percentage of the routed experts on each of two cards, for example 35,65.
    ///
    /// What is left of 100 runs in RAM. A share that does not fit its card is refused. Without this option the first
    /// card is filled first, then the second.
    #[arg(long, value_name = "MAIN,PEER", requires = "pack")]
    pub peer_alloc: Option<Shares>,

    /// The most tokens of a conversation, prompt and answer together. 32768 by default.
    #[arg(
        long,
        value_name = "TOKENS",
        requires = "pack",
        value_parser = clap::value_parser!(u32).range(1..=262_144)
    )]
    pub context: Option<u32>,

    /// How to store the weights outside the experts. bf16 by default.
    #[arg(long, value_name = "FORMAT", requires = "pack")]
    pub dense: Option<Dense>,

    /// How to draft tokens, so that one step of the model can check several. off by default. Works with one slot only.
    /// A request with an image anywhere in its conversation runs without drafts.
    #[arg(long, value_name = "DRAFTER", requires = "pack")]
    pub drafter: Option<DrafterChoice>,
}

impl CardArgs {
    /// Whether any option was given.
    pub fn is_given(&self) -> bool {
        self.gpu.is_some()
            || self.peer_alloc.is_some()
            || self.context.is_some()
            || self.dense.is_some()
            || self.drafter.is_some()
    }
}

/// The value of `--gpu`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gpus {
    /// The card that runs the model.
    pub main: u32,
    /// The card that runs only experts.
    pub peer: Option<u32>,
}

impl fmt::Display for Gpus {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.peer {
            None => write!(formatter, "{}", self.main),
            Some(peer) => write!(formatter, "{},{peer}", self.main),
        }
    }
}

impl FromStr for Gpus {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let number = |text: &str| {
            text.trim()
                .parse::<u32>()
                .map_err(|_| format!("'{text}' is not the number of a card"))
        };
        let Some((main, peer)) = text.split_once(',') else {
            return Ok(Self {
                main: number(text)?,
                peer: None,
            });
        };
        let (main, peer) = (number(main)?, number(peer)?);
        if main == peer {
            return Err(format!("card {main} cannot be both cards"));
        }

        Ok(Self {
            main,
            peer: Some(peer),
        })
    }
}

/// The formats of the weights outside the experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Dense {
    /// The checkpoint's values.
    Bf16,
    /// Rounded to 8 bits, which is faster. Its effect on the answers has not been measured yet.
    Int8,
}

/// The drafters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum DrafterChoice {
    /// None: every step gives one token.
    Off,
    /// `DFlash` 2, up to 7 tokens at a time.
    Dflash2,
    /// The model's own MTP layer, up to 3 tokens at a time.
    Mtp,
}

/// The arguments of `gravel serve`.
#[derive(Debug, Args)]
pub struct ServeArgs {
    /// The pack made by `gravel convert`. It must be on an SSD.
    #[arg(long, value_name = "FILE")]
    pub pack: PathBuf,

    /// How to run the model.
    #[command(flatten)]
    pub card: CardArgs,

    /// Requests that can run at the same time, 1 to 8.
    ///
    /// Each slot takes memory on the card for a whole --context, which is then missing for experts: about 0.76 GB at
    /// the default of 32768 tokens. If they don't fit, the server doesn't start and says how much is missing.
    #[arg(
        long,
        value_name = "N",
        default_value_t = 1,
        value_parser = clap::value_parser!(u8).range(1..=8)
    )]
    pub slots: u8,

    /// The address to listen on.
    #[arg(long, value_name = "ADDRESS", default_value = "127.0.0.1:8080")]
    pub listen: SocketAddr,

    /// Do not serve the web page.
    ///
    /// Without this option a page for chatting is at `/`, beside the APIs. If the server has an API key, the page is
    /// public and asks for the key.
    #[arg(long)]
    pub no_web_ui: bool,

    /// Let the web page search the web, through this server.
    ///
    /// Without this option there is no search and nothing is sent anywhere. With it, the reader of the page still has to
    /// turn it on. The model then writes queries with words from the conversation, and they go to the provider from this
    /// machine's address.
    #[arg(long, value_name = "PROVIDER")]
    pub web_search: Option<SearchChoice>,
}

/// Who searches the web for the page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum SearchChoice {
    /// `DuckDuckGo`, without a key. It has no official interface for this, so the server reads a page made for browsers,
    /// which can change or refuse at any time. Its acceptable use policy forbids to "frame, inline link, or similarly
    /// display any portion of the services within another service", which may cover this: decide for yourself.
    /// See <https://duckduckgo.com/acceptable-use>
    Ddg,
    /// Exa, through its official API. It needs a key in `GRAVEL_EXA_API_KEY`, and each search costs the owner of the key
    /// money. Exa may keep the queries and train models with them
    Exa,
}

/// The arguments of `gravel bench`.
#[derive(Debug, Args)]
pub struct BenchArgs {
    /// The pack made by `gravel convert`. It must be on an SSD.
    #[arg(long, value_name = "FILE")]
    pub pack: PathBuf,

    /// How to run the model. The default context is 69632 here, which the long prompt needs.
    #[command(flatten)]
    pub card: CardArgs,

    /// Compare with a second setting, which differs in this option: gpu, peer-alloc, context or dense. Can be
    /// repeated.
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

    /// The card to use, as CUDA numbers them. Without it, every card is looked at and one has to work.
    #[arg(long, value_name = "N")]
    pub gpu: Option<u32>,

    /// The most tokens of a conversation that should fit. 32768 by default.
    #[arg(long, value_name = "TOKENS", value_parser = clap::value_parser!(u32).range(1..=262_144))]
    pub context: Option<u32>,

    /// How the weights outside the experts would be stored. bf16 by default.
    #[arg(long, value_name = "FORMAT")]
    pub dense: Option<Dense>,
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
    /// server. Loading it takes 18 GB of RAM.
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
    pub card: CardArgs,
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
    /// The directory of the `RadixArk/Qwen4-35B-A3B-NVFP4` checkpoint.
    #[arg(long, value_name = "DIR")]
    pub checkpoint: PathBuf,

    /// The directory of the `RadixArk/Qwen4-35B-A3B-Dflash2` checkpoint.
    #[arg(long, value_name = "DIR")]
    pub dflash: PathBuf,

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
            let local = complete(&["--pack", "p", "--gpu", "1", "--dense", "int8", "hi"]);
            assert_eq!(local.server.card.drafter, None);
            let drafting = complete(&["--pack", "p", "--drafter", "dflash2", "hi"]);
            let found = drafting.server.card.drafter;
            assert_eq!(found, Some(super::DrafterChoice::Dflash2));
            assert_eq!(
                (local.server.card.gpu, local.server.card.dense),
                (
                    Some(Gpus {
                        main: 1,
                        peer: None
                    }),
                    Some(Dense::Int8)
                )
            );
            let two = complete(&["--pack", "p", "--gpu", "1,0", "--peer-alloc", "30,50", "hi"]);
            assert_eq!(
                two.server.card.gpu,
                Some(Gpus {
                    main: 1,
                    peer: Some(0)
                })
            );
            assert_eq!(two.server.card.peer_alloc, "30,50".parse().ok());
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
            assert_eq!(
                refusal(&["gravel", "complete", "--gpu", "1", "hi"]),
                ErrorKind::MissingRequiredArgument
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
                    Command::Serve(args) => args.slots,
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
            assert!(args.listen.ip().is_loopback());
            assert!(!args.card.is_given());
            assert_eq!(
                refusal(&["gravel", "serve"]),
                ErrorKind::MissingRequiredArgument
            );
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
