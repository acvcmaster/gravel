//! The command line. The doc comments here are the `--help` text.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

/// Gravel: inference for Qwen4-35B-A3B on NVIDIA Blackwell.
#[derive(Debug, Parser)]
#[command(name = "gravel", version, arg_required_else_help = true)]
pub struct Cli {
    /// What to do.
    #[command(subcommand)]
    pub command: Command,
}

/// The commands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Build a .gravel pack from the two checkpoints, or check them.
    ///
    /// Without --check this writes the pack, with progress on stderr. An interrupted conversion
    /// leaves OUTPUT.partial behind, which the next one overwrites.
    Convert(ConvertArgs),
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

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory as _;
    use clap::error::ErrorKind;

    /// Parses a command line that must be refused.
    fn refusal(line: &[&str]) -> ErrorKind {
        Cli::try_parse_from(line).unwrap_err().kind()
    }

    mod parse {
        use super::*;

        #[test]
        fn accepts_a_consistent_definition() {
            Cli::command().debug_assert();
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
}
