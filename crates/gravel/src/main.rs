//! The `gravel` command line.

#![forbid(unsafe_code)]

mod cli;
mod convert;
mod log;

use std::process::ExitCode;

use clap::Parser as _;

use cli::{Cli, Command};

/// Runs the command line.
fn main() -> ExitCode {
    let cli = Cli::parse();
    log::init();
    let result = match cli.command {
        Command::Convert(args) => convert::run(&args),
    };
    let Err(error) = result else {
        return ExitCode::SUCCESS;
    };
    tracing::error!("{error:#}");
    ExitCode::FAILURE
}
