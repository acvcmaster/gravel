//! The `gravel` command line.

#![forbid(unsafe_code)]

mod cli;
mod complete;
mod convert;
mod failure;
mod image;
mod log;
mod remote;
mod sanitize;
mod source;

use std::process::ExitCode;

use clap::Parser as _;

use cli::{Cli, Command};
use failure::Failure;

/// Runs the command line.
fn main() -> ExitCode {
    let cli = Cli::parse();
    log::init();
    let result = match cli.command {
        Command::Complete(args) => complete::run(&args),
        Command::Convert(args) => convert::run(&args),
    };
    let Err(error) = result else {
        return ExitCode::SUCCESS;
    };
    let failure = error.downcast_ref::<Failure>();
    if failure != Some(&Failure::Interrupted) {
        tracing::error!("{error:#}");
    }

    ExitCode::from(failure.map_or(1, Failure::code))
}
