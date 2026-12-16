//! The `gravel` command line.

#![forbid(unsafe_code)]

mod bench;
mod chat;
mod cli;
mod complete;
mod convert;
mod doctor;
mod failure;
mod image;
mod interrupt;
mod log;
mod reader;
mod remote;
mod request;
mod sanitize;
mod serve;
mod source;

use std::process::ExitCode;

use clap::Parser as _;

use cli::{Cli, Command};
use failure::Failure;

/// Runs the command line.
fn main() -> ExitCode {
    let cli = Cli::parse();
    log::init();
    if let Some(reason) = gravel_sys::machine::refusal() {
        tracing::error!("{reason}");
        return ExitCode::FAILURE;
    }

    let result = match cli.command {
        Command::Chat(args) => chat::run(&args),
        Command::Complete(args) => complete::run(&args),
        Command::Serve(args) => serve::run(&args),
        Command::Bench(args) => bench::run(&args),
        Command::Doctor(args) => doctor::run(&args),
        Command::Convert(args) => convert::run(&args),
    };
    let Err(error) = result else {
        return ExitCode::SUCCESS;
    };
    let failure = error.downcast_ref::<Failure>();
    if !matches!(failure, Some(Failure::Interrupted | Failure::Terminated(_))) {
        tracing::error!("{error:#}");
    }

    ExitCode::from(failure.map_or(1, Failure::code))
}
