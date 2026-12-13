//! Prints the help of every setting, or with `--print` those in effect. It reads the same options and config file as the
//! commands.
//!
//! `cargo run -p gravel-settings --example settings -- --help`

#![allow(
    clippy::print_stdout,
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "an example"
)]

use clap::Parser;
use gravel_settings::{ServerOptions, SettingsError};

#[derive(Parser)]
struct Example {
    #[command(flatten)]
    options: ServerOptions,
}

fn main() -> Result<(), SettingsError> {
    let resolved = Example::parse().options.resolve()?;
    if let Err(error) = resolved.check() {
        println!("{error}");
        return Ok(());
    }

    println!("{resolved}");
    println!("Not at their defaults: {:?}", resolved.differences());
    Ok(())
}
