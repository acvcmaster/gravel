//! Tells the binary its commit, which `gravel bench` prints with every speed.

#![allow(
    clippy::print_stdout,
    reason = "cargo reads build script directives from stdout"
)]

use std::process::Command;

/// The output of a git command, or `None` if there is no git or no repository.
fn git(arguments: &[&str]) -> Option<String> {
    let output = Command::new("git").args(arguments).output().ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    let text = text.trim();
    (output.status.success() && !text.is_empty()).then(|| text.to_owned())
}

fn main() {
    let commit = git(&[
        "describe",
        "--always",
        "--dirty",
        "--abbrev=12",
        "--exclude=*",
    ]);
    println!(
        "cargo::rustc-env=GRAVEL_COMMIT={}",
        commit.as_deref().unwrap_or("unknown")
    );
    let lto = std::env::var("CARGO_PROFILE_RELEASE_LTO");
    println!(
        "cargo::rustc-env=GRAVEL_LTO={}",
        lto.as_deref().unwrap_or("as in Cargo.toml")
    );
    println!("cargo::rerun-if-env-changed=CARGO_PROFILE_RELEASE_LTO");
    // The index changes with every commit and the sources with every edit, and either changes the answer above.
    for path in ["HEAD", "index"] {
        if let Some(path) = git(&["rev-parse", "--git-path", path]) {
            println!("cargo::rerun-if-changed={path}");
        }
    }

    for path in [
        "../../crates",
        "../../kernels",
        "../../Cargo.toml",
        "../../Cargo.lock",
    ] {
        println!("cargo::rerun-if-changed={path}");
    }
}
