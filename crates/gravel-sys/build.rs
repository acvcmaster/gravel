//! Links MLX and mlx-c when the `mlx` feature is on and the target is macOS (`docs/spec/macos.md`). Does nothing
//! otherwise, so the other builds are as before.

#![allow(
    clippy::print_stdout,
    reason = "cargo reads build script directives from stdout"
)]

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    println!("cargo:rerun-if-env-changed=GRAVEL_MLX_PREFIX");
    println!("cargo:rerun-if-changed=build.rs");
    let mlx = env::var_os("CARGO_FEATURE_MLX").is_some();
    let macos = env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos");
    if !(mlx && macos) {
        return ExitCode::SUCCESS;
    }

    let Some(prefix) = env::var_os("GRAVEL_MLX_PREFIX").map(PathBuf::from) else {
        println!(
            "cargo:warning=the mlx feature needs GRAVEL_MLX_PREFIX: run tools/macos/build-mlx.sh and set it to the prefix it prints"
        );
        return ExitCode::FAILURE;
    };
    let lib = prefix.join("lib");
    if !lib.join("libmlxc.a").is_file() || !lib.join("libmlx.a").is_file() {
        println!(
            "cargo:warning={} has no libmlxc.a and libmlx.a",
            lib.display()
        );
        return ExitCode::FAILURE;
    }

    println!("cargo:rerun-if-changed={}", lib.display());
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=mlxc");
    println!("cargo:rustc-link-lib=static=mlx");
    if lib.join("libjaccl.a").is_file() {
        println!("cargo:rustc-link-lib=static=jaccl");
    }

    for framework in ["Metal", "Foundation", "QuartzCore", "Accelerate"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }

    println!("cargo:rustc-link-lib=dylib=c++");
    // MLX's `@available` checks call `__isPlatformVersionAtLeast`, which lives in clang's runtime library; rustc links
    // without it.
    let resource = std::process::Command::new("xcrun")
        .args(["clang", "-print-resource-dir"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| PathBuf::from(String::from_utf8_lossy(&output.stdout).trim()));
    let Some(darwin) = resource.map(|dir| dir.join("lib/darwin")) else {
        println!(
            "cargo:warning=cannot find clang's runtime library with `xcrun clang -print-resource-dir`"
        );
        return ExitCode::FAILURE;
    };
    println!("cargo:rustc-link-search=native={}", darwin.display());
    println!("cargo:rustc-link-lib=static=clang_rt.osx");
    ExitCode::SUCCESS
}
