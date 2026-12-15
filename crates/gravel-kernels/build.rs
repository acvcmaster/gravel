//! Writes `gravel_params.h` from the Rust parameter structs and compiles `kernels/nvidia/sm_120/*.cu` with nvcc.

#![allow(
    clippy::print_stdout,
    reason = "cargo reads build script directives from stdout"
)]

#[allow(
    dead_code,
    reason = "the library uses the items the build script does not"
)]
#[path = "src/params.rs"]
mod params;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::thread;

/// Where CUDA installs nvcc on Linux when it is not on `PATH`.
const FALLBACK_NVCC: &str = "/opt/cuda/bin/nvcc";

/// Finds nvcc: `PATH` first, then the install location: `%CUDA_PATH%\bin\nvcc.exe` when building on Windows, where
/// the CUDA installer sets `CUDA_PATH`, and [`FALLBACK_NVCC`] elsewhere.
fn nvcc() -> PathBuf {
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    let on_path = Command::new("nvcc").arg("--version").output();
    match (on_path, env::var_os("CUDA_PATH")) {
        (Ok(output), _) if output.status.success() => PathBuf::from("nvcc"),
        (_, Some(cuda)) if cfg!(windows) => Path::new(&cuda).join("bin").join("nvcc.exe"),
        _ => PathBuf::from(FALLBACK_NVCC),
    }
}

/// Lists the kernel translation units: every `.cu` file, so adding one needs no edit here.
fn units(kernels: &Path) -> Result<Vec<PathBuf>, String> {
    let entries = fs::read_dir(kernels).map_err(|error| error.to_string())?;
    let mut found = entries
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| error.to_string())?;
    found.retain(|path| path.extension().is_some_and(|extension| extension == "cu"));
    found.sort();
    Ok(found)
}

/// Compiles one unit to a cubin for `sm_120a`, the only target with the `cvt` E2M1 forms.
fn compile(
    (compiler, source, include, output): (&Path, &Path, &Path, &Path),
) -> Result<(), String> {
    let mut command = Command::new(compiler);
    command
        .args(["--cubin", "-arch=sm_120a", "-O3", "-std=c++17"])
        .arg(format!("-I{}", include.display()))
        .arg(format!(
            "-I{}",
            source
                .parent()
                .map_or(Path::new("."), |parent| parent)
                .display()
        ))
        .arg("-o")
        .arg(output)
        .arg(source);
    let result = command
        .output()
        .map_err(|error| format!("cannot run {}: {error}", compiler.display()))?;
    if result.status.success() {
        return Ok(());
    }

    Err(format!(
        "nvcc failed on {}:\n{}\n{}",
        source.display(),
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    ))
}

/// Generates the header and compiles every unit.
fn build() -> Result<(), String> {
    let manifest = env::var("CARGO_MANIFEST_DIR").map_err(|error| error.to_string())?;
    let out_dir = PathBuf::from(env::var("OUT_DIR").map_err(|error| error.to_string())?);
    let kernels = Path::new(&manifest).join("../../kernels/nvidia/sm_120");
    println!("cargo:rerun-if-changed={}", kernels.display());
    println!("cargo:rerun-if-changed=src/params.rs");
    println!("cargo:rerun-if-changed=src/params");
    println!("cargo:rerun-if-changed=build.rs");

    fs::write(out_dir.join("gravel_params.h"), params::generate_header())
        .map_err(|error| error.to_string())?;
    let compiler = nvcc();
    let sources = units(&kernels)?;
    thread::scope(|scope| {
        let jobs: Vec<_> = sources
            .iter()
            .map(|source| {
                let (compiler, out_dir) = (&compiler, &out_dir);
                scope.spawn(move || {
                    let name = source.with_extension("cubin");
                    let name = name.file_name().ok_or("a kernel has no file name")?;
                    compile((compiler, source, out_dir, &out_dir.join(name)))
                })
            })
            .collect();
        jobs.into_iter().try_for_each(|job| {
            job.join()
                .map_err(|_| String::from("a compile thread panicked"))?
        })
    })
}

fn main() -> ExitCode {
    match build() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            println!("cargo:warning={}", message.replace('\n', " | "));
            ExitCode::FAILURE
        }
    }
}
