//! Writes `gravel_params.h` from the Rust parameter structs, compiles the kernels of every variant in
//! `kernels/nvidia/` with nvcc, and writes `images.rs`, which embeds them. See `docs/spec/gpu-archs.md`.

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

#[path = "build/amd.rs"]
mod amd;

use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::Mutex;
use std::thread;

/// Where CUDA installs nvcc on Linux when it is not on `PATH`.
const FALLBACK_NVCC: &str = "/opt/cuda/bin/nvcc";

/// The build variable that limits the variants to build, as a comma-separated list of their names.
const ARCHS_VARIABLE: &str = "GRAVEL_CUDA_ARCHS";

/// One kernel variant: a set of sources compiled for one nvcc target.
struct VariantSpec {
    /// The nvcc target, which is also the variant's name.
    target: &'static str,
    /// The directory under `kernels/nvidia/` whose `arch.cuh` and units join `common/`.
    sources: &'static str,
    /// The lowest compute capability the cubin runs on.
    capability: (u32, u32),
    /// Whether the cubin runs only on exactly that compute capability (an `a` target).
    specific: bool,
    /// Whether the sources use the FP4 tensor core (`GRAVEL_FP4_MMA`).
    fp4_mma: bool,
}

/// Every variant, the one table that the runtime's list comes from. A cubin runs on its compute capability and,
/// unless it is `specific`, on later minor versions of the same major one.
const VARIANTS: [VariantSpec; 6] = [
    VariantSpec {
        target: "sm_80",
        sources: "sm_80",
        capability: (8, 0),
        specific: false,
        fp4_mma: false,
    },
    VariantSpec {
        target: "sm_89",
        sources: "sm_89",
        capability: (8, 9),
        specific: false,
        fp4_mma: false,
    },
    VariantSpec {
        target: "sm_90",
        sources: "sm_90",
        capability: (9, 0),
        specific: false,
        fp4_mma: false,
    },
    VariantSpec {
        target: "sm_100",
        sources: "sm_100",
        capability: (10, 0),
        specific: false,
        fp4_mma: false,
    },
    VariantSpec {
        target: "sm_120a",
        sources: "sm_120",
        capability: (12, 0),
        specific: true,
        fp4_mma: true,
    },
    VariantSpec {
        target: "sm_120",
        sources: "sm_80",
        capability: (12, 0),
        specific: false,
        fp4_mma: false,
    },
];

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

/// Lists the `.cu` files of a directory by file name, so adding one needs no edit here.
fn units(directory: &Path) -> Result<BTreeMap<String, PathBuf>, String> {
    let entries = fs::read_dir(directory)
        .map_err(|error| format!("cannot read {}: {error}", directory.display()))?;
    let mut found = BTreeMap::new();
    for entry in entries {
        let path = entry.map_err(|error| error.to_string())?.path();
        if path.extension().is_some_and(|extension| extension == "cu") {
            let stem = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .ok_or_else(|| format!("{} has no usable name", path.display()))?;
            found.insert(stem.to_owned(), path.clone());
        }
    }

    Ok(found)
}

/// One nvcc run: a unit of one variant.
struct Job {
    /// The variant's nvcc target.
    target: &'static str,
    /// The source file.
    source: PathBuf,
    /// The variant's own directory, searched before `common/`.
    arch: PathBuf,
    /// The cubin to write.
    output: PathBuf,
}

/// Compiles one unit to a cubin.
fn compile((compiler, job, include): (&Path, &Job, &Path)) -> Result<(), String> {
    let common = job.arch.with_file_name("common");
    let result = Command::new(compiler)
        .args([
            "--cubin",
            &format!("-arch={}", job.target),
            "-O3",
            "-std=c++17",
        ])
        .arg(format!("-I{}", include.display()))
        .arg(format!("-I{}", job.arch.display()))
        .arg(format!("-I{}", common.display()))
        .arg("-o")
        .arg(&job.output)
        .arg(&job.source)
        .output()
        .map_err(|error| format!("cannot run {}: {error}", compiler.display()))?;
    if result.status.success() {
        return Ok(());
    }

    Err(format!(
        "nvcc failed on {} for {}:\n{}\n{}",
        job.source.display(),
        job.target,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    ))
}

/// The variants to build: all, or those that `GRAVEL_CUDA_ARCHS` names.
fn chosen() -> Result<Vec<&'static VariantSpec>, String> {
    println!("cargo:rerun-if-env-changed={ARCHS_VARIABLE}");
    let Ok(list) = env::var(ARCHS_VARIABLE) else {
        return Ok(VARIANTS.iter().collect());
    };

    // `none` builds no NVIDIA variant, for a build of the AMD variants only (`amd.yml`, which has no nvcc).
    if list.trim() == "none" {
        return Ok(Vec::new());
    }

    let names: Vec<&str> = VARIANTS.iter().map(|variant| variant.target).collect();
    let wanted: Vec<&str> = list
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .collect();
    if let Some(unknown) = wanted.iter().find(|name| !names.contains(name)) {
        return Err(format!(
            "{ARCHS_VARIABLE} names {unknown}, and the variants are {}",
            names.join(", ")
        ));
    }

    let picked: Vec<_> = VARIANTS
        .iter()
        .filter(|variant| wanted.contains(&variant.target))
        .collect();
    if picked.is_empty() {
        return Err(format!(
            "{ARCHS_VARIABLE} is set but names no variant; the variants are {}",
            names.join(", ")
        ));
    }

    Ok(picked)
}

/// The units of one variant: `common/` and the variant's own directory, which may add units or replace one of the
/// same name.
fn variant_units(
    (nvidia, variant): (&Path, &VariantSpec),
) -> Result<BTreeMap<String, PathBuf>, String> {
    let mut all = units(&nvidia.join("common"))?;
    all.extend(units(&nvidia.join(variant.sources))?);
    Ok(all)
}

/// Runs every job on as many threads as cargo allows.
fn run_jobs((compiler, jobs, include): (&Path, Vec<Job>, &Path)) -> Result<(), String> {
    let threads = env::var("NUM_JOBS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    let queue = Mutex::new(jobs);
    let next = || queue.lock().ok().and_then(|mut jobs| jobs.pop());
    thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    while let Some(job) = next() {
                        compile((compiler, &job, include))?;
                    }

                    Ok::<(), String>(())
                })
            })
            .collect();
        workers.into_iter().try_for_each(|worker| {
            worker
                .join()
                .map_err(|_| String::from("a compile thread panicked"))?
        })
    })
}

/// The Rust constant name of a unit.
fn constant(unit: &str) -> String {
    unit.to_uppercase()
}

/// One row of the runtime's variant table: NVIDIA's or AMD's, with the directory of its compiled units under `OUT_DIR`.
struct Row {
    /// The variant's name.
    name: &'static str,
    /// Its source directory.
    sources: &'static str,
    /// The lowest compute capability it runs on.
    capability: (u32, u32),
    /// Whether it runs only on exactly that compute capability.
    specific: bool,
    /// Whether it has the FP4 tensor core.
    fp4_mma: bool,
    /// Whether it runs only when `GRAVEL_KERNELS` names it.
    forced_only: bool,
    /// `Nvidia` or `Amd`.
    vendor: &'static str,
    /// Its units' compiled files, by unit.
    units: BTreeMap<String, PathBuf>,
}

/// The rows of the NVIDIA variants and then of the AMD ones.
fn rows(
    (variants, per_variant, built): (&[&VariantSpec], Vec<BTreeMap<String, PathBuf>>, amd::Built),
) -> Vec<Row> {
    let nvidia = variants
        .iter()
        .zip(per_variant)
        .map(|(variant, units)| Row {
            name: variant.target,
            sources: variant.sources,
            capability: variant.capability,
            specific: variant.specific,
            fp4_mma: variant.fp4_mma,
            forced_only: false,
            vendor: "Nvidia",
            units,
        });
    let amd = built.into_iter().map(|(variant, units)| Row {
        name: variant.name,
        sources: variant.sources,
        capability: variant.capability,
        specific: variant.specific,
        fp4_mma: false,
        forced_only: variant.forced_only,
        vendor: "Amd",
        units,
    });
    nvidia.chain(amd).collect()
}

/// Writes `images.rs`: the variant table and one `KernelImage` per unit, with a cubin or code object for each variant
/// that has it.
fn images_source(rows: &[Row]) -> String {
    let mut text = String::from(
        "// Generated by crates/gravel-kernels/build.rs. Do not edit.\n\n\
         /// The variants this build compiled, in the order of every [`KernelImage`]'s cubins.\n\
         pub static VARIANTS: &[Variant] = &[\n",
    );
    for row in rows {
        let _ = writeln!(
            text,
            "    Variant {{ name: {:?}, sources: {:?}, capability: ({}, {}), specific: {}, fp4_mma: {}, forced_only: {}, \
             vendor: Vendor::{} }},",
            row.name,
            row.sources,
            row.capability.0,
            row.capability.1,
            row.specific,
            row.fp4_mma,
            row.forced_only,
            row.vendor
        );
    }

    text.push_str("];\n");
    let all: std::collections::BTreeSet<&String> =
        rows.iter().flat_map(|row| row.units.keys()).collect();
    for unit in all {
        let _ = write!(
            text,
            "\n/// The cubins of `{unit}.cu`.\npub static {}: KernelImage = KernelImage {{\n    unit: {unit:?},\n    cubins: &[\n",
            constant(unit)
        );
        for row in rows {
            match row.units.get(unit) {
                Some(path) => {
                    let _ = writeln!(
                        text,
                        "        Some(include_bytes!({:?})),",
                        path.display().to_string()
                    );
                }
                None => text.push_str("        None,\n"),
            }
        }

        text.push_str("    ],\n};\n");
    }

    text
}

/// Writes `images.rs` for a target without NVIDIA cards (macOS, `docs/spec/macos.md`): no variants, and every unit of
/// every variant with no cubin, so that the crate builds without nvcc and any card is refused with the empty list.
fn images_without_cubins((nvidia, out_dir): (&Path, &Path)) -> Result<(), String> {
    let mut all = units(&nvidia.join("common"))?;
    for variant in &VARIANTS {
        all.extend(units(&nvidia.join(variant.sources))?);
    }

    let mut text = String::from(
        "// Generated by crates/gravel-kernels/build.rs for a target without NVIDIA cards. Do not edit.\n\n\
         /// The variants this build compiled: none.\n\
         pub static VARIANTS: &[Variant] = &[];\n",
    );
    for unit in all.keys() {
        let _ = write!(
            text,
            "\n/// `{unit}.cu`, not compiled for this target.\npub static {}: KernelImage = KernelImage {{ unit: {unit:?}, cubins: &[] }};\n",
            constant(unit)
        );
    }

    fs::write(out_dir.join("images.rs"), text).map_err(|error| error.to_string())
}

/// Generates the header, compiles every unit of every chosen variant and writes `images.rs`.
fn build() -> Result<(), String> {
    let manifest = env::var("CARGO_MANIFEST_DIR").map_err(|error| error.to_string())?;
    let out_dir = PathBuf::from(env::var("OUT_DIR").map_err(|error| error.to_string())?);
    let nvidia = Path::new(&manifest).join("../../kernels/nvidia");
    println!("cargo:rerun-if-changed={}", nvidia.display());
    println!("cargo:rerun-if-changed=src/params.rs");
    println!("cargo:rerun-if-changed=src/params");
    println!("cargo:rerun-if-changed=build.rs");

    fs::write(out_dir.join("gravel_params.h"), params::generate_header())
        .map_err(|error| error.to_string())?;
    if env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos") {
        return images_without_cubins((&nvidia, &out_dir));
    }

    let variants = chosen()?;
    let mut per_variant = Vec::new();
    let mut jobs = Vec::new();
    for variant in &variants {
        let units = variant_units((&nvidia, variant))?;
        let directory = out_dir.join(variant.target);
        fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
        for (unit, source) in &units {
            jobs.push(Job {
                target: variant.target,
                source: source.clone(),
                arch: nvidia.join(variant.sources),
                output: directory.join(format!("{unit}.cubin")),
            });
        }

        per_variant.push(
            units
                .keys()
                .map(|unit| (unit.clone(), directory.join(format!("{unit}.cubin"))))
                .collect(),
        );
    }

    if !jobs.is_empty() {
        run_jobs((&nvcc(), jobs, &out_dir))?;
    }

    let kernels = Path::new(&manifest).join("../../kernels");
    let built = amd::build((&kernels, &out_dir, &units))?;
    fs::write(
        out_dir.join("images.rs"),
        images_source(&rows((&variants, per_variant, built))),
    )
    .map_err(|error| error.to_string())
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
