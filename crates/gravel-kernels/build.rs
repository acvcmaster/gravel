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

/// The build variable that names the nvcc of CUDA 12, for the variants that CUDA 13 no longer compiles.
const LEGACY_VARIABLE: &str = "GRAVEL_NVCC_LEGACY";

/// Where CUDA 12 installs nvcc, tried in order when [`LEGACY_VARIABLE`] is not set.
const LEGACY_LOCATIONS: [&str; 4] = [
    "/usr/local/cuda-12.9/bin/nvcc",
    "/opt/cuda-12.9/bin/nvcc",
    "/usr/local/cuda-12/bin/nvcc",
    "/opt/cuda-12/bin/nvcc",
];

/// The variable that NVIDIA's Windows installer of CUDA 12.9 sets to its directory, tried after the locations.
const LEGACY_WINDOWS_VARIABLE: &str = "CUDA_PATH_V12_9";

/// The toolkit that compiles a variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Toolkit {
    /// The pinned toolkit, CUDA 13, found by [`nvcc`].
    Current,
    /// CUDA 12, the last that compiles for compute capability 6.x and 7.0, found by [`legacy_nvcc`].
    Legacy,
}

impl Toolkit {
    /// The oldest driver its cubins load on, as `cuDriverGetVersion` reports it: one of the same CUDA major version,
    /// and for CUDA 12 not older than 12.8, whose `cuEventElapsedTime_v2` Gravel loads (`gravel_sys::cuda::MIN_DRIVER_API`).
    fn driver(self) -> u32 {
        match self {
            Self::Current => 13_000,
            Self::Legacy => 12_080,
        }
    }
}

/// One kernel variant: a set of sources compiled for one nvcc target.
struct VariantSpec {
    /// The variant's name, which `GRAVEL_CUDA_ARCHS` and `GRAVEL_KERNELS` take.
    name: &'static str,
    /// The nvcc target.
    target: &'static str,
    /// The directory under `kernels/nvidia/` whose `arch.cuh` and units join `common/`.
    sources: &'static str,
    /// The lowest compute capability the cubin runs on.
    capability: (u32, u32),
    /// Whether the cubin runs only on exactly that compute capability (an `a` target).
    specific: bool,
    /// Whether the sources use the FP4 tensor core (`GRAVEL_FP4_MMA`).
    fp4_mma: bool,
    /// Whether the variant runs only when `GRAVEL_KERNELS` names it: a build of older sources for a newer card.
    forced_only: bool,
    /// The toolkit that compiles it.
    toolkit: Toolkit,
}

/// Every variant, the one table that the runtime's list comes from. A cubin runs on its compute capability and,
/// unless it is `specific`, on later minor versions of the same major one. The `sm_60` sources are the portable path
/// below `sm_80` (`docs/spec/gpu-archs.md`, "Below compute capability 8.0"); CUDA 13 compiles only `sm_75` of them.
const VARIANTS: [VariantSpec; 10] = [
    VariantSpec {
        name: "sm_60",
        target: "sm_60",
        sources: "sm_60",
        capability: (6, 0),
        specific: false,
        fp4_mma: false,
        forced_only: false,
        toolkit: Toolkit::Legacy,
    },
    VariantSpec {
        name: "sm_70",
        target: "sm_70",
        sources: "sm_60",
        capability: (7, 0),
        specific: false,
        fp4_mma: false,
        forced_only: false,
        toolkit: Toolkit::Legacy,
    },
    VariantSpec {
        name: "sm_75",
        target: "sm_75",
        sources: "sm_60",
        capability: (7, 5),
        specific: false,
        fp4_mma: false,
        forced_only: false,
        toolkit: Toolkit::Current,
    },
    VariantSpec {
        name: "sm_80",
        target: "sm_80",
        sources: "sm_80",
        capability: (8, 0),
        specific: false,
        fp4_mma: false,
        forced_only: false,
        toolkit: Toolkit::Current,
    },
    VariantSpec {
        name: "sm_89",
        target: "sm_89",
        sources: "sm_89",
        capability: (8, 9),
        specific: false,
        fp4_mma: false,
        forced_only: false,
        toolkit: Toolkit::Current,
    },
    VariantSpec {
        name: "sm_90",
        target: "sm_90",
        sources: "sm_90",
        capability: (9, 0),
        specific: false,
        fp4_mma: false,
        forced_only: false,
        toolkit: Toolkit::Current,
    },
    VariantSpec {
        name: "sm_100",
        target: "sm_100",
        sources: "sm_100",
        capability: (10, 0),
        specific: false,
        fp4_mma: false,
        forced_only: false,
        toolkit: Toolkit::Current,
    },
    VariantSpec {
        name: "sm_120a",
        target: "sm_120a",
        sources: "sm_120",
        capability: (12, 0),
        specific: true,
        fp4_mma: true,
        forced_only: false,
        toolkit: Toolkit::Current,
    },
    VariantSpec {
        name: "sm_120",
        target: "sm_120",
        sources: "sm_80",
        capability: (12, 0),
        specific: false,
        fp4_mma: false,
        forced_only: false,
        toolkit: Toolkit::Current,
    },
    VariantSpec {
        name: "sm_120_fp32",
        target: "sm_120",
        sources: "sm_60",
        capability: (12, 0),
        specific: false,
        fp4_mma: false,
        forced_only: true,
        toolkit: Toolkit::Current,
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

/// Returns whether `compiler` runs and is CUDA 12.
fn is_cuda_12(compiler: &Path) -> bool {
    Command::new(compiler)
        .arg("--version")
        .output()
        .is_ok_and(|output| {
            output.status.success()
                && String::from_utf8_lossy(&output.stdout).contains("release 12.")
        })
}

/// Finds the nvcc of CUDA 12: [`LEGACY_VARIABLE`], which must then be one, or else the first of
/// [`LEGACY_LOCATIONS`] and the Windows installer's directory that is.
fn legacy_nvcc(needed: &[&str]) -> Result<PathBuf, String> {
    println!("cargo:rerun-if-env-changed={LEGACY_VARIABLE}");
    println!("cargo:rerun-if-env-changed={LEGACY_WINDOWS_VARIABLE}");
    let names = needed.join(", ");
    if let Some(named) = env::var_os(LEGACY_VARIABLE) {
        let compiler = PathBuf::from(named);
        if is_cuda_12(&compiler) {
            return Ok(compiler);
        }

        return Err(format!(
            "{LEGACY_VARIABLE} is {}, which is not the nvcc of CUDA 12; the variants {names} need one",
            compiler.display()
        ));
    }

    let windows = env::var_os(LEGACY_WINDOWS_VARIABLE)
        .map(|directory| PathBuf::from(directory).join("bin").join("nvcc.exe"));
    let mut tried: Vec<PathBuf> = LEGACY_LOCATIONS.iter().map(PathBuf::from).collect();
    tried.extend(windows);
    if let Some(found) = tried.iter().find(|compiler| is_cuda_12(compiler)) {
        return Ok(found.clone());
    }

    let others: Vec<&str> = VARIANTS
        .iter()
        .filter(|variant| variant.toolkit == Toolkit::Current)
        .map(|variant| variant.name)
        .collect();
    let places: Vec<String> = tried
        .iter()
        .map(|path| path.display().to_string())
        .collect();
    Err(format!(
        "the kernel variants {names} need the nvcc of CUDA 12 (CUDA 13 no longer compiles for compute capability \
         6.x and 7.0), and none was found: set {LEGACY_VARIABLE} to it (tried {}), or leave those variants out on \
         purpose with {ARCHS_VARIABLE}={} (the binary then refuses those cards)",
        places.join(", "),
        others.join(",")
    ))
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
    /// The nvcc to run.
    compiler: PathBuf,
    /// The toolkit `compiler` belongs to.
    toolkit: Toolkit,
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
///
/// CUDA 12 refuses host compilers newer than it knows (GCC 15 and later, for one) unless told to go on. A `--cubin`
/// run compiles device code only and uses the host compiler just to preprocess, so the check is lifted for it, and its
/// deprecation warning for the targets below 7.5 is silenced.
fn compile((job, include): (&Job, &Path)) -> Result<(), String> {
    let common = job.arch.with_file_name("common");
    let mut command = Command::new(&job.compiler);
    if job.toolkit == Toolkit::Legacy {
        command.args(["-allow-unsupported-compiler", "-Wno-deprecated-gpu-targets"]);
    }

    let result = command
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
        .map_err(|error| format!("cannot run {}: {error}", job.compiler.display()))?;
    if result.status.success() {
        return Ok(());
    }

    Err(format!(
        "{} failed on {} for {}:\n{}\n{}",
        job.compiler.display(),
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

    let names: Vec<&str> = VARIANTS.iter().map(|variant| variant.name).collect();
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
        .filter(|variant| wanted.contains(&variant.name))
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
fn run_jobs((jobs, include): (Vec<Job>, &Path)) -> Result<(), String> {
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
                        compile((&job, include))?;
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
    /// The oldest CUDA driver its cubins load on, as `cuDriverGetVersion` reports it; 0 for AMD.
    driver: u32,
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
            name: variant.name,
            sources: variant.sources,
            capability: variant.capability,
            specific: variant.specific,
            fp4_mma: variant.fp4_mma,
            forced_only: variant.forced_only,
            driver: variant.toolkit.driver(),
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
        driver: 0,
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
             driver: {}, vendor: Vendor::{} }},",
            row.name,
            row.sources,
            row.capability.0,
            row.capability.1,
            row.specific,
            row.fp4_mma,
            row.forced_only,
            row.driver,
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
    let legacy: Vec<&str> = variants
        .iter()
        .filter(|variant| variant.toolkit == Toolkit::Legacy)
        .map(|variant| variant.name)
        .collect();
    let current = nvcc();
    let older = if legacy.is_empty() {
        None
    } else {
        Some(legacy_nvcc(&legacy)?)
    };
    let mut per_variant = Vec::new();
    let mut jobs = Vec::new();
    for variant in &variants {
        let units = variant_units((&nvidia, variant))?;
        let directory = out_dir.join(variant.name);
        fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
        let compiler = match (variant.toolkit, &older) {
            (Toolkit::Legacy, Some(older)) => older.clone(),
            _ => current.clone(),
        };
        for (unit, source) in &units {
            jobs.push(Job {
                compiler: compiler.clone(),
                toolkit: variant.toolkit,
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
        run_jobs((jobs, &out_dir))?;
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
