//! The AMD variants of the build script: the units of `kernels/nvidia/common/` and `kernels/amd/common/` compiled as HIP with
//! `ROCm`'s clang, one linked code object per variant and unit. See `docs/spec/amd.md`, "The build".

use std::collections::BTreeMap;
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::thread;

/// The build variable that limits the AMD variants, as a comma-separated list of their names, or `none`.
pub const ARCHS_VARIABLE: &str = "GRAVEL_AMD_ARCHS";
/// The build variable that names the `ROCm` installation, tried before `ROCM_PATH` and `/opt/rocm`.
pub const ROCM_VARIABLE: &str = "GRAVEL_ROCM_PATH";
/// The build variable that names a directory searched first for `lld`, for systems where `ROCm`'s own does not run.
pub const LINKER_VARIABLE: &str = "GRAVEL_HIP_LINKER_DIR";

/// One AMD variant: a set of sources compiled for one clang target.
pub struct AmdVariantSpec {
    /// The variant's name, which `GRAVEL_AMD_ARCHS` and `GRAVEL_KERNELS` take.
    pub name: &'static str,
    /// The clang offload target, a generic target that runs on a whole family.
    pub target: &'static str,
    /// The directory under `kernels/amd/` whose `arch.cuh` joins `amd/common/` and `nvidia/common/`.
    pub sources: &'static str,
    /// The lowest compute capability, as HIP reports it, that the code object runs on.
    pub capability: (u32, u32),
    /// Whether it runs only on exactly that compute capability.
    pub specific: bool,
    /// Whether it runs only when `GRAVEL_KERNELS` names it.
    pub forced_only: bool,
}

/// Every AMD variant. HIP reports a gfx name's major and minor version as the compute capability: gfx1030 to gfx1036 are
/// 10.3, gfx1100 to gfx1103 are 11.0 and gfx1150 to gfx1153 11.5, gfx1200 and gfx1201 12.0.
pub const AMD_VARIANTS: [AmdVariantSpec; 5] = [
    AmdVariantSpec {
        name: "gfx10_3",
        target: "gfx10-3-generic",
        sources: "gfx10_3",
        capability: (10, 3),
        specific: true,
        forced_only: false,
    },
    AmdVariantSpec {
        name: "gfx11",
        target: "gfx11-generic",
        sources: "gfx11",
        capability: (11, 0),
        specific: false,
        forced_only: false,
    },
    AmdVariantSpec {
        name: "gfx12",
        target: "gfx12-generic",
        sources: "gfx12",
        capability: (12, 0),
        specific: false,
        forced_only: false,
    },
    AmdVariantSpec {
        name: "gfx11_fma",
        target: "gfx11-generic",
        sources: "gfx10_3",
        capability: (11, 0),
        specific: false,
        forced_only: true,
    },
    AmdVariantSpec {
        name: "gfx12_fma",
        target: "gfx12-generic",
        sources: "gfx10_3",
        capability: (12, 0),
        specific: false,
        forced_only: true,
    },
];

/// The units of `kernels/nvidia/common/` that AMD does not build: the NVFP4 expert kernels. AMD cards run the int4 pack,
/// whose expert kernels are AMD's own (the owner's decision of 2026-12-16, "a pack per platform, with no emulation").
pub const NVFP4_ONLY: [&str; 5] = [
    "moe",
    "moe_wide",
    "expert_e2m1",
    "expert_fp4",
    "expert_tiled",
];

/// The `ROCm` installation: `GRAVEL_ROCM_PATH`, then `ROCM_PATH`, then `/opt/rocm`, if its clang is there.
fn rocm() -> Option<PathBuf> {
    println!("cargo:rerun-if-env-changed={ROCM_VARIABLE}");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    [env::var_os(ROCM_VARIABLE), env::var_os("ROCM_PATH")]
        .into_iter()
        .flatten()
        .map(PathBuf::from)
        .chain(std::iter::once(PathBuf::from("/opt/rocm")))
        .find(|root| clang(root).is_file())
}

/// `ROCm`'s clang.
fn clang(root: &Path) -> PathBuf {
    root.join("lib").join("llvm").join("bin").join("clang")
}

/// The AMD variants to build: those `GRAVEL_AMD_ARCHS` names, or all of them when it is unset and `ROCm` is found, or none
/// when it is unset and `ROCm` is missing, with a warning that names the variables.
fn chosen(root: Option<&Path>) -> Result<Vec<&'static AmdVariantSpec>, String> {
    println!("cargo:rerun-if-env-changed={ARCHS_VARIABLE}");
    let names: Vec<&str> = AMD_VARIANTS.iter().map(|variant| variant.name).collect();
    let Ok(list) = env::var(ARCHS_VARIABLE) else {
        if root.is_none() {
            println!(
                "cargo:warning=ROCm not found ({ROCM_VARIABLE}, ROCM_PATH, /opt/rocm): building without the AMD variants; \
                 set {ROCM_VARIABLE} to build them, or {ARCHS_VARIABLE}=none to silence this"
            );
            return Ok(Vec::new());
        }

        return Ok(AMD_VARIANTS.iter().collect());
    };

    if list.trim() == "none" {
        return Ok(Vec::new());
    }

    let wanted: Vec<&str> = list
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .collect();
    if let Some(unknown) = wanted.iter().find(|name| !names.contains(name)) {
        return Err(format!(
            "{ARCHS_VARIABLE} names {unknown}, and the AMD variants are {}",
            names.join(", ")
        ));
    }

    if root.is_none() {
        return Err(format!(
            "{ARCHS_VARIABLE} asks for {} but ROCm is not found: set {ROCM_VARIABLE} to its directory",
            wanted.join(", ")
        ));
    }

    Ok(AMD_VARIANTS
        .iter()
        .filter(|variant| wanted.contains(&variant.name))
        .collect())
}

/// Lists the `.cu` files of a directory by unit name, as the NVIDIA half of the build script does.
pub type UnitLister = dyn Fn(&Path) -> Result<BTreeMap<String, PathBuf>, String>;

/// One clang run: a unit of one AMD variant.
struct Job {
    /// The variant.
    variant: &'static AmdVariantSpec,
    /// The source file.
    source: PathBuf,
    /// The code object to write.
    output: PathBuf,
}

/// The directories and tools every job shares.
struct Toolchain {
    /// The `ROCm` installation.
    root: PathBuf,
    /// `kernels/`.
    kernels: PathBuf,
    /// The directory of the generated header.
    include: PathBuf,
    /// A directory searched first for `lld`, if set.
    linker: Option<PathBuf>,
}

/// Compiles one unit to a linked code object.
fn compile((tools, job): (&Toolchain, &Job)) -> Result<(), String> {
    let amd = tools.kernels.join("amd");
    let mut command = Command::new(clang(&tools.root));
    command
        .args([
            "-x",
            "hip",
            "--offload-device-only",
            "--no-gpu-bundle-output",
        ])
        .arg(format!("--offload-arch={}", job.variant.target))
        .arg(format!("--rocm-path={}", tools.root.display()))
        .args([
            "-O3",
            "-std=c++17",
            "-DGRAVEL_AMD=1",
            "-DHIP_DISABLE_WARP_SYNC_BUILTINS",
        ])
        .arg("-include")
        .arg(amd.join("common").join("hip_compat.h"))
        .arg(format!("-I{}", tools.include.display()))
        .arg(format!("-I{}", amd.join(job.variant.sources).display()))
        .arg(format!("-I{}", amd.join("common").display()))
        .arg(format!(
            "-I{}",
            tools.kernels.join("nvidia").join("common").display()
        ));
    if let Some(linker) = &tools.linker {
        command.arg(format!("-B{}", linker.display()));
    }

    let result = command
        .arg("-o")
        .arg(&job.output)
        .arg(&job.source)
        .output()
        .map_err(|error| format!("cannot run {}: {error}", clang(&tools.root).display()))?;
    if result.status.success() {
        return Ok(());
    }

    Err(format!(
        "clang failed on {} for {}:\n{}\n{}",
        job.source.display(),
        job.variant.name,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    ))
}

/// The units of one AMD variant: `nvidia/common/` without the NVFP4-only units, and `amd/common/`, which may add units or
/// replace one of the same name.
fn variant_units(
    (kernels, units): (&Path, &UnitLister),
) -> Result<BTreeMap<String, PathBuf>, String> {
    let mut all = units(&kernels.join("nvidia").join("common"))?;
    all.retain(|unit, _| !NVFP4_ONLY.contains(&unit.as_str()));
    all.extend(units(&kernels.join("amd").join("common"))?);
    Ok(all)
}

/// Runs every job on as many threads as cargo allows.
fn run_jobs((tools, jobs): (&Toolchain, Vec<Job>)) -> Result<(), String> {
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
                        compile((tools, &job))?;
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

/// What the AMD half of the build made: per variant, its units and their code objects.
pub type Built = Vec<(&'static AmdVariantSpec, BTreeMap<String, PathBuf>)>;

/// Compiles every unit of every chosen AMD variant into `OUT_DIR/amd/<variant>/<unit>.hsaco`.
pub fn build((kernels, out_dir, units): (&Path, &Path, &UnitLister)) -> Result<Built, String> {
    println!("cargo:rerun-if-env-changed={LINKER_VARIABLE}");
    println!("cargo:rerun-if-changed={}", kernels.join("amd").display());
    let root = rocm();
    let variants = chosen(root.as_deref())?;
    let Some(root) = root.filter(|_| !variants.is_empty()) else {
        return Ok(Vec::new());
    };

    let tools = Toolchain {
        root,
        kernels: kernels.to_path_buf(),
        include: out_dir.to_path_buf(),
        linker: env::var_os(LINKER_VARIABLE).map(PathBuf::from),
    };
    let mut built = Vec::new();
    let mut jobs = Vec::new();
    for variant in variants {
        let found = variant_units((kernels, units))?;
        let directory = out_dir.join("amd").join(variant.name);
        std::fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
        let mut outputs = BTreeMap::new();
        for (unit, source) in found {
            let output = directory.join(format!("{unit}.hsaco"));
            jobs.push(Job {
                variant,
                source,
                output: output.clone(),
            });
            outputs.insert(unit, output);
        }

        built.push((variant, outputs));
    }

    run_jobs((&tools, jobs))?;
    Ok(built)
}
