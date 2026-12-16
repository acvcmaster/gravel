# AGENTS.md

Guidance for coding agents working on **Gravel** (binary `gravel`, crates `gravel-*`, variable prefix `GRAVEL_`), a
highly specialized inference engine in Rust. It runs one model shape, **Qwen4-35B-A3B**, in one quantization recipe per
platform: that of `RadixArk/Qwen4-35B-A3B-NVFP4` on NVIDIA cards and in the CPU mode on x86-64, and the formats each other
platform runs natively on Apple Silicon and AMD (below; the owner, 2026-12-16). It runs on **every NVIDIA GPU architecture
from compute capability 6.0 (Pascal) on** (the owner, 2026-12-15; tested on Blackwell sm_120, the others compiled only), on **Apple
Silicon Macs through MLX** and on **AMD GPUs from RDNA 2 on through HIP** (the owner, 2026-12-16; both in progress, neither
run here). This file covers what is not
obvious from reading the code. The roadmap is in `docs/plan.md`; the model and reference notes are in `docs/spec/`.

## Non-negotiable rules

- **One model shape, one quantization per platform, on the platforms below.** No other model shape and no other quantization of the
  routed experts than its platform's one (NVFP4 on NVIDIA and x86-64, MLX 4-bit on Apple Silicon, int4 on AMD). Dimensions
  are compile-time constants (`gravel_model::geometry`). Do not add generic paths, dispatch or
  configuration for other shapes. The only exception is `gravel_model::reference`, a verification tool that also runs
  small random models from tests.
- **GPU architectures** (the owner, 2026-12-15): every NVIDIA architecture from compute capability 6.0 (Pascal) on,
  through one kernel variant per architecture (`docs/spec/gpu-archs.md`). From 8.0 the matrix products use the BF16 tensor
  core and every variant gives the bits of sm_120; below 8.0 (Pascal, Volta, Turing) they are FP32 fused multiply-adds whose
  bits differ, judged by KL and top-1 against the native kernels with the forced-only variant `sm_120_fp32` on the cards
  here. These older cards run the NVFP4 pack with the software E2M1/E4M3 decode the FP4 rule allows (the owner, 2026-12-16):
  the "pack per platform" rule concerns Apple Silicon and AMD only. Kepler and Maxwell are refused. A card without a variant is refused at
  startup with its compute capability and the list. Apple Silicon and AMD (below) are the only other vendors; no other is built.
  Only sm_120 cards are here: say plainly which architectures a change was compiled for and which it ran on.
- **No FP4 arithmetic without FP4 tensor cores** (the owner, 2026-12-15). The W4A4 paths (`--prompt-fp4`) need the
  block-scaled FP4 `mma` of compute capability 12.0; elsewhere they are refused at startup with the compute capability and
  the variants that have it, never switched off silently, and there is no W4A4 fallback. Other NVIDIA architectures replace
  only the E2M1 and E4M3 decode instructions with software that gives the same bits. Apple GPUs have no FP4 tensor cores either,
  so `--prompt-fp4` is refused on a Mac in the same way, and so do AMD's RDNA cards.
- **A pack per platform, with no emulation** (the owner, 2026-12-16). Apple Silicon and AMD do not run NVFP4: each has its own
  pack, whose experts are in a format that platform's hardware and libraries run natively, so nothing there decodes E2M1 in
  software. The Mac pack holds MLX's affine 4-bit (group 64, scale and bias), run by MLX's own quantized products; the AMD pack
  holds int4 with group scales (AWQ/GPTQ style), turned into FP16/BF16 for WMMA on gfx11/12 and plain FP16 arithmetic on gfx10.3.
  Both are converted from **community checkpoints** of the same model (an MLX 4-bit and an AWQ/GPTQ int4 repository), never
  re-encoded from NVFP4, which would round the weights twice. The converter's manifest for each format decides what it
  accepts, as for fine-tunes. A pack records its expert format, and the engine refuses a pack whose format its platform does not
  run, naming the right one. On a Mac the CPU mode reads the Mac pack. Each pack is checked by KL divergence and top-1 agreement
  against the NVFP4 engine's logits on the same prompts before it is published; the limits are **top-1 agreement at least 85%
  and mean KL at most 0.15** (the owner, 2026-12-16, provisional until real figures exist).
- **AMD GPUs through HIP/ROCm** (the owner, 2026-12-16; `docs/spec/amd.md`, in progress). RDNA 2 and later (gfx10.3 without
  matrix cores, gfx11 and gfx12 with WMMA), one code-object variant per architecture, Linux first; a card without a variant is
  refused at startup with its gfx name and the list. Instinct (CDNA) is not built. `libamdhip64` is loaded at run time behind a
  safe API in `gravel-sys`, as the CUDA driver is. Kernels are shared with `kernels/nvidia/common/` where HIP allows. Results are
  validated by KL divergence and top-1 agreement against the reference, not by the `answer_bits` hashes. No AMD card is here or on
  GitHub's runners (`amd.yml` only compiles): say plainly that a change never ran on one. Linux without ROCm still builds.
- **Apple Silicon through MLX** (the owner, 2026-12-16; `docs/spec/macos.md`, in progress). macOS on M1 and later (arm64) runs
  the same model shape from the Mac pack (below) on the Mac's GPU through MLX; MLX's C API (`mlx-c`) sits behind a safe API in
  `gravel-sys`, so there is no third `unsafe` crate. An Intel Mac is refused at startup with the reason. The GPU and the
  experts share one unified memory, and the memory plan counts it once. Its arithmetic need not give the NVIDIA cards' bits:
  it is validated by KL divergence and top-1 agreement against the reference, not by the `answer_bits` hashes. It is built and
  tested on GitHub's macOS runner (`macos.yml`, started by hand only) and on the owner's M4 (16 GB) over SSH, whose setup is in
  the session notes; say plainly where a change ran, and do not build for macOS on Linux (Apple's SDK licence allows it only on
  Apple hardware). macOS 14.4 or later; MLX is pinned (`docs/spec/macos.md`). Rosetta is refused like an Intel Mac.
- **A CPU-only mode exists by the owner's decision of 2026-12-14** (`--gpu none`, `gravel_core::cpu`, `docs/spec/cpu-mode.md`).
  It runs the same single model shape from the same pack, on an x86-64 CPU with AVX2, FMA and F16C, or on an arm64 CPU with
  NEON (the owner, 2026-12-16, in progress: Apple Silicon first), behind the same backend. It
  is not a door to generic model support, and it is never chosen silently: without a usable card
  the engine refuses to start and names it.
- **Native Windows is supported** (the owner, 2026-12-15): Windows 10 and 11 on x86-64, built with MSVC, the same model shape, pack
  and kernel variants as on Linux. It is a platform layer, not a door to other targets: everything that differs by operating system
  lives in `gravel-sys/src/platform/{linux,windows}` and `gravel-cpu/src/platform`, behind one safe API (`gravel_sys::file`,
  `signals`, `stdout`, `host_memory`); other crates use that instead of `std::os::unix` or `libc` and have no `cfg(windows)` of
  their own. No third `unsafe` crate; `windows-sys` is the only Windows dependency. Each release tag also builds
  `gravel-v<version>-x86_64-pc-windows-msvc.zip` (job `windows` in `release.yml`); `windows.yml` runs only by hand. Only Linux runs
  here: say plainly what a change was checked with (MSVC `check`/clippy, the GNU target under Wine) and that it never ran on real
  Windows or with a card on Windows (`docs/spec/windows.md`).
- **Fine-tunes of the same shape are allowed** (the owner, 2026-12-14), such as `TheUnderscore/Swift-Qwen4-35B-A3B-NVFP4`: a
  checkpoint whose tensors match the converter's manifest in name, dtype and shape, with NVFP4 routed experts in the same recipe.
  The converter's manifest decides, not the checkpoint's name. A fine-tune needs no code path of its own; its pack records its name
  (`convert --model-id`, `--owned-by`), and it is checked against the CPU reference on its own weights before it is published.
- **The n-gram table is on SSD by default**, in every mode, and then a rotational disk is refused at startup. `--ngram-table ram`
  holds all of it in RAM instead, about 20.5 GB, and is refused if that does not fit. It is then read only once, from any disk.
- **Experts that do not fit in RAM are read from the SSD** (the owner, 2026-12-15). `--expert-ram auto`, the default, keeps every
  expert pinned in RAM when they fit and otherwise as many as fit, the rest read from the pack while the model runs; a rotational
  disk is then refused. `--expert-ram all` refuses to start unless every expert fits (`docs/spec/ssd-experts.md`).
- **Licence: MIT.** The notice reads `Copyright (c) 2026 The Gravel Engine contributors`. No personal names in copyright
  notices.
- **Third-party material only under a permissive licence (MIT, Apache-2.0 or equivalent)**, with the copyright notice in
  the copied file and the licence text in `notices/`. Basalt is a source of ideas, not of code: several of its kernels
  derive from Apache-2.0 projects, so anything adapted needs its notice.
- **Never commit secrets.** Never print a token: replace it with `<redacted>` in any output you show.
- **Do not push, publish or deploy without an explicit request.** Commit only when asked or when the task says so.
- **Performance claims need evidence.** Report a speed only from A-B-B-A runs with the commit, power limit, clocks,
  context size, prompts and run-to-run spread. Sanity-check every number and flag odd ones with the suspected cause. Never
  claim a target is met without such a run.
- **Do not copy tuning constants from Basalt on faith.** Measure them here.
- **Speed-critical threads run on P-cores only, and never on physical core 0** (on macOS, which cannot pin threads, see the end
  of this rule). The OS puts its own work on core 0, and the
  E-cores are slower. That covers the window thread, the expert pool and the swap thread. The choice is made in one place,
  `gravel_cpu::topology`, from the detected topology and not from fixed CPU numbers. **On macOS there is no pinning** (the
  owner, 2026-12-16): macOS cannot bind a thread to a core, so speed-critical threads ask for the QoS class `USER_INTERACTIVE`,
  their count leaves one P-core to the system, and an explicit `--cpus` list is refused there with the reason.
- **Never silently adjust what the user configured.** A setting that cannot be honoured, such as a `--peer-alloc` share
  that does not fit its card, is refused at startup with the numbers.

## Language

Everything is in English: documentation, comments, identifiers, logs, errors, `--help` text and commit messages.
Talk to the owner in English.

## Conventions

- Rust edition 2024, toolchain pinned in `rust-toolchain.toml`, clippy `pedantic` plus `unwrap_used`, `expect_used`,
  `print_stdout`, `missing_docs_in_private_items` and others (see `Cargo.toml` and `clippy.toml`).
- **`unsafe` is forbidden except in `gravel-sys` and `gravel-cpu`.** Every other crate starts with
  `#![forbid(unsafe_code)]`. In the two exempt crates, every `unsafe` block has a `// SAFETY:` comment and the unsafety
  stays behind safe APIs. Do not add a third exempt crate.
- **`too-many-arguments-threshold = 2`, and `self` counts.** Every function and method takes at most two parameters.
  Group the rest in tuples (`fn f(db: &Db, (a, b, c): (A, B, C))`) or parameter structs. Follow the pattern rather than
  adding `#[allow]`. Declarations of foreign functions are exempt, because their signatures are not ours, and so are the Rust wrappers
  that `gravel-sys` generates for them with the same parameters (`dynamic_api!`), with an `#[allow]` that says so.
- Doc comment (`///`) on every item, including private ones. Names with internal capitals (`OpenAI`, `PyTorch`) go in
  backticks or `doc_markdown` complains.
- No `else if` (use `match`), early returns, iterator adapters over manual loops, blank line after closing a block.
  **Hot-path exception:** a manual loop is fine in a kernel or per-token path when a benchmark shows it matters.
- `anyhow` only in the command layer (the `gravel` binary crate). Everything else returns its crate's `thiserror` error.
- Output to stdout through `writeln!(std::io::stdout().lock(), ...)`; logs to stderr through `tracing`.
- Unit tests at the end of each file, one `mod` per function tested, names that say what they verify. Integration tests in
  `tests/` start with `#![allow(clippy::unwrap_used, reason = ...)]`.
- **Tests never use the network.** Tests that need a GPU or the real checkpoint are `#[ignore]`d with a reason and run
  explicitly.
- Commits use Conventional Commits, in English, **title line only, no body and no `Co-Authored-By` trailer**. Small and
  frequent.
- **The version is in one place,** `[workspace.package]` of `Cargo.toml`, and a release has the tag `v<version>`. They are always the same: change the
  version only with `tools/release/version.sh set X.Y.Z`, and GitHub refuses a tag that differs (`.github/workflows/release.yml`). The kernels of a release are
  compiled with the CUDA versions pinned there (13.x, and 12.9 for sm_60 and sm_70), which have to be the ones that the GPU
  tests ran with. Making a release is the owner's decision.
- Dependencies are few and permissively licensed. Declare them in `[workspace.dependencies]`. Do not add an async runtime.

### Kernels (`kernels/nvidia/`)

CUDA C++ is outside Clippy, so these rules are enforced by review:

- Each kernel takes **one parameter struct**, defined as `#[repr(C)]` in Rust. The C++ header is generated from Rust, and a
  test catches any drift. Never hand-edit the generated header.
- **Layout:** `kernels/nvidia/common/` holds every unit and the shared headers; `kernels/nvidia/<arch>/arch.cuh` (`sm_60`, `sm_80`,
  `sm_89`, `sm_90`, `sm_100`, `sm_120`) picks native or emulated forms of the few primitives that differ by architecture.
  An arch directory may add units of its own. Write new kernels in `common/` against those primitives; an instruction
  newer than sm_80 goes behind a primitive with an emulated form that gives the same bits, checked by
  `emulation_check.cu`. The `sm_60` sources (variants `sm_60`, `sm_70`, `sm_75`, `sm_120_fp32`) are the portable FP32 path
  below sm_80; they use no instruction newer than sm_60.
- Built by `crates/gravel-kernels/build.rs` with nvcc, one cubin per variant and unit (the variant table is there), embedded
  in the binary and loaded through the CUDA driver API for the variant the card's compute capability picks.
  `GRAVEL_CUDA_ARCHS` limits a local build to some variants. CUDA 13 compiles nothing below sm_75, so `sm_60` and `sm_70`
  need CUDA 12.9's nvcc (`GRAVEL_NVCC_LEGACY`, or a standard CUDA 12 location). **A default local build leaves them out with
  a warning when no CUDA 12 nvcc is found** (the owner, 2026-12-16); naming them in `GRAVEL_CUDA_ARCHS` without that nvcc is
  an error, and CI and releases always build them. Their cubins need a driver for CUDA 12.8 or later, the others CUDA 13.
- The `sm_120a` cubins of the engine's kernels must not change by accident: `answer_bits` gives the same hashes.
- Each kernel has a parity test against the CPU reference on the local cards, run natively and with
  `GRAVEL_KERNELS=sm_120`, which runs the portable `sm_80` sources on them. Never assume a minimum number of blocks or
  SMs: the 5060 Ti has only 36, and other architectures differ again. Tuning measured here is unmeasured elsewhere. The
  portable path below sm_80 runs on the cards here with `GRAVEL_KERNELS=sm_120_fp32`: the parity tests, and
  `cpu_accuracy gpu-replay --frozen` against a native `gpu-record --frozen` for KL and top-1.

### The `.gravel` pack

The expert codes and scales are preserved byte for byte from the checkpoint the pack was converted from, whatever its format
(NVFP4, MLX 4-bit or int4). Any format change bumps the pack version and is recorded in `docs/pack-format.md`.

## How to verify before saying you are done

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

GPU and checkpoint tests, when your change touches them:

```sh
cargo test --release -- --ignored
```

The checkpoints live in `models/`, and generated test data and Python environments in `tools/golden/.venv`; all are
gitignored.

## Pitfalls

- **Moving the repository breaks fixture tests.** `env!("CARGO_MANIFEST_DIR")` is baked into cached test binaries. After
  moving or renaming the folder, run `cargo clean` for the affected crates.
- zsh mangles `echo ===foo` (it expands `=`), fails on an unmatched glob and does not word-split `$VAR` (use `${=VAR}` or
  arrays). Use quotes or explicit names.
- A mechanical rename can break Rust identifiers. Compile the tests after any `replace`.
- Keep packs on an NVMe drive, never on a rotational disk, also because experts may be read from it while the model runs.
- The memory of both cards is overclocked on purpose, to about 34 Gbps (`nvidia-smi` shows about 17,000 MHz). Record the memory
  clock under load with every benchmark, and compare only runs at the same clock. If a result is wrong once and can't be
  reproduced, repeat it at stock memory clocks before looking for a kernel bug; changing clocks is the owner's to do.
- `nvidia-smi` reports PCIe generation at idle (Gen 1). Read link speed under load before drawing conclusions.
