# Gravel on macOS (Apple Silicon)

Milestone `m1/macos` (owner, 2026-12-16): a macOS version of Gravel, **Apple Silicon (arm64, M1 and later) only**. The model
runs on the Mac's GPU through **MLX** (Metal), and the CPU mode (`--gpu none`) runs on arm64 with NEON. The model shape and
the quantization stay the same: one model, NVFP4 routed experts whose codes and scales come byte for byte from the pack.

This note is the design, written before the large code. **Nothing here has run on a Mac.** No Mac exists here, and Apple's
SDK licence rules out building for macOS on Linux, so every macOS line is checked by GitHub's macOS runner
(`.github/workflows/macos.yml`, started by hand) or not at all. The status of each part is at the end.

## 1. Does MLX express NVFP4 as the pack stores it? Yes.

Pinned versions: **mlx-c v0.8.0** (MIT, `Copyright (c) 2023 ml-explore`), which pins **MLX v0.32.4** (MIT, `Copyright © 2023
Apple Inc.`) in its CMake file. Read from the sources at those tags on 2026-12-16 (`mlx/ops.cpp`, `mlx/backend/metal/quantized.cpp`,
`mlx/backend/metal/kernels/fp_quantized.h`, `mlx/c/ops.h`):

- `quantized_matmul` and `gather_qmm` take `mode = "nvfp4"`: group size 16, 4 bits, **E2M1 codes packed eight to a
  `uint32`, the low nibble first**, and **one E4M3 scale byte per 16 values** (`uint8` array, decoded through
  `fp8_e4m3`). The Metal kernels dequantize `code * scale` and accumulate in `f32`.
- The pack's expert blob (`docs/pack-format.md`) is exactly that: gate codes `U8 [512, 1024]` are `uint32 [512, 256]` read
  little-endian, element 0 in the low nibble of byte 0, which is also the checkpoint's order (`text-decoder.md`: "low nibble
  first"). Gate scales `F8_E4M3 [512, 128]` are MLX's `uint8 [512, 128]` scales for K = 2048. Down: codes `[2048, 256]` =
  `uint32 [2048, 64]`, scales `[2048, 32]` for K = 512. **No conversion of bytes.**
- `gather_qmm(x, w, scales, lhs_indices, rhs_indices, transpose = true, mode = "nvfp4")` with `w` of shape
  `[slots, N, K/8]` is the MoE product: `rhs_indices` names each token's expert (slot). It runs on Metal. It is in mlx-c
  v0.8.0 (`mlx_gather_qmm`).
- **`weight_scale_2` (the per-tensor F32 scale) is applied after the product, not through MLX's `global_scale`.** MLX's
  `global_scale` (NVFP4 "3-tier") is the *encoding* amax: the kernel multiplies each block scale by
  `global_scale / (448 * 6)`, so passing the checkpoint's `weight_scale_2` would need `weight_scale_2 * 2688` and two
  roundings that the reference does not have. Instead the product runs with `x` in `f32` (BF16 inputs are exact in `f32`),
  its `f32` output is multiplied by `weight_scale_2` of the slot (gathered with the same indices), and then rounded to BF16,
  which is the reference's order: sum, global factor, BF16 rounding (`text-decoder.md`, `cpu-mode.md`). MLX's
  global-scale paths had bugs on Metal in 2026 (issues 3550, 3557, 3911, all closed by v0.32); this design does not use them.
- `e2m1 * e4m3` has at most 2 + 4 significant bits, so the dequantized weight is exact in BF16, `f16` or `f32` (the smallest
  E4M3 subnormal is 2^-9; the product stays far inside every format's range). The only difference from the reference is
  then the order of the `f32` additions.
- `input_scale` (activation scale of W4A4) is not used: Macs run W4A16 only. `--prompt-fp4` is refused on macOS as on
  every card without the FP4 tensor core (`AGENTS.md`).

So: **no load-time conversion of the expert bytes and no custom NVFP4 kernel are needed.** What is needed is a different
*arrangement* in memory: `gather_qmm` wants each of the six parts as one array over all slots of a layer
(`[slots, 512, 256]` gate codes, ...), while the pack keeps the six parts of one expert together in one blob. The loader
copies each part of each blob into its slot of the layer's arrays: the same bytes, regrouped, in memory only; the pack is
unchanged. A check runs at load in debug builds and in a test: the bytes of a slot equal the pack's bytes.

If a later MLX stops accepting this layout, the fallback is a Metal kernel of our own through `mlx_fast_metal_kernel`
(MLX's custom-kernel API, in mlx-c), reading the pack's blob as it is. Not needed now.

## 2. How each part of the model maps

The forward pass is the reference's (`text-decoder.md`) with the CPU mode's choices of where to round (`cpu-mode.md`). On
Metal the sums are `f32` in MLX's orders, so **bit equality with Linux is not expected**; validation is by KL divergence and
top-1 agreement (section 7).

| Part | On MLX | Notes |
|---|---|---|
| Embedding, 4 hyper-connection streams, mixer | `take`, `matmul`, element-wise ops in `f32`, BF16 roundings where the reference rounds | Small |
| Dense layers (BF16) | `matmul` with BF16 weights from the pack's tensors, `f32` accumulation, BF16 output | Zero-copy is not attempted: weights are copied once into MLX arrays (5.7 GB) |
| `--dense int8` | **Refused at first.** MLX's affine int8 needs groups of 32 to 128 columns; one scale per row (the cards' format) is not an MLX mode. A row-scaled kernel through `mlx_fast_metal_kernel` later | Refused with the reason, never replaced by MLX's grouped int8 |
| GDN (30 layers): projections, short convolution, delta rule, gated norm | Projections and convolution with MLX ops; **the delta rule as a Metal kernel of our own** (`kernels/apple/gdn_delta.metal`, through `mlx_fast_metal_kernel`), one threadgroup per head, state `[128, 128]` in `f32` | MLX 0.32 has no built-in delta rule (mlx-lm writes its own Metal kernel too) |
| QSA attention (10 layers) and its indexer | Indexer scores and group choice with MLX ops (`matmul`, `argpartition` with an explicit lowest-index tie rule), attention over the chosen cells with `fast::scaled_dot_product_attention` on gathered keys, or a kernel of our own if the gather costs too much | KV cells in MLX arrays, cut back for prefix reuse as in `cpu/state.rs` |
| PLE / n-gram block (layer 1) | Rows read from the table (SSD or RAM) by the existing `NgramStore` on the CPU, uploaded as one small array per chunk | The table never enters the GPU's working set |
| Router | Softmax and top-8 with MLX ops; ties broken to the lowest index as the reference does | Checked against `cpu::model`'s router in a test |
| Routed experts | `gather_qmm` nvfp4 over the layer's slot arrays, `f32` in and out, × `weight_scale_2`, BF16; `silu(gate) * up` with the four BF16 roundings of `tiled::hidden_bf16`; down the same way; weighted sum in `f32` in the order of the experts | Section 1 |
| Shared expert and its switch | BF16 `matmul` | |
| Head and sampling | BF16 `matmul` to 248,320 logits; the best 64 and sampling on the CPU from the logits, the code of `cpu/sample.rs` | Same random numbers per seed as every other mode |
| Drafter (`DFlash`, MTP) | **Refused at first**, as in the CPU mode | Later, once the base model is validated |
| Vision | **Refused at first**, as in the CPU mode | |
| Several slots | One at first; batching is MLX's leading dimension later | |

The whole layer is one MLX graph, evaluated once per chunk or token (`mlx_eval`); MLX fuses element-wise work with
`compile`. Prompts run in chunks of `--prompt-chunk-tokens`, as in the CPU mode.

### Backend interface

The MLX engine is a new `Runner` beside `CpuRunner` (`gravel-core/src/cpu/runner.rs`), in a new module
`gravel-core/src/apple/` that exists only on macOS. It reuses `cpu/state.rs` for the sequence and snapshots, `cpu/sample.rs`,
`cpu/plan.rs`'s accounting and the n-gram store, so `serve`, `chat`, `complete`, `bench` and `doctor` work unchanged. The
setting is `--gpu 0` on macOS (the Mac's only GPU) and `--gpu none` for the CPU mode. Peer mode and the card options
(`--peer-alloc`, `--gpu-experts`, `--prompt-path`, `--swap-*`, ...) are refused on macOS with the reason, as the CPU mode
refuses them.

## 3. The expert cache in unified memory

On a Mac the GPU and the CPU share one RAM. There is **no VRAM tier and no RAM tier: one pool**, and the memory plan
must not count an expert twice.

- **All experts resident** (`--expert-ram all`, and `auto` when they fit): per layer, six MLX arrays of 256 slots each, filled
  once from the pack; `rhs_indices` are the experts' ids. No synchronisation per layer. 18.1 GB.
- **Fewer slots than experts** (`--expert-ram auto` when they do not fit, or a size in GiB): the slot arrays hold `S < 256`
  experts per layer and a slot table maps experts to slots, the same `Heat` policy as the RAM cache (`ssd-experts.md`). The
  router's choices are needed on the CPU before the layer's experts run, so a layer with misses ends its graph after the
  router, reads the choices back (one `mlx_eval` and a few hundred bytes), reads the missing experts from the SSD into their
  slots, and continues. This costs one synchronisation per layer, which is why it is phase 2 and why the all-resident case
  never pays it. A slot is written only when no evaluated graph still reads it (`mlx_synchronize` before the write).
- Writes into a slot go through the array's data pointer (unified memory) after `mlx_synchronize`, from a buffer read with
  the macOS reader pool (section 5). That is a write MLX does not see: safe only because nothing in flight reads the slot.
  The safe wrapper in `gravel-sys` enforces it by taking `&mut` of the slot arrays and synchronizing first.

### The memory plan

One budget, from `hw.memsize` and the available memory of `host_statistics64` (free, inactive, purgeable and speculative
pages), minus `--ram-free-mib`:

`dense weights + expert slots + KV cells and indexer keys + recurrent state and snapshots + MLX working memory of a chunk
+ the n-gram table if --ngram-table ram`.

Two limits apply, and the plan is refused with the numbers if either fails, never shrunk silently:

1. The sum must fit the available memory (as `CpuPlan` does).
2. The GPU's share (everything but the n-gram table and the CPU's buffers) must fit Metal's
   `recommendedMaxWorkingSetSize` (read through `mlx_metal_device_info`, typically about 65 to 75% of RAM). MLX can keep
   more resident with a wired limit (`iogpu.wired_limit_mb`, a system setting that needs root): Gravel never changes it; the
   refusal says which setting would make it fit, and the owner of the Mac decides.

With the defaults (BF16, context 32,768, 4 snapshots, table on the SSD) that is the CPU mode's 25.0 GB plus MLX's working
memory: a 32 GB Mac does not fit all experts (phase 2 runs it with slots), 48 GB and above do. Calculated, not measured.

## 4. Building and linking mlx-c

- **Pinned sources, built once per checkout, no network in the Rust build.** `tools/macos/build-mlx.sh` downloads the
  tarballs of mlx-c v0.8.0 and MLX v0.32.4 and MLX's own CMake downloads (`metal-cpp` 26, `nlohmann/json`, `fmt`; listed
  with their URLs in the script), checks every sha256 written in the script, and builds with CMake into
  `target/mlx/<sha>/` (static `libmlxc.a` and `libmlx.a`). It passes `FETCHCONTENT_SOURCE_DIR_*` so that CMake uses the
  checked downloads instead of fetching, `MLX_METAL_JIT=ON` so that the binary embeds the Metal sources and needs no
  `mlx.metallib` beside it (kernels compile at first use and are cached by Metal), `MLX_BUILD_GGUF=OFF`,
  `MLX_BUILD_SAFETENSORS=OFF`, `BUILD_SHARED_LIBS=OFF`.
- `gravel-sys/build.rs` (new, macOS only) links that prefix (`GRAVEL_MLX_PREFIX`, or the script's default path) and the
  frameworks `Metal`, `Foundation`, `QuartzCore`, `Accelerate` and `libc++`. Without it the macOS build stops with the
  command to run. On Linux and Windows the build script does nothing, so their builds are byte for byte as before.
- A system install (Homebrew's `mlx-c`) is accepted through `GRAVEL_MLX_PREFIX` for development, but the release and CI
  use the pinned build: Homebrew moves its versions.
- The bindings are written by hand for the few dozen functions used (`extern "C"` in `gravel-sys/src/platform/macos/mlx/`,
  no `bindgen`), behind a safe API `gravel_sys::mlx` (`Array`, `Stream`, `Device`, the ops above, `eval`, `synchronize`,
  `device_info`, `fast_metal_kernel`). Every handle is freed in `Drop`; errors from mlx-c's error handler become a
  `thiserror` error. **`unsafe` stays in `gravel-sys`**; no third unsafe crate.
- Licences: MLX and mlx-c are MIT (checked at the pinned tags), `metal-cpp` Apache-2.0, `nlohmann/json` and `fmt` MIT. Their
  texts go into `notices/` with the first commit that links them.

## 5. The macOS platform layer

As `windows.md`: everything that differs lives in `gravel-sys/src/platform/macos/` and `gravel-cpu/src/platform/macos.rs`,
with the same items and signatures as the Linux and Windows sides. The macOS side shares the Unix parts with Linux where
the calls are the same (positional I/O, `dlopen`, `signal-hook`, `poll`, `mmap`, `/dev/urandom`).

| Linux | macOS | Differences |
|---|---|---|
| `io_uring` with `O_DIRECT` (`PageReader` ring) | A pool of reader threads doing `pread` on a descriptor with `F_NOCACHE` (and `F_RDAHEAD` off), completions through a queue, the same `Ring` interface as the Windows port | No asynchronous file I/O on macOS that reaches NVMe queue depths (POSIX AIO is emulated with threads). 8 readers by default, a constant to measure on a Mac |
| `O_DIRECT` + `pread` (`UnbufferedFile`) | `F_NOCACHE` + `pread` | `F_NOCACHE` needs no alignment; the 4 KiB alignment is kept so the code is shared |
| Rotational disk from sysfs | `statfs` gives the device of the path; `diskutil info -plist <device>` says `SolidState` (APFS volumes resolve to their physical store) | Same rule: rotational refuses (`Rotational`); a device that does not answer (network volume, disk image, RAM disk) refuses as `UnknownDevice`. The plist parsing is plain Rust, tested on Linux |
| `MemAvailable` | `host_statistics64(HOST_VM_INFO64)`: free + inactive + purgeable + speculative pages, times the page size (16 KiB) | macOS compresses memory before it swaps; compressed pages are not counted as available |
| `RLIMIT_MEMLOCK` | `RLIMIT_MEMLOCK` exists; nothing is pinned on macOS (no CUDA) | `gravel doctor` skips the check |
| `mmap` + `MADV_HUGEPAGE` | `mmap` without huge pages (arm64 macOS has no superpages for user memory) | |
| sysfs topology | `sysctl hw.nperflevels`, `hw.perflevel0.physicalcpu` (P-cores), `hw.perflevel1.physicalcpu` (E-cores) | Census only |
| `sched_setaffinity` | **None.** macOS has no thread affinity on Apple Silicon (`thread_policy_set` affinity tags are ignored there). Speed-critical threads ask for QoS `USER_INTERACTIVE` (`pthread_set_qos_class_self_np`), which the scheduler keeps on P-cores; there are as many as P-cores minus one | **"Never on core 0" cannot be enforced on macOS**: the owner's rule is kept in spirit (one P-core left to the OS), and `--cpus` with a list is refused on macOS because it cannot be honoured |
| `futex` | `os_sync_wait_on_address` / `os_sync_wake_by_address_{any,all}` (macOS 14.4 and later, public API) | MLX needs macOS 14 anyway; the minimum is **macOS 14.4** |
| `dlopen("libcuda.so.1")` | No NVIDIA driver on macOS: `--gpu N` means the MLX GPU, and the CUDA loader reports that macOS has no CUDA | |
| `nvcc` builds the cubins | `gravel-kernels/build.rs` writes an empty variant table on macOS (no nvcc); any CUDA path refuses with "no NVIDIA kernels on macOS" | One small change in `build.rs` (g2's file, coordinated) |

**Intel Macs** are refused at startup: a binary built for `x86_64-apple-darwin` stops in `main` with "Gravel on macOS needs
Apple Silicon (arm64); this is an Intel Mac", or, when `sysctl.proc_translated` is 1, "this is the x86-64 build running
under Rosetta: use the arm64 build". No x86-64 macOS build is made or shipped.

## 6. The CPU mode on arm64 (NEON)

The CPU kernels become per architecture, not per OS: `gravel-cpu` keeps the x86-64 code as it is behind
`cfg(target_arch = "x86_64")` and adds `cfg(target_arch = "aarch64")` with NEON. **So Linux on arm64 (Graviton, Ampere,
Grace) gets the CPU mode too**, with the Linux platform layer as it is. (CUDA on Linux arm64 is another question: the
kernels and the loader are not arch-specific, but nobody has built for it; not part of this milestone.)

NEON and FP16 are in every arm64 CPU that Apple ships; FMA is part of base AArch64. Each kernel aims for **the same bits as
x86-64**, which the order of operations allows everywhere:

| Kernel | x86-64 | arm64 | Same bits? |
|---|---|---|---|
| Dense BF16 and int8 rows (`dense.rs`) | 8 lanes of FMA in column order, fixed horizontal sum | Two `float32x4_t` as lanes 0-3 and 4-7, `vfmaq_f32` (fused, one rounding), the same horizontal order | **Yes**, by construction |
| Delta rule, dot products, weighted sums (`vector.rs`) | Plain loops with `mul_add`, compiled for FMA | The same loops; `mul_add` is a fused instruction on AArch64 | **Yes** (no reassociation either way) |
| Expert tiles (`tiled.rs`): 24-bit fixed-point inputs, byte products | `vpmaddubsw`/`vpdpbusd` on unsigned planes and signed weights | The exact integer sum per step (widening multiplies, or `sdot` with a sign-flip correction; M1 has no `i8mm`), then the same `int → f32` conversion (round to nearest even) and `vfmaq_f32` by the scale in the same order | **Yes**: every step's integer sum is exact on both, and the float operations after it are the same |
| `exp` in `silu`, BF16 rounding, quantization to fixed point | AVX2 polynomial, `round` to nearest even, `cvtps` | `vrndnq_f32`, `vfmsq_f32` (same as `fnmadd`), `vcvtnq_s32_f32` | **Yes** |

A test in `gravel-cpu` computes each kernel on fixed pseudo-random inputs and compares a hash of the output bits with
constants recorded on x86-64; the same test runs on arm64 (under qemu here, natively on the macOS runner), so "same bits" is
checked, not assumed. If some kernel cannot match, the test is changed to a tolerance for that kernel only, and this
section says which and why.

`KernelVariant` gains `Neon`; the CPU mode's requirement ("AVX2, FMA and F16C") becomes "AVX2, FMA and F16C on x86-64;
NEON on arm64". The doctor and the error messages name the right one.

## 7. Validating results on a Mac

Bit hashes (`answer_bits`) are for the CUDA path on Linux. A Mac is judged as g2's architectures below sm_80 are, by
**KL divergence and top-1 agreement**:

- **Against the reference's stored logits** (`models/reference-logits/kld-baseline/base-*.bf16`, the BF16 graph): the example
  `cpu_accuracy reference` already does this for the CPU mode; it runs on a Mac with `--gpu none` once the platform layer
  and NEON kernels are in, and gains `--engine mlx` for the MLX engine. The Mac owner copies the pack, `tokens.json` and the
  `.bf16` files of the texts used (64 MB per 128 positions).
- **Against a card** (`cpu_accuracy gpu-record` on Linux, then `... compare --engine mlx` on the Mac): the recorded tokens and
  logits are fed to the Mac, each token forced.
- Pass marks: those of the CPU mode against the reference (`cpu-mode.md`: top-1 above 90% on prose and code, mean KL
  around the reference's own rounding noise, 0.02 to 0.04 nats). They are not limits set by this milestone: whoever sets the
  KLD limits sets them.
- An `#[ignore]`d test `gravel-core/tests/apple_accuracy.rs` runs a short version (prose and code, 128 positions) and fails
  above the CPU mode's measured figures plus a margin, for a Mac owner to run with
  `GRAVEL_TEST_PACK=... cargo test --release -p gravel-core --test apple_accuracy -- --ignored`.
- The arm64 CPU mode should give the x86-64 CPU mode's bits; `cpu_mode.rs` records a hash of the logits that a Mac (or
  Linux arm64) run is compared with, and any difference is a bug to find, not noise.

## 8. What can only be checked on a real Mac

- Everything MLX on Metal: speed, the JIT, memory under pressure, the working-set limit, `gather_qmm` nvfp4 on the GPU. The
  macOS runner on GitHub is a virtual machine with a paravirtual GPU that MLX may not use; the CI runs MLX tests on MLX's
  **CPU** stream (which shares the op semantics, including nvfp4 in `gather_qmm` without `global_scale`), and the GPU tests
  are `#[ignore]`d.
- The disk check on a real external HDD; `F_NOCACHE` read speed and the reader count; QoS placement on P-cores.
- KL and top-1 of the MLX engine, and the arm64 CPU mode on the real model.

## 9. Effort (honest)

| Part | Estimate | In this milestone |
|---|---|---|
| This note | done | yes |
| arm64 NEON kernels with cross-architecture bit tests (qemu) | 2 to 3 days | yes |
| macOS platform layer (`gravel-sys`, `gravel-cpu`), type-checked here, tested on the runner | 3 to 5 days | yes |
| `gravel-kernels` without nvcc on macOS, Intel refusal, `macos.yml` | 1 day | yes |
| mlx-c pinned build, safe wrapper, nvfp4 `gather_qmm` check against `gravel_model::nvfp4` on MLX's CPU stream | 3 to 5 days | started: build script and wrapper |
| MLX engine: dense, GDN with its Metal kernel, QSA and indexer, hyper-connections, PLE, MoE, head; prefix reuse | **3 to 5 weeks**, mostly checking each layer against `cpu::model` | no: next milestone |
| Expert slots with SSD reads on MLX (phase 2), memory plan with the working-set limit | 1 to 2 weeks | no |
| Validation and tuning on a real Mac | needs a Mac; unknown | no |

The CPU mode on macOS arm64 is the first thing a Mac can run: it needs only the platform layer and the NEON kernels.
The MLX engine is the larger part and comes after, on the same platform layer.

## Status

Written 2026-12-16, before the code. Updated as parts land.
