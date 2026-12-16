# Gravel on macOS (Apple Silicon)

Milestone `m1/macos` (owner, 2026-12-16): a macOS version of Gravel, **Apple Silicon (arm64, M1 and later) only**. The model
runs on the Mac's GPU through **MLX** (Metal), and the CPU mode (`--gpu none`) runs on arm64 with NEON. The model shape and
the quantization stay the same: one model, NVFP4 routed experts whose codes and scales come byte for byte from the pack.

This note is the design, written before the large code. **Nothing here has run on a Mac.** No Mac exists here, and Apple's
SDK licence rules out building for macOS on Linux, so every macOS line is checked by GitHub's macOS runner
(`.github/workflows/macos.yml`, started by hand) or not at all. The status of each part is at the end.

## 1. The Mac's pack: MLX's affine 4-bit (owner, 2026-12-16)

The owner decided after the first draft of this note that **the Mac does not run the NVFP4 pack** ("A pack per platform,
with no emulation", `AGENTS.md`). It gets its own pack, of the recipe `mlx-affine4` (`docs/pack-format.md`), converted
unchanged by `gravel convert --recipe mlx-affine4` from a community MLX checkpoint and never re-encoded from NVFP4. On a
Mac the CPU mode reads that pack too; the engine refuses a pack of another recipe and names the right one
(`gravel_model::recipe`, `DecodeError::WrongRecipe`).

**The checkpoint: `mlx-community/Qwen4-35B-A3B-4bit` at `8f55c0174eea7d6ee46ccaefdc1b59b219800209`** (Apache-2.0, base
model `Qwen/Qwen4-35B-A3B`, 32.2 GB, 2,604 tensors; downloaded to `models/mlx-community-Qwen4-35B-A3B-4bit`). Read from
its headers:

| Part | Encoding |
|---|---|
| Routed experts (`switch_mlp`, all 256 of a layer in one tensor) | affine 4-bit, groups of 64, BF16 scale and bias |
| Every other projection: GDN, QSA and its indexer, shared experts and their gate, hyper-connection gates, PLE, the embedding, the head | affine 4-bit, groups of 64 |
| The n-gram table | affine 4-bit, groups of 64, one tensor per head (no padding rows, no separate scale) |
| Routers (`mlp.gate`), norms, convolutions, `A_log`, `dt_bias` | BF16 |
| Vision tower | BF16 |
| MTP, `DFlash`, the n-gram hash buffers | absent (the buffers' values are `geometry`'s constants) |

Its hyper-connections join the 4 rows of `block_inject_weight` to `input_mix_weight_down` (260 rows), as mlx-lm does;
the pack keeps them joined and the engine has to take them apart (which 4 rows, from mlx-lm's code, is still to check).

Rejected: `unsloth/Qwen4-35B-A3B-MLX-4bit` (`ee9d2107`): its `down_proj` experts are 5-bit and its dense layers 8-bit, so
its experts are not the 4-bit recipe the owner named, although its names follow the original checkpoint and it has MTP.
Both requantize the FP8 n-gram table to 4-bit, as every MLX checkpoint does.

**Memory on the M4 here (16 GB):** experts 18.1 GB in this recipe (1.69 MiB each, as NVFP4), the dense 4-bit tensors
about 2.5 GB, the n-gram table 11.5 GB. So on 16 GB the experts come mostly from the SSD (`--expert-ram auto`), and the
table stays on the SSD.

### How MLX runs it (the engine that is still to be written)

Everything is MLX's own affine 4-bit, which `quantized_matmul` and `gather_qmm` (mode `affine`, bits 4, group 64, with
`biases`) run on Metal natively, so no kernel of ours decodes weights:

- **Experts:** `gather_qmm(x, w, scales, biases, rhs_indices = slots)` over per-layer slot arrays `[slots, N, K/8]`
  filled from the pack's blobs (the parts of a blob are exactly the slices of the checkpoint's `switch_mlp` tensors).
- **Dense projections, embedding, head:** `quantized_matmul` (embedding: `take` of the codes, then `dequantize` of those
  rows).
- **Routers, norms, GDN's convolution and decay:** BF16 MLX ops. The GDN delta rule: a Metal kernel of ours through
  `mlx_fast_metal_kernel` (MLX 0.32 has none built in).
- **QSA and its indexer:** MLX ops and `fast::scaled_dot_product_attention` on the chosen cells.
- **The n-gram block:** rows read from the pack (72 bytes each) by the CPU, uploaded per chunk and dequantized by MLX.

MLX v0.32.4 through mlx-c v0.8.0, pinned. The NVFP4 reading of section 1 of the first draft (MLX's `nvfp4` mode in
`gather_qmm`) is no longer needed.

## 2. How each part of the model maps

The forward pass is the reference's (`text-decoder.md`) on this checkpoint's weights. The weights differ from NVFP4's,
so **neither bit equality with Linux nor with the x86-64 CPU mode is possible**; validation is by KL divergence and
top-1 agreement (section 7). The backend is a new `Runner` beside `CpuRunner`, in `gravel-core/src/apple/` (macOS only),
reusing `cpu/state.rs`, `cpu/sample.rs`, the plan's accounting and the n-gram store, so `serve`, `chat`, `complete`,
`bench` and `doctor` work unchanged. `--gpu 0` is the Mac's GPU, `--gpu none` the CPU mode. Refused at first, with the
reason: `--dense int8` (the pack is already 4-bit), `--prompt-fp4`, `--drafter` (no MTP or `DFlash` in the pack),
images, several slots, peer mode and the options of NVIDIA cards.

## 3. The expert cache in unified memory

On a Mac the GPU and the CPU share one RAM. There is **no VRAM tier and no RAM tier: one pool**, and the memory plan
must not count an expert twice.

- **All experts resident** when they fit: per layer, nine MLX arrays of 256 slots, filled once from the pack;
  `rhs_indices` are the experts' ids. No synchronisation per layer.
- **Fewer slots than experts** (`--expert-ram auto` on 16 to 32 GB): the slot arrays hold `S < 256` experts per layer and
  a slot table maps experts to slots, with the `Heat` policy of `ssd-experts.md`. A layer with misses ends its graph after
  the router, reads the choices back (one `mlx_eval`), reads the missing blobs from the SSD (the macOS reader pool,
  `F_NOCACHE`) into their slots, and continues: one synchronisation per layer with misses. A slot is written only after
  `mlx_synchronize`, when nothing in flight reads it.

The plan: one budget from `hw.memsize` and `host_statistics64`, minus `--ram-free-mib`, for dense weights, expert slots,
KV cells, recurrent state and snapshots, MLX's working memory and the table if `--ngram-table ram`. The GPU's share must
also fit Metal's `recommendedMaxWorkingSetSize`; Gravel never raises `iogpu.wired_limit_mb`, it refuses with the numbers.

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

**After the owner's decision of 2026-12-16 this section serves Linux on arm64:** there the CPU mode reads the NVFP4 pack,
and the NEON kernels below give it the bits of x86-64. On a Mac the CPU mode reads the `mlx-affine4` pack, which needs
kernels for MLX's affine 4-bit (dense and experts alike); they are not written yet, and the CPU mode refuses that pack
with this reason until they are.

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

A Mac is judged by **KL divergence and top-1 agreement**, never by `answer_bits`. Its weights are a different quantization
of the same model, so two yardsticks are used, and a report says which:

- **The NVFP4 engine on card 0** (the 5070): `cpu_accuracy gpu-record` writes the tokens and logits of the KLD baseline's
  six texts (prompt 200, 128 greedy tokens); the Mac's engine is fed the same tokens, each forced, and compared. This
  measures how far the Mac's model is from what the cards give.
- **The BF16 reference's stored logits** (`models/reference-logits/kld-baseline/base-*.bf16`, prose and code, 128 to 2,560
  positions), as `cpu_accuracy reference` does for the CPU mode. This measures both packs against the unquantized model, so
  the Mac's 4-bit can be compared with NVFP4's own distance (`cpu-mode.md`: top-1 91.8% prose, 94.5% code, mean KL 0.042 and
  0.016).
- The tool is `cpu_accuracy` with an engine choice (`--engine mlx`), run on the Mac with the pack, `tests/golden/kld-baseline/
  tokens.json` and the recorded `.bf16` files copied there (64 MB per 128 positions); and an `#[ignore]`d test
  `gravel-core/tests/apple_accuracy.rs` with a short version. Both come with the MLX engine. Pass marks are not set by
  this milestone.

**Not run yet:** no engine runs the `mlx-affine4` pack (MLX engine and the CPU mode's affine kernels are unwritten), so
there is no KL or top-1 figure for the Mac. The NVFP4 recording on card 0 can be made now; it was not, to keep the card
for gated work until an engine exists to compare.

## 8. What can only be checked on a real Mac

The owner's M4 (4 P + 6 E cores, 10-core GPU, 16 GB, macOS 27.0.1) is reachable since 2026-12-16 and was used; see Status.
Still to check there: everything MLX on Metal (the JIT without Xcode's `metal` compiler, which the Command Line Tools do
not have, so `MLX_METAL_JIT=ON` is required, not only preferred), memory under pressure, the working-set limit, speed;
the disk check on an external HDD; `F_NOCACHE` read speed and the reader count; QoS placement.

## 9. Effort (honest)

| Part | Estimate | State |
|---|---|---|
| This note | done | done |
| arm64 NEON kernels for NVFP4, bit-equal to x86-64 | 2 to 3 days | done; now for Linux arm64 |
| macOS platform layer | 3 to 5 days | done, tested on the M4 |
| `gravel-kernels` without nvcc on macOS, Intel refusal, `macos.yml` | 1 day | done; `macos.yml` never ran |
| Pack recipe field, `mlx-affine4` converter and pack | 2 days | done; pack made and checked byte for byte |
| mlx-c pinned build and safe wrapper in `gravel-sys` | 3 to 5 days | not started |
| MLX engine on the `mlx-affine4` pack | **3 to 5 weeks** | not started |
| CPU mode on the `mlx-affine4` pack (NEON affine 4-bit, dense and experts) | 1 to 2 weeks | not started |
| Expert slots with SSD reads on MLX, unified-memory plan | 1 to 2 weeks | not started |
| KL and top-1 on the M4 against both yardsticks | days, once an engine runs | not started |

## Status (2026-12-16)

| Part | Compiled for | Ran on |
|---|---|---|
| NEON kernels (`gravel-cpu` `dense/aarch64.rs`, `tiled/aarch64.rs`, `vector.rs`) | `aarch64-unknown-linux-musl`, `aarch64-apple-darwin` | qemu-user 10.0.13 (all `gravel-cpu` tests, and the six hashes of `tests/same_bits.rs` equal to x86-64's); the M4 natively (same tests) |
| macOS platform layer (`gravel-sys` `platform/macos/`, `gravel-cpu` `platform/macos.rs`) | `aarch64-apple-darwin` | the M4: the reader pool, `F_NOCACHE`, the `diskutil` check, `host_statistics64`, the census, QoS and `os_sync_wait_on_address` through the crates' tests |
| Whole workspace | `aarch64-apple-darwin` (on the M4), `aarch64-unknown-linux-musl` (check here) | the M4: `cargo fmt --check`, `clippy -D warnings` clean; `cargo test`: 70 programs, 1,176 passed, 237 ignored, 1 failed (`duckduckgo` request test expects version 0.1.0 after main's bump to 0.1.1; not macOS) |
| `mlx-affine4` converter | Linux | here: `models/qwen4-35b-a3b.mlx-affine4.v3.gravel`, 32,368,635,904 bytes in 60 s, sha256 `c09c41dd...0105e152`; `tests/mlx_pack.rs` compared experts, n-gram rows and all 1,863 text tensors with the checkpoint (on the first conversion, before `tiktoken.model` was added; the weights' sections are the same code). Copied to the M4, same sha256 |
| `tiktoken.model` of the Mac pack | Linux | written from the checkpoint's `tokenizer.json`; equal byte for byte to the NVFP4 checkpoint's (checked here). On the M4 the tokenizer loads from the pack |
| Recipe refusals | both | the M4: `gravel complete --gpu none` on the Mac pack stops with "the CPU mode cannot run a pack of mlx-affine4 yet"; `gravel doctor` names the weights. A card refusing the Mac pack is covered by unit tests only |
| Linux unchanged | x86-64 | `answer_bits` on card 0: the four answer and state hashes of main; `same_bits.rs` gives the same six hashes on main be2d37f's kernels as on this branch |
| `macos.yml` | | never ran on GitHub |
| MLX engine, CPU mode on `mlx-affine4` | | not written |
