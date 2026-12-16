# AMD GPUs through HIP

The owner decided on 2026-12-16 that Gravel runs on AMD GPUs from RDNA 2 on, through HIP and ROCm, Linux first. OpenCL was
rejected because it cannot reach the matrix cores. The model shape and the quantization stay fixed: the routed experts are the
pack's NVFP4 bytes, decoded in registers as on NVIDIA. Milestone M11, branch `a1/amd-hip`.

**Status: design, toolchain and kernels compiled; never run on an AMD card.** No AMD card is on this machine or on GitHub's
runners. Everything below that says "measured" was measured on the compiled code objects, not on a card. Every statement about
speed is unmeasured.

## Owner's decisions (2026-12-16)

- **RDNA 2 and later**: gfx10.3 (Radeon RX 6000, no matrix cores: plain arithmetic), gfx11 (RX 7000, WMMA with BF16), gfx12
  (RX 9000, WMMA). One code-object variant per family, like the NVIDIA variants. A card without a variant is refused at startup
  with its gfx name and the list. Instinct (CDNA) is out of scope.
- **Validation: KL divergence and top-1 agreement against the reference**, run by someone with an AMD card. `answer_bits` does
  not apply: the sums run in another order, so the bits differ from NVIDIA's.
- **No FP4 arithmetic without FP4 tensor cores**: RDNA has none, so `--prompt-fp4` is refused on every AMD card at startup, as on
  NVIDIA cards below sm_120, with the gfx name and the variants that have the FP4 tensor core.
- Linux (ROCm) first. Windows (AMD's HIP SDK) is assessed below and not built.

## Kernels: what is shared, what is new

### What was found by compiling

All 23 units of `kernels/nvidia/common/` (as on `g2/older-archs`, which moves the remaining base PTX behind primitives) compile
as HIP for `gfx10-3-generic`, `gfx11-generic` and `gfx12-generic` with ROCm 7.2.4's clang, **without a change to their bodies**,
once three things are in place:

1. a forced-include header, `kernels/amd/common/hip_compat.h`, that maps the CUDA names HIP spells differently;
2. per-family `arch.cuh` files under `kernels/amd/<family>/` that give the primitives of `native_base.cuh`, the FP4/FP8 decode,
   the BF16 pairs and the copy ring;
3. `#if GRAVEL_AMD` blocks around the PTX that remains in shared files (12 inline `asm` statements in six blocks of
   `tensor_core.cuh`, `dense_tile.cuh`, `moe.cuh`, `ple.cu` and `probe.cu`), whose `#else` is the existing PTX
   unchanged, so the NVIDIA preprocessor output and cubins do not change.

150 kernels per family, no errors and no warnings (`models/artifacts/2026-12-16/a1/`, `gfx*.res`: per kernel the static LDS,
scratch, VGPRs and spills).

### Mapping

| CUDA / PTX in `common/` | Count | On RDNA (wave32) | Where |
|---|---|---|---|
| warp of 32 lanes (`GRAVEL_WARP`) | everywhere | wave32, the native mode of RDNA; every AMD unit is built for it and `hip_compat.h` refuses wave64 | build flags |
| `__shfl_xor_sync`, `__shfl_up_sync`, `__ballot_sync`, `__syncwarp` (32-bit masks) | 31 | HIP's `__shfl_xor` etc. with width 32; HIP's own `_sync` forms want 64-bit masks and are switched off | `hip_compat.h` |
| `__byte_perm`, `atomicAdd`, `atomicOr`, `__threadfence*`, `__popc`, `__float_as_uint` | many | HIP has them with the same meaning | none |
| `__ldcg`, `__cvta_generic_to_shared`, `__trap` | 3 | plain load, LDS address-space cast, `__builtin_trap` | `hip_compat.h` |
| `clock64()` (`ple.cu`'s wait limit, "at most 4 clocks a ns") | 2 | RDNA's cycle counter on gfx11 is a 20-bit register; the 100 MHz wall clock scaled to exactly 4 a ns instead | `hip_compat.h` |
| `mma.sync.m16n8k16` BF16/FP16 | 2 | gfx10.3: FP32 fused multiply-adds, the algorithm of NVIDIA's portable path below sm_80; gfx11/12: one 16x16x16 WMMA with shuffles (below) | `amd_mma_fma.cuh`, `amd_mma_wmma.cuh` |
| `cvt.rn.bf16.f32`, `cvt.rn.bf16x2.f32` | 2 | integer round-to-nearest-even, the bits of the instruction | `amd_base.cuh` |
| `mul.rn.f16x2`, `add.rn.f16x2`, `cvt.rn.f16.f32`, `cvt.f32.f16` | 4 | packed `_Float16` arithmetic (IEEE, FP16 denormals kept, HIP's default) | `amd_scalar.cuh` |
| `cp.async` (`dense_wide.cu`) | 3 | 16-byte load and LDS store, finished at once; commit and wait are empty | `amd_base.cuh` |
| `cp.async.bulk` + mbarrier ring (`moe_wide.cu`) | 6 | plain copies by the issuing warp and an LDS arrival counter, the algorithm of `portable_bulk.cuh` | `amd_bulk.cuh` |
| `ld.global.acquire.sys`, `st.global.release.sys` | 7 | `__hip_atomic_load`/`store` with acquire/release at system scope, on fine-grained (coherent) host memory | `amd_base.cuh` |
| `ld/st.global.v4`, `bar.sync`, `%globaltimer` (`moe.cuh`, `ple.cu`, `probe.cu`) | 9 | 16-byte vector accesses (volatile where the PTX is), `__syncthreads`, `wall_clock64` at 100 MHz | `amd_memory.cuh`, `amd_probe.cuh` |
| `cvt` E2M1 and E4M3 to FP16/BF16 | 3 | the emulated forms of `emulated_fp4.cuh`/`emulated_fp8.cuh` (byte permutes, one exact FP16 multiply) | `amd_fp.cuh` |
| BF16 pair add and multiply | 2 | widen, FP32, round once, as `portable_bf16x2.cuh` | `amd_fp.cuh` |
| block-scaled FP4 `mma`, rounding to E2M1/E4M3 | W4A4 only | `__trap()`; `GRAVEL_FP4_MMA` is 0 and the host refuses `--prompt-fp4` | `amd_fp.cuh` |

The algorithms that replace NVIDIA instructions are the ones NVIDIA's own portable variants use (`emulated_*.cuh`,
`portable_*.cuh`), which `emulation_check.cu` compares bit for bit with the instructions on the cards here, and which run whole
answers here as `sm_120` and `sm_120_fp32`. The AMD headers restate them in HIP rather than include the NVIDIA files, because
those files hold PTX for their other primitives. Once `g2/older-archs` has landed, the PTX-free helpers can move into a shared
header that both include; until then the duplication is about 150 lines, and the comments name the original.

### The matrix products

- **gfx10.3**: no matrix cores. `mma_bf16` and `mma_f16` are 32 shuffles and 64 FP32 fused multiply-adds a lane, each output
  summing its 16 products in k order (`amd_mma_fma.cuh`). This is exactly NVIDIA's `sm_120_fp32` arithmetic, which g2 measures
  against the native kernels on the cards here (`gpu-replay`), so the expected KL of gfx10.3 is known before an AMD card runs it.
- **gfx11, gfx12, phase 1**: each `mma.sync.m16n8k16` becomes one WMMA 16x16x16 of the transposed product (D^T = B^T A^T, so
  WMMA's 16 rows are B's 8 columns and 8 rows of zeros), with 24 shuffles to build the operands in WMMA's layout and 16 to bring
  the result back to `mma.sync`'s registers (`amd_mma_wmma.cuh`). It wastes half the matrix core and costs about as many shuffles
  as the FMA path; its value is that the products use the matrix core and that every kernel works unchanged. The WMMA register
  layouts are from AMD's ISA documentation, not measured: the synthetic parity tests (`crates/gravel-kernels/tests/parity.rs`) pin
  them down on a card. A forced-only variant per family (`gfx11_fma`, `gfx12_fma`) builds the FMA path for the same card, so that a
  wrong layout can be told from any other error.
- **gfx11, gfx12, phase 2** (not in this milestone): native 16x16 tiles in the hot kernels (`moe.cu`, `moe_wide.cu`,
  `dense_wide.cu`, `dense.cu`): the weight loaders produce WMMA's register layout directly, the expert decode writes the
  operand vector WMMA takes, and two n8 tiles share one WMMA. That is a rewrite of the loaders and the tile loops of those
  kernels, behind the same parameter structs, and the place where tuning for RDNA happens.

### Limits that differ

- **LDS**: 64 KiB per workgroup on every RDNA family (NVIDIA 12.0 opts into 99 KiB). The largest static user is `moe_down` at
  exactly 64 KiB. Kernels with dynamic shared memory above 64 KiB (the wide prompt tiles) take the smaller tiles that
  `g2/older-archs` adds for cards with less shared memory, from the limit the host reads (`hipDeviceAttributeMaxSharedMemoryPerBlock`).
- **Registers**: wave32 kernels may use 256 VGPRs. 54 to 61 of the 150 kernels spill (all variants of `dense_wide`, and kernels of
  `gdn`, `qsa_*`, `vision`, `hyper`, `moe` on some families). Correct, slow; phase 2 work.
- **Timer**: `now_ns` reads the 100 MHz wall clock; the host checks `hipDeviceAttributeWallClockRate` when it opens the card and
  refuses a card where it is not 100,000 kHz rather than run with wrong time limits.
- **Mapped host memory**: the decode contract's mailboxes are host memory the card polls. They must be fine-grained (coherent),
  which `hipHostMalloc` gives by default; pinned registrations use `hipHostRegisterMapped | hipHostRegisterPortable`.

### Layout

```
kernels/
  nvidia/common/      every unit, shared; six #if GRAVEL_AMD blocks around PTX
  amd/
    common/           hip_compat.h (forced include) and the amd_*.cuh primitives; AMD-only units, if any
    gfx10_3/arch.cuh  FMA products
    gfx11/arch.cuh    WMMA, gfx11 layout (GRAVEL_WMMA 11)
    gfx12/arch.cuh    WMMA, gfx12 layout (GRAVEL_WMMA 12)
```

The include order for an AMD unit is the generated header's directory, `amd/<family>/`, `amd/common/`, `nvidia/common/`:
`tensor_core.cuh` finds the AMD `arch.cuh` because `nvidia/common/` has none, as it does for the NVIDIA variants.

## The build

`crates/gravel-kernels/build.rs` keeps the NVIDIA table as `g2/older-archs` leaves it. AMD has its own table in
`crates/gravel-kernels/build/amd.rs` (a module of the build script), agreed with g2 on the board:

| Variant | Sources | clang target | Runs on | Forced only |
|---|---|---|---|---|
| `gfx10_3` | `gfx10_3` | `gfx10-3-generic` | gfx1030 to gfx1036 | no |
| `gfx11` | `gfx11` | `gfx11-generic` | gfx1100 to gfx1103, gfx1150 to gfx1153 | no |
| `gfx12` | `gfx12` | `gfx12-generic` | gfx1200, gfx1201 | no |
| `gfx11_fma` | `gfx10_3` | `gfx11-generic` | as `gfx11` | yes |
| `gfx12_fma` | `gfx10_3` | `gfx12-generic` | as `gfx12` | yes |

- The **generic targets** (LLVM, code object v6) are AMD's own answer to "one binary per family": one code object runs on every
  member of the family. Each unit of each variant is one run of `clang -x hip --offload-device-only --no-gpu-bundle-output
  --offload-arch=<target> -O3 -std=c++17 -DGRAVEL_AMD=1 -DHIP_DISABLE_WARP_SYNC_BUILTINS -include hip_compat.h`, which writes a
  linked code object (an ELF shared object, `EM_AMDGPU`, `generic_v1`), embedded with `include_bytes!` beside the cubins. No
  host code, no offload bundle, no JIT.
- **Finding the compiler**: `GRAVEL_ROCM_PATH`, then `ROCM_PATH`, then `/opt/rocm`; clang is `<rocm>/lib/llvm/bin/clang`, and the
  HIP headers and device libraries come from the same tree (`--rocm-path`). `GRAVEL_HIP_LINKER_DIR` adds a directory searched first
  for `lld` (`-B`): ROCm's own `lld` needs `libxml2.so.2`, which a current Arch-based system no longer has, and the system `lld`
  links these objects as well. Here: `GRAVEL_ROCM_PATH=models/toolchains/rocm-7.2.4/opt/rocm-7.2.4 GRAVEL_HIP_LINKER_DIR=/usr/bin`.
- **`GRAVEL_AMD_ARCHS`** limits the AMD variants as `GRAVEL_CUDA_ARCHS` limits NVIDIA's; `none` builds none. **When ROCm is not
  found and `GRAVEL_AMD_ARCHS` is unset**, the AMD variants are skipped with a `cargo:warning` that names `GRAVEL_ROCM_PATH` and
  `GRAVEL_AMD_ARCHS`, and the binary refuses AMD cards saying it was built without them. When `GRAVEL_AMD_ARCHS` names variants
  and ROCm is missing, the build fails: a release or CI build that asks for AMD gets it or stops. So Linux without ROCm builds,
  and the NVIDIA cubins are untouched either way.
- Size, measured: 3.7 MB (gfx10.3), 4.2 MB (gfx11), 4.4 MB (gfx12) of code objects; with the two forced-only variants about
  20 MB more in the binary. Compile time: about 1 minute per variant on one E-core, run on `NUM_JOBS` threads like nvcc.
- **Toolchain pin: ROCm 7.2.4** (AMD clang 22.0.0git, `roc-7.2.4`), the latest release on 2026-12-16. Here it is extracted, without
  root, from the official Ubuntu 24.04 packages into `models/toolchains/rocm-7.2.4/` (gitignored): the apt `Release` file's
  signature checked with AMD's key, `Packages.gz` against `Release`, each `.deb` against `Packages` (`SOURCE.txt`, `SHA256SUMS`
  there). On GitHub, `amd.yml` uses the `rocm/dev-ubuntu-24.04:7.2.4` container. The release archive keeps one pinned ROCm, as it
  keeps one pinned CUDA.

## The host side

### Driver API: `gravel_sys::hip`

`libamdhip64.so` (`.7`, then `.6`, then the unversioned name) is opened at run time through `dynamic_api!`, exactly as
`libcuda.so.1` is, so a binary runs on machines without ROCm and the CPU mode runs everywhere. The functions used map one to one
onto the CUDA driver calls `gravel_sys::cuda` makes:

| CUDA driver | HIP |
|---|---|
| `cuInit`, `cuDriverGetVersion`, `cuDeviceGetCount`, `cuDeviceGet`, `cuDeviceGetName`, `cuDeviceTotalMem`, `cuDeviceGetAttribute`, `cuDeviceGetPCIBusId` | `hipInit`, `hipDriverGetVersion`, `hipGetDeviceCount`, `hipDeviceGet`, `hipDeviceGetName`, `hipDeviceTotalMem`, `hipDeviceGetAttribute`, `hipDeviceGetPCIBusId`; the gfx name from `hipGetDevicePropertiesR0600` (`gcnArchName`) |
| `cuCtxCreate`, `cuCtxSetCurrent`, `cuCtxDestroy` | the primary context: `hipSetDevice` makes it current; nothing to destroy |
| `cuMemAlloc`, `cuMemFree`, `cuMemHostAlloc`, `cuMemFreeHost`, `cuMemHostRegister`, `cuMemHostGetDevicePointer` | `hipMalloc`, `hipFree`, `hipHostMalloc` (mapped, portable, coherent), `hipHostFree`, `hipHostRegister`, `hipHostGetDevicePointer` |
| `cuMemcpyHtoD`, `DtoH`, `HtoDAsync`, `cuStreamWaitEvent`, `cuCtxSynchronize` | `hipMemcpyHtoD`, `DtoH`, `HtoDAsync`, `hipStreamWaitEvent`, `hipDeviceSynchronize` |
| `cuModuleLoadData`, `cuModuleUnload`, `cuModuleGetFunction`, `cuFuncSetAttribute`, `cuLaunchKernel` | `hipModuleLoadData`, `hipModuleUnload`, `hipModuleGetFunction`, `hipFuncSetAttribute`, `hipModuleLaunchKernel` |
| streams, events, stream capture and graphs | `hipStream*`, `hipEvent*`, `hipStreamBeginCapture`, `hipStreamEndCapture`, `hipGraphInstantiateWithFlags`, `hipGraphLaunch` |
| `cuFuncGetParamInfo` (the parity tests' check of a parameter struct's size) | none in HIP: the size comes from the code object's metadata (`.args[0].size`), read by `gravel-sys` when the module loads |
| NVML (free memory, telemetry) | `hipMemGetInfo` for free memory; no telemetry at first (the dashboard shows none), `amdsmi` later if wanted |

### One API, two vendors

The kernels' host code (`gravel-kernels`, `gravel-core`: 86 files use `gravel_sys::cuda`) does not change. `Device`, `Context`,
`DeviceBuffer`, `Module`, `Function`, `Stream`, `Event`, `Graph` and the host-memory types keep their names and methods; each
carries its vendor, set when the device is opened, and calls CUDA or HIP accordingly. Device ordinals list NVIDIA's cards first,
then AMD's (`gravel doctor` shows the vendor and, for AMD, the gfx name). `KernelImage` holds a cubin per NVIDIA variant and a code
object per AMD variant, and `image.load(context)` takes the one for the context's variant. `Variant::for_context` picks an AMD
variant from the gfx name (`gfx1030`..`gfx1036` to `gfx10_3`, `gfx110x`/`gfx115x` to `gfx11`, `gfx120x` to `gfx12`; the
`:sramecc-:xnack-` suffixes are ignored); a card outside these is refused:

```
no kernel variant runs on gfx906; this build has: gfx10_3 (gfx1030 to gfx1036); gfx11 (gfx1100 to gfx1103, gfx1150 to gfx1153); gfx12 (gfx1200, gfx1201)
```

`GRAVEL_KERNELS=gfx11_fma` forces a variant as it does on NVIDIA. HIP runtimes older than the pinned major (7.x) are refused with
both versions: older runtimes may not load generic code objects, and nothing older has been compiled against. This is
conservative; lowering it needs a run on such a runtime.

### How it plugs into the engine, and m1

There are three kinds of runner. The **card engine** (`decode::Engine`, the kernels, the expert cache, the decode contract) is
the same for NVIDIA and AMD: AMD enters one layer below it, in `gravel-sys`, because HIP and the kernels are the same model of a
GPU. The **CPU mode** (`cpu::CpuRunner`) and m1's **MLX runner** (`apple/`, `docs/spec/macos.md`) are separate implementations of
the `backend::Runner` interface, because MLX is a graph API and not a kernel API. So m1 and a1 do not need a shared new
abstraction: both use the existing `Runner` seam, AMD through the card engine. Agreed on the board.

### What is refused on AMD cards at first

- `--prompt-fp4` (no FP4 tensor core), with the gfx name and the variants that have one.
- **Peer mode** (`--peer`, `--peer-alloc`) with an AMD card on either side: across vendors it cannot work (no shared address
  space), and AMD to AMD needs `hipDeviceEnablePeerAccess` and a run on two cards; refused until then.
- Vision and drafting are not refused: they are kernels like the others. Whether they are right is part of the validation.

## Validation

### Here (no AMD card)

- Every unit compiles for every AMD variant; the list of kernels and their resources is kept (`gfx*.res`).
- The NVIDIA build is unchanged: the `sm_120a` cubins byte for byte (sha256 of every unit before and after), `answer_bits` gives
  the four hashes on card 0, and the full check passes.
- Without ROCm: the workspace builds with the AMD variants skipped and the warning; `GRAVEL_AMD_ARCHS=gfx11` without ROCm fails.
- `gravel-sys`: without `libamdhip64` the HIP functions report "cannot load" and `gravel doctor` lists no AMD card; unit tests of
  the gfx-name parsing, the variant choice and the refusal texts; the metadata reader against the compiled code objects.
- The AMD algorithms that replace instructions are NVIDIA's portable ones, run here as `sm_120` and `sm_120_fp32`.

### On an AMD card (someone who has one)

1. `cargo test --release -p gravel-kernels -- --ignored`: the parity tests against the CPU reference on small random inputs,
   including the synthetic expert parity that pins the WMMA layouts. For gfx11/12, again with `GRAVEL_KERNELS=gfx11_fma` (or
   `gfx12_fma`) to separate WMMA from everything else.
2. **`card_accuracy`** (`crates/gravel-core/tests/card_accuracy.rs`, ignored, needs the pack): the engine on the card against the
   CPU mode on the same machine. Six texts of the KLD baseline, their first 200 tokens as a prompt, 128 greedy tokens of the card;
   the CPU mode is fed the same tokens, each forced; top-1 agreement and mean `KL(card || CPU)` in nats, softmax in `f64`. It
   needs only the pack and about 30 GB of RAM, so a card owner can run it without anything from us. The limits are those the
   5070 meets against the CPU mode with margin (`cpu-mode.md`, "Correctness": 95.3%, 0.018 with BF16 dense weights): **top-1 at
   least 92% and mean KL at most 0.03**. It runs on NVIDIA cards as well, which is how the test itself is checked here.
3. Optionally, against NVIDIA directly: `cpu_accuracy gpu-record` on an NVIDIA card, then `gpu-replay` of that recording on the
   AMD card (`KL(NVIDIA || AMD)`), and `gpu-positions` against the reference's stored logits if they have them.

The commands, the expected output and what to send back are in "Running the check" at the end.

## Windows

AMD's HIP SDK for Windows ships the same runtime API (`amdhip64_7.dll`) and the same clang. The kernels would build unchanged
(the same code objects: they do not depend on the host OS), `build/amd.rs` would look in `%HIP_PATH%`, and `gravel-sys` would add
the DLL name to `platform::library`, beside `nvcuda.dll`. That is little work. The open question is behaviour, not code: the decode
contract has the card poll coherent host memory while the host writes it, and how HIP on WDDM serves fine-grained host memory
and system-scope atomics is not documented as clearly as on Linux. So: little extra code, and a real risk that needs a Windows
machine with an AMD card to settle. Not built now.

## Effort

- **This milestone** (a1): design; toolchain; kernels compiled for all variants; `gravel-sys` HIP loading and the vendor-neutral
  types; build integration; startup refusals; `card_accuracy`; `amd.yml` (compile only). About two to three days of work here, but
  everything runs for the first time on a card owner's machine, and the first run will find problems: layouts, coherence of mapped
  memory, LDS limits, the time limits. Each round trip with a card owner is days.
- **Phase 2**, WMMA-native tiles and tuning for RDNA: two to four weeks with a card in hand; without one, not sensible.
- **Peer mode on two AMD cards**, AMD release archives, Windows: each a separate decision.

## Running the check

On Linux with ROCm 7.x and an RX 6000, 7000 or 9000 card:

```sh
export PATH="$HOME/.cargo/bin:$PATH"
export GRAVEL_ROCM_PATH=/opt/rocm
GRAVEL_AMD_ARCHS=gfx10_3,gfx11,gfx12,gfx11_fma,gfx12_fma cargo build --release
target/release/gravel doctor                       # lists the card, its gfx name and the variant
cargo test --release -p gravel-kernels -- --ignored --test-threads 1
GRAVEL_TEST_PACK=/path/to/qwen4-35b-a3b.v2.gravel \
  cargo test --release -p gravel-core --test card_accuracy -- --ignored --nocapture
```

Send back the output of all four, with `rocminfo | grep gfx` and the ROCm version.
