# GPU architectures

The owner decided on 2026-12-15 that Gravel supports every NVIDIA GPU architecture, not only Blackwell sm_120. The model
shape and the quantization stay fixed. This document says which architectures, how the kernels are laid out and built,
how a card gets its kernels, and what was verified. Milestones `g1/gpu-archs` (8.0 on) and `g2/older-archs` (6.0 to
7.5, the owner's decision of 2026-12-15).

## What was run and what was only compiled

This machine has only compute capability 12.0 cards (an RTX 5070 and an RTX 5060 Ti). So:

| Variant | Runs on | Verified here |
|---|---|---|
| `sm_120a` | 12.0 | **Run**: parity tests, `answer_bits`, the emulation check |
| `sm_120` (the `sm_80` sources built for sm_120) | 12.0 to 12.x | **Run** on 12.0 with `GRAVEL_KERNELS=sm_120`: parity tests and `answer_bits` |
| `sm_100` | 10.0, 10.3 | Compiled only, never run |
| `sm_90` | 9.0 | Compiled only, never run |
| `sm_89` | 8.9 | Compiled only, never run |
| `sm_80` | 8.0, 8.6, 8.7, 8.8 | Compiled only; its sources ran as the `sm_120` variant, its cubin never ran |
| `sm_120_fp32` (the `sm_60` sources built for sm_120) | 12.0 to 12.x, only when forced | **Run** on 12.0 with `GRAVEL_KERNELS=sm_120_fp32`: parity tests, `gpu-replay` and `gpu-positions` ("Below compute capability 8.0") |
| `sm_75` | 7.5 | Compiled only (CUDA 13.5); its sources ran as `sm_120_fp32` |
| `sm_70` | 7.0, 7.2 | Compiled only (CUDA 12.9); its sources ran as `sm_120_fp32` |
| `sm_60` | 6.0, 6.1, 6.2 | Compiled only (CUDA 12.9); its sources ran as `sm_120_fp32` |

Results on 2026-12-15 (RTX 5070 unless said; evidence in the milestone's artifacts):

- `answer_bits` gives 2dd0db231aabee8d a8ceb242c59a7c3d 067632fa8f7bed1b 7e59e7b9418ac93f both natively and with
  `GRAVEL_KERNELS=sm_120`: the portable code computes the same bits through the whole model, decode and prompts.
- The emulation check: 0 of 256, 256, 65,536, 65,536, 2^32 and 2^32 inputs differ. Broken on purpose (one input of the
  BF16 add, and E4M3 byte 0x7e), it reported exactly those (1 input; 256 pairs, the first 126).
- `cargo test --release -p gravel-kernels -- --ignored` on both cards, natively and forced: the same tests pass and the
  same 48 fail in both modes. Every failure is a test opening the source checkpoint `models/Qwen4-35B-A3B-NVFP4` or the
  version 1 pack, both removed on 2026-12-14; none reaches a kernel. With the variant forced, the five W4A4 tests report
  "skipped" and count as passed. The passing tests include the synthetic expert parity (`parity.rs`), `batch.rs`,
  `parity_dense_wide.rs` and `parity_moe_wide.rs` on the real pack, so the emulated copy ring ran.
- The `sm_120a` cubins are byte for byte those of the build before this change.
- `cuobjdump -sass` of every variant: a trap instruction appears only in the W4A4 kernels (`*_fp4`, `*_quantize*` of
  `moe`, `moe_wide`, `expert_fp4`), never in a kernel of the default path.

Every number about another architecture below that is not a hardware limit from NVIDIA's documentation is marked
**unmeasured**.

## The bit-exact floor: compute capability 8.0

Every kernel's matrix products are `mma.sync.m16n8k16` with BF16 or FP16 operands and FP32 accumulation
(`tensor_core.cuh`). The BF16 form needs sm_80. The prompt path's `dense_wide.cu` also uses `cp.async`, sm_80. From
8.0 on, every variant gives the bits of sm_120a. Below it, the owner's decision of 2026-12-15 (GPU support down to
Pascal) adds a second, portable path whose bits differ: see "Below compute capability 8.0". Kepler (3.x) and Maxwell
(5.x) are refused.

What each instruction needs, from compiling every unit for sm_80, sm_90 and sm_120 with nvcc 13.5:

| Instruction | Needs | Used by | Elsewhere |
|---|---|---|---|
| `mma.sync...bf16` / `f16`, `cp.async`, `mbarrier.init`, `fma.rn.bf16x2` | sm_80 | everything | native |
| `cvt.rn.f16x2.e4m3x2` | sm_89 | E4M3 block scales of the weights | emulated on 8.0-8.8 |
| `cvt.rn.satfinite.e4m3x2.f32` | sm_89 | W4A4 activation scales | trap on 8.0-8.8 (W4A4 is off there anyway) |
| `add.rn.bf16x2`, `mul.rn.bf16x2` | sm_90 | int8 decode, E2M1 times scale | `fma.rn.bf16x2` |
| `cp.async.bulk`, `mbarrier.expect_tx`, `try_wait` | sm_90 | the copy ring of `moe_wide.cu` | `cp.async` and `cp.async.mbarrier.arrive.noinc` |
| `cvt.rn.{f16,bf16}x2.e2m1x2`, `cvt.rn.bf16x2.e4m3x2` | sm_100a, sm_120a | every expert weight | emulated (see below) |
| `cvt.rn.satfinite.e2m1x2.f32` | sm_100a, sm_120a | W4A4 activations | trap: no W4A4 |
| `mma.sync...kind::mxf4nvf4.block_scale` | sm_120a only | the W4A4 paths (`--prompt-fp4`) | **none**: refused |

The `a` forms run only on exactly their compute capability, so `sm_120a` cubins do not run on 12.1, nor `sm_100a` on 10.3.

## Layout

```
kernels/nvidia/
  common/     every kernel unit, and the headers that are the same everywhere
              native_*.cuh    the arch-specific primitives in their own instructions
              emulated_*.cuh  the same primitives in sm_80 instructions, bit for bit
  sm_80/      arch.cuh: all four groups emulated
  sm_89/      arch.cuh: native E4M3; E2M1, BF16 pairs and bulk copies emulated
  sm_90/      arch.cuh: native E4M3, BF16 pairs and bulk copies; E2M1 emulated
  sm_100/     arch.cuh: as sm_90 (plain sm_100, so it also runs on 10.3)
  sm_120/     arch.cuh: all native; limit_probe.cu and emulation_check.cu, which exist only here
```

`nvidia/` leaves room for other vendors. Apple Silicon through MLX (`docs/spec/macos.md`) and AMD through HIP (`docs/spec/amd.md`, `kernels/amd/`) were added by the owner on 2026-12-16 and are in progress.

`tensor_core.cuh` includes `arch.cuh`, and nvcc searches the variant's directory before `common/`, so every kernel
compiles unchanged against each architecture's primitives. The four groups of primitives are:

- **FP4**: `e2m1x2_to_f16x2`, `e2m1x2_to_bf16x2`, `e4m3x2_to_bf16x2` (weight decode); `f32x2_to_e2m1x2`, `mma_fp4`,
  `GRAVEL_FP4_MMA` (W4A4 only).
- **FP8**: `e4m3x2_to_f16x2` (scale decode); `f32_to_e4m3` (W4A4 only).
- **BF16 pairs**: `add_bf16x2`, `mul_bf16x2`.
- **Bulk copies**: the ring of `moe_wide.cu`, `ring_init`, `ring_init_done`, `ring_expect`, `bulk_copy`, `ring_issued`,
  `ring_wait`.

A variant directory may also hold units of its own, which are added to `common/`'s, or replace one of the same name.
Only `sm_120` has any: the measurement kernels of `limit_probe.cu` (the engine does not use them) and the emulation check.

### The FP4 expert path on cards without FP4 tensor cores

The owner's decision of 2026-12-15:

1. **No FP4 arithmetic without the FP4 tensor core.** The W4A4 path (`mma...kind::mxf4nvf4`, `--prompt-fp4`, and
   everything that rounds activations to E2M1 to multiply them) is off on such cards, and there is no W4A4 fallback.
   `--prompt-fp4` there is refused at startup with the card's compute capability and the variants that have the FP4
   tensor core (`arch::require_fp4`, on the main card and on a peer); it is never switched off silently.
2. **The weight decode replaces only the instructions.** The default path (W4A16) decodes E2M1 codes times their E4M3
   block scale to BF16 or FP16 in registers and multiplies on the 16-bit tensor core. On cards without the `cvt` forms,
   software versions of just those helpers take their place. Every E2M1 and E4M3 value is exact in BF16 and FP16, so the
   bits are identical.
3. **The software helpers are tested on the cards here** (see "Tests").

The emulated helpers:

- **E2M1 to FP16 or BF16** (`e2m1x2_to_f16x2`, `e2m1x2_to_bf16x2`): the 3 magnitude bits index an 8-entry byte table
  with one `prmt` (FP16, whose low bytes are zero) or two (BF16); the sign bit moves to the top of each lane.
- **E4M3 to FP16** (`e4m3x2_to_f16x2`): the 7 bits moved to the top of an FP16 significand are the value times 2^-8,
  subnormals included, so one `mul.rn.f16x2` by 256 decodes them exactly; 0x7f is NaN. **To BF16**
  (`e4m3x2_to_bf16x2`): through FP32, both steps exact.
- **BF16 add and multiply** (sm_80 to 8.9, used by the int8 dense decode and the E2M1 times scale product):
  `fma.rn.bf16x2` with 1 or -0, which rounds once, as the instructions do.
- **Bulk copies** (sm_80 to 8.9, `moe_wide.cu`'s copy ring): 16-byte `cp.async`; each lane of the issuing warp
  arrives on the stage's mbarrier with `cp.async.mbarrier.arrive.noinc` once its copies land, so the barrier counts 32
  lanes instead of bytes. The data in shared memory is the same, so every result is.

The rounding of activations to E2M1 and E4M3 (`f32x2_to_e2m1x2`, `f32_to_e4m3`) and `mma_fp4` are a `__trap()` on
these variants: the host never launches a kernel that reaches them (`MoeKernels::check_fp4` refuses), and if one did,
it would fail loudly instead of computing something else.

The pack's expert bytes are unchanged on every architecture.

**Does the default path ever round to E2M1?** No. `quantize_hidden` (`moe.cu`), `wide_quantize_hidden` and
`moe_wide_quantize` (`moe_wide.cu`), `quantize_block` and `f32x2_to_e2m1x2` are reached only from the `Fp4 = true`
template instances (`moe_gate_up_fp4`, `moe_down_fp4`, `moe_quantize_fp4`, `moe_wide_gate_up_fp4`, `moe_wide_down_fp4`,
`moe_wide_quantize`) and from the W4A4 probes of `expert_fp4.cu`. The host launches those only with an FP4 scratch
attached, which exists only with `--prompt-fp4` (`PromptSize::fp4`, `PassShape::fp4`). In the `sm_120` variant, where
these helpers trap, the SASS of every other kernel has no trap instruction (checked with `cuobjdump -sass`, see
"Tests").

W4A4 needs the block-scaled `mma.sync`, which exists only on 12.0; the data-centre Blackwell parts have `tcgen05`
instead, which Gravel does not use. So `Variant::fp4_mma` is true only for `sm_120a`.

## Below compute capability 8.0

The owner's decision of 2026-12-15: support down to Pascal. Milestone `g2/older-archs`.

| Variant | Sources | nvcc | Cubin runs on | Driver |
|---|---|---|---|---|
| `sm_60` | `sm_60` | CUDA 12.9, `-arch=sm_60` | 6.0, 6.1, 6.2 (Pascal) | CUDA 12.8 or later (570) |
| `sm_70` | `sm_60` | CUDA 12.9, `-arch=sm_70` | 7.0, 7.2 (Volta) | CUDA 12.8 or later (570) |
| `sm_75` | `sm_60` | CUDA 13.5, `-arch=sm_75` | 7.5 (Turing) | CUDA 13.0 or later (580) |
| `sm_120_fp32` | `sm_60` | CUDA 13.5, `-arch=sm_120` | 12.0 to 12.x, **only when `GRAVEL_KERNELS` names it** | CUDA 13.0 or later |

Kepler (3.x) and Maxwell (5.x) have no variant and are refused like any card without one. Pascal has no tensor core,
Volta's takes only FP16, and Turing's FP16 form (`mma.sync.m16n8k8`) would still need every BF16 operand converted,
which is not exact. None of them has BF16 arithmetic, `cp.async` or mbarriers. So below 8.0 there is one portable
path, the `sm_60` sources, written in sm_60 instructions only and built for all three:

- **Matrix products** (`mma_bf16`, `mma_f16`, `portable_base.cuh`): the same `m16n8k16` register layout as the
  instruction, so no kernel changes, but each lane gathers its rows and columns with 32 shuffles and sums the 16
  products of each output in k order with FP32 fused multiply-adds. Every BF16, FP16, E2M1 and E4M3 operand widens to
  FP32 exactly, so the only difference from the tensor core is the order of summation and its rounding. **The bits
  differ from the variants from 8.0 on**, which all give the bits of sm_120a.
- **Rounding to BF16** (`f32_to_bf16`, `f32x2_to_bf16x2`): integer arithmetic, the same bits as `cvt.rn.bf16.f32`,
  checked over all 2^32 inputs by the emulation check.
- **BF16 pair add and multiply** (`portable_bf16x2.cuh`): widen, operate in FP32, round once. The product of two BF16
  values is exact in FP32, so multiply gives the instruction's bits; the add rounds twice, which FP32's 24 bits make
  harmless for BF16's 8 (24 >= 2 x 8 + 2). The emulation check compares both with the instructions over every pair.
- **E2M1 and E4M3 decode**: the same software helpers as sm_80 (`emulated_fp4.cuh`, `emulated_fp8.cuh`).
- **Copies** (`copy_async`, the copy ring of `moe_wide.cu`, `portable_bulk.cuh`): plain 16-byte loads and stores,
  finished when they return; the ring's barrier is a shared word that each lane of the issuing warp increments, so a
  phase is complete at 32 arrivals. The data in shared memory is the same.
- **Warp sums and system-scope ordering**: five shuffles instead of `__reduce_add_sync`; volatile accesses with
  `__threadfence_system` instead of `ld.acquire.sys` and `st.release.sys` (the peer doorbells and the router record).

The native forms of these primitives moved from `tensor_core.cuh`, `dense_tile.cuh` and the kernels into
`native_base.cuh`, which the `arch.cuh` of every variant from sm_80 on includes. The cubins of those variants did not
change (see "Verified").

### How the portable path is judged

Its bits differ, so `answer_bits` cannot judge it. Instead, `sm_120_fp32` builds the same sources for the cards here,
and the variant is never picked unless `GRAVEL_KERNELS=sm_120_fp32` names it (`Variant::forced_only`):

- every parity test against the CPU reference (`cargo test --release -p gravel-kernels -- --ignored` with the
  variant forced), with the tolerances the native kernels have;
- `cpu_accuracy gpu-record --frozen` with the native kernels, then `gpu-replay --frozen` of the same tokens, each
  forced: natively it must give KL 0 and the same top token everywhere, and with `sm_120_fp32` it measures the
  portable path's mean `KL(native || portable)` and top-1 agreement over whole answers;
- `cpu_accuracy gpu-positions` against the CPU reference's stored logits, natively and forced, as a yardstick.

The cubins for 6.x, 7.0 and 7.5 are the same source compiled for another target, so what this checks is the
arithmetic, not those cubins: they are **compiled only**.

### Smaller cards

- **Shared memory.** A block may opt into 48 KiB on Pascal, 96 KiB on Volta and 64 KiB on Turing. Only
  `dense_wide`'s measured best shape (128 x 64) needs more; `WideKernels::load` leaves out every shape over the card's
  limit (`Device::shared_per_block_optin`), and a launch that would pick one takes 64 x 64 (32 KiB with BF16
  weights). Every shape gives the same bits.
- **Memory.** Nothing in the memory plan depends on the architecture. With the defaults a 6 GB card is refused
  (6,638 MiB needed with 5,500 MiB assumed free); with `--dense int8` it plans 674 expert slots
  (`decode::plan` tests `six_gigabyte_card`). The free memory of such a card is **unmeasured**.
- **Driver.** CUDA 12.9's cubins load on any driver for CUDA 12.x, but Gravel loads `cuEventElapsedTime_v2`, which
  arrived with 12.8, so the floor is 12.8 (driver 570), and Pascal's and Volta's last driver branch (580) has it.
  CUDA 13's cubins need a driver for 13.0. An older driver is refused at startup with both versions
  (`CudaError::DriverTooOld`, `KernelError::DriverTooOld`), also by `gravel doctor`.

### The second compiler

CUDA 13 compiles nothing below `sm_75`. `build.rs` compiles `sm_60` and `sm_70` with the nvcc of CUDA 12: the one
`GRAVEL_NVCC_LEGACY` names, which must report release 12.x, or else the first of `/usr/local/cuda-12.9`,
`/opt/cuda-12.9`, `/usr/local/cuda-12`, `/opt/cuda-12` and `%CUDA_PATH_V12_9%` (the Windows installer) that does.
Without one, the build stops and says so; `GRAVEL_CUDA_ARCHS` without `sm_60,sm_70` leaves them out on purpose, and the
binary then refuses those cards. CUDA 12 refuses host compilers newer than it knows, so it gets
`-allow-unsupported-compiler`; it compiles device code only (`--cubin`), so the host compiler's version does not
reach the cubins. The release workflow installs CUDA 12.9's compiler beside 13.5.

Every number about Pascal, Volta and Turing here that is not from NVIDIA's documentation is **unmeasured**, speed above
all: the FP32 path does 64 fused multiply-adds and 32 shuffles per lane where one instruction did the work.

### Verified

On 2026-12-16, RTX 5070 unless said, memory at 17,001 MHz, driver 620.85.02 (evidence in the milestone's artifacts):

- **Cubins.** Built from bf66b0e (before this change) and from the branch: of the 140 cubins of the six earlier
  variants, 139 are byte for byte the same; the one that differs is `sm_120a/emulation_check`, the test unit that
  gained the three checks below. So every engine kernel from sm_80 on computes exactly what it did.
- **The emulation check** (sm_120a): the six earlier checks and the three new ones (FP32 to BF16 in integer
  arithmetic, BF16 add and multiply through FP32), every input: 0 differ in all nine.
- **Parity with the portable path forced** (`GRAVEL_KERNELS=sm_120_fp32`, both cards, so that the tests that open two
  cards run): 57 passed, 45 failed. Every failure is a test opening the source checkpoint or the version 1 pack, both
  removed on 2026-12-14 (as for `g1`); none fails a comparison. The passing tests include the synthetic expert parity
  (`parity.rs`, 12 of 12), `batch.rs`, `parity_dense_wide.rs` and `parity_moe_wide.rs` on the real pack, with the
  tolerances of the native kernels. The five W4A4 tests say "skipped".
- **The 6 GB memory plan**: the two `six_gigabyte_card` tests pass (above).
- **`answer_bits`** natively and with `GRAVEL_KERNELS=sm_120`: the four hashes 2dd0db231aabee8d a8ceb242c59a7c3d
  067632fa8f7bed1b 7e59e7b9418ac93f both times, so the `sm_80` sources still compute the bits of sm_120a after the
  primitives moved into `native_base.cuh`.
- **The portable path against the native kernels**, `cpu_accuracy gpu-record --frozen` (six texts, 200 tokens of prompt
  and 128 greedy tokens each, BF16 dense weights), then `gpu-replay --frozen` of the same tokens, each forced.
  Natively: top-1 768 of 768, mean KL 0, largest 0, as it must be. With `GRAVEL_KERNELS=sm_120_fp32`: **top-1 722 of
  768 (94.0%), mean `KL(native || portable)` 0.0169 nats, largest 0.42** (per text 88.3% to 100%, mean KL 0.0015 to
  0.041; the first different top token as early as the third answer token). `--frozen` keeps the experts where the
  engine placed them at the start, as `answer_bits` does: without it the swaps follow the timing, the CPU runs other
  experts from run to run, and even a native replay gave top-1 99.1% and mean KL 0.0006.
- **Against the CPU reference's stored logits** (`gpu-positions`, 128 positions of two texts, each token forced):
  natively top-1 90.6% and 92.2%, mean KL 0.033 and 0.020; with `sm_120_fp32` 90.6% and 93.0%, mean KL 0.037 and
  0.024. The portable path is about as far from the reference as the native kernels are, and about as far from them
  as they are from the reference: its differences are those of another order of summation, amplified by the BF16
  rounding between layers, not an error that grows. Whether that is close enough for Pascal, Volta and Turing is the
  owner's call; no limit was set before the measurement.

## The build

`crates/gravel-kernels/build.rs` holds the one table of variants: name (the nvcc target), source directory, lowest
compute capability, whether it is an `a` target, and whether it has the FP4 tensor core.

| Variant | Sources | nvcc | Cubin runs on |
|---|---|---|---|
| `sm_60` | `sm_60` | CUDA 12.9, `-arch=sm_60` | 6.0 to 6.x |
| `sm_70` | `sm_60` | CUDA 12.9, `-arch=sm_70` | 7.0 to 7.x |
| `sm_75` | `sm_60` | `-arch=sm_75` | 7.5 |
| `sm_80` | `sm_80` | `-arch=sm_80` | 8.0 to 8.x |
| `sm_89` | `sm_89` | `-arch=sm_89` | 8.9 |
| `sm_90` | `sm_90` | `-arch=sm_90` | 9.0 |
| `sm_100` | `sm_100` | `-arch=sm_100` | 10.0 to 10.x |
| `sm_120a` | `sm_120` | `-arch=sm_120a` | 12.0 only |
| `sm_120` | `sm_80` | `-arch=sm_120` | 12.0 to 12.x |
| `sm_120_fp32` | `sm_60` | `-arch=sm_120` | 12.0 to 12.x, only when `GRAVEL_KERNELS` names it |

Each unit of each variant is one `nvcc --cubin` run (SASS only, no PTX: a card no variant runs on is refused rather
than JIT-compiled from PTX nobody tested). The runs share `NUM_JOBS` threads. `images.rs` is generated next to the
cubins: the table as `arch::VARIANTS`, and per unit a `KernelImage` with one cubin per variant, `None` where a variant
lacks the unit. Measured on this machine's E-cores: about 11 s of wall time per variant, 6 variants; the cubins are
36 MB in all (4.9 to 7.2 MB a variant), all embedded in the binary. With the four variants of `g2/older-archs` they are 85 MB (the FP32 path
unrolls into more code: 7.8 MB for `sm_60`, 12 to 16 MB for `sm_70`, `sm_75` and `sm_120_fp32`).

`GRAVEL_CUDA_ARCHS=sm_120a,sm_120` (a comma-separated list of names) builds only those variants, for faster local builds.
The binary then supports only those, and says so when it refuses a card. Release builds leave it unset.

The `sm_120a` cubins are byte for byte those of the single-architecture build before this change (all 23 units
compared with `sha256sum`), so the engine on 12.0 computes exactly what it did.

There is no `sm_86` variant: the `sm_80` cubin runs on 8.6, and a separate build would differ only in instruction
scheduling, which is **unmeasured**. Compute capability 11.0 (Thor) has no variant either; it is a line in the table
when someone can run it.

## Choosing at run time

`Context::new` reads the device's compute capability once and keeps it (`Context::compute_capability`). The engine's
`open_card` then asks `Variant::for_context`, so an unsupported card is refused at startup, before any memory is
planned, with its compute capability and the list:

```
no kernel variant runs on compute capability 5.2; this build has: sm_60 (compute capability 6.0 to 6.x); sm_70
(compute capability 7.0 to 7.x), from the sm_60 sources; ...
```

`gravel doctor` uses the same test. The choice: among the variants whose cubins run on the card, an `a` variant first,
then the highest minor version. `KernelImage::load` loads that variant's cubin.

`GRAVEL_KERNELS=<name>` forces a variant on every card, read once. It exists to run the portable code on the cards here:
`GRAVEL_KERNELS=sm_120` runs the `sm_80` sources, every primitive emulated, on a 12.0 card. A forced variant that does not
run on the card is refused like an unsupported card. It is not a setting of `gravel-settings` on purpose: it does not
change what the engine computes on a supported card (the emulated primitives give the same bits), only which code
computes it.

A peer card picks its own variant. Two cards of different architectures in peer mode compute an expert the same way,
because the W4A16 path is bit for bit the same everywhere; with `--prompt-fp4` both must have the FP4 tensor core, and
only the main card is checked at startup (the peer's `check_fp4` refuses at the first pass). Untested: this machine has
no mixed pair.

## Memory plan and tuning by architecture

Nothing in the memory plan is architecture-specific: VRAM comes from the card's free memory, expert slots from that.
The kernels' limits, from NVIDIA's tables:

| | 8.0 | 8.6, 8.9 | 9.0, 10.0 | 12.0 |
|---|---|---|---|---|
| Shared memory a block may opt into | 163 KB | 99 KB | 227 KB | 99 KB |
| Threads an SM holds | 2,048 | 1,536 | 2,048 | 1,536 |
| Registers an SM holds | 64 K | 64 K | 64 K | 64 K |

The largest opt-in of any kernel fits 12.0's 99 KB, which is also the smallest of all; `moe_wide`'s two blocks of 256
threads and 44 KiB an SM fit everywhere. The launch shapes never assume a number of SMs. So every variant runs with the
12.0 shapes and constants. Whether they are good there is **unmeasured**: the ring depths, `BLOCKS_PER_SM`, the wide
tiles' sizes, the expert ring and the n-gram and slot budgets were all measured on the 5070 and 5060 Ti only. The
emulated paths cost extra instructions (a bulk copy of 576 bytes becomes 36 `cp.async` per lane; E2M1 decode one or two
`prmt` instead of one `cvt`), also **unmeasured**. Per-architecture tuning, where measurement shows it pays, goes in the
variant's directory (`arch.cuh` constants) or in a host table keyed by `Variant`, never as a copy of another engine's
numbers.

## Tests

- `crates/gravel-kernels/src/arch.rs` unit tests: which variant runs where, the choice, the error text, one cubin
  per variant per unit.
- `crates/gravel-kernels/tests/arch.rs` (GPU): the card's variant, the compiled `GRAVEL_FP4_MMA` against the table,
  and the emulation check on sm_120a.
- `the_emulated_primitives_give_the_native_bits` (sm_120a): all 256 E2M1 bytes to FP16 and BF16, all 65,536 E4M3
  pairs (every byte in both lanes) to FP16 and BF16, and every pair of BF16 values for add and multiply, emulated
  against the instruction. A NaN lane matches any NaN lane in the BF16 arithmetic; no kernel reads NaN bits.
- Every parity test runs on whatever variant the card picks. `cargo test --release -p gravel-kernels -- --ignored`
  once plainly and once with `GRAVEL_KERNELS=sm_120` puts both the native and the portable code against the CPU
  reference. The W4A4 tests say "skipped" on a variant without the FP4 tensor core.
- `answer_bits` with `GRAVEL_KERNELS=sm_120` must give the same four hashes as without: the portable code computes the
  same bits through the whole model.
