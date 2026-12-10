# Basalt design notes

A reading of `jesdga95/basalt` (MIT, C++/CUDA), the existing engine for this model. Paths are in that repo. Use it for
ideas and evidence; do not copy its code. Sections marked *inference* are not stated by the repo.

## NVFP4 on sm_120

| Path | Execution | Evidence |
|---|---|---|
| Prompt, T ≥ 1,024 | Inline PTX `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`; activations rounded with `cvt.rn.satfinite.e2m1x2.f32` (W4A4) | `src/prefill/moe_fp4.cu`, `fp4_dense.cu` |
| Decode tiles | E2M1 decoded in registers (`cvt.rn.f16x2.e2m1x2`) times the scale, then `mma...m16n8k16.f32.f16.f16.f32` with FP16 activations | `src/kernels/cuda/expert_tile.cuh`, `expert_tma.cuh`, `moe_tile.cu` |

Translation units using FP4 instructions build for `120a-real`, since `cvt...e2m1x2` exists only on `-a` targets. Tensor
maps use `SWIZZLE_64B` for codes, none for scales, `128B` for output, with L2 promotion for weight codes in `fp4_dense.cu`.
`moe_fp4.cu` uses `SWIZZLE_NONE` with software bank-swizzled activations per 64-token tile. Basalt links statically through
nvcc with no runtime loader. Graphs are captured at load, with two warm passes at start, so a first request pays no lazy load.

## Expert tiers

- Rank order: main-card homes, RAM head that main-card slots copy, peer homes, rest of RAM.
- Profile: 5 u32 header (`1, 40, 256, 10240, 10240`), 10,240 `(u16 layer, u16 expert)` pairs, an unused i32 table. Learned
  from a run: resident first, decayed heat, prior rank.
- Adaptive swap pairs hottest non-resident with coldest resident from decayed counts. A round takes three windows: copy out,
  copy in on a side stream, use. `landed` words keep kernels off a blob in flight. Its constants conflict between code and docs,
  so measure ours.
- CPU tier: `vpsignb`/`vpmaddubsw`/`vpmaddwd`, or `vpdpbusd`/`vpdpbssd` with VNNI, each block decoded once across tokens. Pool
  is a flat batch with a CAS on `epoch|n|index`, the host joins the drain, parked workers spin then sleep. On hybrid CPUs it
  uses P-cores minus one plus half the E-cores. Memory pinned with `cudaHostRegister(Portable|Mapped)`, `mlock` as fallback.
- Peer: a route kernel writes the ring and rows to mapped host memory and rings doorbells; the peer's persistent kernel polls
  and writes rows to mapped memory, then a `done` word. Bounded waits, abort records and overflow to the CPU pool.
- A one-card PCIe share cost 8–18% and was removed for lone requests: "the copy waited on the routing and the experts waited
  on the copy."

## N-gram path

`O_DIRECT` with a pool of blocking `pread` threads, one 4 KiB read per row, 16 per token. Cache of 1,048,576 rows, 8-way
set-associative. Reads are issued as soon as the token id is known and collected before layer 1, so only the embedding and
layer 0 hide them. A prefetch ring covers drafted tokens. Collect spins 2,000 µs, then sleeps. A keep-alive read counters SSD
low-power stalls.

## Decode

One captured graph per window size, plus one per batch composition up to 128. Programmatic dependent launches, device-side
routing, fixed device addresses for inputs. Device kernels spin with `__nanosleep` on acquire loads. A window appends K/V and
leaves GDN state untouched; `commit(n_keep)` replays kept tokens, restores the indexer tail from a snapshot and re-appends
accepted keys; rejected cells are overwritten.

## Prefill and batching

FP4 fused path groups on the GPU, avoiding per-layer sync. Non-resident experts stream through a pinned ring. Slots map memory
on first position, admission is by pool pages and FCFS, preemption moves the newest slot's cells to RAM.

## Reported weaknesses

- Peer on 2×5060 Ti decoded 180 tok/s, against about 228–339 for one card (mixed versions). Peer stops loading between 393K and
  458K context (#2183).
- #2155: temperature above 0 with batching gives wrong tokens in 1–5 of 8 slots on a 5060 Ti.
- #2174: verify-head pruning collapses below 64 blocks; the 5060 Ti has 36 SMs (#2143).
- #2166: pinned tier varied from 8.54 to 24.49 GiB on the same flags.
- #2177: MTP head is about 85–96 µs per step, about 4.6% of a window on a 5080.

## Community figures, NVFP4 on one 5060 Ti (mixed versions, some overclocked)

Decode 227.6–339.1; conversation 136–207; structured 308–461; prose 113–174; prefill 64K 3,984–10,542 tok/s.
