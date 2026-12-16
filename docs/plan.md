# Gravel: a Qwen4-35B-A3B inference engine

## Context

Build `gravel`, a from-scratch Rust inference engine for one model only: **Qwen4-35B-A3B** with the NVFP4 quant `RadixArk/Qwen4-35B-A3B-NVFP4`, on **Blackwell (sm_120)**. Supporting only one model and one architecture lets us drop the generality that makes Basalt complicated. (The owner later widened the hardware: every NVIDIA architecture from sm_80 on, Windows, and Apple Silicon; see the decisions below. The model and quantization stay one.) Basalt is the reference for ideas, not code to fork.

The repository starts empty. AGENTS.md comes first.

### Decisions

| Topic | Decision |
|---|---|
| Inference modes | Single GPU with expert offload, and peer mode, in v1. Full-fit single GPU is **deferred**. |
| GPU architectures | **Widened by the owner on 2026-12-15**: every NVIDIA architecture from compute capability 8.0 on, one kernel variant each (`docs/spec/gpu-archs.md`). Only sm_120 runs here |
| Operating systems | Linux; **native Windows** (the owner, 2026-12-15, `docs/spec/windows.md`); **macOS on Apple Silicon through MLX**, with the CPU mode on arm64 (the owner, 2026-12-16, `docs/spec/macos.md`, in progress). Mac results are validated by KL and top-1 against the reference, and built on GitHub's macOS runner |
| AMD GPUs | **Added by the owner on 2026-12-16**: RDNA 2 and later through HIP/ROCm, Linux first (`docs/spec/amd.md`, in progress). OpenCL was rejected because it cannot reach the matrix cores. Validated by KL and top-1 against the reference by a card owner |
| CPU-only mode | **Added by the owner on 2026-12-14** ("It only makes sense to implement CPU mode"): `--gpu none` runs the same model from the same pack on the CPU alone, behind the same backend. Same single model shape, experimental, far slower than a card: `docs/spec/cpu-mode.md` |
| Quantization | **NVFP4 only** on NVIDIA and x86-64. Expert codes and scales come from the checkpoint unchanged, with no MXFP8, EXL3 or re-rounded experts. **One pack per platform** (the owner, 2026-12-16): Apple Silicon gets MLX's affine 4-bit and AMD int4 with group scales, each converted unchanged from a community checkpoint, so no platform decodes a format its hardware lacks. Never re-encoded from NVFP4 |
| Peer allocation | User-set percentage of experts per card, via `--peer-alloc MAIN,PEER` (see below) |
| Expert storage | All experts in RAM when they fit; otherwise a RAM cache of the hottest and the rest read from the pack on NVMe, via `--expert-ram auto\|all\|GiB` (`docs/spec/ssd-experts.md`) |
| N-gram table | On SSD by default, in every mode. In RAM with `--ngram-table ram` (the owner allowed it on 2026-12-13) |
| Drafting | **DFlash 2** as primary, MTP as second option |
| Other v1 features | Continuous batching, images, tool calling |
| Later | Video (interfaces reserved), full-fit mode |
| APIs | OpenAI, Anthropic, Prometheus `/metrics`, detailed console metrics |
| Command line | `gravel chat` (interactive TUI) and `gravel complete` (one request from parameters or stdin, no TUI) |
| Reasoning effort | `high` by default when a request doesn't set one, matching the official encoder. A request's own value always wins. |
| `unsafe` | Forbidden except in `gravel-sys` and `gravel-cpu`, with a `// SAFETY:` comment on every block |
| Licence | **MIT**. No personal name: the notice reads `Copyright (c) 2026 The Gravel Engine contributors`. |
| Toolchain | Pinned to the latest stable, **Rust 1.100.1** |

### Measured facts this plan relies on

**Machine**

| Item | Value |
|---|---|
| GPU 0 | RTX 5070, 12 GB, PCIe x16 |
| GPU 1 | RTX 5060 Ti, 16 GB, **reads x4 of a possible x8** (idle reading, recheck under load) |
| GPU peer-to-peer | **Not supported** (`topo -p2p` = NS), so peer traffic must go through host memory |
| BAR1 | 16 GiB on both cards |
| CPU | i9-12900KS with AVX2 and AVX-VNNI, **no AVX-512** |
| RAM | 31 GB |
| Storage | NVMe. A rotational disk must be refused for the n-gram table and for experts on the SSD |
| Toolchain | CUDA 13.5, nvcc |

**Checkpoint** (from the safetensors headers; 46.86 GB total)

| Component | Size | Format |
|---|---|---|
| Routed experts (10,240) | 16.875 GiB, 1.6875 MiB each | NVFP4 codes + E4M3 scales + F32 `input_scale` |
| GDN | 1.884 GiB | BF16 |
| Embeddings / output head | 0.947 GiB each | BF16 |
| Hyper-connections | 0.639 GiB | BF16 |
| QSA | 0.532 GiB | BF16 |
| Shared expert, router, PLE (non-table) | 0.313 GiB | BF16 |
| **Dense total** | **about 5.26 GiB** | |
| MTP | 1.599 GiB | BF16 |
| Vision | 0.832 GiB | BF16 |
| N-gram table | about 20.5 GB (160,003,584 rows × 128 values) | FP8, one F32 scale |
| DFlash 2 (separate repo) | 0.74 GiB | BF16 |

Each token reads 16 n-gram rows of 128 bytes.

### Estimated capacity

These are calculated, not measured. They reserve about 1 GiB for KV and scratch at small contexts.

| Configuration | Experts in VRAM |
|---|---|
| Offload, 5060 Ti alone | about 5,400 (53%); the other 4,800 or so use about 8.1 GiB of pinned RAM |
| Offload, 5070 alone | about 3,000 (29%) |
| Peer, either card order, default allocation | all 10,240, so RAM spillover only happens here if `--peer-alloc` asks for it |

## Performance targets

These are the v1 acceptance targets, on the NVFP4 quant:

| Workload | Target |
|---|---|
| Prefill | **16,500 tok/s** |
| Decode, prose | **268 tok/s** |
| Decode, structured output | **630 tok/s** |
| Decode, code | **350 tok/s** |

**Assumed conditions (correct these if you meant something else):**
- **Memory overclock:** both cards run their memory at about 34 Gbps instead of the stock 28, deliberately (the owner's choice). The targets and every measurement in this repository assume it. At stock clocks, bandwidth-bound work would be about 18% slower.
- **Hardware:** peer mode on this machine, on the best-performing card order and `--peer-alloc`, with the 250 W and 180 W stock power limits.
- **Decode:** DFlash 2 on, one request at a time, default sampling (T=1.0, top-p 0.95, top-k 20), n-gram table on SSD.
- **Prefill:** cold 64K-token prompt, one request.
- **Result:** median of A-B-B-A runs from a fixed prompt set that we check into the repo. The code workload is new, since Basalt's suite has conversation, structured and prose but no code test.

**How far these are from existing numbers.** Basalt community runs on one 5060 Ti (mixed versions, some overclocked) reached:

| Workload | Basalt, one 5060 Ti | Our target |
|---|---|---|
| Prefill, 64K | 3,984–10,542 | 16,500 |
| Prose | 113–174 | 268 |
| Structured | 308–461 | 630 |
| Code | not measured | 350 |

Its one peer result on this model, on 2×5060 Ti, was about 9,000–11,500 tok/s prefill and lower decode than one card. Published Basalt speeds also mostly read the n-gram table from RAM, while we use SSD for the targets. So these targets require real gains over the current state of the art on similar cards, and nothing here shows yet that they are reachable.

**Tracking:** `gravel bench` prints each workload against its target from M3 onward. If projections at M3/M4 show a target is out of reach, I'll report that with the measured bottleneck rather than wait until M8. Int8 dense rows (non-expert weights only) are the first lever to try, along with KV format and the window policy.

## Peer allocation

`--peer-alloc MAIN,PEER` (also in the config file) sets the percentage of the 10,240 routed experts held by each card, for example `--peer-alloc 35,65`.

- **Placement:** the hottest experts go to the main card, the next hottest to the peer, and any remainder to RAM. So `30,50` puts the remaining 20% in RAM.
- **Fixed counts:** adaptive swaps change which experts sit on each card, never how many.
- **Validation:** totals over 100, or a share that doesn't fit its card after dense weights, KV and scratch, are refused at start with the numbers. Nothing is adjusted silently.
- **Default when unset:** the main card fills first, then the peer, then RAM.
- **Shares set where an expert runs, not where it is stored.** RAM holds a copy of every expert whatever the shares are, when they fit (`--expert-ram`); otherwise the hottest, the rest on the SSD (see below).
- **Visibility:** the start line prints the percentage, count and GiB per tier, and `/metrics` exposes the same as gauges.
- **Reduced testing need:** this flag replaces any test-only cap, because RAM spillover can be exercised directly.
- **Benchmarks:** `gravel bench` can sweep allocations to find the best split for a given card order.

## Expert storage

Expert weights never change, so copies can't go out of date. Basalt uses the same design by default, and we adopt it in offload and peer mode:

- **RAM holds every expert** (16.9 GiB) by default when they fit, pinned and mapped for both cards (`PORTABLE | DEVICEMAP`). Otherwise RAM holds a cache of the hottest experts and the rest are read from the pack on NVMe (`--expert-ram`, `docs/spec/ssd-experts.md`). Startup refuses with the numbers if even the minimum does not fit.
- **VRAM holds copies.** Evicting an expert is free, and a swap is a single copy in over that card's own link. Without the RAM copy, moving an expert between cards would mean copying it out and back in, since the cards have no peer-to-peer access.
- **The CPU can run any expert,** so a late or failed peer reply always has a fallback.
- **Spare VRAM on the peer holds second copies of main-card experts.** In peer mode the two cards have room for about 1,800 to 2,000 more than the 10,240 experts (calculated, at small contexts). Basalt copies the main card's coldest, so growing KV doesn't push experts out to RAM. Copying hot experts, so either card can run them and balance the load, is worth comparing in M8.
- **Mapped does not mean computed over PCIe.** Kernels read weights from VRAM. An expert read over PCIe takes at least about 250 µs on the 5060 Ti (1.77 MB at 7 GB/s), against 36 to 51 µs on the CPU.
- **Open for M3: one layout or two.** The fast GPU kernels want tiled weights and the CPU kernels read the checkpoint's row layout. Two copies don't fit in 31 GB, so either the CPU kernels learn the tiled layout or each copy-in is rearranged on the GPU. Measure both.

## Architecture

```
crates/
  gravel-sys        CUDA driver API, NVML, mmap, pinning, O_DIRECT/io_uring (unsafe allowed)
  gravel-cpu        AVX2/VNNI NVFP4 kernels, worker pool (unsafe allowed)
  gravel-kernels    build.rs runs nvcc on kernels/nvidia/common/*.cu for each architecture in kernels/nvidia/<arch>/ and embeds the binaries
  gravel-model      constants, .gravel pack format, converter, CPU reference model
  gravel-tokenizer  tiktoken BPE, Qwen4 chat protocol, think/tool-call parsing
  gravel-core       sessions, decode and prompt pipelines, tiers, drafters, sampling, slots
  gravel-metrics    lock-free counters and histograms, console and Prometheus output
  gravel-server     HTTP/1.1, OpenAI, Anthropic, /metrics
  gravel            binary: convert, serve, bench, doctor
kernels/nvidia/      CUDA C++ with inline PTX, one folder per architecture
tests/golden/       reference vectors
```

- **Kernels are not Rust.** PTX tensor-core instructions need `asm!` on nvptx, which is nightly-only and conflicts with a pinned stable toolchain. So kernels are CUDA C++ compiled by nvcc for `sm_120a`, loaded through the driver API. The host engine is all Rust. `#[repr(C)]` parameter structs generate the kernel header, and a test catches any drift.
- **One compile-time shape.** Dimensions are constants (40 layers, H=2048, 256 experts, top 8), with no generic paths to dispatch through.
- **HTTP is synchronous**, thread per connection, using `httparse`. This gives exact control over SSE flushing and client-disconnect detection, without an async runtime.
- **`.gravel` pack**, built by `gravel convert`: one file containing the 124,348 source tensors (124,267 from the checkpoint, 81 from DFlash 2) in page-aligned sections with checksums, and the n-gram table merged from 128 shards into one array. Expert codes and scales are preserved byte for byte.

## Basalt ideas: what we adopt and where we aim to improve

| Area | Adopt | Improve (evidence) |
|---|---|---|
| Kernel structure | Captured graphs, dependent launches, device-side routing | Single-shape kernels instead of an 86 KB multi-shape MoE tail. Basalt's own comments there have gone stale. |
| Expert math | Decode: E2M1 decoded in registers with FP16 activations. Long prompts: native FP4 tensor core (`mxf4nvf4`) | Measure the crossover on our hardware instead of copying the 1,024-token threshold, which Basalt doesn't explain |
| Dense weights | | Start with the checkpoint's BF16 weights. Add int8 rows (Basalt's approach) only if measured speed justifies the precision cost. |
| N-gram table | `O_DIRECT`, issuing reads as soon as the token is known, a set-associative row cache | Keep the checkpoint's FP8 rows rather than IQ4_NL, with no second rounding. Benchmark `pread` against io_uring and keep the winner. |
| Tiers | Ranked placement, decayed heat, async swaps | Explicit pinned-memory accounting that reports or refuses at start (Basalt #2166: pinned tier varied from 8.5 to 24.5 GiB on identical flags). Tune swap constants by measurement, since Basalt's own defaults conflict between code and docs. |
| Peer mode | Mapped ring buffers with doorbells, deadlines, overflow to CPU | **Main performance goal.** Community runs put Basalt peer on 2×5060 Ti at 180 tok/s against 228–339 for one card, on mixed versions. Batch per window to reduce round trips. |
| GDN state | Keep committed state untouched during speculation; replay accepted tokens on commit | Same design, with layout tailored to this model's fixed shape |
| Batching | Slots, admission by memory, preemption by moving cells to RAM | Per-slot RNG isolation tests (Basalt #2155: wrong tokens with temperature above 0 in batches). No assumptions about SM count (Basalt #2174: pruning collapses below 64 blocks, and the 5060 Ti has 36 SMs). |

We write our own code. Several Basalt kernels derive from Apache-2.0 projects (Infernix, NInfer). If anything is ever adapted, its notice goes in `notices/`.

## Drafting

- **DFlash 2:** 5 causal layers with a sliding window of 2,048 tokens, fed by target layers 19, 23, 27, 31 and 35. It proposes 7 tokens per pass. RadixArk reports a pooled acceptance length of 4.35 at T=1 and 4.66 greedy.
- **MTP:** one QSA layer using the 8192-wide hidden state before the mixer. Selectable as an alternative.
- **Window sizing:** DFlash 2 has **no confidence head**, which I checked in its tensor list. So we take DSpark's scheduling idea and feed it from data: an online table of acceptance by proposal position and selector margin, combined with measured round time per window size, picks the window (1–8 tokens) with the highest expected tokens per millisecond.
- **Correctness:** greedy output must be bitwise identical with drafting on or off. Sampled output must keep the model's distribution, checked statistically.
- **DSpark later:** no public Qwen4 DSpark checkpoint exists today. The `Drafter` interface leaves room for one.

## Metrics

**Console:** a placement summary at start, a line per request, and a periodic summary covering:
- tok/s (decode and prompt), time to first token
- acceptance rate and average accepted tokens per window
- tier hit rates, swaps, n-gram latency and cache hits
- slot usage, GPU power, clock and memory

**`GET /metrics`** (Prometheus text format, `gravel_*` names, bounded label sets):

| Group | Metrics |
|---|---|
| Requests | Counts by API and outcome, tokens, queue time, TTFT, inter-token latency |
| Pipeline | Prompt and decode throughput, window duration by size, per-stage histograms |
| Drafting | Proposed and accepted tokens, by position, by drafter |
| Experts | Hits by tier (main, peer, RAM), swaps, bytes moved, deadline misses, peer round-trip time, predicted copies and those used by card |
| N-gram | Read latency, IOPS, queue depth, cache hit rate |
| Memory | VRAM by purpose, pinned RAM, KV cells, prefix-cache hits |
| GPU (NVML) | Utilization, power, clocks, temperature, PCIe throughput |

Always-on counters must cost under 1%, measured with metrics on and off. Per-layer GPU timing changes the timing it measures, so it runs only under `--profile`.

## Command line

- **`gravel chat`:** a terminal UI for multi-turn chat, with streamed text, collapsible reasoning, token and speed figures, and cancel.
- **`gravel complete`:** one request, for scripts. The prompt comes from an argument or stdin, the answer goes to stdout and everything else to stderr. It never opens a TUI.
- **Two sources, one code path:** both commands use the `Backend` trait. `--url` attaches to a running `gravel serve`, which matters because a server already holds the VRAM. Without it they load the engine in-process, once M3 provides one. Until then that form is refused with a clear message.

## Milestones

Each one has a gate that must pass before the next begins.

| # | Work | Gate |
|---|---|---|
| **M0** | AGENTS.md, CLAUDE.md, LICENSE, `git init`, install rustup, workspace lints, download checkpoints | Empty workspace passes `build`, `test`, `clippy -D warnings`, `fmt --check` |
| **M1** | Pack converter and scalar CPU reference model from the forward-pass spec | Matches golden logits from HF transformers on a tiny random-weight model; real-checkpoint comparison below |
| **M2** | `gravel-sys`, kernel build, `gravel-metrics`, FP4 and E2M1 primitives | Each kernel matches the CPU reference on both cards; microbenchmarks recorded |
| **M3** | Offload mode decode: all 40 layers, SSD n-gram, CPU expert tier, learned profile, adaptive swaps. QSA kernel with FlashAttention as a measured option (see below) | Rounding-noise baseline measured first (see below), then top-1 and KLD against the reference judged by it; tok/s compared with Basalt on this machine in A-B-B-A runs; FlashAttention measured and kept or dropped on the evidence |
| **M4** | Fast prompt path, FP4 crossover measurement, checkpoints and prefix reuse | With every expert resident, prefix-reuse output is bitwise equal to a sequence that ran the same pieces without going back, and to a cold run wherever both cut the prompt alike (`docs/spec/prefix-reuse.md`); prompt speed recorded |
| **M5** | Tokenizer, chat protocol, OpenAI and Anthropic endpoints with streaming and tools, `/metrics`, console, `gravel chat` and `gravel complete` | Official OpenAI and Anthropic SDKs work end to end, including tool calls and client disconnect |
| **M6** | DFlash 2 (first read its exact forward pass in SGLang), MTP, window policy | Greedy output bitwise identical with drafting on or off; distribution test passes; acceptance near RadixArk's figures on comparable prompts |
| **M7** | Continuous batching | Greedy batch output equals solo output when placement is frozen; temperature above 0 clean across slots; load test up to the slot limit |
| **M8** | Peer mode, in both card orders, `--peer-alloc`, RAM spillover, allocation sweep | Each peer expert's rows match the main card's bitwise; greedy output identical with placement frozen; compared with offload mode on the same main card; **all four performance targets measured and reported** |
| **M9** | Images: vision tower and preprocessor, loaded on demand | Golden embeddings match; OpenAI and Anthropic image requests work |
| **M10** | macOS on Apple Silicon: MLX backend, macOS platform layer, CPU mode on arm64 (NEON) (the owner, 2026-12-16) | `macos.yml` passes on GitHub's macOS runner; KL and top-1 against the reference on a real Mac |
| **M11** | AMD GPUs through HIP: gfx10.3, gfx11, gfx12 variants, kernels shared with `kernels/nvidia/common/` where possible (the owner, 2026-12-16) | `amd.yml` builds every AMD variant; KL and top-1 against the reference on a real AMD card |

If peer mode doesn't beat offload mode, we report that plainly and don't make it the default.

### KLD baseline for rounding noise (M3, before the first whole-model comparison)

The real model is sensitive to harmless rounding: one softmax rounding fix moved its logits by up to 1.69 and changed 1 of 60 top-1 tokens. Without a baseline, a KLD figure can't tell a kernel bug from noise.

- **Method:** run the CPU reference on the real NVFP4 weights with the input tokens fixed, once unchanged and once per harmless variation, and compare each variation with the unchanged run.
- **Variations, one at a time and then together:** a different choice among tied experts and tied indexer groups, a different summation order in fp32 dot products, and a different order for adding expert outputs. Seeded, with several seeds each.
- **Report:** mean, median, p99 and worst KLD per token, and top-1 agreement, for each variation, with prose and code separate. Break top-1 changes down by the reference's margin between its first two tokens.
- **Size:** the reference takes about 10 s per token, so start with about 128 tokens each of prose and code, and state the uncertainty. Extend it once a verified GPU path is fast enough.
- **Use:** fix the M3 pass limits from this baseline and write them here before looking at any kernel's result. A kernel above the limits is treated as a bug until explained.
- **Seeds, fixed before any rounding result existed:** 5 per text to start. That is enough if the 95% interval of the mean KLD over seeds is within ±25% of the mean, for prose and code separately. Otherwise add seeds up to 10 and report the interval reached. The limits are checked against the 1,024-token runs too, because two texts of 128 tokens are a small sample.
- **What the limits cover:** the mean KLD and top-1 agreement first. p99 is a looser check, because it rests on about 6 values here. They come from the rounding variations only; the tie-order variation is reported separately, since a kernel that breaks ties differently has a bug.
- **It does not replace per-operation checks.** Noise can hide a small bug in a whole run, so each kernel is still compared with the reference on identical inputs, allowing one BF16 step next to a midpoint.
- **It is not a quality measure.** It says how far apart two correct runs can be, not how close NVFP4 is to the BF16 model.

### Expert execution in M3

From `docs/spec/kernel-measurements.md`, in order of measured benefit:

1. **One launch per layer for all its experts.** One launch per expert tops out at about 150 tok/s on experts alone (calculated), below every decode target. Grouping 16 gives 4.9x on the 5070 and 2.9x on the 5060 Ti.
2. **Tile-major weights in VRAM**, a further 1.5x and 2.0x. The pack stays as it is. Measure what rearranging costs at load and during swaps.
3. **Decode in windows.** 8 tokens cost 2.0–2.7x the expert time of 1 (calculated).
4. **Swaps must adapt quickly.** Expert heat learned from one text gave only a 21–35% hit rate on the other, while LRU gave 91–95%. Both come from 64-token traces, too short to size tiers, so trace longer texts first.

### FlashAttention in the QSA kernel (M3 option)

**Result:** the FlashAttention-style kernel was kept. It is faster for windows of 1 to 8 rows on both cards (1.02 to 1.53x, a few µs per layer) and for prompt chunks on the 5070 (1.22 to 1.54x), but 6 to 18% slower for prompt chunks on the 5060 Ti. It is also further from the BF16 reference per row, 0.29 to 0.38% against 0.05 to 0.08% for plain attention. The plain kernel is in commit `7017984`. **Revisit it** if the whole-model KLD points at attention, and in M4 for prompts on the 5060 Ti. The text below is the original plan.


Build the QSA kernel with a plain attention baseline first, then a FlashAttention-style tiled version, and keep whichever the measurements support. AGENTS.md's single-target approach means only one survives.

- **Why it may gain little:** QSA attends to at most 2,051 cells per query, so the matrix is already small in decode.
- **Where it may help:** prompt reads, where many queries hit selected cells, and long contexts.
- **Measure, A-B-B-A on both cards:** attention stage time at window sizes 1–8 and on prompt chunks, at contexts around 8K, 64K and 262K, plus VRAM used and the effect on whole-pipeline tok/s.
- **Correctness:** check output against the CPU reference, which follows HF's eager path. HF's `sdpa` differs from eager in BF16 by up to about 5% of the largest logit on the tiny model, so rounding order matters. Report any difference as KLD and top-1.

## AGENTS.md

**Translated to English and kept:**
- Permissive-only third-party rule, with notices in `notices/`
- No secrets in commits; never print tokens
- No push, publish or deploy without an explicit request; commit only when asked
- Rust edition 2024, pinned toolchain, clippy `pedantic` plus `unwrap_used`, `expect_used`, `print_stdout`, `missing_docs_in_private_items`
- `too-many-arguments-threshold = 2` with `self` counted, using tuples or parameter structs
- Doc comments on every item, including private ones
- No `else if`, early returns, iterators over manual loops, blank line after a block
- `anyhow` only in the command layer, `thiserror` elsewhere
- stdout through `writeln!`, logs through `tracing` on stderr
- Unit tests at the end of each file, one `mod` per function tested; tests never use the network
- Conventional Commits in English, title line only, no `Co-Authored-By` trailer
- The "verify before saying you're done" section, rewritten with this project's commands
- Still-relevant pitfalls: moved-repo fixture paths, zsh quirks, compiling tests after mechanical renames

**Changed:**
- All documentation and conversation in English
- The MIT licence and the contributors notice above
- `unsafe` exception for the two named crates

**Removed:** everything that only concerns other projects.

**Added, short and specific:**
- Target model and architecture only
- Kernel parameter-struct rule, since C++ kernels sit outside Clippy
- Performance claims need A-B-B-A evidence, and odd numbers get flagged
- `.gravel` format changes bump its version
- Gitignored locations for checkpoints

`CLAUDE.md` will contain exactly `@AGENTS.md`.

## Verification

```sh
cargo build --release
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
gravel doctor                                    # cards, driver, kernels, pack checksums, SSD, memory
gravel bench --mode offload --gpu 1              # also on GPU 0
gravel bench --mode peer --gpu 0,1 --peer-alloc 35,65   # also 1,0 and other splits; prints results against targets
gravel serve --mode offload --gpu 1 --pack models/qwen4-35b-a3b.gravel
curl -s 127.0.0.1:8080/metrics
```

**Correctness comes from three references:**
1. HF transformers golden logits on a tiny random model, which is quick and runs in the test suite.
2. The Rust CPU reference on the real NVFP4 weights.
3. HF transformers on the real BF16 weights for a short prompt, used for KLD. Whether this fits in 31 GB of RAM via lazy loading is unproven, and Basalt's published KLD figures are the fallback for comparison.

Benchmarks record the commit, power limit, clocks, context size and prompts, and report run-to-run spread.

## Known risks

- **Peer mode cost is mostly latency, not bandwidth.** Peer experts run on the peer card and read weights from its own memory. A layer sends one 4 KB input row per token and gets back one summed row of up to 8 KB. Measured with both cards busy, that round trip through mapped memory takes 10–11 µs for 1 token and 39–49 µs for 8, so 40 layers add up to 1.55–1.97 ms per 8-token window. Part of it overlaps with the main card's own experts. M8 may still not beat offload.
- **The CPU tier is small.** Measured with other jobs running: one cold expert takes 36–51 µs on 8 P-cores and system RAM bandwidth (39–50 GB/s) is the limit, so more threads don't help. At 3 ms per token, or 75 µs per layer, that is 1 to 2 cold experts of the 8 each layer needs. Tokens that share an expert are cheap (8 tokens on one expert took 75–120 µs), so offload mode depends on hit rate and on window batching. Not yet confirmed on an idle machine or with GPU copies competing for RAM.
- **N-gram reads cost more than one layer.** A 16-page batch, one token, takes 170–184 µs at p50 and up to 455 µs at p99.9 through io_uring. A window of 8 tokens needs up to 128 pages, and only the embedding and layer 0 hide the wait, so the row cache and early reads for drafted tokens matter.
- **Dense BF16 weights can't meet the structured target.** One window reads about 4.6 GB of them: 5.9 ms on the 5070 and 8.9 ms on the 5060 Ti at measured peak bandwidth (calculated), against about 6.9 ms per window in total at 630 tok/s. M3 therefore builds every dense kernel for BF16 and for int8 rows, and measures the KLD cost of int8.
- **Basalt comparisons aren't like for like:** its pack uses different dense and n-gram formats, so speed and KLD have to be compared together.
- **Not yet read:** DFlash 2's exact forward pass (M6), and the vision preprocessing details (M9). The text-decoder spec is from transformers source, but its multi-token GDN form is only inferred to match single-step GDN mathematically, not bitwise.
- **Scale:** this is a large build, and M3 is the point where real feasibility and speed become known.

## M5 wiring notes (engine, tokenizer and server)

- **All generated tokens go through `gravel_core::response::ResponseEvents`.** Non-streaming requests get their result from `ParsedResponse`, never from stream events: `ToolCallAborted` with `StreamedArgumentsRevised` (a repeated key with a different value, or a streamed string that never closes) is a call `ParsedResponse` keeps. Tested through the real server in `crates/gravel-core/tests/tool_call_forms.rs`.
- **Indexes:** aborted calls keep theirs, so later ones can have gaps. Streams end at the first abort, so clients never see a gap, and `streams_still_fail_a_call_whose_fragments_were_wrong` holds this at the framing level.
- **Tools and arguments:** use `ToolDefinition.raw` via `JsonValue::parse`, and pass `ToolCall.arguments` as `JsonValue::String`, unparsed.
- **Effort:** leave it unset for the encoder's `high`. API `medium` maps to `high`.
- **Late values:** tools with no schema, and non-string values, send nothing until the parameter closes. Clients see a pause; keep-alive frames hold the stream open.
- **Running token counts:** streams report usage only at the end, so `gravel chat` estimates live tok/s from text length (marked `~`) and a stopped answer never gets a real count. Add the standard `continuous_usage_stats` stream option; the client already reads usage from any chunk.
- **`/v1/completions` refuses `reasoning_effort`,** because raw completions have no reasoning.
- **The engine is wired in `gravel_core::backend`.** One thread loads and owns the engine and runs one request at a time; up to 32 more wait, and further ones get an overload error. Tests put scripted tokens behind its `Runner` trait, so they need no card.
- **Refused for now, by name:** `tool_choice` of `required` or a named tool, response formats other than text, images, and continuing a last assistant message. So is a token limit that doesn't fit the context together with the prompt.
- **A reasoning budget is enforced** by making `</think>` the next token once it is spent.
- **A disconnect cancels the request, unless the stream is resumable.** The SDKs stop a generation by closing the connection, so going on is opt-in: `x-gravel-resumable: true` on a streaming request of either API. The answer then goes into a buffer (`replay.rs` in `gravel-server`) with numbered events, and the `x-gravel-stream` response header has its id. `GET /v1/streams/{id}` with `Last-Event-ID` sends what was missed and follows live, and `DELETE` stops it. After 5 minutes without a reader the generation is cancelled, or the finished answer forgotten. Finished answers take at most 64 MiB, and a restart loses them all. `gravel chat` and `gravel complete` ask for it with `--resumable`: they then reconnect for up to 30 s without news, and send the `DELETE` whenever they give up an answer, also on the way out.
- **Still missing in `/metrics`:** n-gram read latency (the engine's histogram has other buckets) and the per-stage times. Expert and n-gram counters are published when a request ends, not during it.
