# Kernel measurements: what limits cold experts, and what it means for decode

**Calculated** means worked out from measured numbers. **Inferred** means an explanation the experiments fit but do not prove.
Everything else is measured on this machine.

**Conditions.** RTX 5070 (48 SMs, 250 W limit) and RTX 5060 Ti (36 SMs, 180 W limit), stock settings. Memory clock 16801 MHz
under load on both, median graphics clock 3020 to 3067 MHz and 2775 to 2827 MHz. Other agents were using the CPU (load average
1.5 to 13). Most figures are the median of 5 samples. Weights are real experts from the pack, activations are synthetic.

**Runs.** Run 2 of every section is at commit `6ff676d`, except the second `tiled` run and the pointer chase (one valid run), which
used the same sources just before they were committed. Run 1 of `dram`, `loads`, `launch`, `group`, `layout` and `sweep` predates the
upload fix described at the end. The median row differs by 0.1 to 1.7% between runs; exceptions are under "Odd results".

```sh
cargo run --release -p gravel-kernels --example cold_limit -- all
cargo run --release -p gravel-kernels --example route_trace -- models/reference-logits/routing-trace 64
python3 tools/route_stats.py models/reference-logits/routing-trace/routing.jsonl
python3 tools/expert_limit_calc.py ROUTING_JSONL TILED_OUTPUT EXCHANGE_OUTPUT
```

## Answer

The cold rate of about 40,000 experts/s is **not a memory bandwidth limit**. It comes from launching one expert at a time: a gate+up
launch at up to 8 tokens is only 32 warps, each waiting for its loads at every step, so most of the card is idle. Many experts in
one launch, with each thread's weights contiguous, gives 5.7 to 7.2 times the rate at 16 experts per launch.

| Whole expert, FP16 path, T=8, cold, experts/s | 5070 | 5060 Ti |
|---|---|---|
| One expert per launch, row-major | 40,100 | 38,600 |
| 16 per launch, row-major | 194,000 to 196,000 | 110,000 |
| 16 per launch, tile-major | 287,000 | 222,000 |
| 64 per launch, tile-major | 353,000 | 224,000 |

## Hypotheses

| | Verdict | Evidence |
|---|---|---|
| H1 DRAM bandwidth | Not the limit of serial launches; close to the ceiling for large groups | Peak read 784 and 522 GB/s, against about 71 and 68 GB/s used by serial launches |
| H2 L2 | Real, worth 1.34 times, not the main limit | About 54,000 and 51,700 experts/s up to 16 experts (27 MiB); 40,100 and 38,600 from 32 experts (54 MiB) |
| H3 Kernel loading | Main cause, with H5 | On the FP16 path, removing the `mma` saves 0.6 to 1.5% of cold time; tile-major weights give 2.2 to 3.1 times on gate+up |
| H4 Launch and sync | Not the limit | One graph of 128 launches against queued launches: +0.4 to +1% in run 1, +4 to +5% in run 2 |
| H5 Parallelism | Main cause, with H3 | 16 experts per launch: 4.9 times (5070) and 2.9 times (5060 Ti) with no layout change |
| H6 Test artefact | No | Flat from 54 MiB to 4.9 GiB (5070) and 9.7 GiB (5060 Ti), in order or shuffled, with real bytes |

### H1: device memory bandwidth

Plain global loads, 6 GiB buffer, GB/s:

| | 5070 | 5060 Ti |
|---|---|---|
| Peak | 784 | 522 |
| 1 block of 256 threads, 4 / 8 / 16 B | 3.8 / 7.1 / 13.3 | 3.4 / 6.5 / 12.3 |
| 1 block per SM, 256 threads, 4 / 8 / 16 B | 182 / 340 / 601 | 133 / 250 / 436 |
| 4 blocks per SM, 256 threads, 4 / 8 / 16 B | 642 / 779 / 782 | 463 / 520 / 523 |
| 1 block of one warp per SM, 16 B | 79 | 58 |
| 4 blocks of one warp per SM, 1 KiB stride, 8 / 16 B | 72 / 144 | 37 / 74 |

Throughput follows the accesses in flight. One warp per SM reaches about a tenth of the peak, and that is how serial expert launches
run. The cards' nearly equal serial rate is not a shared bandwidth limit, since their peaks differ by 1.5 times. *Inferred:* it is
nearly equal because both are latency bound and their latencies are close.

### H2 and H6: cache, translation and working set

Pointer chase, one thread, 128-byte lines, ns per hop:

| | L2 hit | Transition | DRAM |
|---|---|---|---|
| 5070 | 107 | 48 MiB: 137, 64 MiB: 244 | 251 to 254 |
| 5060 Ti | 120 | 32 MiB: 150, 48 MiB: 278 | 281 to 286 |

So the L2 holds between 32 and 48 MiB on the 5070 and between 24 and 32 MiB on the 5060 Ti. At a 64 KiB stride over 4 GiB the lines
still fit in the L2, and latency rises only from 107 to 110 ns and from 120 to 124 ns: address translation is not a visible cost.
The page size could not be varied, because `cuMemAlloc` chooses it.

Touching an expert's lines with a separate kernel just before computing it made serial launches 1 to 6% **slower**.

### H3: loads against the tensor core

Gate+up of one expert at T=8 (32 blocks of one warp), microseconds per queued launch, ranges covering both runs:

| | 5070 warm / cold | 5060 Ti warm / cold |
|---|---|---|
| FP16 path, complete | 16.4 / 21.5 | 17.1 / 22.4 |
| FP16 path, loads and decoding, no `mma` | 16.1 / 21.1 | 16.9 / 22.3 |
| FP16 path, loads only | 11.6 / 17.5 | 12.0 / 18.2 to 19.1 |
| FP16 path, `mma` on fixed registers | 3.6 / 3.9 | 3.9 to 4.2 / 4.3 to 4.6 |
| FP4 path, complete | 8.5 / 17.0 | 8.8 to 9.3 / 18.0 to 18.5 |
| FP4 path, loads only | 6.0 / 10.3 | 6.1 to 6.5 / 10.8 to 11.6 |

On the FP16 path, one step (16 values of k, both matrices) takes 340 to 370 clocks warm and 460 to 490 cold. The `mma` pair alone needs
50 to 75. *Inferred:* 350 clocks is about 115 ns, one L2 round trip, so each warp waits for its loads once per step. These are
clocks per warp, not per SM. On the FP4 path the parts do not add up the same way: loads alone are 60% of the cold time.

Layout and load mechanism, gate+up only, cold, 512 real experts, T=8, experts/s at 1 / 16 / 64 experts per launch, run 2:

| | 5070 | 5060 Ti |
|---|---|---|
| FP16, row-major loads | 20,800 / 203,000 / 227,000 | 20,600 / 135,000 / 134,000 |
| FP16, tile-major loads | 45,600 / 499,000 / 623,000 | 44,900 / 376,000 / 416,000 |
| FP16, tile-major, `cp.async` ring of 4 | 24,600 / 483,000 / 526,000 | 24,000 / 277,000 / 373,000 |
| FP4, row-major loads | 90,300 / 266,000 / 263,000 | 85,600 / 140,000 / 140,000 |
| FP4, tile-major loads | 94,500 / 592,000 / 648,000 | 90,700 / 409,000 / 431,000 |
| FP4, tile-major, `cp.async` ring of 4 | 154,000 / 611,000 / 647,000 | 147,000 / 414,000 / 427,000 |
| FP4, tile-major, TMA bulk copies | 122,000 / 521,000 / 545,000 | 116,000 / 364,000 / 384,000 |

The layout is what matters. `cp.async` helps clearly only for FP4 with one expert per launch. The TMA kernel uses one-dimensional
bulk copies of a 576-byte step and beat plain loads only in that same case. Tensor maps with swizzles and L2 promotion hints
were **not tested**. These variants time the loads and the `mma`; their outputs are not checked. The whole-expert tile-major
kernels below are, against the scalar computation, on both cards.

### H4: launch overhead

An empty kernel costs 0.97 us (run 1) and 1.5 us (run 2) queued without a sync on the 5070, and 0.93 and 3.0 us on the 5060 Ti. 64 cold
experts as 128 queued launches gave 36,500 to 40,200 experts/s, and as one captured graph 38,400 to 40,600. Dependent launches
(programmatic) were not tested.

### H5: experts per launch

Tile-major kernels, whole expert, FP16 path, cycling 1,024 real experts, T=8. Microseconds cover the gate+up and down launches of one
group. The two runs agree within 0.6%, except three 5060 Ti rows at T=4 (1 to 7%).

| Experts per launch | 5070 experts/s | us | 5060 Ti experts/s | us |
|---|---|---|---|---|
| 1 | 26,300 | 38.0 | 25,700 | 38.9 |
| 8 | 187,000 | 42.8 | 160,000 | 49.9 |
| 16 | 287,000 | 55.7 | 222,000 | 72.1 |
| 32 | 338,000 | 94.8 | 221,000 | 144.8 |
| 64 | 353,000 | 181.2 | 224,000 | 285.9 |

Fewer tokens per expert change this little: at one token, 64 per launch gives 376,000 and 255,000. That reads weights at about 665 and
451 GB/s (**calculated**), 85% of each card's measured peak, so DRAM is close to the ceiling there. Group runs touched the power
limit (peak 245 to 253 W of 250 W, 165 to 181 W of 180 W) with no visible drop in the median clock. `PCIe` traffic stayed under
350 MiB/s.

## Real routing

64 tokens of prose and 64 of code, fed as fixed text through `gravel_model::reference` on the real NVFP4 weights. The model's top-1
equals the next token at 56% (prose) and 84% (code) of positions. The trace is
`models/reference-logits/routing-trace/routing.jsonl` (gitignored). Non-overlapping windows of W tokens:

| W | Distinct experts per layer, prose / code | Widest layer of a window, prose, mean | Experts serving 1 / 2 / 3 / 4 / 5+ rows, prose |
|---|---|---|---|
| 1 | 8.0 / 8.0 | 8.0 | 100% |
| 2 | 12.4 / 12.6 | 15.9 | 71 / 29% |
| 3 | 15.9 / 16.2 | 22.2 | 63 / 23 / 14% |
| 4 | 18.9 / 19.5 | 27.9 | 59 / 21 / 12 / 9% |
| 5 | 21.7 / 22.4 | 32.8 | 57 / 21 / 10 / 7 / 6% |
| 6 | 24.2 / 25.1 | 37.8 | 54 / 21 / 10 / 7 / 9% |
| 7 | 26.5 / 27.6 | 44.0 | 53 / 21 / 10 / 6 / 11% |
| 8 | 27.6 / 29.8 | 46.4 | 50 / 20 / 10 / 6 / 13% |

There are only 8 windows per text at W=8. These are windows of real text; a drafted window with wrong tokens may spread wider.

Hit rate of a tier of N experts, over every token-layer-expert access:

| N | LRU, second half of the trace, prose / code | Heat from the same trace (oracle) | Heat learned on the other text |
|---|---|---|---|
| 3,000 | 94.8 / 90.6% | 100 / 96.2% | 27.1 / 21.5% |
| 5,400 | 94.8 / 91.6% | 100 / 100% | 34.5 / 21.5% |

The texts touch only 2,968 and 3,775 distinct experts, so the LRU misses at these sizes are mostly first touches. 64 tokens cannot say
what a learned profile achieves. They do show that heat from one of these texts does not predict the other. Sizing tiers needs a
longer trace.

## Peer row exchange

Round trip main, host, peer, host, main: 4 KB out per token and 4 or 8 KB back per token. "Mapped" is a 256-thread kernel on each side
copying with 16-byte accesses and ringing a doorbell. "Copies" is four blocking copy-engine calls from a host thread. "Busy" means
both cards also run grouped expert kernels. Microseconds, ranges covering both runs and both choices of main card:

| T | Back per token | Mapped, idle | Mapped, busy | Copies, idle | Copies, busy |
|---|---|---|---|---|---|
| 1 | 4 KB | 8.6 to 10.7 | 8.8 to 10.9 | 34 to 37 | 27 to 44 |
| 1 | 8 KB | 9.6 to 12.8 | 9.8 to 10.9 | 31 to 40 | 28 to 42 |
| 2 | 8 KB | 13.6 to 15.9 | 14.6 to 17.0 | 35 to 44 | 31 to 51 |
| 4 | 8 KB | 21.6 to 25.0 | 23.2 to 25.9 | 40 to 91 | 36 to 97 |
| 8 | 4 KB | 27.1 to 29.1 | 27.9 to 39.2 | 43 to 100 | 38 to 45 |
| 8 | 8 KB | 37.1 to 46.1 | 38.8 to 49.2 | 48 to 51 | 42 to 58 |

Mapped access is about 3 times faster at one token, and the gap closes by 8. Each sample is thousands of round trips inside one launch, so
launch cost is excluded. Not measured: how much the exchange kernels slow the expert kernels sharing the card. Payload bytes are not
checked by a test; the doorbell sequence is.

## What this allows (calculated, not measured)

`tools/expert_limit_calc.py` runs 40 layers over the traced windows, with one grouped launch pair per layer at the measured microseconds
and 4.35 tokens accepted per 8-token window (RadixArk's pooled figure, applied to both texts). In peer mode a layer costs
`max(main's group, round trip + peer's group)`. Dense layers, attention, routing, drafting, sampling, RAM misses and other
synchronization are left out, so real speed is lower.

| Case | us per window | tok/s bound |
|---|---|---|
| Serial launches at 25 us per expert, 8-token windows, one card | 27,700 to 29,800 | 146 to 157 |
| Grouped, 8-token windows, every expert on the 5070 (they do not fit) | 3,380 to 3,600 | 1,208 to 1,289 |
| Grouped, 8-token windows, every expert on the 5060 Ti (they do not fit) | 4,990 to 5,390 | 807 to 872 |
| Grouped, 1-token windows, every expert on the 5070 / 5060 Ti | 1,712 / 1,996 | 584 / 501 |
| Peer, 5070 main, random placement, 35% on main, 8-token windows | 4,900 to 5,420 | 803 to 888 |
| Peer, 5070 main, random placement, 50% on main | 4,290 to 4,720 | 922 to 1,015 |
| Peer, 5060 Ti main, random placement, 35% on main | 4,110 to 4,580 | 949 to 1,059 |
| Peer, 5060 Ti main, random placement, 50% on main | 3,780 to 4,220 | 1,031 to 1,150 |

- The serial bound is **below** all three targets (268, 350 and 630 tok/s). The grouped 8-token bounds are above all three. That does not
  show the targets are reachable: at 630 tok/s and 4.35 accepted tokens a window has 6.9 ms, and the experts alone take 3.4 to 5.4 ms.
- The 40 round trips sum to 1.55 to 1.97 ms per 8-token window, or 360 to 450 us per accepted token. Moving 480 KB at 7 GB/s would
  suggest 70 us. Part of it overlaps with the main card's own experts.
- The splits are not checked against each card's capacity. By the plan's estimate the 5070 holds about 3,400 experts (33%), so the
  50% rows with the 5070 as main do not fit.
- With the trace's own heat deciding placement, most layers never use the peer, because 64 tokens touch about as many experts as the
  main card holds. The script prints those rows; they say nothing about a real workload.

## Recommendation for M3, ranked by measured benefit

1. **Run a layer's experts as one grouped launch over a table.** 4.9 times (5070) and 2.9 times (5060 Ti) at 16 experts per launch with
   today's layout. A layer already has 8 experts at W=1.
2. **Store resident experts tile-major** (`expert::tile_weights`: same bytes and size, different order). A further 1.5 and 2.0 times at 16 per
   launch. `Kernels::tiled_gate_up` and `tiled_down` do both. The pack keeps the checkpoint's order, so something must reorder an
   expert when it is loaded; that cost was not measured, and the CPU tier reads the row-major order.
3. **Decode in windows.** From 1 to 8 tokens the experts per layer grow 3.5 to 3.7 times and the calculated expert time 2.0 to 2.7 times, for
   4.35 accepted tokens instead of 1.
4. **Exchange peer rows through mapped memory with 16-byte accesses** for windows below 8 tokens, rather than blocking copies.
5. **Leave for later:** TMA bulk copies, `cp.async` rings, warming the L2 and graphs. At 8 to 64 experts per launch the loaders gave between
   -27% and +9% against plain tile-major loads, warming the L2 was negative, and graphs gave at most 5%.

## Odd results and open questions

- A group launch holding one expert runs at about 26,000 experts/s, against 40,000 for the direct kernels. The extra 13 us is not explained.
- 5060 Ti, row-major groups at T=64: 10 to 15% between runs, and not monotonic in group size.
- The `mma`-only FP4 kernel is close to the cost of an empty launch, so its figures are unreliable and are not in the tables.
- Copy-engine exchanges in run 1 spread by up to 531% with busy cards, against 17% in run 2, when the CPU was quieter.
- Not settled: tensor maps with swizzles and L2 promotion, huge pages, how far drafted windows spread, what a learned profile's hit rate
  is, and the speed of either path with the dense layers running.

## A wrapper bug these runs found

`DeviceBuffer::write` could return before a pageable upload had reached the device, and launches on our streams do not wait for it. A
test that launches right after an upload read stale data in 13,399 of 20,000 rounds on the 5070 before the fix (`af6111b`), and in 0 of 80,000
across both cards after it. Two `tiled` runs had faulted at address 0 on the 5060 Ti, which fits a kernel reading its table before it
landed; both later runs completed.

## Wide-tile dense products of prompt passes (2026-12-14)

`kernels/nvidia/common/dense_wide.cu` (see `prompt-path.md`, "Wide-tile dense products"), timed with `bench_dense_wide 512`: one launch of each
product of a prompt chunk of 512 tokens, weights cycled through 192 MiB so that they come from device memory, median of 9 passes, in
microseconds per launch. RTX 5070, 250 W, memory 16,801 MHz and graphics 2,820 to 2,872 MHz under load, CPU limit 120 W, the tree of
`4793bb4` (run `tiles-512-c`; runs `tiles-512` and `-b` before it agree within 2% on the plain shapes). One run: figures, not a
benchmark of record. Int8 / BF16 weights:

| Product, `[rows, cols]` | Narrow (16 x 8) | 64 x 64 | 64 x 128 | 128 x 64 | 128 x 128 | 64 x 256 | 256 x 64 |
|---|---|---|---|---|---|---|---|
| GDN input `[12352, 2048]` | 982 / 1,334 | 457 / 466 | 466 / 463 | **457 / 460** | 541 / 555 | 568 / 554 | 544 / 543 |
| GDN, QSA output `[2048, 4096]` | 354 / 449 | 169 / 182 | 173 / 172 | **170 / 171** | 237 / 245 | 249 / 243 | 237 / 238 |
| QSA input `[9856, 2048]` | 788 / 1,145 | 352 / 382 | 359 / 357 | **353 / 353** | 423 / 434 | 446 / 434 | 424 / 425 |
| Shared expert down `[2048, 512]` | 40 / 49 | 25 / 26 | 25 / 23 | **25 / 23** | 35 / 33 | 36 / 33 | 35 / 33 |
| Shared expert gate and up, gated unit | inside `moe.cu` | **59 / 57** | 60 / 59 | 60 / 60 | 62 / 62 | 63 / 62 | 62 / 62 |
| Hyper-connection `up` and mean | (see read) | 81 / 88 | 82 / 72 | **81 / 72** | 95 / 88 | 98 / 87 | 94 / 88 |
| Hyper-connection `down`, split block | (see read) | 64 x 32, 8 warps on the columns: **82 / 76** | | | | | |

- **The plain products take half the time or less,** 2.1 to 2.9 times faster. Calculated: the GDN input product in int8 is 25.9 GFLOP in
  457 us, 57 TFLOP/s. *Inferred:* they are now limited by the tensor core, not by loads, since BF16 weights (twice the bytes) take the
  same time as int8.
- **Blocks of 128 x 64 are chosen** (best, or within 2% of it, everywhere). Blocks of 8 warps lose 15 to 40%: each thread keeps two
  sets of 64 accumulators (the running chain and the total) and uses 188 to 208 registers, so a block of 256 threads fills an SM alone.
- **`down` of a hyper-connection has 260 rows over 8,192 columns:** 5 row blocks, too few for 48 SMs, so every shape of the ring takes
  125 to 135 us. The split block gives each of its 8 warps another chain of 256 columns and adds the chains in order through shared
  memory: 76 to 82 us.
- **The whole hyper-connection read is not faster:** narrow 190 / 207 us, wide 210 / 172 us with `up` on 128 x 128 (the shape
  then chosen). In whole prompts the wide read was 1 to 4% slower (`prompt-path.md`), so passes keep the narrow read. *Inferred:*
  its products are small (2.2 and 2.1 GFLOP), so per-block latency, the norm and the scattered BF16 pairs of the finishes dominate.
