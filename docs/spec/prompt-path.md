# Prompt path (M4)

How a long prompt gets through the model. The kernels and the state rules are those of `decode-contract.md`. **Calculated** means worked
out from measured numbers. Step 1 below is done: `gravel_core::decode::prompt` and `experts::ring`.

## Measured

5070, int8 dense weights, 32K context, memory clock 16,801 MHz, 250 W limit, LTO off, greedy, on the code of 2026-12-11. The
prompts are this repository's documents and sources. `cargo run --release -p gravel-core --example prompt_bench`.

| Prompt tokens | Decode windows of 8 | Passes of 4,096 in chunks of 512, ring of 288 |
|---|---|---|
| 320 | 536 to 573 ms | 445 ms |
| 1,000 | 1,474 to 1,721 ms | 451 to 459 ms, about 2,200 tok/s |
| 4,096 | not run | 1,259 to 1,361 ms |
| 16,384 | not run | 5,108 to 5,783 ms, about 3,200 tok/s |

- **The first two rows are from A-B-B-A runs,** two runs of each length per engine. The others are two runs of one engine.
- **A pass costs about 445 ms however short it is:** that is the copying, near the 0.39 s calculated below. From about 320 tokens it is
  faster than windows, so shorter prompts stay on those.
- **Long prompts are limited by the computation,** about 0.31 ms per token. Passes of 8,192 tokens and chunks of 1,024 were no faster. Which
  kernel takes the time has not been measured.
- **Decoding is about 3% slower** (161.6 against 166.6 tok/s, means of 16 A-B-B-A runs), because the ring and the buffers take about 420 of 4,470
  expert slots.

## With a second card

With `--gpu MAIN,PEER`, a pass of at most 1,024 tokens (`PeerConfig::pass_tokens`) gives the peer the rows of the experts that it holds and
the main card lacks, and copies only what neither card holds into the ring (`RingPlan::beside`); longer passes run as above. The design,
its bits and the measurement behind the limit are in "Prompts" of `peer-mode.md`.

**Measured, A-B-B-A:** `prompt_bench` with `--peer 1`, passes of 4,096 in chunks of 512, ring of 288, int8 dense weights, context 32,768, on
`crates/gravel/bench/long.txt`. Before is 60af58c, after is ed309ad (same code as the branch head but for documents). CPU power limit 120 W,
the 5070 at 250 W and the 5060 Ti at 180 W, both memories at 16,801 MHz in every sample under load; links `PCIe` 4 x16 and x4. LTO off. Each
cell is four times: two runs on each of two engines. `models/artifacts/2026-12-14/peer-prompt/abba2`.

| Prompt tokens | Before | After |
|---|---|---|
| 1,000 | 484 to 568 ms, about 1,950 tok/s | 396 to 437 ms, about 2,400 tok/s |
| 2,300 | 736 to 772 ms | 739 to 769 ms |
| 4,096 | 1,311 to 1,341 ms | 1,299 to 1,341 ms |
| 16,384 | 5,374 to 5,716 ms | 5,390 to 5,676 ms |

- **Only prompts with a pass of at most 1,024 tokens change,** by about 18% at 1,000 tokens. The others are one or more passes of 4,096 and
  run as before, within the spread.
- The second "before" engine was slower at 1,000 tokens (550 and 568 ms) than the first (484 and 507) and than a run before it (483 to 506,
  `abba1`); the cause is not known. The first run on an engine is slower than the second in every pair, as in `prompt-fp4.md`.
- With the peer in every pass (`abba1`), 4,096 and 16,384 tokens took about 1.2 times as long: see `peer-mode.md` for why.

## Why not wider windows

Today a prompt goes through the decode window, 8 tokens at a time. Every kernel family already takes up to 1,024 rows, so a wider window
is easy, but it does not solve the experts that are not on the card. A window of 1,024 tokens touches nearly every expert of a layer, so
all the missing ones are needed for every window:

| | 5070 | 5060 Ti |
|---|---|---|
| Copy rate into the card (from 114 and 31 experts in 8 ms, `CardSetup`) | about 25 GB/s | about 6.9 GB/s |
| Experts not on the card (logs of 2026-12-11: int8 with 4K context, BF16 with 32K) | 5,465 | 4,385 |
| Copying each of them once | 9.7 GB, 0.39 s | 7.8 GB, 1.1 s |
| Ceiling with 1,024 tokens per copy of everything | 2,600 tok/s | 900 tok/s |
| Ceiling with 4,096 | 10,500 tok/s | 3,700 tok/s |
| Ceiling with 8,192 | 21,000 tok/s | 7,300 tok/s |

All of these are calculated and count only the copies. The CPU cannot replace them: it runs an expert in 36 to 51 µs, and with 1,024
rows an expert has about 32 of them.

## Layer by layer

A **pass** takes `P` tokens, a multiple of the chunk, through one layer completely before the next layer starts:

```
for each layer:
    bring in the layer's missing experts
    for each group of up to 2,048 rows (half a pass by default):
        for each chunk of up to 1,024 rows of the group:
            read, attention, commit of this layer's state
            read of the experts' input
        experts of the whole group, in wide tiles
        residuals of the group
```

With `--prompt-fp4` the experts still run chunk by chunk, after each chunk's attention (see "Experts once per pass" below).

- Each missing expert is copied **once per pass**, not once per chunk.
- It is correct because a layer's row `t` depends only on the layer below at rows up to `t`, and on its own state. The chunk before is
  committed in the layer before the next one runs.
- The streams of the whole pass have to be kept: `P * 4 * 2048` BF16 values, 67 MB for 4,096 tokens. The other window buffers stay
  the size of one chunk.
- The copies of layer `n + 1` run beside the computation of layer `n`, on their own stream, ordered by events.
- Nothing is decided by the routes, so the host never waits for the card inside a pass.

## Experts once per pass

On the 16-bit path a layer's routed experts run once per **group** of rows, `PromptSize::expert_rows`: the pass, at most
`EXPERT_ROWS` (2,048) rounded down to whole chunks. Each expert's weights are then read once per 64 of its rows, instead of once per 8
rows of each chunk (`gravel_kernels::moe::wide`, `kernels/nvidia/sm_120/moe_wide.cu`).

### Why it is correct

The argument of `basalt-prefill.md` ("experts don't feed the next chunk's attention"), checked against Gravel's order. A layer of a
chunk is: (layer 1 only) the n-gram block on the chunk's streams, the attention read of the chunk's streams, the attention with its
state, then the expert read, which first adds the attention's residual to the chunk's streams, then the experts and their residual.

- **Hyper-connections are per row.** A read mixes the 4 streams of each row with that row's own weights; the injection adds a row's
  output to that row's streams. Nothing reads another row's streams.
- **State is carried only by the attention.** The GDN state is committed from what the forward left for the chunk (`GdnWindow`),
  and the forward's input is the attention read of the chunk, made from streams that hold layer `n - 1`'s result. QSA appends cells made
  from the same input. The n-gram block's history is committed from its own window, before the attention. None of these reads an
  expert output of layer `n`.
- **So row `t` of layer `n` needs layer `n - 1` at rows up to `t` and the layer's state, never layer `n`'s experts of earlier rows.**
  The experts of a group can run after the attention of all its chunks, as long as each chunk's attention residual is added before the
  next chunk's attention overwrites its buffer: the expert read of each chunk runs right after the chunk's attention, into the group's
  buffers, and applies that residual. Layer `n + 1` starts after all of layer `n`'s residuals, as before.
- The draft taps read the attention input, which is unchanged. Only the last chunk's routes are reported, as before.

### Same bits

The wide kernels do the operations of `moe_gate_up` and `moe_down` in the same order: the same k16 products, gate and up summed in the
same four slices of 512 columns and added in the same order, the same factors and roundings. A column of a tensor core product depends
only on that column's inputs, and the router, the shared expert and the combine are the kernels of the chunk path, which compute each
row alone. **So a pass gives the bits of the chunk path,** and the order of sums does not change. Checked:

- `gravel-kernels/tests/parity_moe_wide.rs`: 2,300 random rows through layers 0, 3 and 39 of the v2 pack, against `MoeKernels::forward`
  in windows of 512: every hidden value, weighted expert output and block output has the same bits, on the 5070 and the 5060 Ti. Against
  the CPU, for every 41st row: every hidden value in the range that its FP32 sums allow around the exact sums of the decoded weights, and
  every weighted output within `(steps + 24) * 2^-24` of the sum of magnitudes of the exact down product (at most 0.31 of that bound).
  A kernel that sums gate and up in one chain instead of four slices fails the bit check and passes the CPU one. A missing expert
  faults, and leaves the other rows' bits alone.
- `gravel-core/tests/prompt_wide.rs`, 40 layers on the 5070: the last logits of 2,300 tokens (passes of 2,048 in chunks of 512) and of
  5,888 tokens (one pass of 8,192 in chunks of 1,024, so groups of 4,096 and 1,792, and since the merge of the wide shared expert
  2,048, 2,048 and 1,792) have the same bits in wide tiles and in 8-row jobs
  (largest difference 0), and again on a second run. In chunks of 8, four layers give the streams of decode windows bit for bit.

### Memory

The group's expert scratch, input, injection weights and output take about 92 KiB a row, against 43 MiB for the expert scratch
of a chunk of 512 before. The largest part is the FP32 output of every expert of every row (64 KiB a row), which the combine needs to
add a row's experts in ascending order. The chunk path (jobs, and passes with the peer) uses the same scratch. On the 5070's plan of
`prompt_bench` (int8, 32K context, ring of 288) this leaves 3,995 expert slots with groups of 2,048 rows (82 fewer than `m4/prompt`'s
4,077), 3,889 with groups of 4,096 (188 fewer) and 4,048 with 1,024 (29 fewer).

### Decode cost and the size of a group

Groups of 4,096 rows cost decoding about 3%, so `EXPERT_ROWS` is 2,048. `examples/draft_speed.rs` (`--greedy --tokens 400`, four
texts: hard story, hard essay, easy JSON, easy code), 5070 alone, context 32,768, int8, CPU limit 120 W, memory 16,801 MHz in every
sample over 100 W. A-B-B-A, mean tok/s of the four texts of each engine, and the mean share of the CPU in the experts of a window
(`decode-abba*.log`):

| | Slots without a drafter | No drafter | CPU share | DFlash 2 | CPU share |
|---|---|---|---|---|---|
| `main` `7bc3048` | 4,079 | 145.1, 140.4 | 6.2% | 195.4, 180.2 | 19.2% |
| groups of 4,096 (`0ddbf5a`) | 3,867 | 140.7, 136.6 | 7.0% | 192.2, 176.1 | 19.8% |
| `m4/prompt` `a37e982` | 4,077 | 143.9, 138.7 | 6.3% | 197.7, 209.4 | 18.1% |
| groups of 2,048 | 3,995 | 141.1, 144.5 | 6.7% | 202.7, 189.9 | 18.9% |

- Groups of 4,096: without a drafter every text was 1.5 to 4.4% slower in the mean of the two engines, about 3% in all; with DFlash 2
  about 2%, and the CPU's share of the experts grew by 0.6 to 0.8 points. That is the 212 slots that the buffers took, near the earlier
  estimate of 2.1 ms a window per percent of experts in RAM.
- Groups of 2,048: no drafter +1% and DFlash 2 -3.5%, both within the spread of `m4/prompt`'s own two engines (up to 10% with DFlash 2);
  the CPU's share grew by 0.4 to 0.9 points.
- Prompts in mirrored order on one machine state (`sweep-rows.log`, 5070, `m4/prompt` against the branch at `c929ec4` with each group
  size, median of four times): at 4,096 tokens 3,833 tok/s for `m4/prompt`, 3,966 for 1,024, 4,250 for 2,048 and 4,380 for 4,096; at
  16,384 tokens 3,778, 3,967, 4,242 and 4,400.
- Lending the buffers from the expert cache during a pass, as Basalt does, would keep every slot, but the swap thread may reuse any
  non-resident slot during a pass; that needs a protocol with it and was not tried.

### FP4

`--prompt-fp4` runs on the same tiles: a stage of 4 k16 steps of a tile is exactly one k64 step of the FP4 tensor core, so the
staged weights feed `mma...mxf4nvf4` as they are. The rounded inputs and hidden values are read from global memory (their 4 scale
bytes a step are too few for a bulk copy). Each run's input is still rounded on its own with its expert's gate `input_scale`
(`moe_wide_quantize`), as `moe_quantize_fp4` does, so the FP4 path also keeps its bits; rounding each token once, as Basalt does,
would save that work only where every expert of a layer shares the scale, which the startup check does not demand.

### Jobs for checks, and the peer

`Engine::prompt_experts_in_jobs(true)` (`prompt_bench` size suffix `:jobs`) runs the experts chunk by chunk in 8-row jobs, as before,
for comparisons. **A pass that the peer takes part in** (at most `PeerConfig::pass_tokens`, 1,024 by default) also runs its experts
chunk by chunk, because its exchanges with the peer are per chunk; `plan_window<Peer>` and `MoeKernels::experts` are unchanged. Both
use the wide scratch, which has room for at least one chunk.

**The shared expert** runs on the wide dense tiles of `dense_wide` (`DenseWideKernels::shared_expert`), one launch per chunk in a group as
in `run_experts`, so its bits do not depend on the group either; the combine reads its output.

### Measured

**Against `m4/prompt`** (`a37e982`, with the wide dense products and the GDN recurrence that runs once), after merging it: `45a5576`,
groups of 2,048 rows, 16-bit, same conditions as below (memory 16,801 MHz in every sample over 100 W), A-B-B-A, `final-abba.log`:

| Prompt tokens | `m4/prompt` | `45a5576` |
|---|---|---|
| 4,096 | 3,750 tok/s (1,016 to 1,179 ms) | 4,176 (902 to 1,061) |
| 16,384 | 3,775 (4,086 to 4,537) | 4,246 (3,643 to 4,073) |

At 1,000 tokens (one pass, bound by the ring's copies) both took 478 to 507 ms in a timed repeat (`times-1000.log`); a first sweep had
odd times of 494 to 780 ms for the branch there, which the repeat did not show.

**Before the merges, A-B-B-A**, `prompt_bench` on `crates/gravel/bench/long.txt`, passes of 4,096 in chunks of 512, ring of 288, int8 dense weights, context
32,768, v2 pack, LTO off. Before is `60af58c` (`main`), after is `170c76f` (16-bit) and `a1b8ffa` (FP4), both before the merge of the
peer's share and of the GDN recurrence that runs once. CPU power limit 120 W, the 5070 at 250 W with its memory at 16,801 MHz in every
sample over 100 W (SM 2,565 to 2,872 MHz); in the peer runs the 5060 Ti's memory was at 16,801 MHz, and it idles in passes of 4,096.
Four times per cell (two runs on each of two engines): median as tokens per second and the range. `models/artifacts/2026-12-14/experts-wide/abba-*.log`,
`smi-*.csv`.

| Prompt tokens | 5070, before | 5070, after | 5070 + 5060 Ti, before | 5070 + 5060 Ti, after | 5070 FP4, before | 5070 FP4, after |
|---|---|---|---|---|---|---|
| 1,000 | 1,794 tok/s (536 to 591 ms) | 1,936 (493 to 531) | 1,755 (536 to 622) | 1,668 (557 to 621) | 1,844 (501 to 570) | 1,770 (539 to 642) |
| 4,096 | 3,057 (1,283 to 1,397) | 3,375 (1,155 to 1,274) | 3,032 (1,294 to 1,400) | 3,360 (1,157 to 1,277) | 3,176 (1,236 to 1,354) | 3,626 (1,070 to 1,191) |
| 16,384 | 3,012 (5,221 to 5,601) | 3,337 (4,732 to 5,081) | 2,992 (5,319 to 5,622) | 3,311 (4,760 to 5,113) | 3,157 (4,995 to 5,347) | 3,596 (4,365 to 4,737) |

- **From 4,096 tokens on, 10 to 11% faster on the 16-bit path and 14% with FP4.** One pass of 1,000 tokens is bound by the ring's copies;
  there the changes (+8%, -5%, -4%) are inside the spread, and the after engines have about 200 fewer slots, so they copy more.
- The first run on an engine is slower than the second in 34 of 36 pairs (7 to 10% at 4,096 and 16,384 tokens), which makes most of the
  spread.
- With the peer in the bench the 5060 Ti does nothing in passes of 4,096, so the two-card columns repeat the 5070's.

**By kind of work**, one 16,384-token prompt with `--times`, milliseconds of the card over its 4 passes (`times-*.log`):

| | Expert blocks | GDN layers | QSA layers | Everything else | Sum |
|---|---|---|---|---|---|
| 16-bit, before | 1,981 | 2,142 | 620 | 646 | 5,389 |
| 16-bit, after | 1,426 | 2,154 | 625 | 622 | 4,826 |
| FP4, before | 1,715 | 2,122 | 613 | 670 | 5,120 |
| FP4, after | 1,081 | 2,132 | 618 | 616 | 4,447 |

**The expert block of one layer** on 4,096 random rows of layer 20, medians of 5, `stage_times` in `parity_moe_wide.rs` (5070, 16-bit):
router 0.51 ms, grouping 0.02, shared expert 1.06, gate+up 4.22, down 2.64, combine 0.43, in all 8.9 ms, against 12.6 ms in 8-row
jobs (of which the single-block plan 2.0, gate+up with the shared expert 6.4, down 3.2). The wide gate+up and down reach about 33 and
26 TFLOPS of BF16 products; the shared expert, still in 8-row jobs, is now an eighth of the block.

**Open:** the router in wide tiles, buffers lent from the expert cache during a pass instead of 82 permanent slots, FP4 inputs staged
in shared memory, the peer's chunks in wide tiles, and FP4 measured against `m4/prompt`.

## What it needs

1. **A ring of slots** for the missing experts. It is circular: a layer takes the next slots, and a copy waits for the last layer that used its
   slot. With 256 slots any layer fits, and more let the copies run further ahead. Lending the ring out of the resident slots during a
   prompt is not tried.
2. **One residency table for the whole pass.** Which slot an expert gets is fixed before the pass starts, and a layer's entries are read only
   while it runs. The swap thread needs no pause, because the decode table changes only at a window's boundary and a pass counts as
   one window. Only the last chunk's routes teach it.
3. **A commit for one layer.** A GDN chunk commits itself (`GdnKernels::forward_prompt`, below). The n-gram block is in one
   layer only. QSA appends its cells as it runs.
4. **The position word and the rotations** change from chunk to chunk inside a layer. The word is written on the stream before each chunk,
   and the rotations are computed again or kept per chunk.
5. **N-gram rows** for a chunk at a time, in layer 1 only: 16 reads per token, 16,384 per chunk. Not measured at this queue depth. At 16,500
   tok/s it would be 264,000 reads per second.
6. **No miss may reach the host mailbox.** The expert kernels post misses to it, sized for a window. A pass brings in every missing expert of
   the layer, so a miss is a bug and has to fail the prompt.

## What stays the same

- The last row of the prompt chooses the first token, through the decode path's head.
- The state after a prompt is what single steps would leave, up to rounding. Sums in the kernels depend on the number of rows, so the
  bits depend on how a prompt is cut. **Cut the same way, the same prompt gives the same bits**, if every expert of its windows is on the card.
- **With prefix reuse on, a pass never ends a prompt.** The last 1 to 8 tokens go through a decode window, with a snapshot before it.
- **Reuse gives the bits of a cold run only where the cold run has the same cuts:** the same prompt again, a start between two passes, and prompts
  too short for a pass. It does not after an answer that ran token by token, nor in a longer prompt after a snapshot near the end of the last one, which
  is what most chat turns are. There it gives the bits of a sequence that ran on without going back. `prefix-reuse.md` has the details.
- Short prompts stay on the decode window. The length where a pass becomes faster is measured, not copied from Basalt.

## The GDN recurrence of a chunk runs once

A chunk of a pass is always committed whole, so the GDN layers no longer run `gdn_delta` and then `gdn_commit`, which replayed every
row of the chunk to write the state. `gdn_delta_prompt` is the same kernel (`delta_head<true>` in `kernels/nvidia/sm_120/gdn.cu`): it keeps S in
registers through the rows as before, skips writing the keys, changes and decays that only the replay read, and writes its cells at
the chunk's end. `gdn_history` then keeps the convolution's last 3 rows; it is a launch of its own because two value heads read the
same q and k channels of the history, so no block of the recurrence may overwrite it. Decode windows keep `gdn_delta` and the commit,
because they commit only the rows that are accepted.

**The bits do not change.** The replay applied the same `fmaf` operations to the same values in the same order, so the cells that the
recurrence holds at the end are the replay's result. Checked on real weights (v2 pack), all as GPU tests:

- `gravel-kernels/tests/gdn_prompt.rs`: all 30 GDN layers, chunks of 512, 2, 1, 300 and 285 rows (shorter than the history and
  partial), both ways from the same start. `y`, the gated output, S and the history are equal bit for bit after every chunk, on
  the 5070 and on the 5060 Ti: 285,081,600 values each, and every cell of S is non-zero at the end. With the write of S removed
  from the kernel, the test fails at the first chunk ("S differs").
- `gravel-core/tests/prompt_gdn.rs`: passes in chunks of 8 through the first 4 layers give the streams of decode windows with
  their commit, bit for bit, for passes of 8, 64 and 200. 2,300 tokens through all 40 layers in chunks of 512 give the logits hash
  `5fcaa2e8dca0f5af` and token 29328 both with this change and on the commit before it.
- `parity_gdn.rs` needs the `RadixArk` checkpoint, which is no longer on the machine, so only its parameter-size test ran.

**Speed, provisional.** `prompt_bench --times`, `crates/gravel/bench/long.txt`, 5070 alone, int8 dense weights, context 32,768,
chunks of 512, passes of 4,096, ring of 288, v2 pack, LTO off. A is 60af58c, B is this change, A-B-B-A with each length twice in a
row on each engine. CPU power limit 120 W, the 5070 at 250 W, its memory at 16,801 MHz in every sample under load. Other agents' jobs
ran on the 5060 Ti at the same time. Two A-B-B-A rounds, so eight times per cell: median, as tokens per second, and range.

| Prompt tokens | A, replay | B, once | Median change |
|---|---|---|---|
| 4,096 | 2,970 tok/s (1,293 to 1,468 ms) | 3,080 (1,244 to 1,407 ms) | -3.7% |
| 16,384 | 2,960 (5,307 to 6,214 ms) | 3,040 (5,182 to 5,534 ms) | -2.7% |
| GDN layers of 16,384, `--times` | 2,132 to 2,158 ms | 1,934 to 1,946 ms | -205 ms, -9.5% |

- The ranges overlap, because the first run on an engine is 4 to 9% slower than the second (as in `prompt-fp4.md`). Run against
  run, the second runs of 16,384 tokens are 5,307 to 5,455 ms for A and 5,182 to 5,296 ms for B.
- One time is odd: 6,214 ms, the first run of the first A engine. The repeat of the whole A-B-B-A gave 5,613 ms in that place.
  *Suspected:* the first engine of the job meets a cold page cache or card.
- The GDN timings by kind do not overlap and are the clearest figure: about 205 ms per 16,384 tokens, 0.21 ms per layer and chunk
  of 512.

The replay was only about 9% of the GDN layers' time, not the half of their recurrence that was expected: what remains of the 1.94 s
is the three projections and the recurrence itself, which are not timed apart.

## Order of work

1. **Done:** the pass with the existing FP16 expert kernels. In chunks of 8 it gives the same bits as decode windows (`tests/decode_prompt.rs`).
2. A timing of each part. The sizes are chosen from whole passes so far.
3. **Behind `--prompt-fp4`, off:** the FP4 tensor core for the routed experts. It rounds activations to 4 bits (W4A4), and that rule is
   inferred. It gains 4 to 5% from 4,096 tokens on and loses at 1,000; the expert blocks are 37% of a pass and GDN 40% (`prompt-fp4.md`).
5. **Done:** a layer's routed experts once per pass in wide tiles, 16-bit and FP4, with the bits of before ("Experts once per pass").
4. **Done:** snapshots of the state that cannot be rolled back, and prefix reuse on top (`prefix-reuse.md`). What is equal bit
   for bit, and what is not, is in `prefix-reuse.md`.

## Wide-tile dense products (2026-12-14)

Prompt passes run the GDN and QSA projections and the shared expert on wide tiles (`kernels/nvidia/sm_120/dense_wide.cu`,
`gravel_kernels::dense_wide`): a block computes up to 128 rows for 64 tokens from shared memory, fed by a ring of four
`cp.async` stages, instead of 16 rows for 8 tokens with weights straight to registers. Decode windows keep the narrow
kernels. Item 4 of `basalt-prefill.md`, "What Gravel should do", in its W8A16 form: int8 weights decoded to BF16 with
`--dense int8`, BF16 with `--dense bf16`, BF16 activations, FP32 sums.

### Same bits as the narrow kernels

Each output is summed exactly as the narrow kernel sums it: in chains of columns, each from zero in rising columns one
`m16n8k16` step at a time, and the chains added in order. The chain is what one warp of the narrow kernel sums: 256 columns
for the products of 1,024 columns or more, 128 below, 512 for the shared expert's gate and up, and all of them for its down
and for a hyper-connection's `up`. The finishes (scale, rounding, gated unit) repeat the narrow arithmetic. A tensor core step
gives the same result for the same inputs whichever tile it is in, so the outputs have the same bits. With one chain over all
columns instead, 85,673 of 172,928 FP32 outputs of the GDN input product changed their last bits (a test broken on purpose).

- `gravel-kernels/tests/parity_dense_wide.rs`, on the 5060 Ti (`parity-*-5060ti.log`): every plain product shape of a pass
  against exact `f64` sums within the FP32 bound of `parity_dense.rs`, the gated unit and the hyper-connection reads against
  their arithmetic on exact sums, and every block shape against the narrow kernels at 1, 37, 512 and 1,024 tokens, with random
  weights and with the v2 pack's weights of layers 0, 1, 3 and 39 and the final mixer: 148 comparisons, none with a differing
  bit. After the merge below it also passed on the 5070.
- End to end: the logits after 1,000, 4,096 and 16,384 tokens of a real text are byte for byte those of the branch's base
  (`60af58c`), with int8 and with BF16 dense weights (`examples/prompt_logits.rs`, `final.log`). So everything that holds for
  the bits of passes (decode windows, prefix reuse) holds unchanged.

### Speed

`examples/prompt_bench.rs` on `crates/gravel/bench/long.txt`, 5070 alone, int8 dense weights, context 32,768, chunks of 512,
passes of 4,096, ring of 288, v2 pack, LTO off. Base `60af58c` (A) against `a6299bf` (B), A-B-B-A, each length twice per run,
so four times per cell. CPU power limit 120 W, the 5070 at 250 W, memory 16,801 MHz in all 331 samples, graphics 2,460 to
2,865 MHz at full load. Run on 2026-12-14 at 17:26 (`final.sh`, `final.log`, `final-clocks.csv` in
`models/artifacts/2026-12-14/dense-wide/`).

| Prompt tokens | Base: median, range | Wide tiles: median, range | Change |
|---|---|---|---|
| 4,096 | 1,373 ms (1,299 to 1,460), 2,980 tok/s | 1,145 ms (1,069 to 1,222), 3,580 tok/s | -17% |
| 16,384 | 5,552 ms (5,418 to 5,686), 2,950 tok/s | 4,609 ms (4,369 to 4,718), 3,550 tok/s | -17% |

- The first of the two runs on an engine is again the slower one, by 7 to 14%, and makes most of the spread.
- An earlier A-B-B-A with the wide hyper-connection read as well (`speed.log`) gave 1,054 to 1,216 ms and 4,250 to 4,686 ms
  against 1,288 to 1,437 and 5,244 to 5,618: the same gain within the spread.

One 16,384-token prompt of each, timed by kind of work (`--times`, not one of the timed runs), milliseconds over 4 passes:

| | Expert blocks | GDN layers | QSA layers | Everything else | Sum |
|---|---|---|---|---|---|
| Base | 2,000 | 2,152 | 625 | 720 | 5,497 |
| Wide tiles | 1,904 | 1,365 | 397 | 689 | 4,355 |

- GDN layers lose 787 ms (37%) and QSA layers 228 ms (36%), which is the projections' share: per launch the GDN input product
  went from 982 to 457 us and the output from 354 to 170 (`kernel-measurements.md`). The rest of a GDN layer, about
  1,040 ms of 1,365 at the time, was the recurrence and its commit, which "The GDN recurrence of a chunk runs once" shortens.
- Expert blocks lose about 5%: the shared expert. Their routed experts are unchanged.
- **The hyper-connection read stays narrow.** Its wide form (`HyperKernels::read_wide`, a split block for `down`) has the same
  bits, but over whole prompts it was 1 to 4% slower, A-B-B-A of four runs per format against the same commit with the
  narrow read (`read.sh`, `read.log`): int8 second runs 4,395 to 4,445 ms narrow against 4,482 to 4,638 wide, BF16 5,012 to
  5,064 against 5,129 to 5,146. "Everything else" spread by 15 to 25% between runs, more than the difference.
- Decode keeps its kernels. The module of the wide kernels takes memory for 2 expert slots (4,077 against 4,079).

### Together with the GDN recurrence that runs once

After the merge of `m4/prompt` the GDN layers of a pass run `GdnKernels::forward_prompt_wide`: the wide projections around
the recurrence that writes the state at a chunk's end. Base `5bd69ca` (`m4/prompt`, which has that recurrence and the peer's
share of passes) against `31529a5` (it merged with the wide products), A-B-B-A as above, same conditions: 5070 alone, memory
16,801 MHz in all 366 samples, graphics 2,505 to 2,865 MHz at full load, CPU limit 120 W, 2026-12-14 at 17:46
(`merged-speed.sh`, `merged-speed.log`).

| Prompt tokens | `m4/prompt`: median, range | With wide tiles: median, range | Change |
|---|---|---|---|
| 4,096 | 1,316 ms (1,237 to 1,390), 3,110 tok/s | 1,097 ms (1,017 to 1,175), 3,730 tok/s | -17% |
| 16,384 | 5,255 ms (5,015 to 5,439), 3,120 tok/s | 4,283 ms (4,087 to 4,496), 3,830 tok/s | -18% |

- By kind of work at 16,384 tokens (one run each): GDN 1,915 to 1,152 ms, QSA 618 to 395, expert blocks 1,974 to 1,891,
  everything else 668 and 708.
- The logits after 1,000, 4,096 and 16,384 tokens are byte for byte those of `m4/prompt`, int8 and BF16. With both cards
  visible, `parity_dense_wide` passes on the 5070 and the 5060 Ti (296 comparisons, none with a differing bit), and so do
  `gdn_prompt`, `prompt_gdn` (logits hash `5fcaa2e8dca0f5af`, as without the wide products), `peer_prompt` and `peer`
  (`merged-tests.log`): the shared expert on wide tiles keeps one card's bits with a peer, as the combine reads its output
  whoever computed it.

### Open

- W8A8 (int8 activations, `m16n8k32` with int32 sums) would double the tensor rate; it changes the numerics and needs an
  accuracy check. The products now look bound by the tensor core (int8 and BF16 weights take the same time).
- A chain register set that only the products of one chain need: half the accumulators, so wider blocks or more of them per SM.
- The hyper-connection read: its norm, `down` and `up` in fewer launches, and the MoE combine folded into it as Basalt does.
- The shapes measured again on the 5060 Ti (36 SMs) and at other chunk sizes.
