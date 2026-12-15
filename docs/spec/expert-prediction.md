# Expert prediction

Before this, placement only followed what was used: decayed heat, and after each window the swaps of its missed experts
(`drafting.md`, "The limit of swaps per window"). This file is about fetching the experts that the coming windows will use **before**
they need them: what each idea would have caught, measured offline on recorded chats, what was built, and what it gave on the cards.
**Read** means that the line follows from code named here, **replayed** that it comes from the offline replay, **measured** that it
comes from the cards.

## The time there is

A layer's experts are planned by `moe_plan` once per layer and window: one thread per expert reads `residency[expert]` once and puts
the expert on the card, the peer or the CPU (read, `kernels/nvidia/common/moe.cu`). So an expert has to be in the table before its layer plans, and
a table entry that changes in between is seen whole by the next layer and not at all by the layers before.

On the 5070 alone, a decode window took 8.0 ms without a drafter and 14.2 ms with DFlash 2 in the traces below (measured, host's view,
experts on the CPU included). A copy of one expert took 70 us (1.77 MB at the measured 25.3 GB/s). So one layer lasts 0.2 to 0.35 ms,
long enough for 3 to 5 copies.

## Tools

| Tool | What it does |
|---|---|
| `Engine::record_routes`, `experts::trace` | Records every window's tokens, routes, what ran each route (CPU, main card, second card) as the tables at the window's start had it, and its times. In windows that run layer by layer also the input of each layer's experts |
| `examples/expert_trace.rs` | Three chats of four turns, each turn on another topic (sourdough, a Rust CSV parser, the French Revolution, JSON; a poem in Portuguese, an integral, SQL, the poem's meter; Kyoto, TCP, a Python class with tests, a Markdown table), the answers of earlier turns in the conversation, 320 tokens per answer, official sampling, reasoning off |
| `examples/expert_replay.rs` | Replays a trace through the production `Residency` and `Heat` with a model of time, once with today's policy and once per idea |
| `examples/router_ahead.rs` | Answers the same chats, runs the last turn of each again layer by layer, and multiplies the router of layer `l + k` with the input of layer `l`'s experts on the CPU |
| `examples/prediction_speed.rs` | Speed with and without prediction in one engine, A-B-B-A, on the four changing texts of `draft_speed` |

**The model of time** (`expert_replay`): windows start and last as recorded. Layer `l` plans at `start + duration * (l + 0.5) / 40`, and its
routes are known to the host 20 us after that. The link moves one expert at a time; a predicted copy goes first, earliest deadline first, and
is not started if it cannot land in time. Today's swaps take the link when no predicted copy waits. A predicted copy that landed in time runs on
the card in its window; any copy enters the table for good at the next boundary. Windows are not shortened by fewer misses, which makes
deadlines a little later than they would be. A miss costs the CPU about 45 us (the middle of the measured 36 to 51), which turns misses into the
"ms saved" below; that figure ignores what the copies cost the card.

**The replay agrees with the engine:** with today's policy it gives 34.40 distinct experts on the CPU per window without a drafter, where the
engine recorded 34.45, and 96.8 with DFlash 2, where the engine recorded 102.4.

## Phase 1: what each idea would have caught

Traces of 2026-12-14 on the 5070 alone, pack v2, int8 dense weights, context 32,768, 32 copies per window, 3,889 slots with DFlash 2 and
4,079 without (the drafter takes memory). Files: `models/artifacts/2026-12-14/expert-prediction/`.

- **Caught** is the share of today's misses that a predicted copy landed in time for. **Wasted** are predicted copies whose window did not
  use the expert. **Misses** are distinct experts on the CPU per window with the idea, today's in the first row. The least chance and the
  spare slots on top of today's 64 are the best setting found for each idea, other settings are in the replay files.
- **Token ids:** the experts that each row's token id took before (`experts::predict`, 16 kept per token and layer), combined over the
  window's rows, known before the window starts, drafts included. **Pairs** use the pair of ids where it was seen.
- **Layer to layer:** the experts of layer `l + 1` that followed the row's experts of layer `l` before, issued when layer `l` is routed.
- **Router ahead:** the best experts of layer `l + 1` by its router on the input of layer `l`'s experts, issued when layer `l` is routed.
  Its trace has windows of one token at the mean time of the trace without a drafter (7.77 ms) and 4,373 slots (context 8,192), so its own
  "today" is the reference.
- **Perfect** ideas know the experts exactly: all of the window at its start, or those of layer `l + 1` when layer `l` is routed. No
  predictor can do better at the same time, so they are the ceiling of each kind.

| Idea | Least chance, spares | Caught | Wasted per window | Misses per window | ms saved per window (model) |
|---|---|---|---|---|---|
| **DFlash 2, 14.2 ms windows** | | | | | |
| Today | | | | 96.8 | |
| Token ids | 0.75, +0 | 5.5% | 13.4 | 94.2 | 0.12 |
| Token ids | 0.5, +32 | 8.9% | 38.2 | 91.8 | 0.23 |
| Token pairs | 0.75, +0 | 6.2% | 15.0 | 94.1 | 0.12 |
| Layer to layer | 0.75, +0 | 0.8% | 2.5 | 94.6 | 0.10 |
| Token ids and layer to layer | 0.75, +0 | 6.5% | 16.2 | 93.3 | 0.16 |
| Perfect, one layer ahead | | 46.7% | 0 | 49.0 | 2.15 |
| Perfect, the window at its start | +32 | 59.1% | 0 | 28.4 | 3.08 |
| **No drafter, 8.0 ms windows** | | | | | |
| Today | | | | 34.4 | |
| Token ids | 0.75, +0 | 3.6% | 4.0 | 33.6 | 0.04 |
| Token ids | 0.25, +32 | 8.0% | 26.5 | 33.0 | 0.07 |
| Layer to layer | 0.25, +0 | 2.2% | 6.3 | 33.6 | 0.04 |
| Token ids and layer to layer | 0.25, +32 | 7.8% | 29.6 | 32.6 | 0.08 |
| Perfect, one layer ahead | | 68.4% | 0 | 6.7 | 1.25 |
| Perfect, the window at its start | +32 | 77.0% | 0 | 3.3 | 1.40 |
| **Router ahead, one token per window** | | | | | |
| Today | | | | 24.3 | |
| Token ids | 0.75, +0 | 2.8% | 2.7 | 24.6 | -0.02 |
| Router ahead, best 8 | +0 | 27.6% | 25.7 | 15.6 | 0.39 |
| Router ahead, best 12 | +32 | 34.2% | 43.8 | 13.8 | 0.47 |
| Router ahead, best 16 | +32 | 36.4% | 56.3 | 13.4 | 0.49 |
| Perfect, one layer ahead | | 72.6% | 0 | 2.6 | 0.97 |

What the table says:

- **The cheap ideas catch little.** Token ids catch 3 to 9% of the misses, layer to layer 1 to 2%, and both waste more copies than they
  catch. Lower least chances copy many more experts that are not used, and those evict residents, so they end with **more** misses than today
  (for example token ids at 0.25 with DFlash 2: 112 per window). The experts that the CPU runs are by nature the rare ones, and a table of
  past uses predicts the common ones, which are on the card already.
- **There is much to gain.** Knowing the experts one layer ahead would remove half of the misses with DFlash 2 and two thirds without, about
  2.1 and 1.2 ms per window. Two or three layers ahead give the same (replayed: 46 to 47% and 68 to 70%), so the 5070's link is not what limits
  this; knowing the right experts is.
- **The router of the next layer on this layer's input** finds 59% of the next layer's experts in its best 8, 70% in its best 12 and 76% in its
  best 16 (below), and in the replay it removes 36 to 45% of the misses, more than half of what perfect knowledge would. It is the only idea
  that pays clearly, and the only one that needs the card: see "Not built".
- **A learned predictor** was not tried. It would sit between the router ahead and perfect knowledge; the router ahead is what the model itself
  computes one layer later, so a small predictor would have to beat that with less.

**The router ahead,** 2026-12-14, 5070, 4,083 tokens of the last turns (prompt and answer) of the three chats, one token per window, layer by
layer (`router-ahead.log`). Share of the experts that layer `l + k` took that are among the best of its router on the input of layer `l`:

| Layers ahead | best 8 | best 12 | best 16 | best 24 |
|---|---|---|---|---|
| 1 | 58.9% | 69.6% | 75.7% | 82.5% |
| 2 | 48.7% | 58.7% | 65.0% | 73.1% |
| 3 | 46.3% | 55.9% | 62.4% | 70.6% |

Layers 14 to 26 are the hardest (52.6% in the best 8 one layer ahead), the last third the easiest (65.0%). As a check, a layer's own router on
its input, in FP32 on the CPU, picks exactly the experts that the card picked in 80.6% of rows and layers. The card rounds the logits to
BF16 and breaks ties by the lower expert, so near ties at the eighth place differ; that the figure is not 100% was not looked at further.

## Phase 2: what was built

**The engine can now fetch inside a window** (read, `experts/swapper.rs`). This is what every predictor needs, the router ahead included:

- At the boundary the window thread sends the window's tokens to the card's swap thread (`CardTier::begin_tokens`), right after the table of
  the boundary was queued and before the launch.
- The swap thread picks the experts to fetch, earliest layer first, and only those that can land before their layer plans: it estimates the
  window's time from the last ones and the link's time per copy from the initial placement, and counts the copies already on its stream.
- Each copy goes into a **free** slot and is followed on the same stream by its entry in the device's table. The window that runs reads the
  entry once per layer in `moe_plan`, so a layer either sees the expert whole, because the entry comes after the copy, or does not see it and
  sends it to the CPU as before.
- Nothing ever leaves the table inside a window. The copy is an ordinary load for `Residency`: it is published at the next boundary, where
  the coldest resident makes room, and is evicted later like any other.

**Why no running window sees a wrong slot** (the argument of `swapper.rs`, extended):

- A free slot is one that no running window's table names (`residency.rs`). Writing it and then naming it changes nothing that a window reads
  before the entry exists.
- An entry is written only after its copy, on the same stream, so whoever reads the entry finds the expert.
- The slot cannot be reused before the expert was published, evicted and retired, which happens at boundaries only, after the copy's event
  passed.
- The table uploaded at a boundary may overwrite an entry written before it reaches the card, if the swap thread did not know of the copy when it
  proposed that table. The expert then runs on the CPU in that window, and enters at the next boundary. That loses a copy's use, never
  correctness.
- With 0 copies per window there is no spare slot, so nothing is fetched and the placement stays frozen.

**The predictor built is the one by token ids** (`experts::predict`), behind `--expert-prediction`, **off by default**, with
`--expert-prediction-percent` 75. At 0.75 it is the cheap idea that the replay leaves above zero on both chat traces (0.12 and 0.04 ms per
window), though not on the trace of the router ahead (-0.02), and it needs nothing from the card. It is built mainly as the first user of the
mechanism, so that the cost of copies inside a window could be measured on the cards. It learns from every window once on, also while stopped with `Engine::set_prediction(None)`, so that a comparison in
one engine starts warm. Memory: 16 experts for each token and layer, at most 20,000 tokens, about 2 KiB each.

With a second card only the main card predicts. An expert that the second card holds may be fetched to the main card, which saves its trip.

## Correctness evidence

Tests on the 5060 Ti (card 1 of the queue, 2026-12-14, at 8b8cb29 plus the tests of 56ee21a), pack v2. Logs:
`models/artifacts/2026-12-14/expert-prediction/gpu-tests-5060ti.log`.

- **`experts::predicted_copies_enter_the_table_only_once_they_landed`:** 200 windows of two rows on a card of 100 slots, with prediction on.
  Four times in each window, while copies were in flight, the test read the device's table and compared **every** slot it named with the
  store, byte for byte: 70,327 entries, all right. 3,127 of them were predicted entries seen inside a window, before their table was published,
  so the race was exercised. 1,098 predicted copies, 455 of them used by their window.
- **`expert_prediction::prediction_changes_nothing_with_a_frozen_placement_and_copies_otherwise`:** the whole engine, 3,400 slots, two prompts on
  different topics, 96 greedy tokens. With 0 copies per window, prediction on and off gave the same tokens, and nothing was copied
  (`copies_started` 0). With 32 copies per window, 822 predicted copies were made and 276 used.
- **The other GPU tests of `experts.rs`** passed, except two that fail without this change too: `the_miss_service_returns_the_references_partial_sums`
  needs the checkpoint, which was removed, and `a_card_gives_the_same_output_while_its_misses_turn_into_residents` found exactly 8 misses at the start
  where it wants more than 8: with no cached activations in this worktree it runs on synthetic inputs, and it does not use prediction.
- Unit tests: `experts::predict` (the table, the combination of rows, the bound on memory) and `experts::trace`.

## Speed on the cards

Measured 2026-12-14 at 8b8cb29 (`prediction_speed` of ef73073), alone on the machine, CPU power limit 120 W, memory of both cards at
16,801 MHz under load (overclocked), 5070 core at 2,840 to 2,865 MHz, context 32,768, int8 dense weights, official sampling, the four changing
texts of `draft_speed` with up to 400 tokens each, `--expert-prediction-percent` 75, default copies per window (32 alone, 8 with a second card).
One engine per row: a pass to warm up, then off, on, on, off twice; prediction learned through all passes. Tokens per second over all tokens
after the first of each text, mean of four passes and their range. Log: `speed.log`, clocks: `speed-clocks.log`.

| | Off | On | CPU share of evaluations, off and on | Predicted copies per window, used |
|---|---|---|---|---|
| 5070, DFlash 2 | 193.3 (192.4 to 195.2) | **183.6** (182.7 to 184.5) | 11.0% and 12.6% | 9.8, 5.8 |
| 5070, no drafter | 144.0 (143.5 to 145.1) | 143.5 (141.9 to 144.8) | 10.4% and 10.7% | 3.0, 2.0 |
| 5070 and 5060 Ti, DFlash 2 | 296.3 (291.4 to 299.1) | 294.5 (287.0 to 305.2) | 0.03% and 0.03% | 4.6, 2.9 |

- **With DFlash 2 on the 5070 prediction is 5% slower,** and the ranges do not overlap. The CPU ran more experts with it, not fewer: its copies
  land, push residents out at the next boundary, and those are missed later. "Used" counts the copies whose window routed to the expert, in time
  or not. Without a drafter and with two cards the difference is within the spread.
- **The replay was too kind to it.** It gave token ids at 0.75 +0.12 ms per window with DFlash 2. It does not charge the copies to the card, it
  treats an expert as caught when the copy landed before the layer's estimated start, and the engine guesses that start from a running mean.
  So the replay's small gains of the cheap ideas mean nothing, while its large ones (the router ahead, perfect knowledge) still stand out.
- The setting stays **off**.

## Phase 3: the router ahead, built

Behind `--expert-prediction router` (read, 2026-12-14, branch `p7/router-ahead`):

- **The kernel** `moe_ahead` (`kernels/nvidia/common/moe_ahead.cu`, `gravel_kernels::moe::ahead`, one `MoeAheadParams`): 16 blocks per 8 rows compute the
  logits of layer `l + 1`'s router on layer `l`'s expert input as `moe_logits` does, but keep them FP32. The last block to finish (a count in
  device memory, set back to 0 by that block) ranks each row's experts, ties to the lower index, keeps every expert that is among the best `K`
  of some row (`--expert-prediction-experts`, 1 to 32), orders them by their best rank and then by index, and writes layer `l`'s record to
  mapped host memory: the experts as bytes, their count, and last, with release order, the window number. Parity: `tests/parity_moe_ahead.rs`
  against the exact FP64 logits on the CPU, rows 1 to 16 and `K` 1 to 32; exact where no row has a near tie within the FP32 error, and as a
  set with that freedom where one does. Passed on the 5070 and the 5060 Ti.
- **Where in the graph:** `CardWindow::layer`, right after the read that forms layer `l`'s expert input (`buffers.mixed`), for `l` below
  39. The window's stream records an event, a second stream waits for it, runs the kernel and records another, and the window's stream waits
  for that one after the layer's expert block, before anything overwrites the input. Captured, this is a branch of the graph beside the
  expert block, which takes far longer than the kernel, so the join costs no wait in the window. With the router ahead off, the graphs have
  no branch at all and are those of before; `Engine::set_prediction` captures them again when the mode or `K` changes.
- **How the host learns of it:** the window thread sends the window's number with its tokens at the boundary
  (`CardTier::begin_tokens`). The main card's swap thread, on its CPU from `gravel_cpu::topology` as before, then watches the records of that
  window without sleeping, layer by layer. For each record it estimates when the next layer plans: the running mean of the time from that
  layer's record to the next layer's record, because the next record is written beside the next plan. An expert that is listed, not on the
  card, not on its way, held by the store and hotter than the coldest resident at the window's start (since db54d0a) is copied if the copy can land by then, less `--expert-prediction-margin-us`, counting the
  link's queue at the measured time per copy. Each copy goes through the mechanism of phase 2: into a free slot, followed on the same stream
  by its table entry, published at the next boundary like any other.
- **The link:** while the router ahead is on, the swaps of finished windows no longer go to the copy stream all at once (18 to 32 of them on
  the 5070, 1.3 to 2.2 ms of link). They wait in a queue, and the next one goes to the stream only when the link is idle by the estimate, so
  that a predicted copy waits behind one swap at most.
- **The slots:** predicted copies took every free slot in the first runs, and most candidates then found none (`ahead_no_slot`). So the router
  ahead keeps `--expert-prediction-spares` more slots free (default 32, the replay's best), out of the slots for experts:
  `Residency::set_spares` lowers the capacity, and the next proposal evicts the coldest residents until the table fits. Stopping gives them
  back. With `--gpu-experts` the spares are added to the slots, so that the number keeps its meaning.
- **Counters** (`CardCounters`): `ahead_records` read, `ahead_wanted` (listed, not on the card), `ahead_late` (could not land in time),
  `ahead_no_slot`, beside `copies_predicted` and `copies_predicted_used`, which count the router ahead's copies too.

### Correctness so far

On the 5060 Ti (card 1 of the queue, at a37e982 plus the working tree that became 4c1c11f to 03c9f3d, before the spares and before giving up
unused copies; log `models/artifacts/2026-12-14/router-ahead/gpu-tests-5060ti.log`), and the kernel's parity also on the 5070 (`parity-a.log`):

- `parity_moe_ahead`: passed on both cards; 6 of 7 windows compared exactly, one (8 rows, best 32) as a set because of a near tie.
- `predicted_copies_enter_the_table_only_once_they_landed` (token ids) and `router_ahead_copies_enter_the_table_only_once_they_landed`
  (the test writes the records as the kernel would; every named slot compared with the store four times a window): passed, 67,432 entries
  checked, 232 seen before their table was published, 61 predicted copies, 33 used. Most candidates were late then (2,450 of 2,512), because
  swaps kept the link busy; since then a swap goes to the link only when it is idle, and the test waits 1 ms instead of 0.4.
- `expert_prediction`: with a frozen placement the router ahead gave the same 96 greedy tokens as no prediction, copied nothing, and the swap
  thread read 3,978 records of 102 windows. With 32 copies per window it made 3,280 predicted copies, 1,299 used.
- **2026-12-15, after merging `m4/prompt`** (logs in `models/artifacts/2026-12-15/p7/`): `answer_bits` on the 5070 gave main's four hashes
  (2dd0db231aabee8d, a8ceb242c59a7c3d, 067632fa8f7bed1b, 7e59e7b9418ac93f) and the same states with prediction off and with
  `GRAVEL_TEST_ROUTER_AHEAD=1`, at 8e44709 and again at db54d0a. On the 5060 Ti, `parity_moe_ahead` and `expert_prediction` passed. The router's table test
  failed at d3c17c6: it still asked for 0 spares, which since then also cap the copies held, so nothing was copied. `--expert-prediction-spares`
  now refuses 0 (c21feeb). With 8 spares it passed: 63,243 entries checked, 2,379 seen before their table was published. Since only hot experts are copied
  (db54d0a), it makes 43 to 45 copies instead of 621, and its floor went from 50 to 30 (02b553a). It still saw 159 entries before their table was published.

### Speed, first build (03c9f3d): it does not pay

2026-12-14, 5070 alone, `prediction_speed --modes off,router,token-id --rounds 2` (A-B-C-C-B-A twice), the four texts of `draft_speed`, up to
400 tokens each, official sampling, context 32,768, int8 dense weights, 32 copies per window, router ahead with the best 12 and 32 spares,
margin 0. CPU power limit 120 W, package at 94 to 100 °C (throttling), 5070 memory 16,801 MHz and core 2,857 to 2,872 MHz under load, PCIe
Gen 4 x16. Logs: `speed-5070-none.log`, `speed-5070-dflash2.log` and their `.clocks`. Provisional: the CPU was at its thermal limit and the
spread is large.

| | Off | Router | Token ids |
|---|---|---|---|
| 5070, no drafter, tok/s (range) | 143.1 (138.1 to 145.4) | 129.1 (115.4 to 139.5) | 123.7 (106.3 to 145.0) |
| CPU share of evaluations | 10.4 to 10.7% | 10.3 to 10.8% | 10.3 to 11.2% |
| Predicted copies, used, per window | | 4.2 to 10.7, 1.9 to 2.9 | 2.2 to 2.5, 1.5 |
| Router ahead per window: wanted, late, no slot | | 92, 71 to 78, 8 to 10 | |
| 5070, DFlash 2, tok/s (range) | 199.7 (197.1 to 202.5) | **139.2** (134.4 to 144.3) | 184.0 (178.1 to 188.0) |
| CPU share of evaluations | 11.0 to 11.8% | 16.2 to 18.3% | 11.9 to 13.0% |
| Distinct CPU experts per window | 86 to 102 | 111 to 123 | 87 to 97 |
| Predicted copies, used, per window | | 47, 8 | 9.3, 5.4 to 6.0 |
| Router ahead per window: wanted, late, no slot | | 201 to 222, 32 to 35, 121 to 139 | |

Why, as far as these counters say:

- **With DFlash 2 the copies did harm.** Nearly every copy was a predicted one (47.8 copies, 47.1 predicted): they took the free slots before
  the swaps of the window could, and 83% of them went unused but entered the table for good and evicted residents. The CPU ran 25 to 35% more
  distinct experts. That is the cost that the replay did not charge.
- **Without a drafter little arrived in time.** Of 92 listed experts per window that were not on the card, 71 to 78 could not land before the
  next layer planned: a layer lasts about 0.2 ms and a copy 70 us, so after one swap on the link at most one or two per layer fit. The CPU
  share did not move. The 10% loss there is not explained by misses: the cost of the kernel branch and of the swap thread that watches
  without sleeping (on a second hardware thread of a pool core) was not measured apart yet.
- The token-id passes were also slower here than on 2026-12-14 morning (123.7 against 143.1 without a drafter), with a range of 106 to 145; the
  CPU at its thermal limit is the likely cause, so these runs are only good for the direction.

**Levers built after it (d3c17c6), measured below:** a predicted copy that its window did not use is given up instead of entering the table
(`Residency::discard`), so it evicts nobody; and the router ahead holds at most `--expert-prediction-spares` slots with copies that no
proposal has taken in, so the swaps keep theirs.

### Speed after giving up unused copies, and the levers (2026-12-15): it still does not pay

2026-12-15, 5070 alone (whole machine), `prediction_speed --modes off,router`, A-B-B-A twice unless "once" (4 passes per mode; once is 2),
the four texts of `draft_speed`, up to 400 tokens each, official sampling, context 32,768, int8 dense weights, 32 copies per window,
router with the best 12, 32 spares and margin 0 unless the row says otherwise. CPU power limit 120 W, 5070 power limit 250 W, 5070 memory
16,801 MHz and core 2,857 to 2,872 MHz under load in every run, PCIe Gen 4 x16. Commit c21feeb (the engine of 8e44709) or c21feeb plus one
patch, each patch alone. Logs, clocks, scripts and patches: `models/artifacts/2026-12-15/p7/`. The CPU package went from 68 °C to 95 °C over
the afternoon, and the off passes got slower with it (147 down to 130 tok/s without a drafter), so compare each row's columns only, not rows.

| Run (no drafter unless named) | Off, tok/s (range) | Router, tok/s (range) | Router vs off | CPU share, off and router | Predicted, used per window |
|---|---|---|---|---|---|
| d3c17c6 as is | 146.2 (143.0 to 147.5) | 134.7 (133.9 to 135.4) | -7.9% | 11.3%, 12.0% | 31.4, 3.7 |
| Margin 10,000 us: nothing copied (once) | 147.3 (146.9 to 147.7) | 143.9 (143.8 to 144.0) | -2.3% | 11.3%, 12.2% | 0, 0 |
| The same with 1 spare | 130.6 (124.6 to 134.5) | 127.1 (116.0 to 133.4) | -2.7% | 11.4%, 12.3% | 0, 0 |
| DFlash 2 | 189.9 (184.8 to 195.1) | 168.2 (163.2 to 173.9) | -11.5% | 12.2%, 14.1% | 32.0, 4.6 |
| DFlash 2, best 8 (once) | 194.6 (188.6 to 200.7) | 171.9 (168.9 to 174.8) | -11.7% | 12.1%, 13.8% | 31.8, 5.6 |
| Spares 16 | 143.5 (133.7 to 148.0) | 138.6 (137.2 to 140.7) | -3.4% | 11.3%, 11.8% | 16.0, 2.0 |
| Spares 64 | 144.9 (140.6 to 147.7) | 121.1 (117.9 to 124.1) | -16.4% | 11.4%, 13.3% | 47.6, 6.8 |
| Best 8 | 145.3 (142.5 to 147.6) | 125.9 (122.0 to 128.3) | -13.4% | 11.2%, 11.8% | 25.4, 4.2 |
| Best 16 | 145.0 (141.2 to 148.0) | 133.1 (130.5 to 136.2) | -8.2% | 11.2%, 12.2% | 32.0, 3.2 |
| Sleep 10 us instead of spinning | 144.9 (142.6 to 148.2) | 130.3 (125.9 to 132.4) | -10.1% | 11.4%, 12.1% | 30.6, 4.0 |
| The same, nothing copied (once) | 142.9 (142.3 to 143.6) | 138.6 (137.7 to 139.5) | -3.0% | 11.3%, 12.2% | 0, 0 |
| Side stream at the greatest priority | 130.4 (122.0 to 138.1) | 114.2 (104.8 to 121.2) | -12.4% | 11.5%, 12.6% | 31.8, 3.4 |
| Only experts hotter than the coldest resident | 138.4 (134.1 to 140.4) | 136.9 (131.8 to 141.5) | -1.1% | 11.4%, 12.0% | 5.1, 1.6 |
| The same with 8 spares | 135.4 (133.9 to 137.0) | 127.1 (122.1 to 130.8) | -6.1% | 11.7%, 12.6% | 2.5, 0.6 |
| The same with 8 spares, DFlash 2 | 170.8 (162.0 to 178.9) | 168.2 (165.5 to 170.9) | -1.5% | 12.7%, 13.3% | 6.0, 1.3 |
| **Committed, 02b553a** (hotter only, best 12, 32 spares) | 139.5 (136.6 to 142.0) | 131.3 (125.4 to 137.4) | -5.8% | 11.5%, 12.0% | 5.3, 1.6 |
| **Committed, 02b553a,** DFlash 2 | 196.3 (190.6 to 201.5) | 184.7 (179.9 to 186.8) | -5.9% | 12.1%, 13.2% | 16.1, 4.5 |

What they say:

- **Giving up unused copies did not fix it.** With them given up, the router ahead still loses 8% without a drafter and 11 to 12% with DFlash 2.
  Its copies are mostly wrong: 3.7 of 31.4 per window used without a drafter, 4.6 of 32 with DFlash 2. The cap of `--expert-prediction-spares`
  is reached in every window.
- **The loss grows with the number of copies,** and roughly in step with it: 0 copies -2.3%, 16 -3.4%, 31 -7.9%, 48 -16.4%. A copy that its window
  does not use still takes 70 us of the link and 1.77 MB of the RAM's bandwidth, which the CPU's experts and the swaps need in the same window.
  Copies that are used (2 to 7 per window) save at most about 45 us each, 1 to 4% of a window, and only if they land in time.
- **The fixed cost is 2 to 3%** without a single copy, and the CPU share is 0.9 points higher in it: more misses, with 1 spare as with 32, so not
  from the slots the spares take. The likely cause is that swaps wait for an idle link in router mode and land later. The kernel's branch
  of the graph is the other candidate. Neither was measured apart.
- **Spinning is not the fixed cost:** sleeping instead was slower, with and without copies. The priority of the side stream made fewer
  candidates late (17.7 against 24.8 per window) but did not help; that run was on the hottest machine, with the widest spread.
- **Best 8 lost more than best 12** with fewer copies (25 against 31). That does not fit the pattern above, and it was not looked into.
- **Copying only experts hotter than the coldest resident** (built in db54d0a, always on in router mode) cuts the copies to 5 per window without a
  drafter (about 30% used) and to 16 with DFlash 2 (28% used). Its first run gave -1.1%, inside the spread, but the run of the committed code
  gave -5.8%, so that -1.1% was noise. With DFlash 2 it halves the loss, -11.5% to -5.9%. It is never ahead of off.
- **Conclusion:** on the 5070 alone the router ahead does not beat off in any setting tried. Its ceiling here is small: the copies used, 1.6
  per window with the filter and no drafter, are worth about 1% of a window, less than the fixed cost of 2 to 3%. It stays **off**, and the branch is
  not worth merging for speed. To win, it would need far better precision than the router of the next layer on this layer's input gives
  (12 to 30% of copies used), or a fixed cost near zero. The 5060 Ti alone, where a miss costs the same but a copy 250 us, is worse placed.

## In the metrics

`/metrics` has both counts of the main card, `gravel_expert_predicted_copies_total{gpu}` and `gravel_expert_predicted_copies_used_total{gpu}`,
published once a second with the other expert counters (`api.md`). The metrics view of the page shows the share used over the time shown,
and says "Off" while nothing was predicted (`web-ui.md`). "Used" is as in the table above: the window routed to the expert, in time or not.
Both modes feed them: the router ahead's copies count as predicted copies like those by token ids, and a router copy that its window did not
use and that was given up still counts as predicted and not used.

## Not built

- **The router ahead from the next layer's own mix.** Gravel's layers read their input from four streams through a learned mix. Mixing the
  streams after layer `l` with layer `l + 1`'s expert mix would leave out only that layer's attention, and is likely nearer than layer `l`'s
  input. Not measured.
- **A margin against experts that go back and forth** (`drafting.md`) is a separate idea and was not tried here.
- **The 5060 Ti alone,** where a copy takes 250 us, was not traced. The replay takes `--copy-us 250` for it.
