# Expert prediction

Before this, placement only followed what was used: decayed heat, and after each window the swaps of its missed experts
(`drafting.md`, "The limit of swaps per window"). This file is about fetching the experts that the coming windows will use **before**
they need them: what each idea would have caught, measured offline on recorded chats, what was built, and what it gave on the cards.
**Read** means that the line follows from code named here, **replayed** that it comes from the offline replay, **measured** that it
comes from the cards.

## The time there is

A layer's experts are planned by `moe_plan` once per layer and window: one thread per expert reads `residency[expert]` once and puts
the expert on the card, the peer or the CPU (read, `kernels/nvidia/sm_120/moe.cu`). So an expert has to be in the table before its layer plans, and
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

## In the metrics

`/metrics` has both counts of the main card, `gravel_expert_predicted_copies_total{gpu}` and `gravel_expert_predicted_copies_used_total{gpu}`,
published once a second with the other expert counters (`api.md`). The metrics view of the page shows the share used over the time shown,
and says "Off" while nothing was predicted (`web-ui.md`). "Used" is as in the table above: the window routed to the expert, in time or not.

## Not built

- **The router ahead.** It needs, for each layer `l` below 39: the router of layer `l + 1` multiplied with the input of layer `l`'s experts
  (1 MiB of weights, the same as `moe_logits`), the best 12 or 16 of each row written to mapped memory with a word that says the layer is
  done, and a host thread that watches those words during the window and starts the copies through the mechanism above. That is new work in
  `kernels/nvidia/sm_120/moe*.cu` and in the captured graph of `decode/window.rs`, both outside of this task, and it adds a kernel per layer to every window
  unless it runs beside the experts on a second stream. The replay gives it 0.4 to 0.5 ms per window on the 5070 without a drafter
  (about 6%), before the cost of 44 to 56 wasted copies per window; with DFlash 2 more, since there were 97 misses per window.
- **The router ahead from the next layer's own mix.** Gravel's layers read their input from four streams through a learned mix. Mixing the
  streams after layer `l` with layer `l + 1`'s expert mix would leave out only that layer's attention, and is likely nearer than layer `l`'s
  input. Not measured.
- **A margin against experts that go back and forth** (`drafting.md`) is a separate idea and was not tried here.
- **The 5060 Ti alone,** where a copy takes 250 us, was not traced. The replay takes `--copy-us 250` for it.
