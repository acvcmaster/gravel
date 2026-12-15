# Peer mode (M8)

The main card runs the model. Routed experts are split between its memory, the second card (the **peer**) and RAM. This file says
how the cards work together and why. The rules shared with one-card mode are in `decode-contract.md`. **Calculated** means worked out from
measured numbers in `kernel-measurements.md`.

## Parts

| Part | File |
|---|---|
| Kernels of the exchange | `kernels/nvidia/sm_120/peer.cu`, and `moe_plan_peer` and `moe_combine_peer` in `kernels/nvidia/sm_120/moe.cu` |
| Layout of the exchange memory, the peer's launches | `gravel-kernels/src/moe/peer.rs` |
| The peer as a card: slots, swaps, graphs, what happens when it fails | `gravel-core/src/experts/peer.rs` |
| Both cards behind the calls that one card has | `gravel-core/src/experts/tiers.rs` |
| Who gets how many experts | `gravel-core/src/experts/placement.rs` |

## The exchange

Memory mapped for both cards, one part per layer. The payload goes through host memory because the cards have no peer-to-peer access.

1. **`moe_plan_peer` on the main card** sorts each selection into three tiers: its own slot, the peer, or RAM. For the peer it writes the jobs
   and runs, ready to execute, the inputs of the rows that need them, and then one 64-bit **doorbell** with the window number and the counts.
   Every layer rings it, also with a count of 0, because the peer has to know that it can go on.
2. **`peer_fetch` on the peer** waits for the doorbell and copies jobs, runs and inputs into its VRAM, since the expert kernels read an input
   once per expert and tile.
3. **`moe_gate_up` and `moe_down` on the peer** are the main card's kernels with the same parameter struct, without a shared expert. The same
   code on the same inputs is what makes an expert's rows equal bit for bit on both cards.
4. **`peer_reply` on the peer** adds up each row's outputs, FP32 in ascending expert order, writes them to the mapped memory and then the reply
   word.
5. **`moe_combine_peer` on the main card** adds its own partial, the peer's, the CPU's and the shared expert, and rounds once. A row
   without peer experts does not wait for the peer.

All of this is queued before the window starts and fits into a captured graph on each card.

### One graph per window, not a polling kernel that never ends

| | Persistent kernel | Queued per window (chosen) |
|---|---|---|
| Launch cost per layer | none | 4 launches, 1 to 3 µs each if not overlapped, so 0.16 to 0.48 ms per window (calculated; an upper bound, as graphs launch faster) |
| Size of the work | must be scheduled by hand inside one kernel | each launch has its own grid |
| If the host dies or a word is lost | the card stays busy until something stops it | every wait is bounded, and the stream ends by itself |
| Swaps and tables | need their own protocol inside the kernel | ordered by the stream, as on the main card |

The launch cost is the price of never hanging a card. Merging `peer_fetch` with gate+up is the first thing to try if it matters.

### What is batched and what is not

- **One exchange per layer is the minimum.** The inputs of a layer depend on the output of the one before it.
- **All rows of a window travel together,** and all experts of a layer run in one launch. A round trip costs 10 to 11 µs for 1 row and 39 to
  49 µs for 8, so a row costs half as much in a window of 8.
- **Everything else is per window:** one launch of the peer's graph, one boundary for both tables, one reading of the times.

### Mapped loads and stores, not copies

Kernels write and read the mapped memory with 16-byte accesses. That was measured as about 3 times faster than copies for 1 row and about equal for
8, and it is the only form that works inside a graph without the host.

## Nothing waits for ever

| Wait | Limit | Then |
|---|---|---|
| Peer for a doorbell | that of the kernels that wait for the host | the peer skips the rest of the window at once |
| Main card for a reply | `PeerConfig::deadline` (20 ms, not tuned) | it asks the CPU. For the rest of that window the limit is a sixteenth |
| Main card for the CPU | unchanged | a fault, and the window is lost |
| Host for the peer's stream after a window | twice the peer's own limit | the peer is **lost** |

- **The CPU fallback is a second miss mailbox per layer,** with the same layout and the same service. Its entries and inputs are what the main card
  wrote for the peer, so asking the CPU is a single word. Its partial sums have their own place, so a late peer cannot write into them.
- **A lost peer** (a driver error, or a stream that does not finish) is not used again. The main card's copy of its table is emptied, and its
  experts become ordinary CPU misses. The engine goes on, slower, and logs it once.
- **A deadline miss changes bits,** because the CPU adds in another order inside an expert. The output stays correct up to rounding.

## Equal bits with and without the peer

An expert's output has the same bits on either card. The **sum** over experts does not: one card computes `((o0 + o1) + o2) + ...` in ascending
order, and two partial sums are added in another order. FP32 addition is not associative, so a few BF16 outputs round differently, and the
router's ties turn some of that into another expert. With partial sums only a tolerance is possible.

So there are two forms of the reply, `ReplyForm`:

| | `Sums` (default) | `Outputs` |
|---|---|---|
| The peer sends back | one row of 8 KB per window row | one row of 8 KB per expert and window row |
| The main card adds | partial sums | every output in ascending order, as if it had run them |
| Bits | those of another order of adding | **those of one card that holds the experts of both** |
| Back per layer, 8 rows, 65% on the peer, over 7 GB/s (calculated) | 64 KB, 9 µs | 340 KB, 49 µs |

`Outputs` costs about 1.6 ms more per window (calculated), so it is for checking and not for speed.

**When the bits are equal:** with `Outputs`, a frozen placement (`copies_per_window: 0`), the same experts in RAM with and without the peer, and
no deadline miss. The comparison is with one card that holds the main card's and the peer's experts together. One card with fewer experts runs
the rest on the CPU, whose sums inside an expert have another order, so that comparison can only have a tolerance in any form.

**Greedy text with `Sums` diverges early,** because a few percent of the choices are near ties that any rounding flips. This is not specific to
the peer: with the same tokens given, sums are about as far from `Outputs` as one card with the CPU tier is
(`sums_differ_from_outputs_no_more_than_the_cpu_tier_does`).

## Placement

- **Counts are fixed at startup.** `--peer-alloc MAIN,PEER` gives percentages of the 10,240 experts. The boundaries are rounded to whole experts, so
  shares that add up to 100 cover every expert. Refused with the numbers: a total over 100, a share of 0, and a share that does not fit its
  card after dense weights, KV, scratch, the prompt ring and the spare slots. Without the option the main card fills first, then the peer.
- **Each card is one `CardTier`** with its own slots, spares, swap thread and link.
- **The peer ranks below the main card.** Its swap thread learns from the same routes and also sees the main card's table. An expert that the main
  card holds is worth nothing to the peer, so it is the first to be replaced. One that leaves the main card is a candidate at once. The hottest
  experts therefore end on the main card and the next on the peer.
- **During such an exchange** an expert is on both cards, and the one it replaced is in RAM only, until the peer's copy lands a window or two
  later. The counts per card never change. The expert that is in RAM meanwhile was the coldest of the main card.
- **The main card has two tables,** its own and a copy of the peer's, both changed on its stream at the same window boundary as the peer's.

## Prompts

**The peer runs its own experts in a pass** (`experts/peer_pass.rs`). Before a pass, `RingPlan::beside` leaves the experts that the peer holds
and the main card lacks missing from the pass's table and copies only what neither card holds into the ring. Each chunk's expert block is then
an exchange as in a window: `moe_plan_peer` writes the peer's jobs, runs and inputs and rings, the peer fetches, runs
`MoeKernels::experts` (the main card's kernels, FP4 too with `--prompt-fp4`) and replies, while the main card runs its own experts, and
`moe_combine_peer` waits only for rows with work on the peer. No kernel changed.

- **One part of the exchange memory for the whole pass,** sized for a chunk: 4.2 MB with `Sums` and 32 MB with `Outputs` for 512 rows, and a
  6 MB fallback mailbox through which the inputs travel. Exchanges follow each other, because the main card plans a chunk only after it has
  combined the one before.
- **Every exchange has a number of its own** in place of the window, as the part is used again at once. The numbers count up from pass to pass
  and are written to both cards before the pass. The host queues the peer's side of each exchange just before the main card's, so neither
  card's queue runs far ahead of the other.
- **No CPU behind it.** The host serves no mailbox during a pass. An exchange that misses the deadline faults on the fallback mailbox, the pass
  fails with `DecodeError::PeerLate`, and later passes run without the peer (`pass_misses` counts it). Windows still use it.
- **Which passes:** those of at most `PeerConfig::pass_tokens` tokens, 1,024 by default; 0 keeps the peer out, as before. The peer's
  buffers for a chunk (43 MB for 512 rows, more with FP4) are planned with its memory and shown as "prompt buffers".
- **Bits:** with `Outputs` a pass has the bits of one card, as an expert has the same bits on both and the outputs are added in their places.
  With `Sums`, the logits are within rounding (`tests/peer_prompt.rs`).

### Why only short passes

An exchange moves the chunk's inputs to the peer and its sums back: 2 MB and 4 MB for 512 rows. The 5060 Ti sits on `PCIe` 4 x4
(`nvidia-smi` under load), about 7 GB/s, so that is about 0.9 ms per layer and chunk that nothing hides, as the main card waits for the reply
before its next chunk. The ring instead copies a fixed 0.45 s of experts per pass, which runs beside the layers before and hides once a
layer's computation is longer than its copies, from about 1,400 tokens on the 5070.

Measured, one pass each, chunks of 512, the same engine with `pass_tokens` unlimited (peer) and 0 (ring), A-B-B-A, four times each
(`models/artifacts/2026-12-14/peer-prompt/limit1`, conditions as in `prompt-path.md`):

| Tokens | Peer | Ring |
|---|---|---|
| 512 | 206 to 230 ms | 501 to 555 ms |
| 1,024 | 400 to 422 ms | 526 to 596 ms |
| 1,536 | 590 to 606 ms | 554 to 580 ms |
| 2,048 | 780 to 791 ms | 653 to 660 ms |

The peer costs about 0.07 ms a token over the main card's own computation, and the ring about 0.5 s up to 1,400 tokens and little after.
Hence the default of 1,024. The last pass of a long prompt is usually short, so it gains there too.

## Metrics

Per tier: percent, count and GiB at the start, and hits. For the peer: round trip (doorbell to reply seen, on the main card's clock), how long the
main card really waited, the peer's own time from doorbell to reply, and deadline misses. The kernels write the times next to the doorbell, and
the host reads them between windows.

## Checked by `gravel-core/tests/peer.rs`, in both card orders

- Every expert's output row has the same bits on both cards, with 24 rows, more than a decode window has.
- Two cards with `Outputs` give the bits of one card with the experts of both, over four layers, as graphs and launch by launch, with and without
  40% of the experts in RAM.
- The whole model gives the same 96 greedy tokens for two splits. No card holds it alone, so the splits are compared with each other.
- A late peer, one that never answers, and one that was disconnected. The last two have the bits of ordinary misses.
- Prompt passes have the bits of one card, and the output stays right while experts are swapped.

And by `gravel-core/tests/peer_prompt.rs`, on the whole model:

- With `Outputs`, two-card passes of 2,048 and 252 tokens give the logits of one card bit for bit, in both card orders, with 30% and 10% of the
  experts in RAM so that the ring runs too, and with `--prompt-fp4`. With `Sums`, the same token and KL(one card || two) of 1.2e-4 and 1.7e-4.
- Prefix reuse after two-card passes (5 layers, `Outputs`, nothing in RAM): reused, cold and one-card runs give the same logits, tokens
  and states.
- By default a pass of 2,048 tokens leaves the peer out and one of 252 uses it.

**Not covered:** a card that fails with a driver error, or whose stream hangs in spite of the limits. The first takes the same path as
`disconnect_peer`, which is tested. A peer that misses the deadline in a pass (`DecodeError::PeerLate`) is not tested.

## Open

- **The deadline, the reserve and the copies per window** are guesses. The 32 copies per window were chosen for one card.
- **Swapping between the cards costs two copies** for each expert that moves up, and it moves many: an expert on the peer is copied to the main card
  as readily as one in RAM, although a miss there costs far less.
- **Second copies of main-card experts in the peer's spare memory** (`docs/plan.md`) are not built.
- **The peer spins during a window,** also in layers that have no work for it.
- **Prompt exchanges do not overlap anything.** The main card waits for the reply before the next chunk's attention, although that
  attention does not need it: only the injection of the chunk's experts into the streams does. Running the next chunk's attention while the peer
  works, with two sets of the chunk buffers, would hide most of the 0.9 ms and lift the limit of 1,024 tokens.
- **Some layers to the peer, the rest through the ring** in passes of 512 to 1,536 tokens, so that the copies of the others hide behind the
  computation: calculated from the table above, 10 to 15% less time. Not built, and the constants would have to be measured per machine.
- **A failed pass after a deadline miss** is not run again without the peer: the sequence is lost, as after any failure in a pass.
