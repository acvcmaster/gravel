# Batching (M7)

How several sequences generate at the same time on one card. The state rules are those of `decode-contract.md`, the prompt path is in
`prompt-path.md`. **Calculated** means worked out from known sizes or measured numbers. Nothing here is tuned.

## State of the work (2026-12-11)

**Built:** mixed windows and their graphs, the state and the memory plan of up to 8 slots, the scheduler, `gravel serve --slots N`, and the
handling of failures below.

**Not built yet:** the prompt path for several slots, because it has to follow the work on prefix reuse in `generation.rs` and `prompt.rs`.

- With `--slots 2` or more, `CardRunner` loads no prompt path, so **every prompt goes through windows of 8 tokens**, which is several
  times slower for long ones. `Engine::prompt` refuses any slot but the first, because its commit tables hold the first slot's state only.
- The scheduler already shares the time with passes and lets prompts take turns. This is tested with a scripted engine. The shorter pass
  while others decode is only a flag that the engine does not use yet.
- Reuse of a prefix for each slot: a history and snapshots per slot, and an admission that prefers the free slot with the longest common
  prefix.

## Words

- **Slot:** the state of one sequence on the card. `gravel serve --slots N` sets how many there are, 1 to 8. The slots of experts are
  something else and are always called expert slots here. In the code of `decode`, a slot is a *sequence*.
- **Segment:** consecutive rows of one slot in a window, 1 to 8.
- **Mixed window:** up to 16 rows, made of segments of different slots.

## A mixed window

Hyper-connections, the router, the experts, the projections of both kinds of attention and the head treat each row on its own. They run over
all rows at once, as they do for one sequence. The other kernels look at neighbouring rows or at committed state, and run per segment:

| Kernel | What it needs of its segment |
|---|---|
| `gdn_delta` | `S` and 3 rows of history |
| `qsa_rotations`, `qsa_prepare`, `qsa_score`, `qsa_select`, `qsa_flash`, `qsa_merge` | the committed count, the cells, the indexer keys |
| `ple_conv` | 9 rows of history |
| `gdn_commit`, `ple_commit` | the state, and how many rows to keep |

Each has a second entry point, `..._batch`, that covers every segment in **one launch**. A block finds its segment in a small device table,
moves the pointers of the old parameter struct to that segment's rows and state, and runs **the same kernel body** as a window of one
sequence. So a segment is an old window at other addresses: the state rules hold for it, each segment has its own `commit(n)`, and it may have
up to 8 rows, so drafting in a batch needs no new kernel.

**The tables.** A static one per layer holds the addresses of every slot's state. The table of segments (slot, first row, rows, committed
count) is written before each window, with the tokens and the window number.

Not chosen:

- **Attention launched once per segment.** It needs no new kernels, but 30 GDN and 50 QSA launches per window for each further slot, one
  after the other. At a few µs each, 8 slots add milliseconds (calculated) to a window whose whole budget is 7 to 11 ms.
- **A window per sequence, taking turns.** The dense weights and the experts are read again for each, so nothing is gained.
- **One row per sequence only.** Short prompts would crawl, and drafting would need all of this again.
- **A table per row for the recurrences.** A segment's rows go through `S` in order and read each other's convolution inputs, so the
  segment is the natural unit.

## Graphs

A graph fixes the grid of each launch. There is one per **total number of rows**, 1 to 16, whatever the segments are:

- Launches over rows have the grid for that number.
- Launches over segments have the grid for `min(rows, slots)` segments, and blocks past the real count return at once.

A graph for each composition would mean thousands. One graph for all of them would need the number of rows in device memory in every kernel,
the experts and dense layers included, and grids for 16 rows in a window of 1.

**With one slot none of this is used:** the 8 graphs, the kernels they launch and the buffers are those from before. With more slots every
window is a mixed one, also when one slot is busy, so there is no second set of graphs.

## When bits are equal

With the **same placement of the experts**, a row's bits do not depend on how many rows its window has or whose they are:

- **Tensor-core products** compute a token's column from that column alone. Grids grow by whole tiles of 8 tokens.
- **QSA** splits a row's cells over `256 / rows` lanes, at most 32, and the sum depends on their number. Every window up to 8 rows uses 32. A
  mixed window always uses 32, with 16 rows too. Chunks of the prompt path use fewer, so their bits differ from a window's.
- **GDN and the n-gram block** see only their own segment.
- **Experts on the CPU** quantize each row on its own and are added in ascending order.

Two things do change bits:

- **Where an expert runs.** The CPU quantizes activations and the card does not. Swaps are asynchronous, so even two runs of one request
  alone can differ. This is why the gate says "when placement is frozen". `EngineConfig::copies_per_window = 0` freezes it.
- **How a long prompt is cut into chunks.** The cut depends on the prompt alone, whoever else is running (see "Scheduling").

**Random numbers belong to a slot.** A generation has its own generator, seeded by its request, and draws one number for each chosen token.
Temperature, top-k and top-p are per row too. So with frozen placement, the same request with the same seed gives the same tokens alone and
in a batch, at any temperature. Without it, answers repeat as well or as badly as they do alone.

## Memory

Calculated, for the whole model:

| Part | Size |
|---|---|
| Recurrent state of a slot | 64.6 MB, or 36 expert slots |
| KV of a slot | 21.1 KB per token of context and 5.2 MB: 697 MB at 32K, or 393 expert slots |
| Window buffers for 16 rows instead of 8 | once, whatever the number of slots |

**Every slot gets the full context.** `--context` stays what one request can use, and `--slots` multiplies it. All of it is allocated at startup
according to `MemoryPlan`, and refused with the numbers if it doesn't fit. Admission is then one question: is a slot free?

Not chosen:

- **A shared pool of cells with admission by memory.** A request without a token limit may use the whole context. Either each request reserves
  that, and a pool of one context runs one request at a time, or they reserve less and something has to give when the pool runs out.
- **Preemption by moving cells to RAM** is what would give. Only a pool needs it, so it is **not built**. The static table has an address per
  slot, so a pool of contiguous ranges can be added without changing a kernel.

## Experts

- The mailboxes, the CPU service, the route reports and the experts' scratch have room for 16 rows instead of 8. Their code does not change.
- The swap policy counts time in rows, so one window of 8 slots ages the past as 8 windows of one do. With a different topic in each slot
  more experts are wanted and more of them miss. Whether the half-life of 64 rows suits that has to be measured.

## Scheduling

One thread, as before. Between two pieces of work it drops cancelled requests, admits new ones and picks the next piece:

1. **Admission.** A free slot takes the oldest waiting request. The queue of 32 stays in front.
2. **A mixed window** has a row for every slot that decodes. The rest of the 16 rows goes to prompts too short for the prompt path, up to 8
   tokens each, in turn. With at most 8 slots nobody who decodes waits for a place, and at least one such prompt moves.
3. **A pass of the prompt path** runs alone, because it queues everything at once and waits.

**Prompts and decoding share the time evenly.** After a pass, the slots that decode get windows until those have taken as long as the pass did. If
nobody decodes, passes follow each other. Several long prompts take turns, pass by pass.

**A pass is shorter while others decode.** A pass of 4,096 tokens takes about 1.3 s, and any pass takes at least 0.45 s, for the copies. While
somebody decodes, a pass takes about 1,024 tokens, so the pause stays near half a second, and long prompts pay for it. The bits stay the same:
a slice ends at a multiple of the chunk, and what is left of the pass that would have run alone still runs as a pass, so no token moves from
a chunk to a window.

## Failures and cancellation

- **Cancelled, or nobody reads the answer:** the slot is left out of the next window. Nobody else notices.
- **A slot's own problem,** such as logits that are not finite or a full context, ends that slot. The other segments are committed.
- **A window that fails as a whole,** because n-gram rows or CPU experts did not come, has committed nothing, and by the state rules nothing
  committed has changed. Each segment then runs again **alone**, with the same random number. One that fails again loses its sequence, and the
  others go on. The CPU service refuses a whole layer for one row that is not finite, and this keeps such a slot from ending its neighbours.
- **A failed pass** leaves layers at different positions, but only those of its own slot.
- **A failure of the driver** breaks the engine and ends every request, as before.

## Prefix reuse and drafting

- The engine has a **current slot**. `begin_sequence`, `window`, `commit`, `prompt` and the rest of the interface for one sequence work on it, so code
  for one sequence, such as snapshots, works for every slot after `select`.
- A draft window in a batch is a segment of several rows with `Choose::All` and then a commit of its own number of rows. Who drafts has to
  divide the 16 rows. This is not built.

## Left for tuning

- The 16 rows, the 8 slots, the slice of 1,024 tokens, the even split of time, and the policy's half-life with several slots.
- The commit reads and writes 2 MB of `S` per GDN layer and slot. A row that is certain to be kept could write the state directly.
