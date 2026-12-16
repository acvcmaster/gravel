# Experts on the SSD (s1)

Until now the engine refused to start without about 22.5 GB of free RAM, mostly for the 16.9 GiB of routed experts that it pinned. This
file says how the experts that do not fit in RAM stay in the pack on the NVMe drive and are read when needed, so that Gravel runs on
machines with less RAM. The owner asked for it on 2026-12-15. **Measured** means a run on this machine, **replayed** the offline replay of
recorded routes, **calculated** worked out from those, **read** that it follows from the code named.

## Parts

| Part | File |
|---|---|
| The cache of experts in RAM, its readers, its prefetch queue and the reads ahead of a prompt pass (s2) | `gravel-core/src/experts/cache.rs` |
| The store: all experts pinned, or the cache; copies of either to a card | `gravel-core/src/experts/store.rs` |
| Pinned staging memory for copies of experts that are not pinned | `gravel-sys/src/staging.rs` |
| Large `O_DIRECT` reads | `DirectFile::read_exact_at`, `AlignedBuffer` in `gravel-sys/src/direct_io.rs` |
| How much RAM the experts get, and the refusals | `gravel-core/src/ram.rs` (`ExpertRam`, `RamPlan::fit`) |
| The setting | `--expert-ram` in `gravel-settings` |
| The CPU mode's experts, all in RAM or the cache (s2) | `gravel-core/src/cpu/routed.rs` |
| Tests | `tests/ssd_experts.rs` (the cache against the pack), `tests/answer_bits.rs` (the whole model, all experts against 4 GiB), `tests/cpu_mode.rs` (the CPU mode, all experts against 1 GiB) |

## The tiers

1. **VRAM slots** of the main card, and of the second card in peer mode, as before (`decode-contract.md`, `peer-mode.md`).
2. **RAM.** Either all experts, pinned and mapped, exactly as before (`ExpertShare::All`), or as many as `--expert-ram` gives, in a cache that
   is **not pinned** (`ExpertShare::Cached`).
3. **The pack on the NVMe drive** for the rest.

### Why the cache is not pinned

Pinned memory is needed only as the source of a copy to a card: the kernels never read experts over PCIe (`plan.md`, "Expert storage"). A
cache changes its contents while copies may still read them, so a pinned cache would need a lease for every copy in flight and new `unsafe`
code to lend pieces of one pinned region. Instead every copy of an expert that is not pinned goes through a **stager**: 8 pinned pieces of
one expert each per card and use (swaps, prompt passes), each lent to the host again only once the event of its last copy has passed
(`StagingRing`). The extra cost is one `memcpy` of 1.69 MiB per copy on the swap thread, about 0.1 ms (calculated at 20 GB/s), against 70 to 250
us for the copy itself. Three stagers take 57 MiB of pinned memory and 5 MiB of buffers.

### Which experts stay in RAM

Hot by count: each expert has a decayed count of uses (`Heat` with `Policy::Decayed`, the code that ranks the slots of the cards). It counts when
the CPU runs the expert, when it is copied to a card, and when it is read in. A new expert takes the place of the one with the lowest score that
nobody reads. Time is counted in requests of the CPU (one per layer and window with misses), and a use counts half after **256 requests**,
about 6 windows.

**Replayed** on the routes of `expert-prediction.md` (5070 alone, 4,079 slots, the experts that the CPU ran), a quarter of each trace as warm-up
(`models/artifacts/2026-12-15/s1/replay.py`):

| Experts in RAM | GiB | No drafter: reads per token, share kept | `DFlash` 2: reads per token, share kept |
|---|---|---|---|
| 256 (the least) | 0.42 | 21.1, 16% | 22.3, 13% |
| 512 | 0.85 | 19.2, 24% | 19.4, 25% |
| 1,024 | 1.7 | 16.4, 35% | 15.5, 40% |
| 2,048 | 3.4 | 12.5, 50% | 11.2, 56% |
| 4,096 | 6.8 | 7.7, 70% | 6.7, 74% |
| all but the card's (6,161 / 6,351) | 10.2 / 10.5 | 4.2, 83% | 3.5, 86% |

The CPU ran 25.2 (no drafter) and 25.7 (`DFlash` 2) distinct experts per token there. The last row is not 100% because the replay starts with an
empty cache, so every expert's first use is a read; the engine starts with a full one. With a half-life of 2,048 requests the cache kept up to 15%
fewer at 1,024 to 2,048 places; 64 and 256 kept as many as LRU (within 1%), so the count is no worse than recency here and keeps the
policy code shared. Two texts of three chats do not settle it.

**At the start** the cache is filled in the interleaved order (every layer alike), as the cards are, so the cards' initial placement is copied
from RAM. Then the experts that a card holds are **demoted** below every other (`HostStore::demote`): the CPU does not run them, so they are the
first to give up their places.

### How a miss on the SSD is served

- **The CPU** (the miss service, `service.rs`): `HostStore::hold` takes the experts of a request. Those not in RAM go to the front of the readers'
  queue, ahead of any prefetch, and the service waits for them; then all of them are held (a read lock per place) until the job is done, so none
  can leave while the kernels read it. The CPU then runs them as before. The card's mailbox waits up to the n-gram timeout plus 5 s (15 s by
  default) before it reports a fault, far beyond a read.
- **A card** (swaps, the initial placement, predicted copies, prompt rings): `HostStore::copy_to` copies from pinned RAM as before, or else through
  the stager, from the cache if it has the expert, or else read from the SSD on that thread straight into the stager, **past the cache**. A swap is
  of an expert that was just missed, which the cache therefore has. A prompt pass reads every expert that the card lacks, and that scan would only
  push the hot ones out, so its reads go past the cache too, but not one by one (next section).

### Prompt passes read ahead (s2)

A pass knows at its start every copy it will make (`RingPlan`, layer by layer). Before its first layer, `HostStore::read_ahead` hands the
list of those experts that are not in RAM, in the order of the copies, to the cache's 4 readers (`ExpertCache::read_ahead`, `PassReads`). They
read them into **32 buffers of their own** (`PASS_BUFFERS`, 54 MiB, made when the first pass runs and counted in the RAM plan), at most 32 ahead of
the copies, never into the cache. The window thread's copies then take each from its buffer as it arrives (`PassReads::take` in
`HostStore::copy_to`), and copy the experts that are in RAM from the cache as before. The readers serve, in this order: a miss that the CPU waits
for, the pass's next read, a prefetch.

So the reads of layer N+1 run while the card computes layer N, and 4 run at once instead of 1. The window thread still queues a layer's copies
in order and may wait for a buffer, and the copies on the card wait for the layer that used each ring slot last, as before. Bits do not change:
the same bytes reach the same slots. An expert that left the cache between the start of the pass and its copy is read on the window thread as
before. A pass that fails or ends drops its reads; the next pass starts once no reader still writes a buffer of the last one.
- **Can the CPU kernels run on the buffer of an `O_DIRECT` read?** Not as the pack is: they read the tiled slot layout and the pack keeps the
  checkpoint's rows, so every read is laid out by `tile_payload` into its place (the same function as the full load). A pack that stored the
  experts tiled would let a read land in its place and be copied to a card as it is. That is a permutation of the checkpoint's bytes, so whether
  it keeps them "byte for byte" (`AGENTS.md`) is the owner's call, and a pack version 3. Not done.

### Peer mode

The cards relied on the shared mapped copy only as the source of their copies; they never compute from it. So nothing changes for the
exchange. Each card's swap thread has its own stager, and the peer's fallback to the CPU after a missed deadline is the same miss service, which
reads from the SSD if needed (the main card then waits beyond the 20 ms deadline, up to the host's limit, so a late peer and a cold expert cost
the time of a read). With the default allocation two cards hold all 10,240 experts and the CPU ran 0.03% of the evaluations (`expert-prediction.md`),
so **peer mode with a small `--expert-ram` loses almost nothing**: the RAM is then only the source of swaps.

### The CPU mode (s2)

`--gpu none` takes `--expert-ram` too (the owner, 2026-12-15). With all experts in RAM it reads them into unpinned RAM as before
(`gravel_core::cpu::experts::CpuExperts`). With a cache it uses this same cache without a card (`HostStore::load_cached_alone`: nothing pinned, no
stagers, no pass buffers), and each experts block takes one `HostStore::hold` for the experts its tokens chose (`gravel_core::cpu::routed`).
`CpuPlan::fit` counts the cache instead of all experts, with the same rules as `RamPlan::fit` (auto, all, a size, at least 256, the least
that runs), and a rotational disk is refused at start when some experts stay on the SSD. Details in `cpu-mode.md`.

## Reads

**In place, no new pack version.** The `Experts` section starts on a page, each blob is 433 pages (1,773,568 B) and starts on a page, so one
`O_DIRECT` read of a whole blob needs no alignment fix-up (`pack-format.md`). The codes and scales are read as they are. The scalars of all
10,240 experts are read once at the start (240 KiB in RAM), so every expert's are known without reading it.

**The readers:** 4 threads with blocking `pread` (`DirectFile::read_exact_at`, behind `gravel-sys`'s `direct_io` for the Windows port). Each read
is 433 pages, which the drive splits into several commands. Measured 2026-12-15 on this machine's NVMe drive (PCIe 4, 1.9 TB, 63% full), random
whole blobs with `O_DIRECT`, 150 reads per thread, one run each, other jobs on the machine (`randread.py`):

| Threads | Experts per second | GB/s | Latency p50, p99 |
|---|---|---|---|
| 1 | 1,437 | 2.55 | 0.68 ms, 0.87 ms |
| 2 | 2,242 | 3.98 | 0.86 ms, 1.45 ms |
| 4 | 2,601 | 4.61 | 1.51 ms, 2.07 ms |
| 8 | 2,687 | 4.77 | 2.95 ms, 3.43 ms |

4 threads reach 97% of 8 at half the latency. `io_uring` with registered buffers, as the n-gram reads use, would need 1.7 MiB of locked memory
per read in flight, against the 8 MiB limit of this user; plain reads of this size have no per-read overhead worth saving.

## Bandwidth budget

One expert is 1,773,568 B. A token routes 320 evaluations (40 layers, 8 each); the CPU's share comes from the cards' size, and the reads from
the cache's share of that (table above).

**What the drive allows** (calculated): tokens per second at most = experts per second / reads per token, if the reads were always in flight.

| Reads per token | 3 GB/s (1,690 experts/s) | this drive, 4 readers (2,600/s) | 7 GB/s (3,950/s) |
|---|---|---|---|
| 21 (256 in RAM) | 80 | 124 | 188 |
| 16 (1,024) | 106 | 163 | 247 |
| 12.5 (2,048) | 135 | 208 | 316 |
| 7.7 (4,096) | 219 | 338 | 513 |
| 4 (all but the card's, cold) | 423 | 650 | 988 |

**Latency matters more than bandwidth.** The CPU waits for a layer's misses before the layer goes on, and a token with 16 reads spreads them
over about 10 layers (replayed traces: 1 to 2 per layer). At 0.7 to 1.5 ms per wait that adds about 7 to 15 ms per token to the 7 ms of a window
without a drafter on the 5070 (calculated), so roughly 45 to 70 tok/s instead of 144, and 4,096 experts in RAM (6.8 GiB) about 85. These are
estimates, not measurements: see "Speed" below.

**So prediction matters much more here.** With all experts in RAM a caught miss saves the CPU about 45 us; with the expert on the SSD it saves a
read of 0.7 ms or more, 15 times as much. The token-id predictor caught 3 to 9% of misses (`expert-prediction.md`), so it would save about 0.5 to
1.5 reads per token. Knowing the experts one layer ahead removes 47 to 68% of the misses (replayed, "Perfect, one layer ahead"), but one layer
lasts 0.2 to 0.35 ms, less than one read, so the router ahead hides part of a read's latency, not all of it; two or three layers ahead
(48 to 65% found in the best 16) would hide all of it.

### The n-gram table shares the drive

A token reads 16 n-gram rows of 4 KiB, 64 KiB, against 16 experts of 1.69 MiB (27 MiB) at 1,024 places: the experts take 99.8% of the bytes.
The n-gram reads are latency-bound and few (16 per token, `ngram-queue-depth` 256). The expert readers keep at most 4 reads in flight, so an
n-gram read waits behind at most about 4 blob reads in the drive's queue: up to about 1.5 ms (calculated from the table above) instead of the
measured 0.17 ms p50 alone (`plan.md`). Not measured together yet. The n-gram rows are asked for at the window's start and hide behind the
embedding and layer 0; with experts on the SSD that margin may not suffice, which `gravel_ngram_read_seconds` will show.

## Prediction and the prefetch hook

- **`HostStore::prefetch(&[ExpertId])`**: any thread, does not wait. Experts not in RAM and not on their way go to the back of the readers' queue
  (at most 512 wait; more are dropped and counted), after every miss that the CPU waits for. A prefetched expert that is asked for while in RAM
  counts as a prefetch hit. Nothing happens when all experts are pinned.
- **`HostStore::in_ram(id)`**: whether an in-window copy can start at once.
- **The token-id predictor** (`--expert-prediction`, off by default) already chooses experts at the boundary on the swap thread. An expert that it
  would copy to the card but that is not in RAM is prefetched into RAM instead (`Worker::guess`), because a read does not land within a layer.
  So with prediction on, a predicted expert that misses the card at least finds the CPU's copy in RAM.
- **The router ahead** (`--expert-prediction router`, landed from `p7/router-ahead`): its swap thread reads a record per layer
  (`Worker::read_records`); a listed expert that is not `in_ram` is prefetched and not copied, the others are copied as before. Agreed on the
  board with p7 (2026-12-15). As an SSD prefetcher it does not pay (measured, `ssd-prefetch.md`): its lead is one layer, 0.2 to 0.35 ms, against about
  1 ms for a read.

## Configuration

`--expert-ram auto|all|GIB`, default `auto` (`settings.md`):

- **`auto`:** all experts pinned when they fit beside the rest of the RAM plan, which is exactly the behaviour before (and on this machine with 47
  GiB). Otherwise as many as fit in a cache, logged at the start ("experts in RAM: 2,560 of 10,240 (25.0%), 4.2 GiB, not pinned, ...").
- **`all`:** all of them or refuse, as before. The refusal suggests `--expert-ram auto` if that would fit.
- **A size in GiB** (up to two decimals): exactly that many experts' places, 1.69 MiB each. Refused if fewer than 256 (0.42 GiB), as much as all
  of them (use `all`), or if the plan does not fit; never rounded up or down to something else.
- **The least that runs** with the defaults is the embedding (0.95 GiB pinned), 256 experts (0.42 GiB), three stagers (62 MiB), the buffers of
  a prompt pass's reads (54 MiB), the snapshots (4 x 64.5 MB), what images may hold (768 MiB), and `--ram-free-mib` (2 GiB): about **4.8 GB
  available** (calculated). When `auto` cannot
  reach it, the refusal prints that plan's numbers and says "That is the least that runs".
- **A rotational disk** is refused when some experts are on the SSD, as for the n-gram table (`DirectFile::open`; `CardRunner::load` checks it
  before anything is loaded). With all experts in RAM and the n-gram table in RAM, any disk still does.
- **`gravel doctor`** prints how many experts `auto` (or the setting) puts in RAM, what that takes, and the least that runs, and judges the
  drive with that in mind.

## Metrics

`/metrics`, published once a second with the other expert counters:

| Metric | What |
|---|---|
| `gravel_expert_ram_experts` | Experts the RAM holds: 10,240, or the places of the cache |
| `gravel_expert_ram_lookups_total{result="hit"\|"miss"}` | Experts that the CPU and the copies asked of the cache, by whether it had them |
| `gravel_expert_ssd_reads_total`, `gravel_expert_ssd_read_bytes_total` | Experts read from the SSD, into the cache or straight for a copy |
| `gravel_expert_prefetches_total`, `gravel_expert_prefetch_hits_total` | Experts read in advance, and those asked for while still in RAM |

`gravel_expert_hits_total{tier="ram"}` keeps its meaning: evaluations that the CPU ran, whether their expert was in RAM or came from the SSD. The
metrics view of the web page shows them while some experts are on the SSD (`web-ui.md`), and `/metrics/history` keeps them.

## Correctness

- **All experts in RAM:** the code path of the pinned store is the one from before, unchanged except that the scalars are kept beside it. The
  test `answer_bits::prints_the_hash_of_every_answer` gave main's hashes (2dd0db231aabee8d a8ceb242c59a7c3d 067632fa8f7bed1b 7e59e7b9418ac93f) on the
  5070 at 6db60af.
- **A small share:** `answer_bits::a_small_share_of_experts_in_ram_gives_the_same_bits_as_all_of_them` runs the same four answers with all experts
  and with 4 GiB (2,421 experts), in one process one after the other, and wants the same hashes of tokens and of the whole committed state. It
  passed on the 5070 at 6db60af: the same four answer hashes and the same four state hashes. The
  placement on the card is frozen (`copies_per_window: 0`), so the CPU runs the same experts; only where their bytes come from changes. Swaps would
  make the placement depend on timing, and then bits differ as they would with any change of timing (`peer-mode.md`, "When the bits are equal").
- **The cache:** `ssd_experts` compares experts held, copied out and prefetched with the pack's bytes tiled independently, checks the counters,
  and checks that experts in use stay while experts used once leave.

## Speed

No speed claims. One labelled time, 2026-12-15 at 6db60af, the 5070 (card 0 of the queue), int8 dense weights, 3,000 slots and a frozen
placement, the four answers of `answer_bits` (150 tokens each, two through windows and two after a prompt pass of 1,500 tokens), in one
process: **12.0 s with all experts pinned, 30.6 s with 4 GiB (2,421 experts)**. With 4 GiB the cache answered 86% of 156,221 lookups, read 16,375
experts into RAM and 5,398 straight for the prompt rings (38.6 GB, 20.5 s of reads summed over the readers). One run each, with a cold cache and
other jobs on the machine; the passes' reads one at a time (below) are a large part of it. Log: `models/artifacts/2026-12-15/s1/answer-gate.log`.

## Not done

- **Prompt passes** now read ahead on the 4 readers (above). Not done: copying a layer's experts that are in RAM before those still being
  read (the copies keep the plan's order), and a shortest prompt for a pass (`--prompt-min-tokens`) that depends on the share in RAM.
- A measurement of the n-gram latency beside expert reads.
- A pinned cache (zero-copy swaps) for machines where most experts fit; and a tiled pack (above).
