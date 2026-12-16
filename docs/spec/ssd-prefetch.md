# Expert prediction as an SSD prefetcher (x1)

`ssd-experts.md` keeps the experts that do not fit in RAM in the pack and reads them when needed, and it left one question open: does
`--expert-prediction` (`token-id` or `router`, `expert-prediction.md`) pay when it also prefetches experts from the SSD into RAM? This file
answers it with A-B-B-A measurements across `--expert-ram` sizes, with and without `DFlash` 2, and in peer mode. **Measured** means a run on
this machine; **read** means that it follows from the code named.

## The answer

**No. Keep `--expert-prediction off` when experts are on the SSD.**

- **`token-id` loses whenever experts are on the SSD**: 7 to 15% without a drafter and 19 to 30% with `DFlash` 2. It roughly
  doubles the SSD reads per token, and only 2 to 24% of its prefetches are asked for while in RAM (0.5 to 1.7 hits per token),
  fewer the smaller the share.
- **`router` is level at 8 and 4 GiB** (−1.3% and −0.5% without a drafter, −7.1% and −0.4% with `DFlash` 2, every range overlapping off's)
  and **loses at 2 GiB and below** (−6.2% and −4.9% without a drafter, −2.6% and −11.1% with it). With all experts in RAM it loses 6 to 8%,
  as `expert-prediction.md` found. The small gain at 4 GiB in the provisional runs of 2026-12-15 (+2.6%, +5.8%) did not come back: it was noise.
- **`router` with `--cold-prefetch`** (3fed74b, off by default: also prefetch listed experts that are colder than the card's floor) loses
  more as RAM shrinks: −7% at 4 GiB, −13% at 2 GiB, −28% at the least. Its prefetches hit 7.5 per token at 4 and 2 GiB, but cost 14 to 54
  extra reads per token, and a read that is in flight delays the misses that the CPU waits for.
- **In peer mode** off loses only 4 to 8% with experts on the SSD, and prediction makes it much worse: token-id −13% and −24%, router
  −28% and −52% at 4 GiB and the least (measured with other jobs on the CPU, below).

Why (read and measured): a miss on the SSD costs about 1 ms, while the router knows the experts only one layer (0.2 to 0.35 ms) ahead, so a
prefetch rarely lands before the miss; and the drive has no spare capacity to waste. With 4 readers it delivers about 2,600 experts per
second (`ssd-experts.md`), and the off runs already read 7 to 35 experts per token, so every useless prefetch delays a useful read.

## Conditions

- **Harness:** `crates/gravel-core/examples/prediction_speed.rs` (a786585, with `--expert-ram` and the SSD counters), a copy built at
  eb5f166 (the hold fix of `ssd-experts.md` in, see below). Each cell runs off, token-id and router A-B-C-C-B-A twice: 4 passes per mode,
  each the four texts of `draft_speed`, up to 400 tokens each, official sampling, context 32,768, int8 dense weights, 32 copies per window (8 in
  peer mode), router best 12 / 32 spares / margin 0, token-id 75%.
- **Machine, 2026-12-16:** unless the peer section says otherwise, the 5070 alone (CUDA 0, a `--card both` job: both cards to the job,
  no other GPU job), power limit 250 W, memory 16,801 MHz under load in every sample (one 17,001 sample in four runs), core 2,850 to
  2,902 MHz, PCIe Gen 4 x16. CPU power limit 120 W; CPU package 41 to 89 °C over the runs. NVMe drive PCIe 4, 1.9 TB. Other
  agents' CPU jobs (builds, tests on the E-cores) may have run beside these; they are not recorded, except a 27 s build of mine during the first pass of the first 2 GiB run (12:31), which was then rerun.
- **Columns:** mean tok/s over the 4 passes (min to max), change against off in the same cell, SSD reads per token (into the cache, after a
  miss or a prefetch), prefetches per token, prefetch hits per token. Logs, clocks and scripts: `models/artifacts/2026-12-16/x1/`.

### No drafter

| Experts in RAM | Off | Token-id | Router | SSD reads/token: off, token-id, router | Prefetched, hit/token: token-id; router |
|---|---|---|---|---|---|
| All (10,240) | 153.5 (151.4-155.3) | 151.1 (146.5-156.8), −1.5% | 144.4 (136.9-150.8), −5.9% | none | none |
| 8 GiB (4,843) | 83.2 (81.6-84.2) | 77.4 (76.1-78.2), −6.9% | 82.1 (81.3-83.1), −1.3% | 7.3, 14.0, 7.2 | 6.0, 1.4; 0.1, 0.1 |
| 4 GiB (2,421) | 65.2 (63.7-66.5) | 58.1 (56.7-59.3), −10.8% | 64.8 (64.4-65.5), −0.5% | 12.5, 24.6, 12.7 | 11.2, 1.1; 0.3, 0.2 |
| 2 GiB (1,210) | 50.9 (45.6-54.0) | 43.1 (41.4-46.3), −15.2% | 47.7 (43.5-51.3), −6.2% | 16.9, 35.4, 19.1 | 16.4, 0.9; 2.6, 1.3 |
| Least (256) | 41.0 (38.7-42.8) | 35.7 (33.7-37.0), −12.9% | 39.0 (37.6-39.8), −4.9% | 28.6, 54.8, 37.1 | 21.7, 0.5; 9.3, 3.3 |

The 2 GiB row is the rerun (14:42 to 14:51). The first 2 GiB run (12:30) gave off 43.8 (36.7-48.5), token-id −9.4%, router +4.2%, with 1,460 us
per read against about 950 in every other run and my build in its first pass: disturbed, so not used. The off run of the cold-prefetch cell
at 2 GiB (13:17) gave 52.0 (50.3-53.5), which agrees with the rerun.

### `DFlash` 2

| Experts in RAM | Off | Token-id | Router | SSD reads/token: off, token-id, router |
|---|---|---|---|---|
| All | 229.4 (225.7-231.3) | 214.9 (209.3-221.0), −6.3% | 211.5 (206.7-213.8), −7.8% | none |
| 8 GiB | 105.5 (101.4-107.9) | 85.2 (79.5-92.9), −19.3% | 97.9 (93.1-103.8), −7.1% | 7.3, 17.3, 6.9 |
| 4 GiB | 74.7 (70.2-79.7) | 52.2 (42.8-56.6), −30.1% | 74.4 (72.8-75.9), −0.4% | 13.2, 35.1, 13.7 |
| 2 GiB | 54.2 (45.4-59.3) | 38.8 (36.2-42.9), −28.5% | 52.8 (47.2-60.6), −2.6% | 20.8, 55.9, 25.4 |
| Least | 36.4 (35.3-38.5) | 28.5 (26.5-29.6), −21.7% | 32.4 (31.3-34.3), −11.1% | 35.4, 79.0, 50.2 |

`DFlash` 2 still helps with experts on the SSD down to 2 GiB (+27% at 8 GiB, +15% at 4, +6% at 2 against no drafter, off), but at the least it
is 11% slower than no drafter (36.4 against 41.0): a verify window touches more distinct experts, so it reads more per token (35.4 against 28.6).

### Router with `--cold-prefetch` (off against router, no drafter)

| Experts in RAM | Off | Router, cold prefetch | SSD reads/token: off, router | Prefetched, hit/token |
|---|---|---|---|---|
| 4 GiB | 63.1 (57.2-66.7) | 58.7 (53.0-62.7), −7.0% | 12.5, 26.1 | 18.7, 7.6 |
| 2 GiB | 52.0 (50.3-53.5) | 45.1 (42.3-47.7), −13.2% | 17.1, 44.9 | 32.1, 7.5 |
| Least | 44.3 (43.0-46.7) | 32.1 (26.4-35.7), −27.6% | 29.0, 82.6 | 52.5, 4.9 |

### Peer mode

The 5070 main and the 5060 Ti peer (`--peer 1`, 8 copies per window), no drafter, 15:05 to 15:14. 5060 Ti: power limit 180 W, memory
16,801 MHz, core 2,595 to 2,827 MHz, PCIe Gen 4 x4. **Measured with company** (marked \*): from 15:06 other agents' CPU-queue jobs ran
beside the 4 GiB and least cells (a build, another agent's queue job, and a full test run that may read the drive), and the CPU package
reached 99 to 100 °C (it throttles there). No other GPU job ran.

| Experts in RAM | Off | Token-id | Router | SSD reads/token: off, token-id, router | CPU share: off, router |
|---|---|---|---|---|---|
| All | 162.2 (161.3-163.1) | 163.7 (163.3-164.4), +0.9% | 157.2 (155.4-158.5), −3.0% | none | 0.04%, 0.11% |
| 4 GiB \* | 155.0 (151.6-158.5) | 134.7 (126.4-146.2), −13.1% | 112.3 (107.6-114.9), −27.5% | 6.7, 11.8, 12.4 | 0.19%, 1.02% |
| Least \* | 148.8 (140.4-158.6) | 112.8 (100.3-127.4), −24.2% | 72.1 (70.6-73.6), −51.6% | 8.5, 18.4, 32.0 | 0.33%, 1.67% |

With off, **peer mode loses only 4% at 4 GiB and 8% at the least** against all experts in RAM, as `ssd-experts.md` expected: the two cards
hold the experts and the RAM is only the source of swaps (6.7 to 8.5 reads per token). Prediction is worse here than on one card: the
router's copies are swaps that now need SSD reads (12.4 and 32 per token instead of 6.7 and 8.5), and their prefetches almost never hit
(0.03 to 0.08 per token).

## Other observations

- **The n-gram reads suffer when token-id floods the drive:** the mean n-gram row read rose from about 130-320 us (off) to 270-570 us at 2 GiB
  and the least with token-id, and the window's wait for its rows from about 50-110 us to 90-330 us (`prediction_speed` prints both per pass).
  The router did not change them by more than the spread.
- **Read latency is flat:** about 0.93 to 1.13 ms per expert read in every undisturbed run, from 1 to 4.7 GB/s, so the drive was not
  saturated and the cost is the wait, not the bandwidth (`ssd-experts.md`, "Latency matters more than bandwidth").

## Correctness gates

- `answer_bits::a_small_share_of_experts_in_ram_gives_the_same_bits_as_all_of_them` (5070, card 0), the four answer hashes of main
  (2dd0db231aabee8d a8ceb242c59a7c3d 067632fa8f7bed1b 7e59e7b9418ac93f) and identical state hashes against all experts in RAM:
  at 4 GiB with off, token-id and router (a786585, 2026-12-15); at 2 GiB with off (f6eebcf) and with router plus `--cold-prefetch` (b0730ac).
  `GRAVEL_TEST_EXPERT_GIB` sets the share (whole GiB, default 4).

## The hold deadlock found on the way

At 2 GiB and at the least, the first runs of 2026-12-15 hung: `ExpertCache::hold` asked for a missing expert only on its first pass, so an
expert that arrived and was pushed out by another read before the holder looked was never read again. The fix (asked again whenever the
expert is missing and not queued, c864f06, landed as cd15f1c) and the test `ssd_experts::every_hold_ends_while_others_hold_and_prefetch_at_once`
(fails when no hold ends for 30 s): without the fix it stalled in 2 of 3 runs (the third was too slow to finish in 300 s), with it 0 of 7.
With 4 holders and a prefetcher on 256 places, many arrived misses are still pushed out by prefetches before their holder looks (wasted
reads, slow but not stuck): a place read for a waiting miss could be kept until a holder takes it. Not done.

## Not measured

- The 5060 Ti alone, prompt lengths (`--prompts`), and `token-id` with a lower `--percent`.
- Whether a lead of two or three layers (which `expert-prediction.md` estimates would hide a whole read) would make the router pay here.
