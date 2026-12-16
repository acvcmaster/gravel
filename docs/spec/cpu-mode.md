# CPU mode (`--gpu none`)

The whole model on the CPU, from the same `.gravel` pack, behind the same backend as a card: `gravel serve`, `chat`, `complete`
and `bench` work unchanged with `--gpu none`, and `gravel doctor` says whether it fits. The owner decided on 2026-12-14 that Gravel
has this mode ("It only makes sense to implement CPU mode"). It is for the same single model shape as everything else, and it is
**experimental**: far slower than any card. **All figures here are provisional:** the machine's RAM is suspected of rare bit flips,
other agents built and ran jobs on it at the same time, and the CPU power limit was 120 W.

## Parts

| Part | File |
|---|---|
| Dense layers in BF16 or int8 rows, `y = W x` for some tokens at once | `gravel-cpu/src/dense.rs` |
| The delta rule of GDN, dot products and weighted sums of attention | `gravel-cpu/src/vector.rs` |
| Parallel loops over disjoint chunks of buffers | `gravel-cpu/src/chunks.rs` |
| Routed experts: the CPU tier's kernels, unchanged | `gravel-cpu/src/partial.rs`, `tiled.rs` |
| The weights in RAM, read from the pack | `gravel-core/src/cpu/weights.rs`, `experts.rs` |
| The routed experts: all in RAM, or the cache of `ssd-experts.md` with the rest on the SSD | `gravel-core/src/cpu/routed.rs` |
| The forward pass over a chunk of tokens | `gravel-core/src/cpu/model.rs` |
| The sequence, its KV cells and its snapshots for prefix reuse | `gravel-core/src/cpu/state.rs` |
| Choosing tokens as `head_sample` does | `gravel-core/src/cpu/sample.rs` |
| What it takes of the RAM | `gravel-core/src/cpu/plan.rs` |
| The engine's `Runner`, loading and metrics | `gravel-core/src/cpu/runner.rs` |
| The setting, and what is refused with it | `gravel-settings`: `Cards`, `check.rs` |
| `gravel doctor` | `gravel-core/src/doctor/cpu.rs`, `gravel/src/doctor.rs` |

`unsafe` code stays in `gravel-cpu`; the model in `gravel-core` is safe Rust on top of it.

## How it runs

- **The forward pass is the reference's**, operation by operation, with its BF16 roundings (`gravel_model::reference`, `text-decoder.md`),
  so the CPU mode is the reference run fast rather than a model of its own. The differences: sums are `f32` in 8 lanes instead of `f64`; the
  dense layers read int8 rows with `--dense int8`; the routed experts run on the CPU tier's kernels, which round their inputs to 24-bit fixed
  point and add the experts' outputs in `f32` before one rounding, as the cards do; the n-gram projections are scaled after the product, as
  the cards do; the attention softmax is `f32`; and the cells that QSA attends are added in the order of their groups.
- **Chunks.** A prompt runs in chunks of `--prompt-chunk-tokens` (512 by default): every dense layer takes the rows of a chunk together, so
  its weights are read once per chunk. GDN's recurrence runs token by token, its 32 heads in parallel; attention runs token by token, its
  heads and tokens in parallel. An answer runs one token at a time.
- **A result does not depend on the chunk.** Each output of a dense layer is one chain of fused multiply-adds in column order, whatever block
  of rows and tokens it runs in, and the expert kernels give the same bits for a row alone or with others. So a prompt that is cut
  elsewhere, or reused from a snapshot, gives the same bits as a cold one. `gravel-cpu`'s
  `gives_the_same_bits_for_any_number_of_tokens_and_threads` checks the dense part.
- **Weights.** Dense weights are read from the pack's BF16 tensors into ordinary RAM, as they are or rounded to int8 rows as `--dense int8`
  does on a card (`max |w| / 127` per row, ties to even). Routers, `in_proj_b` and `in_proj_a` of GDN, the shared experts' switch and the
  n-gram projections stay BF16 in both, as on a card. The 10,240 routed experts are read with `O_DIRECT` into RAM in the layout of a VRAM
  slot, which the CPU tier's kernels read, as in offload mode; nothing is pinned.
- **Experts on the SSD** (`--expert-ram`, the owner's decision of 2026-12-15). When all experts do not fit, or `--expert-ram` gives a
  size, only that many stay in RAM, in the same cache as with a card (`ssd-experts.md`), and the rest are read from the pack when a layer
  needs them. Each experts block takes one `HostStore::hold` for the experts its tokens chose: those not in RAM go to the front of the 4
  readers' queue and the block waits for them, then none of them can leave until the kernels are done. The bytes are the same as with all
  of them in RAM, so the bits are too. The cache needs at least 256 places, the experts of a whole layer, because a chunk of 512 tokens
  can choose all of them. The CPU mode has no prediction, so nothing is prefetched; reads are what a token waits for.
- **The n-gram table** is the same `NgramStore` as on a card: on the SSD by default, in RAM with `--ngram-table ram`. A chunk's rows are
  collected before its first layer, into ordinary memory.
- **Threads.** The engine's thread and its pool run on the CPUs that `gravel_cpu::topology` gives the engine (`--cpus`, `--cpu-threads`):
  one thread on each performance core but that of CPU 0. Loading may use every CPU, as it does with a card. Without AVX2, FMA and F16C the
  engine refuses to start; AVX-VNNI is used for the experts where it is there. arm64 with NEON is being added (the owner, 2026-12-16,
  Apple Silicon first; `docs/spec/macos.md`); until it lands, arm64 is not supported.
- **Prefix reuse.** One slot keeps its sequence and up to `--snapshots` snapshots (4 by default) of the state that cannot be cut back: GDN's
  recurrent state and convolution inputs, the n-gram block's convolution inputs and the indexer's incomplete group, about 64 MB each. KV
  cells and compressed indexer keys are cut back to any length. A snapshot is taken before the last token of every prompt, which serves the
  same prompt again and any that goes on from it; a prompt that goes on from all committed tokens continues the live state.
- **Sampling** is that of `head_sample` on a card: the best 64 logits, the lowest id first among equal ones, temperature, top-k, top-p, and the
  same random numbers per request seed.
- **Metrics.** `/metrics` and the console get the same counters: tokens, prompt and decode rates, prefix-cache hits, n-gram reads, KV cells,
  and every expert evaluation counted as a hit of the RAM tier, which holds all experts or the cache's share of them. With a cache,
  `gravel_expert_ram_experts`, `gravel_expert_ram_lookups_total`, `gravel_expert_ssd_reads_total` and `gravel_expert_ssd_read_bytes_total`
  count as with a card.

## What it does and does not do

| | CPU mode |
|---|---|
| `serve`, `chat`, `complete`, `bench`, `doctor` | Yes |
| OpenAI and Anthropic APIs, streaming, tool calls, the web page, `/metrics` | Yes, unchanged |
| Prefix reuse | Yes, with snapshots as above |
| The n-gram table on the SSD or in RAM | Yes |
| `--dense bf16` and `--dense int8` | Yes |
| `--context` | Yes; its KV cells take 20 KiB per token of RAM |
| `--slots` above 1 | **Refused** at start: one request at a time |
| `--drafter` | **Refused** at start: no drafting |
| Images | `--vision on` given explicitly is **refused** at start; with the default, the mode starts without images and every request with one is refused with the reason |
| Two cards, `--peer-alloc` and the other options of a second card | **Refused**: there is no card, also when they come from the config file |
| `--expert-ram` | Yes, as with a card: what does not fit in the size given is read from the SSD |
| Options of the cards: `--gpu-experts`, `--vram-free-mib`, `--prompt-path`, `--prompt-pass-tokens`, `--prompt-ring-experts`, `--prompt-min-tokens`, `--prompt-fp4`, `--prompt-timeout-secs`, `--window-rows`, `--batch-rows`, `--swap-*`, `--expert-prediction*`, the limits of images | **Refused** with another value than the default, as settings without an effect are (`settings.md`), and also when they come from the config file and `--gpu none` from the command line: a file made for a card is not honoured in part without a word |

**It is never chosen by itself.** Without a usable card, `gravel serve` and the others refuse to start, with the driver's error and the
option of the CPU mode in the same message.

## Memory

All of it is known from the settings, checked as a whole before anything is read (`CpuPlan::fit`), and refused with the numbers, with
advice if `--ngram-table ssd`, `--dense int8` or `--expert-ram auto` would fit.

The routed experts count as what `--expert-ram` gives them. With `auto`, the default, that is all of them if they fit beside the rest,
and otherwise as many as fit (at least 256, 0.45 GB); `all` is all of them or a refusal; a size is that many places of 1.69 MiB, refused if
fewer than 256, as much as all of them, or more than fits. When some experts stay on the SSD, a pack on a rotational disk is refused at
start, before anything is read.

| Part | BF16 | int8 |
|---|---|---|
| Routed experts, all in RAM | 18.1 GB | 18.1 GB |
| Routed experts with `--expert-ram`, per expert in RAM | 1.77 MB | 1.77 MB |
| Dense weights, the embedding included | 5.7 GB | 3.4 GB |
| KV cells and compressed keys, per token of context | 21.8 KB | 21.8 KB |
| Recurrent state, and each snapshot | 66 MB | 66 MB |
| Working memory of a chunk of 512, or of loading if that is more | 0.13 GB | 0.13 GB |
| The n-gram table with `--ngram-table ram` | 20.5 GB | 20.5 GB |

With the defaults (BF16, context 32,768, 4 snapshots, the table on the SSD) that is 25.0 GB (23.3 GiB, as `gravel doctor --gpu none`
prints it), and `--ram-free-mib` (2 GiB) on top. On a machine with 47 GiB of RAM, about 40 GiB of it available, the
defaults fit with room to spare, and `--ngram-table ram` does not, with either dense format: it is refused at start with the
numbers and the advice `--ngram-table ssd`. The least that runs, with 256 experts in RAM and the other defaults, is about 9.5 GB available
with BF16 and 7.2 GB with `--dense int8` (calculated).

Loading reads each dense tensor into its final place in pieces of at most 2 MiB (`gravel_cpu::dense::PIECE_BYTES`), and int8 rows are rounded
from one reused piece of BF16 values, so a loading thread takes at most 4 MiB beyond the weights (2 MiB in BF16), and one reading the
experts a buffer of one slot, 1.7 MiB. Loading ends before a chunk's working memory is taken, so the plan counts the larger of the two:
with the default 6 loading threads that is the chunk's.

## `gravel doctor`

`gravel doctor --gpu none` checks only what the CPU mode needs: the CPU's features, the threads it would run on, the pack and its drive, and
the RAM as `CpuPlan::fit` counts it, with how many experts `--expert-ram` keeps in RAM and the least that runs. It prints the commands that
run it, with `--dense int8` if BF16 does not fit, or keeps fewer experts in RAM than int8 would, and the dense format was not given. When
some experts would stay on the SSD, a rotational disk is a failure. Without `--gpu none` it checks the cards as before and then adds the CPU mode's checks and commands as a section of its own, which
does not count as a failure, so that a machine without a usable card still gets a command that works. If the config file sets options of the cards, the CPU mode's commands keep `--config`
and give those options the value that the CPU mode takes: the default, and `--vision off`.

## Correctness

Measured with `crates/gravel-core/examples/cpu_accuracy.rs` (`models/artifacts/2026-12-14/cpu-mode/`, `accuracy-1.txt`), v2 pack,
i9-12900KS. KL is in nats, `KL(reference || CPU)` or `KL(card || CPU)`, softmax in `f64`.

**Against the CPU reference's stored logits** (`models/reference-logits/kld-baseline`, the BF16 graph without variation). The source
checkpoints are gone, so the reference itself cannot run; its stored logits of every position of two texts are what is left.

| Dense weights | Prose, positions 0 to 255, one token at a time | Code, positions 0 to 255 | 5 prompts of 1,024 to 2,560 tokens, last logits |
|---|---|---|---|
| BF16 | top-1 235 of 256 (91.8%), mean KL 0.042 | 242 of 256 (94.5%), 0.016 | 5 of 5, mean KL 0.013 |
| int8 | 231 of 256 (90.2%), 0.051 | 241 of 256 (94.1%), 0.022 | 5 of 5, mean KL 0.010 |

For scale, the reference against itself with only the order of its `f32` sums changed (`dots-1-prose-128`, the KLD baseline of
`plan.md`) agrees in 115 of 128 top tokens of prose (89.8%) with a mean KL of 0.037, and with ties broken otherwise (`ties-1-code-128`) in
118 of 128 of code with 0.020. The CPU mode is as far from the reference as harmless rounding is. Most of the prompts' KL comes from
prose:1024 (0.065 BF16, 0.050 int8); the code prompts' last tokens are nearly certain, with KL below 0.0015.

**Against the engine on a card** (the 5070, same pack, same dense format, `cpu_accuracy gpu-record` and `gpu-compare`). Six texts of the
KLD baseline (chat, technical, mathematics, Portuguese, story, table), their first 200 tokens as a prompt, then 128 greedy tokens of the
card. The CPU mode is fed the same tokens, each forced, and its logits that choose each token are compared with the card's.

| Dense weights | Top-1 agreement | Mean KL | First different top token, per text |
|---|---|---|---|
| BF16 | 732 of 768 (95.3%) | 0.018 | 7, 2, 21, 46, 22, none |
| int8 | 718 of 768 (93.5%) | 0.021 | 7, 19, 18, 12, 9, 36 |

The first different top token is where a greedy answer of the CPU mode would leave the card's. Bit equality with a card is not expected:
the cards add in other orders and round some intermediate values differently (`decode-contract.md`).

**Prefix reuse and chunks.** `gravel-core/tests/cpu_mode.rs` (ignored, needs the pack): a prompt that continues the live sequence, the
same prompt again from its snapshot, and cold runs in chunks of 64 and of 512 give the same bits of the logits. It passed (`cpu-test-1.txt`).

**Kernels**, each against the reference's arithmetic on small inputs: the dense layers against the exact product of their BF16 or int8
values, and the same bits for any number of tokens and threads (`gravel-cpu` `dense`); the delta rule against the reference's recurrence in
`f64` (`vector`); the norm within one BF16 step of `reference::RmsNorm` and the rotation bit for bit as `reference::Rope`; the router's
choice and rounding, ties to the lowest index; sampling as `head_sample`; and a group of attention heads with the bits of each head alone
(`gravel-core` `cpu::model`, `cpu::sample`).

## Open

- **Several slots, drafting and images.** Refused for now. Batching sequences would share the reads of the dense weights, which is what
  limits answers (see Speed); MTP drafting would do the same within one sequence, and needs the MTP layer on the CPU.
- **Long contexts.** Attention reads all cells up to 2,048 and the indexer scores every complete group: with one token at a time its
  scoring is not split over threads, which matters beyond some tens of thousands of tokens. Not measured.
- **A machine without the NVIDIA driver.** The binary no longer links `libcuda` and `libnvidia-ml` and opens them when a card is
  first used (`gravel-sys` `dynamic`), so it starts without them; `ldd` shows neither. It was not run on such a machine.
- **Cancelling a long prompt** waits for the chunk that runs, up to a few seconds.
- **Not compared:** another CPU engine on the same machine, and AVX-512 or AMX, which this CPU lacks.

## Speed

**Provisional.** `cpu_speed` (`crates/gravel-core/examples/cpu_speed.rs`), A-B-B-A: A is commit 4adccd8, B is 6fc0176 (QSA heads of a
KV head attend together in prompts, narrow matrices split their tokens, one-token weights prefetched). i9-12900KS, CPU power limit 120 W,
mean core clocks 1.8 to 3.7 GHz during the runs (hot), 78 GB RAM, 7 threads on the P-cores but that of CPU 0, context 8,192, the n-gram
table on the SSD, cold prompts from the KLD baseline's texts, then 63 greedy tokens. One run per side and engine, so each cell has two
runs; the range is the two. `models/artifacts/2026-12-14/cpu-mode/speed-abba-1.txt`.

| | A, BF16 | B, BF16 | A, int8 | B, int8 |
|---|---|---|---|---|
| Prompt of 1,000, tok/s | 67.4 (64.8, 69.9) | 70.9 (69.8, 72.0) | 70.3 (69.8, 70.7) | 72.3 (70.1, 74.5) |
| Prompt of 4,096, tok/s | 61.3 (59.7, 62.9) | 66.5 (66.1, 66.9) | 62.9 (61.6, 64.1) | 69.7 (69.6, 69.8) |
| Answer after 1,000, tok/s | 4.32 (4.14, 4.49) | 4.59 (4.54, 4.64) | 7.15 (7.06, 7.24) | 6.70 (6.31, 7.09) |
| Answer after 4,096, tok/s | 4.29 (4.22, 4.36) | 4.51 (4.44, 4.57) | 6.72 (6.27, 7.16) | 6.97 (6.97, 6.97) |

B is faster on prompts of 4,096 (8 to 11%, from attention); answers are within the spread. An earlier run while another 40 GB engine
started on the machine gave similar numbers and is not used.

**Where the time goes** (B, from the engine's own clocks). *Answers* are bound by reading weights from RAM: per token BF16 reads about 5.1 GB
(4.6 of dense weights, 0.5 of experts) and int8 about 2.9 GB, at about 21 GB/s either way, which is what `dense_bench` measured for the
1 GB output head alone (head with one token: 21 GB/s BF16 and int8, with and without prefetch). GDN's projections take the largest share
(about 40%), then the head, the experts, attention and the hyper-connections. *Prompts* are bound by arithmetic: at 4,096
tokens GDN about 31% (its recurrence little), routed experts 30%, QSA 17%, hyper-connections 15%. The dense kernel reaches about 330 GMAC/s
on 512 tokens. A card is 40 to 50 times faster.

**The plain read** (2026-12-15, after the RAM was changed to 47 GiB; single runs, not A-B-B-A; same CPU at 120 W, card memory
overclock on, nothing else running; `dense_bench --stream` and `--tokens 1`, `models/artifacts/2026-12-15/p6/stream-1.txt`). Summing
2 GiB on the engine's 7 threads reads 28.3 and 28.1 GB/s in two runs; adding the 7 second hardware threads gives 28.5 and 28.6 GB/s, so
the SMT pool would add no bandwidth. The one-token dense kernel on the 1 GB output head reads 29.9 GB/s in BF16 and 30.5 GB/s in int8 in
the same job, as fast as the plain read: the kernel is not what holds answers back, and a one-row kernel has nothing to gain on large
matrices. The smaller matrices fit in the caches and their figures are not RAM bandwidth. The head's 21 GB/s of 2026-12-14 was on the
other RAM, or under load; the decode rates above were not measured again.
