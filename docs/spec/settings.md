# Settings (M5)

What can be set when the engine runs, from where, with which default, and what cannot be set and why. The code is the crate
`gravel-settings`.

**State (2026-12-13):** the table in RAM, the definition of all settings, the config file and the checks are built and tested. **The
commands do not use them yet:** that is phase 2, see the end.

## How it works

- **One definition.** `table.rs` has every setting once: its name, type, default, group and help. The options of the command line and the
  keys of the config file are both made of it, so they cannot drift apart. A test compares this document with it.
- **The command line wins over the config file, and the file over the defaults.**
- **Existing options keep their names and defaults:** `gpu`, `peer-alloc`, `context`, `dense`, `slots` and `listen` are in the table as they were. `gravel bench`
  keeps its own default context of 69,632, which its long prompt needs.
- **Nothing is adjusted.** There are three stages of refusal, all before the weights are read, and each lists every problem, not only the first:
  1. A value outside its range, while the command line or the file is read.
  2. Values that do not go together (`Resolved::check`).
  3. What this machine cannot do (`Resolved::check_machine`): too little RAM, forbidden CPUs, a pack on a rotational disk, buffers that
     may not be locked. The memory of the cards is the engine's own plan (`MemoryPlan`), which phase 2 has to make before the experts are read.

### The config file

```toml
# gravel serve --pack qwen.gravel --config gravel.toml
context = 65536
ngram-table = "ram"
peer-alloc = "35,65"
prompt-path = true        # the same as "on"
```

- TOML, with the names of the options without the dashes in front. There are no sections. Values are numbers, strings and switches.
- **Unknown keys are errors**, with the line. The message never repeats the value of one, because it may be a secret.
- **No file is read unless `--config FILE` names it.**
- **The API key is not a setting.** It stays in `GRAVEL_API_KEY`.
- **`--pack` and `--url` are not settings either:** they say what to run, not how.
- **One file serves every command.** `chat`, `complete` and `bench` accept the settings of the server in it and do not use them. They do not have the options.

### Settings without an effect

One with a value of its own that means nothing is refused, for example `--ngram-cache-mib 1024` with `--ngram-table ram`. The default value is accepted, as it asks for
nothing. A setting of the file that an option on the command line made meaningless is left alone, so that `--prompt-path off` can be tried without editing
the file.

### What is in effect

- `Resolved::differences` gives the line that `gravel serve` logs at start: every setting that is not at its default, with its origin.
- `gravel doctor --settings` (phase 2) prints all of them with their origin. The output is a config file that gives the same settings.

## Options

**Where a default comes from:** *measured* means that a document in `docs/spec/` has the numbers. *Reasoned* means worked out and not measured. *Guessed* means
that it works and nothing better is known. No default was changed or tuned in this task.

### Model and server

| Option | Default | Allowed | Where the default comes from, and what limits the range |
|---|---|---|---|
| `--gpu` | `0` | the number of a card, or of two different ones | The first card. No more than two are supported |
| `--context` | `32768` | 1 to 262144 | Guessed. The upper limit is the one the option always had. The model allows 1,048,576, but its KV, 21.1 KB per token and slot, fits no supported card |
| `--dense` | `bf16` | bf16 or int8 | The checkpoint's values, until the effect of int8 on the answers is measured |
| `--drafter` | `off` | off or dflash2 or mtp | Off until its gain is measured and one wrong answer is explained (`drafting.md`). With one slot only |
| `--slots` | `1` | 1 to 8 | One slot runs the kernels of before batching. 8 is `BATCH_SEGMENTS`, an array in the kernels' parameters |
| `--listen` | `127.0.0.1:8080` | an IP address and a port | Only this machine |
| `--web-ui` | `on` | on or off | `--no-web-ui` was released first and is still there, as the same as `--web-ui off` |
| `--web-search` | `off` | off or ddg or exa | Nothing is sent anywhere unless the owner of the server asks for it (`web-search.md`). `exa` needs `GRAVEL_EXA_API_KEY`, or the server does not start |

### Memory

| Option | Default | Allowed | Where the default comes from, and what limits the range |
|---|---|---|---|
| `--gpu-experts` | `auto` | auto, or 1 to 10240, or 1% to 100% | As many as fit. There are 10,240. Spare slots for swaps come on top |
| `--vram-free-mib` | `512` | 0 to 1048576 | Guessed. The card's memory limits it |
| `--ram-free-mib` | `2048` | 0 to 1048576 | Reasoned: with 1 GiB the development machine swapped. The RAM limits it |
| `--snapshots` | `auto` | auto, or 0 to 64 | Reasoned: 4 for a lone slot, 2 for each of several. 64.5 MB of pinned RAM each. 64 is only a guard against typing errors |

### N-gram table

| Option | Default | Allowed | Where the default comes from, and what limits the range |
|---|---|---|---|
| `--ngram-table` | `ssd` | ssd or ram | See below |
| `--ngram-cache-mib` | `256` | 1 to 1048576 | Guessed: `ngram_bench policy` can replay texts against sizes, but no result is written down. The RAM limits it |
| `--ngram-queue-depth` | `256` | 8 to 32768 in multiples of 8 | Reasoned: two windows of 8 tokens. An n-gram is 8 reads. `io_uring` takes 32,768, and the limit on locked memory is usually reached first, at 2,048 for 8 MiB |
| `--ngram-timeout-secs` | `10` | 1 to 600 | Guessed. A healthy drive takes under a millisecond |

### Prompts

| Option | Default | Allowed | Where the default comes from, and what limits the range |
|---|---|---|---|
| `--prompt-path` | `on` | on or off | Measured (`prompt-path.md`) |
| `--prompt-pass-tokens` | `4096` | 1 to 262144 | Measured on the 5070: 8,192 was no faster. 16 KiB of the card for each token |
| `--prompt-chunk-tokens` | `512` | 1 to 1024 | Measured on the 5070: 1,024 was no faster. Every kernel family and the n-gram store take 1,024 rows at most |
| `--prompt-ring-experts` | `288` | 256 to 10240 | Chosen with whole passes on the 5070, but no comparison of sizes is written down. A layer has 256 experts, and all of them may be missing |
| `--prompt-min-tokens` | `320` | 1 to 262144 | Measured on the 5070 only. Behind a slower link a pass takes longer, so the 5060 Ti's best value is probably higher |

### CPU

| Option | Default | Allowed | Where the default comes from, and what limits the range |
|---|---|---|---|
| `--cpus` | `auto` | auto, or a list of CPUs such as 2-7,10 | The owner's rule: performance cores only, and never the core of CPU 0. A list that breaks it is refused with the CPUs that may be chosen |
| `--cpu-threads` | `auto` | auto, or 1 to 1024 | One for each core, which is what the CPU tier was built and measured with. More are refused, because the second threads of the cores are for the swaps |
| `--load-threads` | `6` | 1 to 256 | Guessed. They only run at the start |

### Second card

| Option | Default | Allowed | Where the default comes from, and what limits the range |
|---|---|---|---|
| `--peer-alloc` | `auto` | auto, or two percentages above 0 that add up to at most 100 | The first card is filled, then the second |
| `--peer-vram-free-mib` | `512` | 0 to 1048576 | Guessed |
| `--peer-deadline-ms` | `20` | 1 to 1000 | Guessed. A round trip takes well under a millisecond (`peer-mode.md`) |

### Images

All were reasoned by whoever built images (`vision-engine.md`), and none was measured.

| Option | Default | Allowed | Where the default comes from, and what limits the range |
|---|---|---|---|
| `--vision` | `on` | on or off | The vision tower borrows the ring of the prompt path, so `--prompt-path off` needs `--vision off` |
| `--max-images` | `100` | 1 to 1000 | |
| `--max-image-mib` | `64` | 1 to 4096 | `--max-body-mib` usually comes first |
| `--max-image-megapixels` | `50` | 1 to 400 | Some more than a phone's camera has. 20,000 pixels on a side are fixed, which makes 400 million. What the decoder may take grows with it, 256 MiB by default |
| `--image-memory-mib` | `512` | 64 to 65536 | About 170,000 image tokens. The largest image takes 48 MiB |

### Defaults of requests

A request's own value always wins.

| Option | Default | Allowed | Where the default comes from, and what limits the range |
|---|---|---|---|
| `--default-temperature` | `1` | a number from 0 to 2 | The checkpoint's `generation_config.json`. The range is that of the APIs |
| `--default-top-p` | `0.95` | a number from 0 to 1 | The same |
| `--default-top-k` | `20` | 1 to 64 | The same. 64 is `MAX_TOP_K`, which fixes the scratch of the kernel |
| `--default-max-tokens` | `auto` | auto, or 1 to 262144 | What the context has room for |
| `--default-effort` | `high` | none or low or high or xhigh | The official encoder's default |

### Server limits

Only `gravel serve` has these. All were guessed, apart from what is said.

| Option | Default | Allowed | Where the default comes from, and what limits the range |
|---|---|---|---|
| `--queue-requests` | `32` | 1 to 65536 | The memory of the waiting prompts limits it. At 0 no request would ever be taken |
| `--max-connections` | `256` | 1 to 65536 | Each has a thread |
| `--max-body-mib` | `64` | 1 to 4096 | Each connection may hold one |
| `--max-head-kib` | `64` | 1 to 1024 | The same |
| `--idle-timeout-secs` | `75` | 1 to 86400 | |
| `--request-timeout-secs` | `60` | 1 to 86400 | |
| `--write-timeout-secs` | `30` | 1 to 86400 | |
| `--keepalive-secs` | `15` | 1 to 30 | Gravel's own client takes 40 s of silence for a lost connection |
| `--resume-window-secs` | `300` | 1 to 86400 | A request without a client keeps its slot until then |
| `--resume-memory-mib` | `64` | 0 to 65536 | Counts finished answers only |
| `--shutdown-timeout-secs` | `5` | 0 to 3600 | |

## Tuning options

They are in a section of their own at the end of the help. They need knowledge of the engine, and a benchmark to see what they did.

| Option | Default | Allowed | Where the default comes from, and what limits the range |
|---|---|---|---|
| `--window-rows` | `8` | 1 to 8 | The control words, the graphs and the n-gram mailbox of a window have room for 8 |
| `--batch-rows` | `16` | 1 to 16 | Guessed. 16 is `BATCH_ROWS`, an array in the kernels' parameters. At least `--slots` |
| `--prompt-slice-tokens` | `1024` | 1 to 262144 | Reasoned (`batching.md`). A multiple of the chunk, or the bits would change with who else is running |
| `--prompt-timeout-secs` | `120` | 1 to 3600 | Guessed. The slowest passes are seconds |
| `--image-timeout-secs` | `300` | 1 to 3600 | Guessed. The largest image took 25 s on the 5070 |
| `--draft-tokens` | `auto` | auto, or 1 to 7 | The engine learns the number while it runs (`drafting.md`). A window has 8 rows and the first is no draft. MTP drafts 3 at most |
| `--swap-policy` | `decayed` | decayed or lru | Replayed over two texts (`policy_replay`) |
| `--swap-half-life-tokens` | `64` | a number from 1 to 1000000 | The same. It is the best of 16 to 256 for windows of 8 on the 5070, and 3.4% from the best on the 5060 Ti |
| `--swap-copies-per-window` | `32` | 0 to 1024 | Guessed, for one card. Two spare slots each. 0 freezes the placement, which some tests and comparisons need |
| `--peer-reply` | `sums` | sums or outputs | `outputs` is for checking (`peer-mode.md`) |

## Not settings

**Where a limit of the kernels is the reason, the number can only go down by an option,** as with the rows above. It goes up by changing the kernels.

| What | Why |
|---|---|
| Layers, widths, heads, experts, vocabulary, n-gram hash, head sizes | The model. The kernels are written for these numbers |
| NVFP4 experts, BF16 KV, FP8 n-gram rows, `SLOT_STRIDE`, tile and block sizes, pack alignments | Formats that the pack, the CPU and the cards share |
| `MAX_CHUNK`, `MAX_ROWS`, `MAX_TOKENS` (1,024), `WINDOW_ROWS` (8), `BATCH_ROWS` (16), `BATCH_SEGMENTS` (8), `MAX_TOP_K` (64) | Sizes of arrays and scratch in compiled kernels. They are the upper limits of the options above |
| QSA's 32 lanes per row, its `QSA_SCORED` of 64 rows, the ring of 2,048 raw keys | The order of adding depends on them, so the equal bits that `batching.md` and `prefix-reuse.md` promise would be lost |
| `EngineConfig::graphs`, `EngineConfig::layers`, `UringMode` | For tests. The engine without graphs is the same and slower |
| Two spare slots for each copy per window | What the argument in `swapper.rs` needs, so that no running window sees a slot change |
| `MISS_LIMIT` (1 ms) | A miss inside a pass is a bug, and nobody answers it |
| `HOST_MARGIN` (5 s), the peer's and the host's waits as multiples of it | They only keep the order of the limits right, so that a slow drive is reported as one. `--ngram-timeout-secs` moves all of them |
| Ways of the n-gram cache, histogram bounds, `PIN_STEP`, `STAGING_BYTES`, `EMBEDDING_STEP`, `DIRECT_ALIGN`, `PIECE` | Layouts and step sizes of code that runs once or is accounted for. Nobody could tell a difference, except that the plan would be wrong |
| Spins and polls (`SPIN`, `NAP`, `POLL`, `IDLE_POLL`, `POLLS_PER_DONE_CHECK`, `CANCEL_POLL`, `poll_interval`), `PUBLISH_EVERY`, `TICK` | They trade CPU time for a reaction that is already far below what matters. The one of the workers (20 ms) has to be longer than a window, or they fall asleep in it |
| `Policy::Mixed` | Two more numbers and a weight without a known good value. It stays in `policy_replay` |
| The even split of time between prompts and decoding | A rule and not a number. `--prompt-slice-tokens` sets how coarse it is |
| `MAX_HEADERS`, `MAX_CHUNK_LINE`, `MAX_REFUSERS` | Guards against broken or hostile clients. No real client comes near them |
| Anthropic's thinking budgets that count as low and medium (4,096 and 16,384) | A translation between two APIs. `--default-effort` sets what happens without one |
| The waits of `gravel chat` and `complete` (`STALL`, `RESUME_PATIENCE`, `CONNECT_TIMEOUT` and so on) | Not the engine's. They could become options of those two commands if somebody needs it |
| `BLACKWELL`, checks of the pack, refusing a rotational disk with `--ngram-table ssd` | Correctness, or the owner's rules |

## The n-gram table in RAM

`--ngram-table ram` reads the whole table into ordinary memory at the start, 20,480,458,752 B, and copies the rows of each window from there.

- **The same bytes.** Both ways end in the same `[tokens, 16, 128]` rows in the same mailbox, so the card cannot tell them apart. `tests/ngram_place.rs` compares a
  million random rows, and the tokens, the last logits and the whole committed state of a run of the real model.
- **One run of 2026-12-13 had other last logits, and it is not explained** (5070, memory clock 16,801 MHz when it was read later). The tokens were the same. It did not come back in
  19 further comparisons on that card: 5 by the same program, and 7 more that also took as many expert slots as fit. That run took as many expert slots as fit and did not print how many. The number does change bits,
  and two engines in one process found 4,456 and 4,446, but in the runs that printed it those two gave the same bits. So that is a possible cause and not a
  proven one. A memory error is another. The test now fixes the number and prints it.
- **The choice is made once for a window, not for each row.** `NgramStore` asks one of two stores for a whole window. The path from the SSD is the code from before.
- **Nothing is cached and nothing is started ahead of time,** because there is nothing to wait for.
- **Loading** uses `O_DIRECT` reads of 2 MiB on 6 threads, as for the experts. A second copy in the page cache would compete with the first. The memory is aligned to
  2 MiB with transparent huge pages asked for, because 16 random rows for each token would otherwise miss the TLB as well as the caches. They are advice and
  not a condition.
- **It is not pinned,** because no card reads it. So the system may swap it out if memory runs short, and then a window waits for the swap. `--ram-free-mib` is what keeps
  that from happening.
- **The RAM is checked as a whole** (`gravel_core::ram::RamPlan`): experts and embedding 18.1 GB, snapshots, the table or what the n-gram cache has beyond
  256 MiB, and what must stay free. If it does not fit, it is refused with all the numbers, and says so if the SSD would do. By default that is about 41 GB, so a machine with 32 GB keeps the
  table on the SSD.
- **Any drive will do then.** On this branch the n-gram store is the only thing that reads the pack while the model runs. The experts, the embedding, the dense weights and
  the tokenizer are read once, at the start, and none of those reads ever refused a rotational disk. With `ssd` it is still refused.
- **Images change that when they are merged:** `vision/tower.rs` reads 0.83 GiB of weights from the pack for every batch of images, normally from the page cache. From a
  rotational disk that takes seconds (calculated, not measured), while everybody else waits. It stays correct. Whether that is acceptable, warned about or
  refused has to be decided in phase 2.
- **Metrics.** `gravel_ngram_table_location{location="ssd"|"ram"}` is 1 for the place in use. With `ram` the series of reads and of the row cache are absent, and the
  summary line says `ngram in ram`, because zeros would look like a fault.

## Phase 2: what is left to wire

Files that others are changing now. Each point is small, and all of them together make the settings real.

| Where | What |
|---|---|
| `gravel/src/cli.rs` | Flatten `EngineOptions` (chat, complete, bench) or `ServerOptions` (serve, doctor) in place of `CardArgs`, `slots`, `listen` and the options of `doctor`. Remove `Gpus` and `Dense`. Add `doctor --settings`. The texts that say that the pack has to be on an SSD. `--drafter`, `--no-web-ui` and the like go into the table, which needs a kind of option without a value for the last ones |
| `gravel/src/source.rs` | `Options::resolve`, `check` and `check_machine` before anything is loaded, and that the options need `--pack`. Replaces `card_options` and `DEFAULT_CONTEXT` |
| `gravel/src/serve.rs` | `Settings::server`, and the log of `Resolved::differences` |
| `gravel/src/bench/setting.rs` | `--against NAME=VALUE` with any setting, through `Given::set`, and its own default context |
| `gravel/src/doctor.rs`, `gravel-core/src/doctor{,/suggest}.rs` | Plan with the settings instead of `NgramConfig::DEFAULT`, `KEEP_FREE` and `SNAPSHOTS`. `Choice` gets the place of the table, and the commands it prints name it |
| `gravel-core/src/backend/card.rs` | `CardOptions` carries an `EngineConfig`, the peer's values, the `RamRequest`, the `CpuChoice` and the reading threads, in place of `PROMPT`, `SNAPSHOTS*`, `KEEP_FREE` and `READERS`. `CardRunner::load` checks `RamPlan` and makes the plan of the card (`probe_card`, `plan_card`) **before** `HostWeights::load`. `publish_plan` calls `Registry::record_ngram_place` and logs where the table is |
| `gravel-core/src/backend/mod.rs`, `backend/prompt.rs` | `QUEUE` from the settings. `choice`, `Room` and `chat` take the defaults of requests in place of `SamplingDefaults::OFFICIAL`, no limit and no effort |
| `gravel-core/src/decode/engine.rs` | `EngineConfig` gets the CPUs, the rows of a window and of a mixed one, and the limit of a pass in place of `PASS_LIMIT`. `decode_pool` and the swap threads take `EngineCpus` in place of `Topology::detect` |
| `gravel-core/src/decode/generation.rs` | `cut` and the mixed windows use the configured rows, `slice` the configured slice in place of `SLICE` |
| `gravel-core/src/experts/{service,card,peer}.rs` | Take the CPUs that were chosen. `CardTier::with_swap_cpu` is there already |
| The drafters and images | `--drafter`, the most drafts of a window, and the limits of a picture and of a request |
