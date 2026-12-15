# Basalt's prompt path, read for speed

Why Basalt reads prompts about twice as fast as Gravel on the same machine, and what Gravel should change. Read on 2026-12-14 from
Basalt `7d0b534de` (2026-12-07, branch `qwen4-perf2` of the owner's fork; upstream base `1d486bf63`, 2026-12-04), against
Gravel `b9f339c` (2026-12-14, `main`, FP4 experts merged). Paths without a prefix are Basalt's. Basalt is MIT, but most of its
prompt kernels adapt Apache-2.0 code (see [Licences](#licences)): take ideas, not code. **Calculated** means worked out from
measured numbers and stated assumptions; *inferred* means the code does not say it.

## Summary, ranked

The gap is measured at 4K to 16K tokens: Gravel about 3,000 tok/s (about 327 µs a token, `prompt-fp4.md`), Basalt 5,362 tokens in
748 ms and 8,937 in 1,443 ms (140 to 160 µs a token). Per 4,096 tokens Gravel spends about 1,340 ms (16,384-token split of
`prompt-fp4.md`: experts 490, GDN 530, QSA 153, the rest 168), Basalt about 650. The shares below overlap: once the kernels are fast,
the copies bind (item 5), so they add up to more than the gap.

| # | Finding | Basalt | Gravel | Share of the gap | Sure? |
|---|---|---|---|---|---|
| 1 | **Expert weights are read once per 8 rows** | gate/up tiles of 192 tokens, down of 128, one chunk of the whole prompt, tokens sorted by expert on the card | jobs of 8 rows, per chunk of 512 | 40 to 55% | high on the cause, medium on the size |
| 2 | **GDN layers** | int8 W8A8 GEMMs with 128 x 256 tiles; chunked delta rule (16 tokens) on tensor cores, 64 to 512 blocks | 16 x 8 tiles for the projections; token by token on 32 blocks, and the commit replays every row | 30 to 50% | medium: not timed apart |
| 3 | **Hyper-connection and QSA products** | FP8 and int8 TMA GEMMs, combine folded into the next read | 16 x 8 tiles | 10 to 20% | medium |
| 4 | **Two cards** | the peer computes its experts' rows only for chunks up to 2,559 tokens; a layer pipeline only for 2+ chunks of 4,096+ | the peer idles | about 0 at 4K to 9K; most of the gap at 1,000 tokens | high (code), check Basalt's log |
| 5 | **Fixed cost per pass** | no copy for what the peer holds; ring lent from cache slots only during a prompt; one chunk of up to 12K to 16K tokens | about 445 ms of copies per pass of 4,096; ring held for ever | the 1,000-token gap; binds at 4K once 1 to 3 are done | high |
| 6 | QSA attention | indexer scored in BF16 MMA, partitioned radix top-k, block-union attention | MMA scorer, CUDA-core attention | under 10% | medium |

**The second card does not explain Basalt's speed at 4K to 9K tokens.** Those prompts are one chunk, above the peer's 2,559-row limit
and below the layer pipeline's two-chunk minimum, so the 5070 reads them alone (section 4). The speed comes from kernels whose tiles are
16 to 32 times wider than Gravel's, and from a GDN recurrence on tensor cores. At about 1,000 tokens the second card is the whole story:
it holds the experts the 5070 lacks and computes their rows, so nothing is copied, while Gravel copies about 5,465 experts.

## What the owner's runs went through in Basalt

From the code, for gpu-mode peer with a 5060 Ti (sm_120). *Inferred* where it depends on the start's plan; Basalt's log says it in
lines starting `prompt chunk auto:` and `prompt split:` (`src/models/qwen4exp/serve/prompt_split.cpp:9-55`).

| Prompt | Chunks | Expert path | Peer | Copies to the 5070 |
|---|---|---|---|---|
| ~1,000 | 1 | MMQ (llama.cpp's int8 tiles), since FP4 starts at 1,024 (`layout.hpp:62`) | computes its experts' rows (`run.hpp:142`, `T_max` 2,559) | only experts neither card holds, routed ones only |
| 4,049, 5,362 | 1 | FP4 tensor core, grouped on the host per layer (routed-only walk, `experts.hpp:101`) | idle: `T > 2,559` | every routed expert the 5070 lacks, from RAM, through a 32-slot ring plus slots copied ahead on a guessed routing |
| 8,937 | 1 if the loan funds it, else 2 of ~4,480 | FP4, TMA kernels, grouped on the card (`experts.hpp:106`, from 6,144 tokens in peer mode) | idle; with 2 chunks the layer pipeline may run (chunks of 4,096+) | every expert the 5070 lacks, streamed through a 256-slot ring |

- The chunk is the fewest equal chunks of at most the read cap on a 256-token grid (`include/basalt/prefill/chunk_plan.hpp:35-52`). With
  no `--prefill`, auto takes up to 65,536 (`src/models/qwen4exp/cli/options.cpp:38-42`), cut to what the expert cache can lend
  (`serve/prompt.cpp:120-180`) and to 16,384 or 65,536 with several cards (`load/resident_plan.cpp:105`).
- In peer mode every expert streams from 6,144 tokens, on one card from 2,048 (`load/qfn_run.cpp:178`,
  `include/basalt/models/qwen4exp/prefill/prefill.hpp:100-108`).
- The CPU pool takes no prompt work with several cards (`serve/prompt.cpp:47`).
- **One odd number:** 5,362 tokens (748 ms) read faster than 4,049 (796 ms) on the same path. *Suspected:* a different start
  (a resumed conversation's prefix, a read beside a decoding slot with a shallower ring, `serve/qfn_read.cpp:299-345`) or which
  experts the 5070 held at that moment. One run each is not evidence of a trend.

## 1. Expert GEMMs

### Basalt

- **A chunk goes through all 40 layers, and each layer's experts run once over the whole chunk** (`prefill/run.cpp:45-52`,
  `prefill/layer.cpp:35-178`). At 4,096 tokens an expert has 128 rows on average, at 8,937 about 280.
- **Grouping:** above `stream_all_min` the router's ids are grouped by expert on the card (`fused::group`), a prefix sum gives
  each expert its 64-token tiles and its blocks (`fp4::plan_blocks`), with no host sync (`prefill/expert_fp4.cpp:15-86`). Below it
  the ids go to the host once per layer (`prefill/routing.cpp:62-140`, the `cudaStreamSynchronize` at line 82), which counts them and
  lays the rows out: the 5070's experts first, the peer's as one block after them, so the peer's results land contiguously.
- **Tokens are quantized once, not once per expert:** `fp4::quantize_tokens` rounds each token's row to NVFP4 once per layer
  (`prefill/expert_fp4.cpp:22-23`); every expert's tile gathers its tokens' rows from those planes. This works because the layer's
  experts share one `input_scale` per projection, which Gravel already checks at startup (`prompt-fp4.md`).
- **TMA kernels for these exact widths** (`src/prefill/moe_fp4.cu:1133-1522`, commit `5657f5ce9`, 2026-12-04): persistent blocks,
  one producer warp beside 8 (gate/up: 12) consumer warps, a two-stage mbarrier full/empty ring, K of 256 a stage. The weight rows
  come by TMA (one tensor map per expert blob, `SWIZZLE_NONE`), the token planes by `cp.async` per row. **Gate/up tiles are 192 tokens x
  64 gate and the same 64 up rows** (`kGateTiles = 3`, commit `8a703a1d4`), **down tiles 128 tokens x 128 rows.** Blocks walk a
  layer's (expert, token block, row tile) tasks; the row tiles of one token block run together and share its activations. The
  producer copies a token's codes as whole 32-byte sectors (commit `624a31491`, 2026-12-06: half the L2 sector requests). Batches of up
  to 128 experts a launch (`kMaxBatch`), at most a third of the ring streamed per batch so the next batch's copies land while one
  computes (`prefill/expert_fp4.cpp:31-84`).
- **W4A4,** `mma...kind::mxf4nvf4...m16n8k64`, FP32 accumulation, the hidden values to BF16 and then NVFP4 for down
  (`run_batch`, `moe_fp4.cu:1743-1797`). Below 1,024 tokens a layer takes llama.cpp's MMQ instead: "a chunk shorter than this leaves
  most expert tiles nearly empty and the per-expert launches dominate" (`layout.hpp:61-62`).

### Gravel

- A pass of 4,096 runs each layer in chunks of 512 (`crates/gravel-core/src/decode/prompt.rs:450-458`), and **the experts run per
  chunk**: 4,096 (row, expert) pairs, about 16 rows an expert.
- A job is 8 rows (`kernels/nvidia/common/moe.cuh:13`). A unit is 16 hidden rows by 8 tokens, 4 warps, weights loaded from global memory straight into
  registers (`kernels/nvidia/common/moe.cu:616-725`). Every job reads its expert's whole 1.77 MB. FP4 keeps the same loads (`prompt-fp4.md`).
- `moe_quantize_fp4` rounds each run (one row of one expert): 8 times the work and scratch of rounding each token once.

### Why it matters (calculated)

An NVFP4 expert is 1.77 MB, a layer's 256 are 453 MB. Per chunk of 512 rows Gravel runs about 4,096 / 8 + 256 / 2 = 640 jobs a layer,
so it moves 0.58 TB (each expert once a chunk) to 1.45 TB (each job its own) per 16,384 tokens. At about 816 GB/s (34 Gbps x 192 bits)
that is 0.7 to 1.8 s, against the 1.96 s measured for the expert blocks (1.72 s with FP4). **The expert blocks are bound by weight
loads**, as `prompt-fp4.md` inferred. Basalt reads each expert about once per chunk: 18 to 24 GB per 4,096 tokens, 22 to 30 ms. Its
expert blocks are then bound by the tensor core and by the copies.

**Expected gain:** the expert blocks from about 490 ms per 4,096 tokens to about 100 to 150, until the copies bind (section 5).

### What it would take in Gravel

1. **Run a layer's experts once per pass, not per chunk.** Only attention needs chunks: row `t` of layer `n` depends on layer
   `n - 1` and on the layer's own attention state, not on an earlier chunk's experts. So `launch` can attend every chunk of the
   layer (with its commits), then read, route and run the experts of all `P` rows, then inject. It needs `mixed`/`output` and the
   MoE scratch sized for the pass (16 MB each for 4,096 rows), `MOE_MAX_ROWS` (1,024) raised for this path, and `PlanCounts` widened:
   it packs runs in 14 bits (`kernels/nvidia/common/moe.cu:161-190`), and a pass of 4,096 has 32,768.
2. **A prompt expert kernel with wide tiles:** at least 64, better 128 to 192 token rows per expert tile, the weights staged in shared
   memory and reused across them. Gravel's tile-major slots make this simpler than Basalt's: each 16-row tile's k-chunk is 512
   contiguous bytes, so plain 1-D bulk copies (`cp.async.bulk` with an mbarrier, or `cp.async` 16-byte copies) fill shared memory with
   no tensor map per slot, and the fragment order is already the register order.
3. **Jobs of one expert by token blocks,** planned on the card as now (`moe_plan` already groups rows by expert), with a binary search
   or prefix table from task to expert as Basalt's persistent blocks do.
4. **Round each token once** for FP4 when gate and up share the layer's `input_scale` (already refused otherwise): one plane per
   token, gathered by index.
5. Keep the 8-row kernels for decode windows and short prompts. Measure where the wide one wins; Basalt's 1,024 (for FP4) is not to
   be copied.

## 2. GDN layers

### Basalt

- **Projections** (`prefill/gdn.cpp:11-56`): qkv and z in one int8 W8A8 GEMM with BF16 output, alpha and beta in one BF16 launch,
  `ssm_out` as int8 GEMM whose input plane the closing norm writes directly (commit `275110cdb`).
- **The int8 GEMM** (`src/prefill/i8_gemm.cu`, commit `888e06a42`, 2026-12-04): TMA tiles with 128-byte swizzle through an mbarrier
  ring, a producer warp, consumers ping-ponging `ldmatrix` fragments over k32 steps, `m16n8k32` s8 with int32 sums (exact over any K,
  so a token's bits do not depend on the chunk), token and row scales applied once. Tiles 128 x 256 (`Big`), 128 x 128, 64 x 128,
  32 x 128 (`i8_gemm.cu:108-111`); stream-K and split K where tiles leave SMs idle (`14325a7c0`, `04ac5be9e`); persistent CTAs past one
  wave (`828970da1`); a raster grouped by the L2 (`71b66f286`). **Activations are rounded to int8 per token (W8A8).**
- **The recurrence** (`src/kernels/cuda/gdn_prompt.cu`, rewritten in `1d0cc4655`, 2026-12-04): the chunked gated delta rule in chunks
  of 16 tokens (`CK`, line 28).
  - `gdn_prepare_kernel`, a block per (chunk, key head): the q/k convolution and L2 norm into a BF16 packet, the Gram products on
    BF16 MMA, and per value head the solve `(I + L)^-1 diag(beta)`, the decayed q.k products and the cumulative decays. Every chunk is
    independent, so this runs fully parallel.
  - `gdn_chunk_kernel`, a block per (value head, stripe of 8 to 64 value columns): a producer warp streams the packets through a
    four-stage mbarrier ring and convolves the values; each consumer warp keeps all 128 key rows of its 8 value columns in MMA
    accumulators and moves them to operands with `movmatrix`, so a chunk has no block barrier. K S in TF32, Q S and K^T Delta in BF16.
    The stripe comes from a cost model of the 5090 (`pick_stripe`, line 638): 32 heads give 64 to 512 blocks.
- Only the chunk's sequential part is sequential: 16 tokens per step of the carried state, on tensor cores.

### Gravel

- The three products of `GdnForward` (`crates/gravel-kernels/src/gdn.rs:509-545`) use the dense kernel: 16 rows by 8 tokens a block,
  weights straight to registers (`kernels/nvidia/common/dense.cu:22-40`). The in-projection (2,048 to 12,352) is read 64 times per chunk of 512.
- `gdn_delta` is one block per value head, 32 blocks on 48 SMs (`gdn.rs:453-459, 525-528`), one token after another in FP32
  (`kernels/nvidia/common/gdn.cu:1-8`). Then `gdn_commit` replays every row of the chunk to write the state (`prompt.rs:595-602`): **the sequential
  recurrence runs twice per prompt chunk.**

### Expected gain

GDN layers are 40% of a pass, 530 ms per 4,096 tokens. How that splits between projections and recurrence has not been measured.
**Calculated, rough:** the projections' DRAM traffic is small (consecutive blocks share a weight tile in the L2), but every 8 tokens
re-read a 16-row tile from the L2: about 1.6 GB of L2 reads per GDN layer and chunk, so an L2-bound 0.5 to 1 ms of the 2.2 ms measured
per layer and chunk. The recurrence and its replay are most of the rest. Both changes together plausibly take GDN from 530 to 150 to 250 ms
per 4,096 tokens.

### What it would take in Gravel

1. **First, and free: a prompt variant of `gdn_delta` that writes the state at the chunk's end,** so no commit replays the rows. The
   commit already applies the same operations to the same values, so the bits do not change. Halves the recurrence's time.
2. **Time the GDN layer's parts apart** (`Engine::time_prompts` has families; add projections, recurrence, commit, norm).
3. **The wide-tile dense product** of section 3 for the projections.
4. **A chunked recurrence on tensor cores.** This changes the arithmetic (TF32/BF16 products instead of FP32 FMAs), so it needs a
   tolerance against the reference and a decision on the bits a prompt leaves. Basalt's kernel adapts Apache-2.0 code from Infernix and
   NInfer; the chunked form itself is published (the Gated DeltaNet paper's chunkwise algorithm). A clean-room kernel from the
   formulation needs no notice; adapting Basalt's would need the notices of both.

## 3. Dense products, hyper-connections, the shared expert

### Basalt

- **Every dense prompt projection reads only its int8 copy** (`62aac19b0`) through the int8 GEMM of section 2. A layer's outputs that
  share an input share one rounded activation plane (up to five weights a launch).
- **Hyper-connection down** is an FP8 W8A8 GEMM (`src/prefill/fp8_gemm.cu`, Infernix-derived); at the down shape (256 rows over K 8,192)
  it takes 64 x 128 tiles, two CTAs an SM (`e33b9c73e`, 2026-12-08) and launches as a dependent kernel that loads its weights during the
  combine (`e55557b8b`, 2026-12-08). The epilogues take their scales from shared memory and store 16-byte runs (`8f6f00c6f`,
  2026-12-08). None of these three states a gain in its message.
- **The MoE combine is summed inside the next hyper-connection read** (`8d0062afc`, 2026-12-04): no T x N FP32 write and read per layer,
  same bits. The read writes the next product's int8 plane directly (`c844c19d7`); SwiGLU writes the down product's int8 rows
  (`b8d5112b1`); the attention epilogue writes the o-projection's int8 rows (`db90cdc2f`).
- The shared expert's gate and up rows became BF16 (`93c829a73`, "numerics change"); the block outputs are BF16 (`d42bd1ad8`).

### Gravel

`hyper_down` and `hyper_up` are 16 rows by 8 tokens (`kernels/nvidia/common/hyper.cu:146, 199`), as are the QSA projections and the shared expert.
The "everything else" share (12%) is mostly these reads and injections.

### What it would take in Gravel

**One wide-tile tensor-core product for prompt passes,** used by every dense projection: 64 to 128 tokens by 128 rows a block, weights
staged in shared memory from the tile-major layout (as in section 1), activations from shared memory by `ldmatrix`. Two choices:

| | W8A16 (int8 weights decoded to BF16, as now) | W8A8 (Basalt) |
|---|---|---|
| Numerics | Gravel's current class; only the order of sums changes | activations rounded to int8 per token: a new accuracy check |
| Tensor rate | BF16 `m16n8k16` | int8 `m16n8k32`, twice the rate, exact int32 sums |
| Bits independent of the chunk | only if the K order is fixed per output | yes, by construction |

Start with W8A16: the gain comes from reading weights once per 64 to 128 tokens, not from the rate. Fold the MoE combine into the next
read as Basalt does.

## 4. Two cards in prefill

### Basalt

Three mechanisms, chosen per prompt:

1. **The peer computes its own experts' rows** (`prefill/peer_experts.cpp:16-72`, `include/basalt/prefill/peer_share.hpp:1-91`,
   `src/prefill/peer_share.cpp`), only for routed-only chunks of at most 2,559 tokens on an sm_120 peer (`kPeerSlowRows`,
   `layout.hpp:63-65`; `peer_tokens`, `prefill/peer.cpp:68-73`): "past it a slower peer's share binds the chunk". It takes the experts the
   main card does not hold and the peer does (`routing.cpp:96-110`).
   - Once a layer the main card writes the layer's activations as q8_1 into mapped host memory with one small kernel, plus strided copies.
   - The peer stages each group of up to 16 experts from its own slots into a group buffer, runs llama.cpp's MMQ products (int8, not
     FP4), and sends the rows back through host memory; the main card lays them after its own rows (`dst + rows_local * N`).
   - All of it is asynchronous on the peer's streams, issued by a thread of its own; the main card runs its own experts meanwhile, and
     only `join` makes its stream wait before the combine. `prepare` starts staging the next layer's first groups during attention.
   - `peer_plan` and `share_rates` price a layer's split from both links and both cards' MMQ rates (`peer_share.hpp:100-160`).
2. **A layer pipeline** (`load/prompt_split.cpp`, `serve/prompt_split.cpp`): for a part of two or more chunks of at least 4,096 tokens
   (`prompt_split.cpp:155-199`, the minimum at line 174), the main card reads layers 0 to the cut of a chunk and hands the FP32 rows on
   through two pinned buffers (`prefill/handoff.cpp:13-56`); the peer reads the remaining layers while the main card reads the next chunk,
   and the main card reads the last chunk whole. The peer holds a page-locked image of its layers' dense weights and takes them into its
   cache's last slots for the read. The cut follows the shares and the probed links, and moves toward the main card when the peer was the
   long pole (`StageTuner`). Off with `--peer-exclusive` (`prompt_split.cpp:28`), without a RAM copy of the experts, and when the peer
   share already covers the chunk (line 168).
3. **`--peer-exclusive`** (`235a36f6e`, `46095a794`, 2026-10-06; `f205bfa01`, 2026-10-09): the peer's experts have no RAM copy, and the
   prompt ring copies them peer to host to main through 16 pinned buffers with asynchronous calls (`PeerStage`, `prefill/peer.hpp:47-121`).
   Over a 5060 Ti's link (about 6.9 GB/s in `prompt-path.md`) that is slower than RAM. The auto plan picks it only when the full RAM
   copy does not fit and the exclusive one does (`src/program/auto_plan.cpp:34-41`). Commit `c7bf02c51` measured the crossover where
   streaming every expert beats the routed-only path at about 2.6K tokens without it and about 6K with it.

**What the owner's fork adds:** one commit on the prompt path, `a351b42fb` (2026-12-04, branch `fix/qwen4exp-split-grouped-kv`): the layer
pipeline's QSA state copy now respects a grouped session's page stride; before it, the reply answered from corrupted K/V from 45K tokens
on the 5070 + 5060 Ti. So the owner does run the layer pipeline on long prompts. The rest of `qwen4-perf2` is upstream work and one decode
commit (`7d0b534de`). **"park floor" is not a prompt setting:** `untiered_park_floor` is the conversation cache's RAM floor
(`src/program/serve/protocol.cpp:148-150`, `54c28db7b`).

### Gravel

The pass copies every expert the main card lacks into its ring, and the peer does nothing (`peer-mode.md`, Prompts;
`gravel-core/tests/peer.rs`, `prompt_passes_give_the_bits_of_one_card`).

### Expected gain

- **4K to 9K tokens: about none** from the peer in Basalt's measured runs (table above). Do not expect the peer to close this gap.
- **About 1,000 tokens: most of the gap.** Gravel: 551 to 626 ms, of which about 445 ms is copies. Basalt: 330 to 360 ms with no copy of
  what the peer holds. *Inferred:* with 0.6/0.4 and a 16 GB peer, the two cards hold nearly all 10,240 experts, so almost nothing comes
  from RAM.

### What it would take in Gravel

The design in `peer-mode.md` (Prompts, "the better design") is what Basalt does, with three refinements worth keeping:

1. **Only for short passes,** where the peer's share does not bind. Measure the limit on the 5060 Ti; Basalt's 2,559 is for its cards.
2. **The main card's own experts run while the peer works;** only the combine waits. Activations go once a layer, results come back as
   one contiguous block of rows.
3. **Stage the next layer's peer groups during attention.**

The pass then copies only what neither card holds. The layer pipeline is a later step: it needs a copy of the dense weights on the peer and
pays only from two long chunks.

## 5. The fixed cost per pass

### Basalt

- **No copy of what the peer computes** (section 4), for short chunks.
- **Routed-only staging below `stream_all_min`:** a 32-slot ring (`STAGE`, `common.hpp:42`) plus up to 64 slots per layer parity copied
  *ahead*: each layer also runs the next layer's router on its own rows, and the guessed experts are copied during the next attention half
  (`prefill/ahead.cpp`, `routing.cpp:54-63`). Unpinned experts are copied into pinned buffers by 16 I/O threads ahead of the launches
  (`prefill/staging.hpp`). Past a few hundred tokens almost every expert is routed, so this saves little bytes; it saves the wait.
- **Stream-all above it:** every non-resident expert of every layer in a fixed order (layer, id) through a 256-slot ring (384 from 16,384
  tokens, `common.hpp:57-70`), issued by a host thread of its own so the launching thread never waits; a slot is refilled once the
  compute stream records that it is done. The copy engine keeps working through the attention halves.
- **A chunk is up to 12K to 16K tokens or more,** so each expert is copied once per chunk, not once per 4,096 tokens.
- **The ring is lent:** the prompt buffers are laid out in cache slots lent for the read, or in free memory when the card has room, and the
  lent slots are refilled after the prompt (`serve/qfn_read.cpp:304-380`). Decode keeps its slots between prompts.
- One card only: a CPU share (default 0.6) of the non-resident experts few tokens route to (`prefill.hpp:168-175`), and a `stream_all_min`
  that follows the probed link (`33a369a34`, 2026-12-07: on a 5070 Ti at 6.9 GB/s a 3K follow-up read went from 5.7 s to 2.7 s).

**Basalt pays the copies too.** On the 5070 every expert it lacks crosses at about 25 GB/s: about 0.39 s for 5,465 (`prompt-path.md`), hidden
under a chunk's compute. At 8,937 tokens that is 44 µs a token of Basalt's 161.

### Gravel

About 445 ms a pass however short (`prompt-path.md`); a ring of 288 slots held for ever, which costs decoding about 3%.

### What it would take in Gravel

1. **Peer share for short passes** (section 4). With two cards that hold everything this removes the floor at 1,000 tokens.
2. **Longer passes once sections 1 to 3 land.** `prompt-path.md` found passes of 8,192 no faster, because the computation bound. At a
   compute cost near Basalt's (about 120 µs a token) a pass of 4,096 is copy-bound (0.39 s, 95 µs a token); 8,192 to 16,384 halves or
   quarters that. The streams grow to `P * 4 * 2048` BF16: 134 MB at 8,192.
3. **Lend the ring from the slots during a prompt** and refill after, to win back the 3% of decode. Measure the refill.
4. Keep what Gravel does better: routing never goes to the host inside a pass, and the copies of layer `n + 1` already overlap layer `n`.

## 6. QSA attention

Basalt (all 2026-12-04, NInfer-derived): the indexer's block scores on BF16 MMA (`73009124f`, not bitwise: a near tie can select another
block), the per-query top-k as a partitioned radix select (`b4067b6d2`, same ids), attention as a union of eight adjacent queries' blocks per
KV head so K and V are staged once for eight queries and every MMA column is a query head (`e89eefec7`), the gate in the epilogue
(`86f29b427`), and two-pass block scores for long prompts (`6c46db05e`, 2026-11-24, from Strata). Gravel scores with MMA and attends on CUDA
cores (`kernels/nvidia/common/qsa_attend.cu`). QSA is 11% of a pass; this comes after sections 1 to 5.

## Recent history aimed at prompt speed

The qwen4exp prompt path was rebuilt mostly in one batch on 2026-12-03 and 2026-12-04 (the "Qwen4 performance branch"). Commits that
state a gain are few:

| Commit | Date | What | Claimed |
|---|---|---|---|
| `2b68d7820` | 2026-12-04 | one card streams every expert from 2,048-token chunks (was 6,144) | 5090 pp32768 at `--prefill 4096` 21,293 to 23,517 t/s; 5060 Ti pp8192 5,406 to 6,062 |
| `33a369a34` | 2026-12-07 | one card's `stream_all_min` follows the probed link | 5070 Ti at 6.9 GB/s: a 3K read 5.7 s to 2.7 s |
| `c7bf02c51` | 2026-10-09 | routed-only chunks with the peer's rows by default | routed-only about 0.3 ms a token, stream-all about 0.12 ms plus the copies (card not named) |
| `5657f5ce9` | 2026-12-04 | NVFP4 expert batch on TMA kernels (NInfer's h2048 schedule) | none stated |
| `8a703a1d4` | 2026-12-04 | gate/up blocks of 192 tokens | none; an expert of 129 to 192 rows is one block, not two |
| `624a31491` | 2026-12-06 | gate/up producer copies 32-byte sectors | half the L2 sector requests |
| `8dc7c0471` | 2026-12-06 | test of the TMA batch at 2048 / 512 | a test: no test had run the TMA kernels before |
| `888e06a42`, `14325a7c0`, `828970da1`, `71b66f286`, `04ac5be9e` | 2026-12-04 | int8 W8A8 TMA GEMM, stream-K, persistent CTAs, L2 raster, split K | none stated |
| `1d0cc4655` | 2026-12-04 | GDN recurrence as NInfer runs it, conv fused | none stated |
| `8d0062afc` | 2026-12-04 | MoE combine summed in the next hc read | none; a T x N FP32 write and read saved per layer |
| `f2e96a23c`, `f8b7db5bf` | 2026-11-30 | GPU-grouped flat NVFP4 batch, no host sync per layer | none stated |
| `e33b9c73e`, `8f6f00c6f`, `e55557b8b` | 2026-12-08 | hc down 64 x 128 tiles; i8 epilogue; hc down as dependent launch | none stated |

Basalt's own figure for this model, a 5090 with every expert resident: 32,715 tok/s at 16K and 31,173 at 32K
(`docs/models/qwen4-35b-a3b.md:118-134`). The 5070 has 48 SMs against the 5090's 170.

## Licences

Basalt is MIT. These prompt-path files adapt Apache-2.0 code and carry the notice (`THIRD_PARTY_LICENSES:203-236, 441-470`):

| File | Source |
|---|---|
| `src/prefill/moe_fp4.cu` | Infernix (the grouped NVFP4 expert GEMM, 64-token tiles); NInfer (the TMA expert batch, lines 1133-1522) |
| `src/prefill/i8_gemm.cu` | NInfer (row-scaled A8 TMA GEMM) |
| `src/prefill/fp8_gemm.cu`, `src/prefill/fp4_dense.cu` | Infernix (TMA FP8 and NVFP4 GEMMs) |
| `src/kernels/cuda/gdn_prompt.cu` | Infernix (chunked formulation), NInfer (recurrence pipeline, stripe cost model) |
| QSA prompt kernels (`qsa_prompt_attn*`, `qsa_prompt_union.cu`, indexer scorer and select) | Infernix and NInfer, per the commits above |
| `src/kernels/cuda/expert_tile.cuh` (decode) | ingine-batch |
| `src/prefill/mmq/*`, `src/prefill/moe_mmq.cu` | llama.cpp, MIT |

Infernix and NInfer are Apache-2.0, which `AGENTS.md` allows, with the copyright notice in the adapted file and the licence text in
`notices/`. Nothing here was copied; the ideas above (wide tiles, a producer warp with an mbarrier ring, tokens grouped by expert, the
chunked delta rule) are general.

## What Gravel should do, in order

1. **Time the parts of a pass apart:** GDN projections, recurrence, commit and norm; expert products against waits for the ring. The
   shares above are estimates until then.
2. **GDN commit folded into the prompt recurrence.** Small, same bits.
3. **Experts once per pass with wide tiles** (section 1). The largest single gain. Check against the reference at the FP4 and 16-bit paths.
4. **A wide-tile dense product** for the GDN, QSA, hyper-connection and shared-expert products (section 3), W8A16 first.
5. **Peer share for short passes** (section 4), which removes the 1,000-token floor in peer mode.
6. **Longer passes and a lent ring** (section 5), once 3 and 4 make the copies bind.
7. **Chunked GDN on tensor cores** (section 2), with an accuracy decision.
8. QSA (section 6), and the layer pipeline over two cards for very long prompts.

**Calculated, under the assumptions above:** after 2 to 4, a pass of 4,096 would cost about 550 to 700 ms of computation (about 6,000 to
7,500 tok/s), with the 0.39 s of copies hidden; 5 and 6 then matter at the two ends. Not a measured claim.

## Open

- Which chunk Basalt took for the 8,937-token prompt, and whether the layer pipeline ran: its log lines say.
- The 5,362 against 4,049 inversion in the owner's figures.
- How many experts each card held in the owner's Basalt runs (`peer GPU 1: N experts` in Basalt's start log).
- The 5070's L2 bandwidth, which the dense-product estimate depends on.
