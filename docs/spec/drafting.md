# Drafting (M6)

The forward passes of both drafters, and the rules for verifying what they propose. **Read** means that the line follows from a source named
below, **inferred** that no source states it, and **decision** that Gravel does it this way for its own reasons.

## Sources

- **DFlash 2:** SGLang (Apache-2.0) at `c19e9c7d19a873498c4fee1d789596c1a2b6e6f0`, the commit that the checkpoint's `config.json` names. Files under
  `python/sglang/`: `srt/models/dflash.py`, `srt/speculative/dflash_worker_v2.py`, `srt/speculative/dflash_utils.py`.
- **The taps in the target:** SGLang `main` at `d8fff3be2bd7e8d2b58f71791d0d00aee77fb01d`, `srt/models/{qwen4_exp,qwen3_vl,qwen3_5}.py`. At the commit above
  SGLang has no taps for this model yet, and the repository the model card names for them, `radixark/sglang-day0-qwen4`, is not public.
- **The selector's formula, a second time:** SpecForge at `5178ebce1699f5e9c5cb821f485c6a5bd127edd4`, `modeling/draft/heads/candidate_selector.py`.
- **MTP:** Transformers at the commit of `text-decoder.md`, `modeling_layers.py` (`MtpLayerHC`), and SGLang's `srt/models/qwen4_exp_mtp.py`.
- **Checkpoint:** names and shapes of the 81 tensors of `Qwen4-35B-A3B-Dflash2`, its `config.json` and model card.
- **Drafting with images:** SGLang `main` at `d8fff3be2bd7e8d2b58f71791d0d00aee77fb01d`: `srt/models/qwen4_exp_mtp.py` (`_prepare_input_embeds`),
  `srt/speculative/eagle_worker_v2.py` (`_draft_extend_for_prefill`, `draft_forward`), `srt/speculative/eagle_utils.py`
  (`should_split_prefill_draft_extend`), `srt/model_executor/forward_batch_info.py` (`mrope_positions` in `init_new`), `srt/managers/mm_utils.py`
  (`mm_input_embeds`), and for DFlash 2 `srt/models/dflash.py` (`DFlashAttention`) and `srt/speculative/dflash_worker_v2.py` (the positions of
  context and block). See "Images".

No code was copied. Gravel's kernels and reference are written from the maths below.

## Checked against other implementations

`tools/golden/dflash.py` and `mtp.py` run SpecForge's and Transformers' own code on the real weights and made-up inputs, on CPU. The references are
`gravel_model::drafting`, and their `#[ignore]`d tests compare them:

- **DFlash 2:** in fp32 every part agrees with SpecForge to 3e-6 (relative error norm), with 12 context positions and with 2,060, which is more than the
  window. A window that is one cell shorter gives 1.8e-3. In BF16 the reference is nearer to fp32 than SpecForge is.
- **MTP:** in fp32 the reference agrees with Transformers to 2e-6. In BF16 it is as near to fp32 as Transformers on every row except one, whose router has a
  tie at the cut.
- **Not checked by this:** which hidden states the target gives the drafter. Only acceptance on real text can show that.

## DFlash 2

### What it reads from the target

`target_layer_ids` is 19, 23, 27, 31, 35, and SGLang adds 1 to each: it captures at the **start** of layers 20, 24, 28, 32 and 36. What it captures
there is not the four streams but the 2,048-wide output of that layer's `attn_hyper_connection`, which is the input of its attention
(`_prepare_attn_stage`, read). So a tap costs a copy of `x`, and the order in a row is ascending by layer:

```
f[p] = concat(x_attn[20][p], x_attn[24][p], x_attn[28][p], x_attn[32][p], x_attn[36][p])    # 10240
ctx[p] = hidden_norm(fc(f[p]))                                                              # 2048
```

### Backbone

Five pre-norm layers. `norm` here is `w * x * rsqrt(mean(x²) + 1e-6)`: the weight multiplies directly, **unlike** the target's `1 + w`.

```
h = embed_tokens[id]                              # the target's; row 0 is the anchor, rows 1..7 the mask token 248077
for each layer:
    x = input_layernorm(h);            x, k = conv_in(attention_conv, x)
    y = attention(x);                  h = h + conv_out(attention_conv, y, k)
    x = post_attention_layernorm(h);   x, k = conv_in(mlp_conv, x)
    y = down(silu(gate(x)) * up(x));   h = h + conv_out(mlp_conv, y, k)
h = norm(h)
```

**Grouped dynamic convolution**, kernel 2, 128 groups of 16 channels. One projection of the sublayer's normalized input gives the corrections of
both sides, laid out `[side, tap, group]`:

```
d = kernel_projection(x)                          # [2, 2, 128], from x before conv_in changes it
conv(side, v)[t][c] = (base[side][0][c] + d[t][side][0][c/16]) * v[t][c]
                    + (base[side][1][c] + d[t][side][1][c/16]) * v[t-1][c]
```

The second term is absent in row 0: the convolution never looks behind the block. The corrections of row `t` are used for both of its terms.

**Attention:** 16 query heads and 2 KV heads of 128, so a KV head serves 8 query heads. `q_norm` and `k_norm` act per head, then RoPE over all 128
dimensions with θ=1e7, halves `a` and `b` as in QSA. Scale `1/sqrt(128)`, softmax, no gate and no bias.

**Context cells:** the keys and values of committed position `p` come from `ctx[p]` alone, the same in every layer except for the weights:
`K = rope(k_norm(k_proj(ctx[p])), p)` and `V = v_proj(ctx[p])`. There is no layer norm, convolution or MLP on this path.

**What a row sees:** the block's row `t` is at position `c + t`, where `c` is the number of committed tokens. It attends to positions
`c + t - 2047` to `c + t`: committed cells, and the cells of the block's own rows 0 to `t`. `is_causal` is true, so no row sees a later one (SGLang's
`window_left` is `sliding_window - 1`).

Two consequences (inferred, from the rules above):

- A position's cells depend only on the target at that position. So the state is a **ring of 2,048 cells** per layer, and a draft can start at any
  position whose last cells are missing: it then sees less context and drafts worse, nothing else.
- The first `n` rows of a block are the same whatever follows them, so a shorter block gives the same proposals.

### From hidden rows to proposals

Rows 1 to 7 propose the tokens at positions `c + 1` to `c + 7`. Row 0 proposes nothing.

```
logits[t] = lm_head(h[t])                         # the target's head; output_multiplier is 1 and there is no softcap
cand[t], u[t] = top 16 of logits[t]               # ties to the lower id
g[t] = hidden_projection(h[t])                    # 256
score[t][a][b] = u[t][b] + sum_r predecessor_codebook[a][r] * g[t][r] * successor_codebook[b][r]
```

`a` is a candidate of the row before, or the anchor for row 1. The path is walked from the first row: greedy takes the best `b` for the `a` that
was just chosen, and sampling draws `b` from `q[t] = softmax(score[t][a] / temperature)` over the 16 candidates, without top-k or top-p. `q[t]` is what
verification needs.

### State that follows the accepted tokens

After a window commits `n` rows, the taps of those `n` rows make `n` new cells in each layer. Nothing else is kept between rounds. The block's own
cells and everything of rejected rows are dropped. SGLang writes the block's cells into the cache and overwrites them later. **Decision:** Gravel
keeps them in scratch, so that the ring needs no room for them and never holds a draft.

### Rounding (inferred)

SGLang runs this on GPUs in BF16 with kernels whose intermediate precision differs by backend, so there are no bits to match. The reference rounds
each linear layer, norm, convolution, residual sum and rotated key or query once to BF16, and keeps the softmax, the attention sums and the
selector in higher precision.

## MTP

`text-decoder.md` has the layer. What it does not say:

- **Chain:** Transformers drafts one token per MTP layer, and this model has one. SGLang applies the same layer again: the next step takes the token just
  drafted and the **streams that the layer left** (8,192 values, before its mixer) in place of the target's (read, `_set_hc_logits_hidden_states`).
- **Cells:** cell `i` is made from the target's streams at position `i` and the token at `i + 1`. Cells that a chain made from its own streams are made
  again from the target's once their tokens are accepted. Transformers rotates by `i + 1`. Only differences of positions matter
  in both attention and indexer, so Gravel uses `i`. Measured with Transformers in fp32: the two differ by 3.7e-7. With images the cell is rotated
  by the target's position of token `i` in time, rows and columns instead, as SGLang does; see "Images".
- **The sources disagree on `pre_fc_norm_hidden`.** Transformers normalizes each of the four streams on its own, SGLang all 8,192 values together. The
  target's own norms of streams are per stream. Gravel follows Transformers unless measured acceptance says otherwise.
- **Experts:** the layer has 256 of its own, stored in BF16 as `[256, 1024, 2048]` and `[256, 2048, 512]`, 1.5 GiB. No NVFP4 version of them was published.
  **Decision:** they are rounded to NVFP4 at load, which makes them 433 MiB in ordinary expert slots and lets the target's expert kernels run them. A
  drafter's rounding cannot change the output, only the acceptance. All 256 stay on the card, so the chain never waits for the host.

## Verifying

A window runs the anchor and `k` drafts, and gives the target's distribution `p[i]` after each row, filtered by temperature, top-k and top-p exactly as
without drafting.

- **Greedy:** draft `i` is kept while it equals the target's choice after the row before it. The first that differs is replaced by that choice, and if all
  are kept, the last row adds one more token.
- **Sampled:** draft `d`, drawn from `q`, is kept with probability `min(1, p(d) / q(d))`. Otherwise the token comes from `max(p - q, 0)`, renormalized, and the
  rest is dropped. If all are kept, the last row's token comes from `p`. This is the standard rule (Leviathan et al. 2023, arXiv:2211.17192; Chen et al. 2023,
  arXiv:2302.01318), and the result has the distribution `p` for every `q`.
- **RadixArk's figures at T=1 use block verification** (Sun et al. 2024, arXiv:2403.10444), which keeps at least as many tokens on average. Gravel
  verifies token by token, so its acceptance at T=1 should be a little lower on the same prompts. Not built yet.

### The window size must not look at the draft it decides about

Whether position `i` is verified may depend only on what was known before `d[i]` was drawn. A counterexample: `p = q = (1/2, 1/2)` over tokens a and b,
and only a draft `a` is verified. Then `a` comes out with probability `1/2 + 1/2 * 1/2 = 3/4`. The plan's *selector margin* is therefore the gap between
the two best entries of `q[i]` for the path so far, and not anything about the chosen token, and the policy decides **from the first position on**, using the
margins up to `i` and only averages for the positions after it. Picking the best size from all seven margins at once would be wrong, because the margin of
position `i + 1` depends on `d[i]`.

### Where a round may end

- **Stop tokens and the token limit:** what follows them in a window is not committed. The engine is left as without drafting: everything has run except
  the last token.
- **Forced tokens:** the caller may replace the next token at any time, so a window stays uncommitted until its tokens have been taken, and is then
  committed up to the last one taken.
- **The context limit** counts drafts, because they write cells. Near it the window gets shorter.

## Built and not built

| | |
|---|---|
| `--drafter dflash2` or `mtp`, one slot | Built, off by default |
| Several slots | **Refused at startup** (`EngineConfig::check_drafter`). A batch would need a `DraftSequence` per slot, taps and reported distributions for 16 rows, a `Rounds` that drafts and verifies in separate steps, and a rule for dividing the rows |
| A second card | Built. The drafter is on the main card, and only the target's experts are on two |
| The prompt path, prefix reuse, forced and replaced tokens | Built |
| Images | Built for both drafters: MTP at the target's image positions and with the images' rows, DFlash 2 by token index, as SGLang does. See below |
| Block verification | Not built |

**The window policy** (`draft::policy`) is described in "The window policy" below.

## The window policy

It verifies drafts while that raises the expected tokens per second, and skips the drafter in rounds where drafting does not pay, trying again every 32nd.
It needs two things:

- **How often a draft is kept,** by position and class of margin, over about 400 judged drafts. A margin means the same in every text (below), so what
  was learned from one text holds for the next.
- **What a round takes.** A round of `n` rows takes `drafter + card(n) + n * misses`. The three parts are learned on their own. The drafter's part is constant,
  the card's is a line that changes slowly, and the CPU's experts cost a time per row that changes fast.

Before 44a5458 the policy kept one time for each size. A size that had been tried while the engine was cold kept a slow time, because only the size in
use and the longest one were measured again.

### What was measured

5070 with int8 and a limit of 250 W, or both cards (5060 Ti with 180 W), memory 16,801 MHz (overclocked), core at stock as far as known, context 32,768, DFlash 2, LTO off, T=1, top-p 0.95, top-k 20,
2026-12-13. `cargo run --release -p gravel-core --example draft_speed`.

**Margins of 2,588 rounds of 8 rows** on the 5060 Ti, in a story, an essay, JSON and code: the share kept of the judged drafts, by the margin in logits.

| | below 0.5 | to 1 | to 2 | to 4 | to 8 | above |
|---|---|---|---|---|---|---|
| Story | 0.21 | 0.20 | 0.40 | 0.49 | 0.86 | 1.00 |
| Essay | 0.24 | 0.30 | 0.39 | 0.62 | 0.86 | 1.00 |
| JSON | 0.22 | 0.26 | 0.38 | 0.68 | 0.97 | 1.00 |
| Code | 0.36 | 0.47 | 0.59 | 0.79 | 0.96 | 1.00 |

**Parts of a round, in ms, by the number of drafts** (two runs of 400 tokens for each text and size):

| | 0 | 2 | 4 | 7 |
|---|---|---|---|---|
| Drafter | 1.5 | 1.5 | 1.5 | 1.5 |
| Card, 5070 alone | 4.9 to 5.3 | 5.1 to 5.8 | 5.1 to 6.0 | 5.3 to 6.3 |
| Card, both cards | 6.0 to 6.8 | 7.3 to 9.1 | 7.9 to 9.5 | 9.0 to 10.4 |
| CPU experts, 5070 alone | 0.6 to 2.5 | 1.7 to 8.4 | 3.3 to 14.7 | 4.0 to 25.8 |

**Tokens per second,** mean of two runs in the order before, after, after, before, each started below 75 °C, with four changing texts of up to 800 tokens in a row. "Before" is the
policy of ce82b57:

| | Story | Essay | JSON | Code |
|---|---|---|---|---|
| Two cards, before and after | 169 and 182 | 183 and 202 | 429 and 432 | 558 and 558 |
| Two cards, without a drafter | 159 | 169 | 160 | 142 |
| 5070, before and after | 156 and 168 | 165 and 189 | 254 and 293 | 262 and 279 |
| 5070, without a drafter | 153 | 166 | 153 | 134 |

- **A bench that keeps its topic shows little:** `gravel bench`, 512 tokens and three runs of each order, gave medians of +1.8% (prose), +7.1% (code) and -1.9%
  (structured) on two cards, and +7.4%, +5.4% and -0.9% on the 5070. The ranges of the single runs overlap in every case.
- **Replaying the margins offline** with a cold start and changing texts, 12 changes and 8 seeds each, gave 94% of the best fixed size before and 103% after on two
  cards, 97% and 114% on the 5070. The best fixed size is picked for each text and round, so over 100% is what the margins are worth. A shorter memory of the
  acceptance was worse (100% and 107%).

**Where a window of 2 drafts goes on two cards** (host's view, story): 8.9 ms are 1.55 ms of drafting, 0.2 ms of waiting for n-gram rows and 7.1 ms for the cards. Of the
last, 0.8 ms are the main card's wait for the second card. The host cannot see how the rest divides into dense kernels and the experts on the main card; the separate
kernel measurements (`decode-contract.md`) are the only figures for that.

### The limit of swaps per window

`copies_per_window` limits the experts copied to each card in a window. Its default, `auto`, is 8 with a second card and 32 with one (since b32e7fb). Four changing texts in a row (story, essay, JSON, code, up to 800 tokens each), DFlash 2, the
conditions above with a CPU limit of 95 W, two runs for each limit in the order there and back, each started below 75 °C. Tokens per second over all texts
(`examples/draft_speed.rs --copies`, commit 707b815). Each figure pools four passes over the four texts. The logs do not record the cards' clocks; the notes of that day give
16,801 MHz memory. Logs: `models/artifacts/2026-12-13/draft/swaps-*.log`.

| Limit | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| Two cards, all tokens | 328 | 316 | 323 | 314 | 292 |
| Two cards, first 100 tokens of each text | 298 | 290 | 293 | 266 | 239 |
| 5070, all tokens | 140 | 155 | 180 | 212 | 227 |
| 5070, first 100 tokens of each text | 113 | 110 | 114 | 129 | 146 |

The spread of the four passes over all tokens: two cards 309 to 349 at 8 and 284 to 299 at 32; the 5070 179 to 182 at 8 and 225 to 230 at 32.

- **The default: 8 with a second card, 32 with one.** On two cards nothing from 2 to 8 differs clearly, and right after a change of text a low limit does not hurt.
  On the 5070 alone a missing expert runs on the CPU, so it needs its swaps. **The 5060 Ti alone was not measured:** it gets 32 too, which is a guess for that card.
- **Without a drafter** on two cards, 8 gives 163.4 tok/s over all texts and 32 gives 156.5, and no text is slower with 8 (two runs each, same conditions). On the
  5070 alone, 32 gives 151.2 and 64 gives 150.5, so nothing is gained above 32 there either.
- **Above 32 on one card there is no clear gain:** 226 and 235 tok/s with 64 and 96 against 227 with 32. These are from the half of one run that nothing
  disturbed.
- **Many copies go back and forth.** With 32 on two cards, 15 to 23 of 33 to 64 copies in a window were of experts that had been copied at most 200
  windows before (`CardCounters::copies_repeated`), and with 8 it was 0 to 2. On the 5070 with 32 it was 8 to 12 of 18 to 32. `Residency::plan` takes in an expert as soon as it is
  hotter than the coldest one. A margin there may do better than a lower limit, also on one card. **Not built.**
- **What the copies slow down was not measured.** The main card's wait for the second one fell from 0.4 to 2.0 ms per window at 32 to 0.1 to 0.8 ms at 8, which is
  part of the gain.

## State of the gate (2026-12-14)

| Part | With the policy of ce82b57 | With the present policy (44a5458) |
|---|---|---|
| Greedy on and off, tokens and committed state, both drafters, fixed sizes 0, 1, 3, 7 and the policy | Passed on the 5070 (tokens of both drafters; tokens and state of DFlash 2 in full and of MTP) and on the 5060 Ti in five of six runs. The sixth is "One run that differed" | Passed in three runs on the 5060 Ti (2026-12-13 and twice on 2026-12-14, at 4cfe4f0) |
| The same with prefix reuse, and with a second card | Passed | Not repeated |
| Distribution of sampled tokens, chi-squared of 4,000 runs (limits 42.9 and 26.3) | DFlash 2: 16.0 and 4.8 (7 drafts), 16.0 and 2.9 (policy). MTP: 10.0 and 3.2 (3 drafts), 10.0 and 4.8 (policy) | DFlash 2: 9.1 and 3.9. It rarely drafts there (864 of 4,000 rounds), so the run with 7 drafts is the stronger one. MTP passed on the 5060 Ti (2026-12-14, at 4cfe4f0) |
| Acceptance against the published figures | Reached for DFlash 2 (below) | Does not depend on it |
| Engine without a drafter against `m4/prompt` (cc26070) | Same tokens and state | Not repeated, the code without a drafter did not change |
| Kernel tests `parity_dflash`, `parity_mtp` and `batch` after the merge of batching | Passed on the 5060 Ti (2026-12-14, at 4cfe4f0). `parity_head` failed once on 2026-12-13 and passed 6 of 6 | The same |
| With images (abc180d): greedy, sampled, MTP's text gates again | | See "Gate with images" under "Images" |

The tests fail when they should: with one token too many accepted, the greedy test fails at the fourth token, and with a wrong rest after a rejected draft the
distribution test gives 292 instead of at most 42.9.

Evidence of 2026-12-14: `models/artifacts/2026-12-14/draft/gate-*-5060ti.txt`. The machine made rare errors on those days (see "One run that differed"), and its
RAM was not tested yet.

**Open work, in this order:**

- **Two flaws of the window policy, found in review on 2026-12-14.** They change only how often the engine drafts, not its answers, and need speed runs on trusted hardware:
  - `Times::add` leaves the drafter's catch-up out of rounds that do not draft, but `Rounds::round` runs it every round. So `window(1)`, the speed without drafting,
    misses that cost while `round(d)` includes it, and the policy stops drafting where it would pay. After a long stretch without drafting the next catch-up is long,
    which raises the drafter's mean and keeps the policy from drafting again.
  - Any round that keeps a draft resets `tries` to `FURTHER_TRIES`. Where the first draft is often kept but drafting does not pay (a slow drafter, or rows made dear
    by the second card), it almost never stops. The tests cover a kept share of the first draft up to about 0.35 only.
- `gravel bench` for the 5070 with the CPU at 95 W (the runs of that part were at two different limits), the swap study without a drafter on the 5060 Ti alone, and a margin
  against experts that go back and forth.
- Smaller: `RoundRecord.experts` repeats `RoundRecord.window.experts`, and `learn` takes the margins beside a record that holds them; `Line::at` guesses in no unit
  before anything is known, and `Times` mixes that guess with seconds.

## Why greedy output does not change

A row's bits do not depend on the other rows of its window, up to 8 (`batching.md`, "When bits are equal"), and a rejected row is never committed. So
with the **same placement of the experts** the tokens and the committed state are the same with and without drafts. Without a frozen placement two runs
can differ with or without drafting, because an expert that moved to the CPU has other bits. A drafter also takes expert slots away, so more of them run on
the CPU. Tests therefore give both engines the same slots.

### One run that differed (2026-12-13, open)

`dflash_changes_no_greedy_token` failed once on the 5060 Ti: the first answer with drafts left the undrafted one at token 24. The same program then passed on
the same card five times, and on the 5070.

- **Something stayed wrong in that process.** The next test in it loaded a new engine without a drafter, and its CPU ran 418,216 experts instead of the 418,466 of
  every other run. With a frozen placement that number cannot change, so that engine was wrong without any drafting. All engines after it agreed with each other.
- **What they share** is the pinned copy of the experts and the embedding in RAM, and the page cache with the dense weights. Each engine loads its card's memory anew.
- **The cause is unknown.** A damaged bit in RAM would look like this, and so would a rare bug that writes there. The RAM has no ECC, and both cards ran with the memory
  overclock and another job beside this one. Per `AGENTS.md` the next step is to repeat it at stock clocks, which is the owner's to set.
- **The core clocks were raised too.** The owner took a core overclock off both cards at about 15:24 and left the memory overclock. Every run before that had both, this
  one (14:21 to 14:28) and the five that passed on the same card included. It is a further possible cause and not the explanation.
- **Another wrong value came once, without an engine.** At 15:25:45 `parity_head` had one BF16 logit two steps off, from the dense product that drafting does not
  touch, and then passed 6 of 6. The memory overclock was on, and the core had been set back shortly before, as far as is known. Its cause is unknown too.
- **The CPU or the RAM is a suspect as well.** At 18:05:03 `rustc` crashed with a segfault in LLVM while it built this crate, and the same build passed right after.
  No card is involved in that. In `parity_head` the expected sum comes from the CPU, so the wrong value there may have been the CPU's and not the card's.
  A memory test of the machine was proposed to the owner.
- **A soak test** (`gravel-kernels/examples/soak.rs`) ran for 15 minutes on each card at 16,801 MHz with 0 errors: the head's product, tiled expert kernels over filled slots and a
  memory pattern, 314 TB read on the 5070 and 262 TB on the 5060 Ti. It finds planted bit flips. It hardly tests the CPU and RAM, and 15 minutes without an error
  only exclude rates above about 12 per hour.
- **The test now helps:** when an answer differs, it says which experts in RAM changed since they were loaded.

## Acceptance measured (2026-12-13)

Tokens per window, int8 dense weights, thinking on, adaptive placement. The prompts have the wording and token limits of SpecForge's benchmark at
`9d585d67`, which the model card names: 16 from each of five of its six datasets, spread over the first 80 rows (MT-Bench: 16
conversations of two turns). AIME is left out, because its answers reach 32,768 tokens. Windows of fixed size, so up to 7 drafts for DFlash 2 and 3
for MTP. `cargo run --release -p gravel-core --example draft_acceptance`.

| | DFlash 2 greedy (5070) | published | DFlash 2 T=1 (5060 Ti) | published | MTP greedy (5060 Ti) | MTP T=1 (5070) |
|---|---|---|---|---|---|---|
| GSM8K | 5.94 | 5.80 | 5.64 | 5.54 | 3.50 | 3.50 |
| MATH-500 | 5.47 | 5.39 | 5.10 | 5.02 | 3.47 | 3.50 |
| HumanEval | 5.03 | 4.93 | 4.46 | 4.52 | 3.28 | 3.30 |
| MBPP | 4.78 | 4.82 | 4.28 | 4.52 | 3.28 | 3.21 |
| MT-Bench | 3.00 | 3.01 | 2.75 | 2.79 | 2.69 | 2.59 |
| These prompts together | 3.76 | | 3.41 | | 2.97 | 2.90 |
| Tokens generated | 77,962 | | 81,377 | | 81,176 | 81,431 |
| Weighted by the published numbers of calls | 4.72 (4.48 to 4.96) | 4.67 | 4.34 (4.11 to 4.59) | 4.37 | 3.25 | 3.22 |

- **The published pooled figures, 4.66 and 4.35, include AIME** and have other shares of each dataset than these prompts, so "together" is not comparable with
  them. The last row gives both sides the same weights, without AIME. Its range is the 95% interval of a bootstrap over prompts.
- **Every published DFlash 2 figure is within the sampling error.** So the hidden states are the right ones, which nothing else had checked. At T=1 the
  published figures use block verification and Gravel does not. The difference that should make is too small to see with this many prompts.
- **MTP has no published figure to compare with.** Its most is 4 tokens per window.
- **With the window policy of ce82b57** DFlash 2 gave 3.62 instead of 3.76 (greedy, 5060 Ti), because it verifies fewer drafts where they seldom hold. The acceptance of the
  present policy was not measured on these prompts.

## Images

**Both drafters draft for requests with images,** in every turn, also after the image. Before abc180d such a request ran without drafts.

### What SGLang does (read)

The sources are the files of SGLang `main` named in "Sources".

- **MTP takes the target's input rows.** `Qwen4ExpForCausalLMMTP._prepare_input_embeds` takes `forward_batch.mm_input_embeds`, which
  `mm_utils.py` sets to the target's input embeddings after the images' rows were put in. `_draft_extend_for_prefill` shifts them by one row,
  as it shifts the tokens, so row `i` takes the target's input of token `i + 1`: an image's row where that token is an image's. Only the last row of
  each part of a prompt, whose next token is not in the part, takes `embed_tokens` of that token. `should_split_prefill_draft_extend` says why a
  path that embeds token ids alone is not taken for images: "The KV-only pass embeds token ids, which do not cover image tokens."
- **MTP is at the target's rotary positions.** The draft runner is an M-RoPE model like the target, and `ForwardBatch.init_new` gives a draft
  extend the request's own `mrope_positions`: row `i` at the target's position of token `i`, in time, rows and columns. Each step of a chain adds 1
  to all three (`draft_forward`, `mrope_positions.add_(1)`).
- **DFlash 2 rotates by the token's index, also with images.** `DFlashAttention` drops the target's M-RoPE fields ("drafts only see 1-D
  positions"), the worker refuses positions that are not 1-D, and both the context cells and the block take `compute_position` and
  `prefix_lens + offsets`: the token's index. The context cells come from the target's hidden states at every position, an image's included. No
  code in the DFlash worker or model checks for images or refuses them.
- So SGLang drafts across images with both. Gravel does the same.

### MTP

- **Rotation:** cell `c` of a sequence whose cell 0 is token `f` is rotated by `at(f + c) - at(f)[0]` on each axis, where `at` is
  `ImagePositions::at`, the target's position. The kernels take these through `QsaKernels::rotations_at`, as the target's windows do: for the
  three cells before a window too, because the indexer rotates a group it completes by its first cell, and `NO_PLACE` before cell 0.
- **Why the shift is allowed, and what holds instead of "only differences of positions matter":** the rotation of each pair of dimensions takes
  the angle of one axis, so a query and a key see, pair by pair, the difference of their positions on that pair's axis. A shift by the same amount
  on all three axes changes no difference. Across an image the three axes differ and the time falls behind the token count, so the cell's number
  is no longer the right position; a common shift still is. `at(f)[0]` is the least of all axes of every token from `f` on, so no place is
  negative. For text it leaves the cell's number, so a sequence without images rotates exactly as before, bit for bit (`rotations_at` gives the
  bits of `rotations` where all three are the index).
- **Input:** the token after row `i` is embedded as before, and where it is an image's token the image's row replaces it
  (`InputRows`, normalized by `pre_fc_norm_embedding` like an embedding). The engine keeps an image's rows from its encoding until a window or pass
  runs after its last token, so they are there when the drafter follows the part of the prompt that ran. The last row of a part takes the pad
  token's embedding if its next token is the first of an image that the next part encodes: as SGLang does for the last row of a part.
- **Not checked against the reference on the card:** `parity_mtp::cells_take_the_positions_and_rows_of_an_image` compares the kernels with
  `Mtp::step_at` at image positions and with image rows, but needs the checkpoint, which is not on this machine now. The greedy gate and the
  acceptance below show that the drafts after an image are kept about as often as on text.

### DFlash 2

Nothing changed: it rotates by the token's index and reads the target's taps at every position, as SGLang does. Its block's own rows are the anchor
and mask tokens, never an image's.

### State that is kept between requests

- **The drafter follows a request with images as any other.** What `Engine::resume` reuses has the same tokens and images, so the cells that the
  drafter keeps are of the same text. `the_drafter_forgets_text_that_an_image_replaced` checks that the turn after an image drafts the same on an engine
  that never saw the first turn.
- **Nothing compares tokens but `History::start`,** which tells images apart. `Waiting` compares positions only, and that is enough.

### Gate with images

`draft_model`, frozen placement, against an engine without a drafter, at fixed sizes 7, 3 and 1 and with the policy, for each drafter:
`images_change_no_greedy_token` (text, then an image in a later turn that reuses part of the text, then text that reuses the start of that, then a
chat whose first turn has an image and whose second turn goes on from its answer), `the_drafter_forgets_text_that_an_image_replaced`, and the
sampled distribution after an image (`sampled_*_drafts_after_an_image_keep_the_models_distribution`).

All on the 5070 at abc180d, memory 16,801 MHz (overclocked), core about 2,880 MHz under load, 250 W, int8, the pack `qwen4-35b-a3b.v2.gravel`,
2026-12-14. Evidence: `models/artifacts/2026-12-14/draft-images/`.

| Part | DFlash 2 | MTP |
|---|---|---|
| `images_change_no_greedy_token`, sizes 7, 3, 1 and the policy | Passed twice (`gate-images-1-5070.txt`, `gate-images-2-5070.txt`) | Passed twice (the same files) |
| `the_drafter_forgets_text_that_an_image_replaced` | Passed once | Passed once |
| Sampled distribution after an image, 7 drafts, 4,000 runs (limits 47.9 and 41.2) | 20.7 and 10.8 (`sampled-images-5070.txt`) | 14.3 and 12.3, the same file (3 drafts, the most of MTP) |
| Text gates again after the change of MTP: `mtp_changes_no_greedy_token`, `reused_prefixes_change_no_greedy_token` | Not repeated, nothing of it changed | Passed once |

- **Both runs of the greedy gate drafted alike:** every turn kept the same drafts at every position in both, so the drafters are deterministic here.
- **Drafts were made and kept in every turn with an image,** at every fixed size: for example 17, 12 and 7 of 22 at the first three positions for MTP in the
  second turn of the chat with the photo. The test asserts that a turn with a fixed size drafted.
- `cargo test` on the whole workspace: 1,175 passed, 0 failed, 197 ignored.

### Acceptance after images

`dflash_acceptance_after_images` and `mtp_acceptance_after_images`: each of five images of `tests/golden/vision` with a question (describe, list,
poem, JSON, Python), then the three text questions of the gate, in the same engine, each from a new sequence, up to 300 tokens, thinking off, windows of
fixed size (7 drafts for DFlash 2, 3 for MTP). The conditions of the gate above; one run each, so the figures are provisional. Tokens per window, pooled:

| | DFlash 2 greedy | DFlash 2 T=1 | MTP greedy | MTP T=1 |
|---|---|---|---|---|
| After an image (5 prompts of 106 to 121 tokens) | 2.64 | 2.66 | 2.68 | 2.72 |
| Text (prose, code, JSON) | 3.50 | 3.31 | 2.88 | 2.83 |
| Prose alone | 2.06 | 1.83 | 2.08 | 1.99 |

- **Drafting after an image pays:** well above 1 token per window, and above prose, which is what the descriptions are most like. Pooled text is higher
  because code and JSON are easy to draft (5.25 and 5.54 for DFlash 2 greedy).
- **By prompt** the range is wide: DFlash 2 greedy 1.86 (a poem about a wide image) to 5.79 (JSON about a tall one); MTP 2.18 to 3.52.
- **Not measured:** the acceptance of MTP after an image with the old positions and pad embeddings, which would show how much the positions and rows are
  worth. The engine has no switch for it.

### Open with images

- `parity_mtp::cells_take_the_positions_and_rows_of_an_image`, and the other tests of `parity_mtp`, need the checkpoint, which is not on this machine now. Not run.
- The gate with images ran on the 5070 only, not on the 5060 Ti or with a second card.
- The acceptance of MTP after an image without its positions and rows, for comparison (see above).
- The last row of a part of the prompt takes the pad token's embedding when the next part begins with an image, as in SGLang. Encoding the image one part
  earlier would give it its row; not measured whether it matters.
