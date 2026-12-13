# Prefix reuse (M4)

A new prompt starts from the tokens it has in common with the last sequence. The code is `gravel_core::decode`: `prefix` decides
where to start and which snapshots to keep, without a card, and `snapshots` copies the state. `EngineConfig::snapshots` turns it
on. `gravel serve` and `--pack` use 4 snapshots, and everything else has it off.

## Where a prompt starts

1. **After everything that is committed**, if the prompt begins with all of it and has more. Nothing is copied.
2. **At the latest snapshot** inside the common tokens that leaves at least one token to run, because the first new token is
   chosen from the last row.
3. **At its first token**, otherwise.

The last token of an answer was chosen but never run, so the committed tokens end before it. A cancelled request leaves what it
had committed. A sequence that the engine lost to a failure is never reused, snapshots included.

**There is one set of KV cells.** A snapshot is worth something only while the cells before its position are unchanged, so going
back to a position forgets every later snapshot, and an unrelated prompt forgets them all. Saving cells to switch between
conversations is not done: two that take turns run cold each time, apart from a start they have in common.

## Snapshots

| | |
|---|---|
| Holds | GDN state and convolution history (30 x 2,146,304 B), the n-gram block's history (147,456 B), up to 3 raw indexer keys per QSA layer (10 x 768 B) |
| One slot | 64,544,256 B |
| Slots | 4 |
| Pinned | 260,046,848 B, rounded up to 2 MiB |

- **The raw indexer keys make every position usable.** Without them, a position that is no multiple of 4 is lost once the ring has
  wrapped, 2,048 tokens later, and long answers pass that.
- **They are taken before the last window of every prompt, and between passes.** With reuse on, a pass never ends a prompt: the
  last 1 to 8 tokens go through a decode window. One snapshot before that window then serves a longer prompt, a changed answer and
  the same prompt again. It costs one more window per long prompt.
- **None is taken** where there is one already, or at the end of an answer, which the live state covers.
- **Which one makes room:** the one whose loss costs least, as tokens to run again times the chance of needing it. Prompts are
  assumed to leave the old tokens near either end. The one where the last turn began is never given up. This, the number of slots
  and the places are reasoned and not measured.

## Memory and the token cap

- **Nothing grows with use.** The slots are pinned once at startup, and the list of committed tokens has room for the whole
  context from the start. Nothing of this is in VRAM, so it takes no expert slots, and KV cells never leave the card.
- **RAM is checked before anything is pinned:** experts and embedding, snapshots, and 2 GiB that must stay free (1 GiB before). If
  that does not fit, the start is refused with all four numbers. Fewer slots are never used instead.
- **`--context` is the cap**, for prompt and answer together, and reused tokens count in full. `backend::prompt::Room` refuses a
  request over it with the numbers. The engine checks every window and pass again, with its position, which includes what was
  reused. Old messages are never dropped.

## What is equal bit for bit

Bits depend on how many rows run together, because attention adds its partial sums in another order. They also depend on whether
an expert ran on the CPU. Windows of 1 to 8 rows gave the same bits as each other in every test so far, and passes bring every
expert to the card. So with every expert resident:

| Start | Equal to a cold run of the same prompt? |
|---|---|
| The prompt is the last one again, or has its length and differs only in the last window | Yes, if the last one ran cold |
| A snapshot between two passes of a cold prompt | Yes: every prompt that is longer than a whole number of passes is cut there |
| Anything, if this prompt and those before it are all under 320 tokens, so that no pass is involved | Yes |
| A snapshot before the last window, and then a longer prompt | **No.** A cold run has no cut there |
| After an answer, or where a cancelled one ended, in a longer prompt | **No.** The answer ran token by token, and a cold run takes it in chunks |

**What always holds** is that reuse changes nothing compared with a sequence that ran the same pieces and never went back. The
tests check both kinds in the committed state, the logits and the sampled tokens (`crates/gravel-core/tests/decode_reuse.rs`, five
layers, all experts resident). It needs the fifth layer: with four, no state comes after attention, and wrong cuts pass.

**With experts missing on the card, which is the normal case, no two runs of decode windows are sure to give the same bits**, with
or without reuse, because the swap thread decides what the CPU runs. That is so for the last window of every prompt as well.

**The gate in `docs/plan.md` asks for what always holds, and for the first three rows.** It used to ask for "bitwise equal to a cold
run" everywhere, and the owner relaxed it on 2026-12-11. A second chat turn over 320 tokens is in the last two rows. To be equal there, a cold run would have to be cut where turns end, which it cannot know, or
reuse would have to go back to a multiple of the chunk and run a pass, about 445 ms instead of a few windows. In the tests, the
logits of such a turn differ from a cold run's by about 4e-3 to 6e-3 (relative error after five layers), which is one BF16 step.

The random numbers are the same with and without reuse, since only chosen tokens take one.

## What the client sees

- `cached_prompt_tokens` goes out in the first usage after the engine has looked, and in the last. The usage before that has 0. So
  `message_start` of the Anthropic API says 0, and `message_delta` at the end has the number. The `OpenAI` API has only the last
  usage.
- The chat shows `cache 97%`, rounded down, once it is known: with `--pack` before the answer, with `--url` after it.
- The metrics are `gravel_prefix_cache_lookups_total` and `gravel_prefix_cache_tokens_total`. `gravel_pinned_ram_bytes` includes
  the snapshots.

## What `gravel chat` sends back

The text and the reasoning of every answer, as they were generated. The model's format trims both before it tokenizes them again,
and the rest depends on whether the tokenizer makes the same tokens of the text. One run of 2026-12-11 on the 5070 with int8
weights and the official sampling, with five conversations of up to three turns (facts, code, Portuguese, lists and tables with
Japanese and emoji, LaTeX) at each of three efforts:

- **The live state matched in all 28 follow-up turns.** Each ran 17 to 28 tokens: the end of the last answer, the new question and
  the start of the next answer. This model writes no blank lines around its reasoning and answers, so trimming changed nothing.
  One run of 15 conversations does not show that it never happens.
- **Asking the same 11,562 tokens again** ran 8 tokens.
- **A client that drops the reasoning** leaves the old tokens right after the last prompt, and so starts from the snapshot before
  its last window. It ran its answer again, 488 tokens instead of 512 in a conversation that had only one short turn before.
- **An answer without text,** such as one that reached its token limit while reasoning, goes back as its reasoning with an empty text. The format renders that as
  what the model generated, up to where it was cut. Until 2026-12-13 the chats left it out together with its question, which lost what the user had asked.

**Times to the first token, single requests and not a benchmark** (same run, 32K context, LTO off): the second turn of the
11,562-token conversation took 154 ms with 94 tokens to run, and 3,850 ms cold. The same prompt again took 31 ms, which includes
putting 64.5 MB back and the window of 8. Taking a snapshot was not timed on its own.
