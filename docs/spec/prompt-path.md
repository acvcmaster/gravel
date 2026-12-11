# Prompt path (M4)

How a long prompt gets through the model. The kernels and the state rules are those of `decode-contract.md`. **Calculated** means worked
out from measured numbers; nothing here has been measured as a whole yet.

## Why not wider windows

Today a prompt goes through the decode window, 8 tokens at a time. Every kernel family already takes up to 1,024 rows, so a wider window
is easy, but it does not solve the experts that are not on the card. A window of 1,024 tokens touches nearly every expert of a layer, so
all the missing ones are needed for every window:

| | 5070 | 5060 Ti |
|---|---|---|
| Copy rate into the card (from 114 and 31 experts in 8 ms, `CardSetup`) | about 25 GB/s | about 6.9 GB/s |
| Experts not on the card (logs of 2026-12-11: int8 with 4K context, BF16 with 32K) | 5,465 | 4,385 |
| Copying each of them once | 9.7 GB, 0.39 s | 7.8 GB, 1.1 s |
| Ceiling with 1,024 tokens per copy of everything | 2,600 tok/s | 900 tok/s |
| Ceiling with 4,096 | 10,500 tok/s | 3,700 tok/s |
| Ceiling with 8,192 | 21,000 tok/s | 7,300 tok/s |

All of these are calculated and count only the copies. The CPU cannot replace them: it runs an expert in 36 to 51 µs, and with 1,024
rows an expert has about 32 of them.

## Layer by layer

A **pass** takes `P` tokens, a multiple of the chunk, through one layer completely before the next layer starts:

```
for each layer:
    bring in the layer's missing experts
    for each chunk of up to 1,024 rows:
        read, attention, commit of this layer's state
        read, experts
```

- Each missing expert is copied **once per pass**, not once per chunk.
- It is correct because a layer's row `t` depends only on the layer below at rows up to `t`, and on its own state. The chunk before is
  committed in the layer before the next one runs.
- The streams of the whole pass have to be kept: `P * 4 * 2048` BF16 values, 67 MB for 4,096 tokens. The other window buffers stay
  the size of one chunk.
- The copies of layer `n + 1` run beside the computation of layer `n`, on their own stream, ordered by events.
- Nothing is decided by the routes, so the host never waits for the card inside a pass.

## What it needs

1. **A ring of slots** for the missing experts of two layers, one being used and one being filled. With an even placement that is about
   2 * 137 slots on the 5070, 490 MB, which are then missing from the decode tier. The alternative is to lend the ring out of the resident
   slots during a prompt and to refill them afterwards. Measure both.
2. **The residency table** gets the ring's slots for a layer before it runs, and loses them after. The swap thread must not plan or copy
   during a pass, and the table it then continues with must be the one it left.
3. **A commit for one layer.** `GdnCommitTable` takes any list of layers, so a table with one entry does it. The n-gram block is in one
   layer only. QSA appends its cells as it runs.
4. **The position word and the rotations** change from chunk to chunk inside a layer. The word is written on the stream before each chunk,
   and the rotations are computed again or kept per chunk.
5. **N-gram rows** for a chunk at a time, in layer 1 only: 16 reads per token, 16,384 per chunk. Not measured at this queue depth. At 16,500
   tok/s it would be 264,000 reads per second.
6. **No miss may reach the host mailbox.** The expert kernels post misses to it, sized for a window. A pass brings in every missing expert of
   the layer, so a miss is a bug and has to fail the prompt.

## What stays the same

- The last row of the prompt chooses the first token, through the decode path's head.
- The state after a prompt is what single steps would leave, up to rounding. Sums in the kernels depend on the number of rows, so the
  bits depend on how a prompt is cut. **Cut the same way, the same prompt gives the same bits**, which the prefix cache relies on.
- Short prompts stay on the decode window. The length where a pass becomes faster is measured, not copied from Basalt.

## Order of work

1. The pass with the existing FP16 expert kernels. Compare its state and its logits with the decode path on the same prompt.
2. A timing of each part, and the sizes of `P`, the chunk and the ring from it.
3. The FP4 tensor core for the experts. It rounds activations to 4 bits (W4A4), and that rule is inferred, so its accuracy is checked before
   its speed counts.
4. Checkpoints of the state that cannot be rolled back (`text-decoder.md`), and prefix reuse on top. The gate is that reuse gives the same
   bits as a cold run.
