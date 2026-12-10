# Decode contract (M3)

The rules that let separately written kernels and host code fit together. The maths is in `text-decoder.md`, the measured
reasons in `kernel-measurements.md`. Change this file before changing an interface, and tell the other owners.

## Budget

A window is one forward pass over 1 to 8 rows. At 630 tok/s and 4.35 accepted tokens it has about **6.9 ms** for everything, on
the main card.

| Part, read once per window | Bytes | 5070 at 783 GB/s | 5060 Ti at 522 GB/s |
|---|---|---|---|
| Dense weights in BF16, without the embedding | 4.63 GB | 5.9 ms | 8.9 ms |
| The same as int8 rows | about 2.3 GB | about 3.0 ms | about 4.4 ms |
| Experts (calculated, `kernel-measurements.md`) | | 3.4 ms | 5.0 ms |

These are bandwidth floors (calculated), so BF16 dense weights alone nearly use the budget. Every dense weight therefore has two
formats from the start, and kernels are written so the format is a load-time choice.

## Data between blocks

Row-major, one row per token. Rows of a window are consecutive positions of one sequence.

| Value | Type | Shape |
|---|---|---|
| Streams `X` | BF16 | `[T, 4, 2048]` |
| Block input `x` and block output `y` | BF16 | `[T, 2048]` |
| Injection weights `iw` | BF16 | `[T, 4]` |
| N-gram rows `emb` | BF16, decoded on the device from FP8 `[T, 16, 128]` | `[T, 2048]` |
| Logits | BF16 | `[T, 248320]`, only where a caller asks for them |

- Kernels take `T` from 1 to 1,024. They are tuned for 1 to 8; the prompt path is M4.
- Inside a block, intermediate values may stay FP32 or FP16 and be rounded once at the block's output. List each place where
  this differs from the rounding table in `text-decoder.md` and measure its effect.
- Top-k ties keep the **lowest index**, in the router and in the indexer.

## Dense weight formats

| Format | Stored as | From |
|---|---|---|
| `Bf16` | the checkpoint's bytes | the pack, unchanged |
| `Int8Rows` | `i8` codes and one FP32 scale per output row, `max_abs / 127` | rounded once at load from BF16 |

Both may be reordered into tiles on upload. The pack does not change. Routers, norms, convolutions, `A_log` and `dt_bias` stay in
their checkpoint type. `Int8Rows` is a quality trade, so it needs KLD evidence before it becomes the default.

## State

The caller owns all state and passes its addresses in the parameter struct. Kernels hold none, so several sequences can be added in
M7 without changing them.

- **A window never changes committed state.** It reads the committed state, and writes what it needs to commit into window buffers.
- **`commit(n)`** applies the first `n` rows, 0 to `T`. After it, the state is what `n` single steps would give, for every `n`.
- **GDN:** `S` FP32 `[32, 128, 128]` per layer, and the last 3 convolution inputs.
- **QSA:** K and V cells are appended at the window's positions and rejected ones are overwritten later. The indexer's incomplete
  group needs its raw keys kept, because they can't be rebuilt from the cells.
- **PLE:** the last 9 rows of normalized `G`.

## Experts

- **Slot:** one expert in VRAM, tile-major gate, up and down, then its six FP32 scalars, at `base + slot * stride`. Slots are the
  same size for every expert.
- **Residency table:** `u32 [40][256]` in device memory, the slot or `0xffffffff`. The host changes it only between windows.
- **One launch per layer** runs all resident experts of the window. Never one launch per expert.
- **Every tier returns a partial sum.** For each row, main card, host and later the peer each compute `Σ p_e * out_e` over the
  experts they ran, FP32 `[T, 2048]`. The combine kernel adds the partials and the shared expert, then rounds once. This adds in a
  different order from the reference, which is one of the variations the KLD baseline covers.
- **Misses** go through one mailbox per layer in mapped host memory: the device writes the inputs `x`, the missed
  `(row, expert, p_e)` entries and their count, then a request word holding the window number. The host writes the partial sum,
  then the reply word. The words are written last, with release order, and read with acquire order. Every wait has a limit and
  reports failure; nothing may hang the card.
- A layer with no misses must not wait for the host.

## Launches

- Everything is ordered by the stream, with no host synchronization inside a window.
- Addresses stay fixed after load, so a window can be captured as a graph.
- Never assume a minimum number of blocks or SMs. The 5060 Ti has 36.

## Ownership

Each family has its own files, so work in parallel does not collide: `kernels/<family>*.cu`,
`crates/gravel-kernels/src/<family>.rs`, `src/params/<family>.rs`, `tests/parity_<family>.rs` and `examples/bench_<family>.rs`.
`build.rs` compiles every `.cu` file it finds. Each family exposes `<Family>Kernels::load(&Context)` and takes part in the
parameter size check. `tensor_core.cuh` is shared: add to it, do not change what is there.

## Checking a kernel

1. Compare with `gravel_model::reference` on identical inputs, using **real weights** for at least layers 0, 1, 3 and 39 where the
   family exists in them, and inputs with the scale of real activations.
2. Report the difference in BF16 ulps. One ulp next to a rounding midpoint is expected; anything more needs an explanation.
3. Test every `T` from 1 to 8, one larger `T`, state across several windows, and every `commit(n)`.
4. Run on both cards.
5. Show that the test can fail, by breaking the kernel once.
