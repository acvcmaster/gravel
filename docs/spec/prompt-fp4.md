# FP4 experts in prompts (`--prompt-fp4`)

Item 3 of `prompt-path.md`: the routed experts of prompt passes on the FP4 tensor core, with their inputs rounded to 4 bits
(W4A4). Off by default. Decode windows never use it, and the shared expert, the router and the combine stay as they are.
**All figures here are provisional:** the machine's RAM is suspected of rare bit flips and was not tested, other users built
on it at the same time, and the CPU power limit was 120 W.

## What runs

`MoeKernels::forward_fp4` replaces gate+up and down of the expert block (`kernels/nvidia/common/moe.cu`) with three launches:

1. `moe_quantize_fp4`: each run (one row of one expert) has its input rounded to NVFP4 with the expert's gate
   `input_scale`, into `MoeFp4Scratch`: 1,152 bytes per run, 5.9 MB for chunks of 512.
2. `moe_gate_up_fp4`: gate and up with `mma...kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` on the tile-major
   weights of the slots, as they are. A k64 step joins the halves of two neighbours' words of the k16 layout
   (`load_fp4_tiled`), so neither the pack nor the slots change. The hidden value is rounded to BF16 as on the 16-bit
   path, then to NVFP4 with the down `input_scale`. A gate+up tile's 16 rows are one block of 16, so the warp finds the
   block's largest value with three shuffles.
3. `moe_down_fp4`: down on the rounded hidden values.

The factors are `weight_scale_2 * input_scale` of each projection. The kernels need gate and up to share their
`input_scale`, as all 10,240 experts of the checkpoint do (one value per layer and projection, the same for every expert
of a layer: `models/artifacts/2026-12-14/fp4/input_scales.txt`). The engine refuses `--prompt-fp4` at startup with the
first expert that does not, with both numbers.

## The rounding rule, and how sure it is

`gravel_model::nvfp4::quantize_activations`: `y = x * (1 / input_scale)` in FP32; each block of 16 takes the E4M3 scale
nearest to `max|y| / 6`, ties to even, saturating at 448; each value the E2M1 code nearest to `y / scale`, ties to the even
code, saturating at 6, keeping the sign; a zero scale gives codes of +0. The value is `e2m1 * e4m3 * input_scale`.

**It is inferred, and nobody documented it.** The evidence: `input_scale` is near 0.002 for gate and up, so as one global
scale it would saturate every activation near 1, while `input_scale * 6 * 448` is a plausible calibrated maximum (4 to
20); the tensor core takes a block scale for B; and Basalt rounds its prompt activations with `cvt.rn.satfinite.e2m1x2.f32`
(`basalt-notes.md`). Whether the checkpoint's makers calibrated `input_scale` for exactly this rule, for example the
divisor 6 or rounding the scale to nearest rather than up, is not known. The reference applies the same rule with
`Shape::expert_activations = ExpertActivations::W4a4`, so kernels can be checked against it; that checks the kernels, not
the rule.

## Checks

- `nvfp4` unit tests: rounding to E2M1 and E4M3, ties, saturation, and whole blocks. `reference::moe` checks that W4A4
  rounds the input of each projection with its own scale.
- `gravel-kernels/tests/parity_moe.rs`, `the_fp4_block_follows_the_w4a4_rule_on_real_weights`: rounded inputs and hidden
  values byte for byte against the rule, hidden values in their FP32 range of the W4A4 reference, and the block output
  within its bound, on both cards. **Not run:** it needs the `RadixArk` checkpoint and the v1 pack, which are no longer
  on the machine.
- `gravel-core/tests/prompt_fp4.rs`: 2,300 tokens through all 40 layers on the 5070, FP4 off and on. Both give finite
  logits and the same bits again; 245,064 of 248,320 logits differ, the chosen token is the same, KL(off || on) 0.00037.

## Accuracy

The logits after a prompt, against the CPU reference's stored logits at that position (`kld-baseline`, `base-prose-1024`
and `base-code-2560`, BF16 graph, no variation). 26 prompts: prose at 1,024 tokens and code at every 64th length from
1,024 to 2,560. 5070, v2 pack, chunks of 512, passes of 4,096, `examples/prompt_fp4_accuracy.rs`. KL is
`KL(reference || engine)` in nats, mean over the prompts. No limits are set, so this is not a pass or a fail.

| Dense weights | Top-1 = reference, FP4 off | FP4 on | Mean KL, FP4 off | FP4 on | On against off: top-1, mean KL |
|---|---|---|---|---|---|
| int8 | 25 of 26 | 24 of 26 | 0.0094 | 0.0127 | 25 of 26, 0.0157 |
| BF16 | 26 of 26 | 25 of 26 | 0.0068 | 0.0139 | 25 of 26, 0.0137 |

- 26 prompts of two texts are few, and most of the KL comes from 5 of them (prose:1024, code:1088, 1280, 1344, 1728).
  At code:1280 FP4 changes the top token (2702 instead of 2420) with both formats. It came out the same in a second run.
- With int8, FP4 off misses the reference's top token at code:1728 and FP4 on also does; with BF16 neither does.

## Speed

`examples/prompt_bench.rs` (the tool of `prompt-path.md`) on `crates/gravel/bench/long.txt`, the snapshot of this
repository that `gravel bench` uses. Commit 634611f, LTO off, int8 dense weights, context 32,768, chunks of 512, passes of
4,096, ring of 288, v2 pack. CPU power limit 120 W, the 5070 at 250 W, its memory at 16,801 MHz in every sample under
load. A-B-B-A: four engines, each length twice in a row on each, so four times per cell. Median time as tokens per
second, and the range of the four times.

| Prompt tokens | 5070 alone, FP4 off | 5070 alone, FP4 on | 5070 + 5060 Ti peer, FP4 off | 5070 + 5060 Ti peer, FP4 on |
|---|---|---|---|---|
| 1,000 | 1,690 tok/s (551 to 626 ms) | 1,530 (613 to 667 ms) | 1,690 (518 to 634 ms) | 1,600 (540 to 752 ms) |
| 4,096 | 3,040 (1,299 to 1,401 ms) | 3,140 (1,250 to 1,355 ms) | 3,040 (1,295 to 1,400 ms) | 3,120 (1,245 to 1,983 ms) |
| 16,384 | 3,000 (5,273 to 5,651 ms) | 3,140 (5,033 to 5,382 ms) | 3,000 (5,273 to 5,625 ms) | 3,110 (5,073 to 5,396 ms) |

- **FP4 gains 4 to 5% from 4,096 tokens on, and loses 5 to 10% at 1,000.** The loss at 1,000 is not explained.
  *Suspected:* a short prompt is one pass bound by the ring's copies, and FP4 adds a launch per chunk and layer and its
  scratch takes 4 to 14 expert slots (4,065 against 4,069 and 4,079); neither seems large enough.
- **Peer mode gives the same speed as the 5070 alone,** because a pass runs every expert on the main card and copies the
  missing ones into its ring: the peer does nothing during a prompt (`tests/peer.rs`,
  `prompt_passes_give_the_bits_of_one_card`). The owner measured about 4,000 tok/s in peer mode; these runs give about
  3,000 under the conditions above. The conditions of that figure are not known here.
- The first of the two runs on an engine is slower than the second in 22 of 24 pairs, by 4 to 17% leaving out the odd time below, which makes most
  of the spread.
- One time is odd: 1,983 ms for 4,096 tokens, FP4 on in peer mode, against 1,245 to 1,355 in the other runs. The run
  after it on the same engine was normal (1,275 ms).

## Where a pass goes

One 16,384-token prompt on the 5070 alone, with events between the launches (`Engine::time_prompts`, `--times`), not one of
the timed runs. Milliseconds of the card over its 4 passes:

| | Expert blocks | GDN layers | QSA layers | Everything else | Sum |
|---|---|---|---|---|---|
| FP4 off | 1,963 | 2,122 | 613 | 672 | 5,371 |
| FP4 on | 1,716 | 2,125 | 615 | 679 | 5,135 |

- Expert blocks include the router, the shared expert, the combine and any wait for the ring's copies. GDN and QSA include
  their own dense projections, which are not timed apart. Everything else is the embedding, the n-gram block and the
  hyper-connections' reads and injections.
- **The expert blocks are 37% of a pass, and FP4 takes 13% off them.** GDN layers are the largest part, 40%. So FP4
  experts cannot close a gap of 4 times to Basalt; GDN and the expert kernels' loading would have to change too.
- *Inferred:* the expert kernels are limited by loading weights, not by the tensor core. A job is 8 rows, so with chunks
  of 512 each expert's 1.7 MB is read for every 8 of its rows, and the FP4 kernel reads it with the same loads as the
  16-bit one, plus byte gathers for the scales.

## Open

- The GPU parity test against the W4A4 reference has not run: it needs the `RadixArk` checkpoint and the v1 pack.
- FP4 for the dense layers and the shared expert.
- When it pays: it does from 4,096 tokens and not at 1,000, but not where in between. Basalt's 1,024 was not copied.
- Whether `input_scale` was calibrated for this rule, and checkpoints whose `input_scale` was not calibrated at all, or
  differs between gate and up (refused at startup for now).
- Larger jobs for the expert kernels in passes (more than 8 rows per load of an expert), staging of weights in shared
  memory, and the GDN layers.
