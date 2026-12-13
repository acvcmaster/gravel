# Golden generator

Produces the fixtures under `tests/golden/` that `gravel_model::reference` is tested against.

## Setup

System Python 3.14 works: PyTorch 2.15.0 has CPU wheels for it, so no older Python is needed.

```sh
python3 -m venv tools/golden/.venv
tools/golden/.venv/bin/pip install -r tools/golden/requirements.txt
```

`.venv` is gitignored. Tests never touch the network or this environment; only regenerating does.

For `vision.py`, also the two packages below. No torchvision names this torch as its own yet, hence `--no-deps`; its resize is torch's.

```sh
tools/golden/.venv/bin/pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torchvision==0.29.2+cpu
tools/golden/.venv/bin/pip install --no-deps pillow==13.0.0
```

## Use

```sh
tools/golden/.venv/bin/python tools/golden/generate.py                  # rewrites tests/golden/tiny-*
tools/golden/.venv/bin/python -I tools/golden/vision.py                 # rewrites tests/golden/vision, needs the checkpoint
tools/golden/.venv/bin/python -I tools/golden/encode_prompt.py models/Qwen4-35B-A3B-NVFP4 "Some text"
```

`generate.py` prints a JSON report. `encode_prompt.py` gives the ids hard-coded in `real_tests.rs`, reading only
`tiktoken.model`, so no Python from the checkpoint runs.

## Fixtures

`tiny-bf16` and `tiny-f32` are random 8-layer models: GDN everywhere except QSA at layers 3 and 7, PLE at layer 1, and
an indexer budget of 8 tokens (2 groups). Each sequence has 44 tokens, so 11 groups exceed the budget, and has EOS
mid-sequence, twice in a row and (in `tiny-f32`) first.

- `config.json`, `model.safetensors`: the model, with keys renamed to the real checkpoint's `model.language_model.*`.
- `expected/model.safetensors`: `tokens`, `logits` `[T, vocab]`, `layer_outputs` `[T, layers, 4*hidden]` and
  `selections_i64` `[T, qsa_layers, budget + group - 1]` (`-1` is padding), from one `DynamicCache` step per token.

`real-nvfp4/model.safetensors` is not from this script. The `#[ignore]`d `real_prompts_continue_plausibly` test writes it from
the Rust reference on the real checkpoint: `{prompt}.tokens`, `{prompt}.top_ids` and `{prompt}.top_logits` `[T, 100]`. The same
run writes all logits to `models/reference-logits/qwen4-35b-a3b-nvfp4/model.safetensors` (57 MB, gitignored), as
`{prompt}.tokens` and `{prompt}.logits` `[T, 248320]`. No Hugging Face run backs these: they pin the reference for later kernels.

`vision/` comes from `vision.py`, which runs the official preprocessing and the official tower on the real weights.

- The images: several shapes, transparency, grey, a palette, EXIF orientation, and each format that is accepted.
- `expected/model.safetensors`: for each image `{name}.grid`, and `{name}.patches`, the FNV-1a hash of its 8-bit values in patch order. For the
  four that run through the tower, `{name}.embeddings` has every 4th token of the FP32 run, and `{name}.bf16_error` the largest and the median
  relative error of a token, over all tokens, of two official BF16 runs: with `sdpa` attention, which is the default, and with
  `eager`. They are off by 2 to 3% for a typical token. Their worst tokens are off by 11 to 38% and differ by up to 2 times between
  the two runs, so a single worst token says little. `photo.jpg.noise_error` has the same two numbers for the FP32 run on
  the same pixels with one level of noise on 40% of the values, which is what a decoder may differ by: the largest of 8 draws. `resize.*` are hashes of resized patterns, `positions.*` the output of `get_rope_index`, `rotations.*` the text
  model's cosines and sines.
- `tiny-text/model.safetensors`: the logits of `tiny-f32` over a prompt with the rows and the positions of two images.

`dflash/model.safetensors` and `mtp/model.safetensors` check the drafters of `gravel_model::drafting`. `dflash.py` and `mtp.py`
write them from SpecForge's and Transformers' own code, with the real weights and made-up inputs, and their headers have the
commands. SpecForge is not in the environment: `dflash.py` takes the path of a checkout, at the commit it names. Each file has the
inputs and the outputs in fp32 and in BF16.

## Choices that matter

- **Loaded through `from_pretrained`.** `model.to(bfloat16)` also rounds the `inv_freq` buffer, and
  `from_pretrained(dtype=...)` leaves it fp32. They give different sines, so a fixture built with `.to()` is wrong.
- **`attn_implementation="eager"`.** This is the form with an explicit fp32 softmax. It is not the default: Hugging Face
  picks `sdpa`, which in BF16 gives different logits (reported as `sdpa_vs_eager_*`). In fp32 they agree to rounding.
- **Default init replaced.** It zeroes the PLE convolution and every RMS norm weight, so most of the graph would go
  untested. See `randomize`.
- **Tied fixtures are refused.** `torch.topk` leaves equal values undefined, which happens for indexer scores of exactly
  0 and for router logits, which are rounded to BF16. A tie across the cut would pin down an `nth_element` detail.
  The seed of `tiny-bf16` was the first from 20261212 without one. The reference breaks ties towards the lowest index.
- **Single-threaded torch**, for reproducible files.

## How BF16 behaves on CPU

Measured on this machine with torch 2.15.0: `linear`, `matmul`, `conv1d`, `sum`, `mean`, `sigmoid`, `silu`, `*`, `+`,
`/`, and `cos` on BF16 tensors equalled the fp32 operation followed by one round to BF16 on random inputs. Nothing
accumulates in BF16. Next to a BF16 midpoint the fp32 error decides the result, so the reference, which sums in `f64`, can
differ by one ulp there; see "Where HF and the reference may differ" in `docs/spec/text-decoder.md`.

## Finding a difference

`trace_step.py FIXTURE STEP LAYER OUT.json` dumps Hugging Face's intermediates for one layer, the mixer and the head as bit
patterns. `midpoint_reproducer.py` shows the router-weight case from six logits.
