# Images

How an image becomes rows of the text model. `vision-engine.md` says how the engine does it. **Derived** means worked out from the code named here. **Inferred** means no source says it.
Nothing here covers video, except where a note says what it would change.

## Sources

- Transformers commit `7278b7e1d0c0736a29b031aac2cfd7c72b92b025`: `models/qwen4_moe/modeling_qwen4_moe.py` (`Qwen4MoeVisionModel`, `Qwen4MoeModel`,
  `Qwen4MoeTextRotaryEmbedding`), `vision_utils.py`, `models/qwen2_vl/image_processing_qwen2_vl.py`, `image_processing_backends.py`,
  `image_transforms.py`.
- The checkpoint: `config.json`, `preprocessor_config.json`, `processor_config.json`, `processing_qwen4.py`, the safetensors headers.
- torchvision 0.29.2 (`transforms/v2/functional/_geometry.py`) for which resize runs, and torch's
  `aten/src/ATen/native/cpu/UpSampleKernelAVXAntialias.h` for its integer arithmetic.

`preprocessor_config.json` names `Qwen2VLImageProcessorFast`, which is now `Qwen2VLImageProcessor` with the torchvision backend. The unit of
everything below is a **patch** of 16x16 pixels. 2x2 patches are one **image token**.

## Preprocessing

1. **Decode** to 8-bit RGB. Two official paths disagree on the rest:
   - an image given by URL, path or base64 is decoded to RGB directly and turned upright by its EXIF orientation (`load_image_as_tensor`);
   - a PIL image is composited onto white if it has transparency (`convert_to_rgb`), and its EXIF orientation is not applied.

   Gravel does what each path does right: upright, and transparency onto white. Dropping the alpha channel would show colours that no viewer
   shows. **This is a choice**, and images with neither property are the same either way.
   The composite is PIL's `alpha_composite` on an opaque background, `(a*c + (255-a)*255) / 255` in fixed point with its rounding.
   Grey is repeated to three channels.
2. **Size** (`smart_resize`) with `factor = 32`, `min = 65536` and `max = 16777216` pixels. An aspect ratio above 200 is refused. `round` is
   Python's, ties to even:

   ```
   h' = round(h/32)*32;  w' = round(w/32)*32
   if h'*w' > max:  b = sqrt(h*w/max);  h' = max(32, floor(h/b/32)*32);  w' likewise
   elif h'*w' < min:  b = sqrt(min/(h*w));  h' = ceil(h*b/32)*32;  w' likewise
   ```

   So an image has 64 to 16,384 tokens, `h'*w'/1024` (derived), and a side can be rounded to 0 only together with the `min` rule, which
   lifts it.
3. **Resize**: bicubic with antialiasing, on 8-bit channels, unless the size is already right. Torch runs its port of Pillow's resampling:
   - the kernel is Keys with `a = -0.5` (antialiased bicubic uses it, plain bicubic -0.75), support 2, stretched by `scale = in/out` when shrinking;
   - for output `i`: `center = (i+0.5)*scale`, taps from `max(int(center-support+0.5), 0)` to `min(int(center+support+0.5), in)`, weights
     normalized to sum 1 in FP64;
   - weights become 16-bit integers with the most fractional bits that keep the largest below `2^15`, rounded half away from zero. A pass
     is `clamp((2^(bits-1) + Σ w*p) >> bits, 0, 255)`, **horizontal first, then vertical**, each rounding to 8 bits. A pass whose size does not
     change is skipped.
4. **Normalize**: `(p - 127.5) / 127.5` in FP32, then cast to the tower's BF16. A value has 256 possible results, so a table holds them.
5. **Patches.** Order: 2x2 blocks of patches, row-major, and row-major within a block. With `gh = h'/16` and `gw = w'/16`, patch `n` is at row
   `2*(n / (2*gw)) + (n/2)%2` and column `2*((n/4) % (gw/2)) + n%2`. A patch is 1,536 values `[channel 3][time 2][y 16][x 16]`, where both
   times hold the same image. A video would have two frames there.
6. `grid_thw = [1, gh, gw]`.

## The tower

27 blocks, width 1152, 16 heads of 72, MLP 4304, all weights BF16 with biases, `model.visual.*`. 333 tensors, 0.83 GiB. No window attention, and
`deepstack_visual_indexes` is empty: nothing enters the text model except the merged output.

```
x = conv(patch) + bias                 # a linear layer over the 1,536 values, weight [1152,3,2,16,16] flattened
x = x + pos(row, col)                  # 2304 = 48x48 learned rows, bilinear, align_corners
for each block:
    x = x + proj(attention(norm1(x)))
    x = x + fc2(gelu_tanh(fc1(norm2(x))))
m = norm(x)                            # the merger: LayerNorm over 1152, then 4 patches in a row make 4,608
y = fc2(gelu_erf(fc1(m)))              # 4608 -> 4608 -> 2048: one row of the text model per token
```

- **LayerNorm:** `eps = 1e-6` inside the root, weight and bias, computed in FP32.
- **Learned position:** `s = row*47/max(gh-1,1)` in FP32, taps `floor(s)` and `floor(s)+1` (clamped to 47), weights `1-frac` and `frac`, and the
  same for columns. The four products are summed in FP32, then cast to BF16, then added.
- **Attention:** every patch of an image attends to every other, with no mask. `qkv` is `[3456,1152]`, in the order q, k, v. `softmax(q k^T / sqrt(72)) v`.
  Images of one request are separate (`cu_seqlens`), as the frames of a video would be.
- **Rotary embedding** of q and k over the whole head: `inv[i] = 10000^(-2i/36)`, `i < 18`. The 36 angles are `row*inv` then `col*inv`, repeated to 72.
  `(a,b) -> (a cos - b sin, b cos + a sin)` with `a` and `b` the two halves. In FP32, with the result cast to BF16. `row` and `col` count patches.
- Two activations: the blocks use the tanh approximation of GELU, the merger the exact one (`nn.GELU()`).

## The text model

- **Rows:** `masked_scatter` puts the tower's rows in place of the embeddings of `<|image_pad|>` (248056), in reading order. They are not scaled or
  normalized.
- **Tokens:** the encoder writes `<|vision_start|><|image_pad|><|vision_end|>` and the processor repeats the pad once per token
  (`Tokenizer::expand_media`). Reading order is that of the **reordered** messages: the encoder sorts tool results by their calls, so images have to be
  collected in that order.
- **N-gram hash:** nothing special. `ple_input_ids` are the expanded token ids, so every pad is id 248056 like any token, and the third
  pad and all after it read the same 16 rows. A pad is not EOS (248044), so it does not end a segment.
- **Positions are three-dimensional** (`get_rope_index`). A text token has the same `(p, p, p)`. An image that starts at position `s` gives the
  token at merged row `r` and column `c` the position `(s, s+r, s+c)`, and the token after the image has `s + max(gh, gw)/2`. So after an image the
  rotary position is behind the token count, by `tokens - max(gh, gw)/2` per image.
- **Rotation:** of the 32 angles, index `i` uses the time position if `i % 3 == 0`, the row if `i % 3 == 1` and the column if `i % 3 == 2` (derived from
  `mrope_section [11,11,10]` with interleaving). For text all three are equal, which is why text alone never shows it.

What this changes, block by block (derived):

| Part | Effect of images |
|---|---|
| QSA cells, groups of the indexer, its selection and its tail | None. They count tokens, not positions |
| QSA rotations of q, k and the indexer's q | From the token's three positions |
| The rotation of a compressed key | From the three positions of the group's first token, which can be an image's while the group ends in text |
| GDN, experts, hyper-connections, the head | None. They have no positions |
| N-gram block | None beyond the ids above |
| MTP and DFlash 2 | MTP rotates by position, so it needs the same ones. DFlash 2 probably does too (**inferred**, not checked) |

A window after an image therefore needs the positions of the 3 tokens before it as well as its own.

## Two different images look the same to the tokens

The ids of two images with equal grids are identical. Whatever compares prompts by their tokens has to compare the images too.
