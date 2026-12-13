# Third-party material in the image path

## Transformers and the Qwen4 checkpoint (Apache-2.0, `Qwen4-Apache-2.0.txt`)

`crates/gravel-model/src/vision/` follows the arithmetic of Hugging Face Transformers, commit
`7278b7e1d0c0736a29b031aac2cfd7c72b92b025`, Copyright The Qwen team, Alibaba Group and the HuggingFace Inc. team, rewritten in Rust
over Gravel's own types:

| Source | Destination |
|---|---|
| `smart_resize` and `patchify` in `image_processing_qwen2_vl.py` | `Grid` in `mod.rs` |
| `vision_utils.py`, `get_rope_index` in `modeling_qwen4_moe.py` | `positions.rs` |
| `Qwen4MoeVisionModel` in `modeling_qwen4_moe.py` | `tower.rs` |

The files under `tests/golden/vision/` are outputs of that code, made by `tools/golden/vision.py`.

## PyTorch and Pillow

`crates/gravel-core/src/vision/resize.rs` computes the same fixed-point resampling as PyTorch's port of Pillow's, and `over_white` in
`decode.rs` the same blend as Pillow's `alpha_composite`, so that the results are equal. Both are written from the arithmetic, with
their own structure. No source was copied.
