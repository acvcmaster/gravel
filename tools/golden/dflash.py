"""Golden values for the CPU reference of DFlash 2, from SpecForge's own model on the real checkpoint.

SpecForge (Apache-2.0) trains these drafters, and its eager attention and convolution are plain torch that runs on
CPU. Nothing of it is copied here: give the script a checkout of commit 5178ebce1699f5e9c5cb821f485c6a5bd127edd4.

    tools/golden/.venv/bin/python -I tools/golden/dflash.py SPECFORGE CHECKPOINT OUTPUT.safetensors

The inputs are made up, because real ones need the target model: they have a seed and the scale of real hidden rows.
The model runs in fp32 and in BF16. The fp32 run checks the maths without anybody's rounding, and the BF16 run says
how much rounding alone moves the values.
"""

import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

HIDDEN = 2048
VOCAB = 248320
TARGET_LAYERS = [19, 23, 27, 31, 35]
BLOCK = 8
TOP = 16
# Context positions, and the position of the first: one case starts a sequence and one is longer than the window.
CASES = {"short": (12, 0), "long": (2060, 1000)}


def settings():
    """SpecForge's description of the checkpoint, from its config.json."""
    return {
        "schema_version": 1,
        "model_type": "specforge_draft",
        "architectures": ["DFlash2DraftModel"],
        "extensions": [],
        "hidden_size": HIDDEN,
        "vocab_size": VOCAB,
        "draft_vocab_size": VOCAB,
        "max_position_embeddings": 1048576,
        "initializer_range": 0.02,
        "tie_word_embeddings": False,
        "attention_configs": {
            "sliding": {
                "type": "gqa",
                "rope_parameters": None,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "qk_norm": True,
                "attention_bias": False,
                "output_gate": False,
                "is_causal": True,
                "sliding_window": 2048,
                "attention_dropout": 0.0,
                "qk_norm_position": "before_rope",
                "qk_norm_scope": "head",
                "qk_norm_config": None,
            }
        },
        "mlp_configs": {"dense": {"type": "dense", "intermediate_size": 6144, "hidden_act": "silu"}},
        "conv_configs": {"conv": {"type": "grouped_causal", "kernel_size": 2, "group_size": 16}},
        "layer_configs": {
            "layer": {"attention": "sliding", "mlp": "dense", "sublayer_conv": "conv", "mlp_output_clip": None}
        },
        "layer_types": ["layer"] * 5,
        "num_hidden_layers": 5,
        "norm_config": {"type": "rms", "eps": 1e-6, "weight_offset": 0, "has_weight": True},
        "residual_config": {"type": "standard"},
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 1.0,
            "interleaved": False,
        },
        "spec_config": {
            "block": {"block_size": BLOCK},
            "target_features": {
                "hidden_size": HIDDEN,
                "mask_token_id": 248077,
                "target_layer_ids": TARGET_LAYERS,
                "hidden_source": None,
            },
            "mtp": None,
            "selector_rank": 256,
            "selector_top_k": TOP,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
        },
        "target_bindings": ["embed_tokens", "lm_head"],
        "target_logit_transform": {"type": "none"},
    }


def build(tensors, dtype):
    """The model with the checkpoint's weights. The target's embedding and head stay without memory."""
    from specforge.config.draft.codec import decode_config
    from specforge.modeling import build_draft_model

    model = build_draft_model(decode_config(settings()), device="meta", dtype=dtype)
    wanted = {name for name, _ in model.named_parameters() if not name.startswith(("embed_tokens", "lm_head"))}
    state, unused = {}, set(tensors)
    for name in wanted:
        # SpecForge nests the layers in `backbone` and the projection in `fusion`.
        source = name.removeprefix("backbone.").removeprefix("fusion.")
        source = {"final_norm.weight": "norm.weight"}.get(source, source)
        state[name] = tensors[source].to(dtype)
        unused.discard(source)
    assert not unused, f"unused tensors: {sorted(unused)}"
    missing = model.load_state_dict(state, strict=False, assign=True).missing_keys
    assert all(name.startswith(("embed_tokens", "lm_head")) for name in missing), missing
    return model.eval()


def run(model, case, dtype):
    """One block after a context, and the selector's scores."""
    from specforge.modeling.draft.layers.attention.masks import AttentionLayout
    from specforge.modeling.draft.layers.inputs import LayerInputs
    from specforge.modeling.draft.models.context import prepare_context_inputs

    features, embeddings, start = case["features"], case["embeddings"], int(case["start"])
    context = features.shape[0]
    keys = torch.arange(start, start + context + BLOCK)[None]
    visible = torch.ones(1, 1, BLOCK, context + BLOCK, dtype=torch.bool)
    layout = AttentionLayout(query_positions=keys[:, context:], key_positions=keys, visibility=visible)
    inputs = [LayerInputs(attention_layout=layout, position_ids=keys) for _ in range(5)]
    layers = []
    hooks = [
        layer.register_forward_hook(lambda _m, _i, out: layers.append(getattr(out, "hidden", out)[0].float()))
        for layer in model.backbone.layers
    ]
    with torch.no_grad():
        prepared = prepare_context_inputs(model.fusion, features[None].to(dtype), inputs, num_layers=5)
        hidden = model.backbone(embeddings[None].to(dtype), prepared)
        scores = model.candidate_selector.build_lattice(
            candidate_ids=case["candidates"][None].long(),
            unary_logits=case["unary"][None],
            hidden_states=hidden[:, 1:],
            anchor_token_ids=case["anchor"].long(),
        )
    for hook in hooks:
        hook.remove()
    return {
        "context": prepared[0].target_context[0, -1].float().clone(),
        "layers": torch.stack(layers),
        "hidden": hidden[0].float().clone(),
        "scores": scores[0].float().clone(),
    }


def main():
    """Writes the inputs and both runs of every case."""
    source, checkpoint, output = map(Path, sys.argv[1:4])
    sys.path.insert(0, str(source))
    tensors = load_file(checkpoint / "model.safetensors")
    generator = torch.Generator().manual_seed(6)
    models = {"f32": build(tensors, torch.float32), "bf16": build(tensors, torch.bfloat16)}
    out = {}
    for name, (context, start) in CASES.items():
        normal = lambda *shape: torch.randn(*shape, generator=generator)
        # A long context repeats 12 rows with different signs, so that the file stays small.
        rows = (normal(12, len(TARGET_LAYERS) * HIDDEN) * 1.5).to(torch.bfloat16)
        signs = 1 - 2 * (torch.arange(context) // 12 % 2)
        case = {
            "rows": rows,
            "features": rows[torch.arange(context) % 12] * signs[:, None],
            "embeddings": (normal(BLOCK, HIDDEN) * 0.05).to(torch.bfloat16),
            "candidates": torch.randint(VOCAB, (BLOCK - 1, TOP), generator=generator).to(torch.int32),
            "unary": normal(BLOCK - 1, TOP) * 4 + 15,
            "anchor": torch.tensor([1234], dtype=torch.int32),
            "start": torch.tensor([start], dtype=torch.int32),
        }
        for dtype, model in models.items():
            result = run(model, case, next(model.fusion.parameters()).dtype)
            out |= {f"{name}.{dtype}.{key}": value.contiguous() for key, value in result.items()}
        del case["features"]
        case["context"] = torch.tensor([context], dtype=torch.int32)
        out |= {f"{name}.{key}": value.contiguous() for key, value in case.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, output)
    for name in CASES:
        for key in ("context", "layers", "hidden", "scores"):
            exact, rounded = out[f"{name}.f32.{key}"], out[f"{name}.bf16.{key}"]
            print(name, key, "BF16 differs from fp32 by", f"{float((exact - rounded).norm() / exact.norm()):.2e}")


if __name__ == "__main__":
    main()
