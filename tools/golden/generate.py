#!/usr/bin/env python3
"""Generates the tiny random-weight Qwen4 MoE goldens in tests/golden/ (see README.md).

Each fixture directory holds the tiny model (`config.json`, `model.safetensors`) and, in
`expected/model.safetensors`, what Hugging Face transformers computes for its token sequence when
the tokens are fed one at a time through a `DynamicCache`.
"""

import argparse
import json
import math
import pathlib
import tempfile

import torch
from safetensors.torch import save_file
from transformers import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

TRANSFORMERS_COMMIT = "7278b7e1d0c0736a29b031aac2cfd7c72b92b025"
VOCAB = 128
EOS = 101
REPO = pathlib.Path(__file__).resolve().parents[2]


def tiny_config(dtype: str) -> Qwen4MoeTextConfig:
    """The tiny config: 8 layers (6 GDN, QSA at 3 and 7), PLE at index 1, a budget of 2 groups."""
    return Qwen4MoeTextConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hc_count=4,
        hc_lowrank=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        num_experts=6,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        ple_layer_ids=[2],
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=16,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=8,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        hidden_act="silu",
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
        },
        eos_token_id=EOS,
        bos_token_id=EOS,
        pad_token_id=None,
        tie_word_embeddings=False,
        rms_norm_eps=1e-6,
        attention_bias=False,
        attention_dropout=0.0,
        max_position_embeddings=4096,
        dtype=dtype,
    )


def randomize(model: Qwen4MoeForCausalLM) -> None:
    """Replaces the default init, which leaves too much inert for a useful test.

    The default init zeroes the PLE convolution and all RMS norm weights, uses a tiny std and a
    fast GDN decay. Here every parameter is non-trivial and unit-variance-preserving, so each
    branch of the forward pass has a visible effect on the logits.
    """
    for name, param in model.named_parameters():
        if name.endswith("A_log"):
            param.data = torch.empty_like(param).uniform_(0.01, 1.0).log()
        elif name.endswith("dt_bias"):
            param.data = torch.empty_like(param).uniform_(-1.0, 1.0)
        elif name.endswith("linear_attn.norm.weight"):
            param.data = torch.empty_like(param).normal_(1.0, 0.2)
        elif "norm" in name and param.ndim == 1:
            param.data = torch.empty_like(param).normal_(0.0, 0.2)
        elif name.endswith("conv1d.weight"):
            param.data = torch.empty_like(param).normal_(0.0, 0.5)
        elif name.endswith("ngram_embedding.weight") or name.endswith("embed_tokens.weight"):
            param.data = torch.empty_like(param).normal_(0.0, 1.0)
        else:
            param.data = torch.empty_like(param).normal_(0.0, 1.0 / math.sqrt(param.shape[-1]))


def checkpoint_name(name: str) -> str:
    """Maps a `Qwen4MoeForCausalLM` key to the real checkpoint's key."""
    if name.startswith("model."):
        return "model.language_model." + name[len("model."):]
    return name


def token_sequence(seed: int, length: int, eos_at: list[int]) -> list[int]:
    """Random non-EOS tokens with EOS at the given positions."""
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, VOCAB - 1, (length,), generator=generator)
    tokens = torch.where(tokens >= EOS, tokens + 1, tokens).tolist()
    for position in eos_at:
        tokens[position] = EOS
    return tokens


def run_stepwise(model, tokens):
    """Feeds one token at a time, recording logits, layer outputs and indexer selections."""
    layer_outputs, selections = [], []
    hooks = [
        layer.register_forward_hook(lambda _m, _i, out: layer_outputs.append(out[0, 0].float().clone()))
        for layer in model.model.layers
    ]
    hooks += [
        layer.self_attn.indexer.register_forward_hook(
            lambda _m, _i, out: selections.append(out[0, 0].clone())
        )
        for layer in model.model.layers
        if layer.layer_type == "indexed_attention"
    ]
    cache = DynamicCache(config=model.config)
    logits = []
    with torch.no_grad():
        for token in tokens:
            out = model(input_ids=torch.tensor([[token]]), cache=cache, use_cache=True)
            cache = out.cache
            logits.append(out.logits[0, 0].float().clone())
    for hook in hooks:
        hook.remove()
    count = len(tokens)
    layers = len(model.model.layers)
    qsa = sum(layer.layer_type == "indexed_attention" for layer in model.model.layers)
    return (
        torch.stack(logits),
        torch.stack(layer_outputs).reshape(count, layers, -1),
        torch.stack(selections).reshape(count, qsa, -1),
    )


def run_whole(model, tokens):
    """Feeds all tokens in one forward: the chunked GDN form, as a cross-check only."""
    with torch.no_grad():
        return model(input_ids=torch.tensor([tokens]), use_cache=False).logits[0].float()


def selection_ties(model, tokens) -> tuple[int, int, int, int]:
    """Counts top-k decisions whose outcome is implementation-defined, plus context for the report.

    `torch.topk` does not define which of several equal values it keeps. Indexer scores are exactly
    0 whenever every head's inner product is negative, and router logits are rounded to BF16, so
    both kinds of tie do occur. A fixture where a tie straddles the cut would pin down a libstdc++
    `nth_element` detail, so `generate` refuses it.

    Returns the past-budget indexer decisions, those holding a zero score, indexer ties across the
    budget and router ties across the top-k.
    """
    decisions = []
    router_ties = []

    def router_hook(module, _inputs, output):
        probabilities = torch.softmax(output[0].float(), dim=-1)[0]
        top = probabilities.sort(descending=True).values
        router_ties.append(bool(top[module.top_k - 1] == top[module.top_k]))

    hooks = [layer.mlp.gate.register_forward_hook(router_hook) for layer in model.model.layers]
    original = hf.select_topk_indices

    def spy(scores, budget, deterministic=False):
        finite = scores[0, -1]
        finite = finite[finite != float("-inf")]
        if finite.numel() > budget:
            top = finite.sort(descending=True).values
            decisions.append((bool((top == 0).any()), bool(top[budget - 1] == top[budget])))
        return original(scores, budget, deterministic)

    hf.select_topk_indices = spy
    try:
        run_stepwise(model, tokens)
    finally:
        hf.select_topk_indices = original
        for hook in hooks:
            hook.remove()
    return (
        len(decisions),
        sum(d[0] for d in decisions),
        sum(d[1] for d in decisions),
        sum(router_ties),
    )


def generate(name: str, dtype: str, seed: int, tokens: list[int], out_root: pathlib.Path) -> dict:
    """Builds, runs and saves one fixture."""
    torch.manual_seed(seed)
    config = tiny_config(dtype)
    built = Qwen4MoeForCausalLM(config).eval()
    randomize(built)
    built = built.to(getattr(torch, dtype))

    # Load back as `from_pretrained` does for the real model. This matters: `.to(bfloat16)` also
    # rounds the `inv_freq` buffer, whereas after `from_pretrained` it stays fp32.
    with tempfile.TemporaryDirectory() as native:
        built.save_pretrained(native)
        model = Qwen4MoeForCausalLM.from_pretrained(
            native, dtype=dtype, attn_implementation="eager"
        ).eval()
        sdpa_model = Qwen4MoeForCausalLM.from_pretrained(
            native, dtype=dtype, attn_implementation="sdpa"
        ).eval()

    directory = out_root / name
    (directory / "expected").mkdir(parents=True, exist_ok=True)
    state = {
        checkpoint_name(key): value.clone().contiguous()
        for key, value in model.state_dict().items()
    }
    save_file(state, directory / "model.safetensors", metadata={"format": "pt"})
    config.to_json_file(directory / "config.json")

    logits, layer_outputs, selections = run_stepwise(model, tokens)
    whole = run_whole(model, tokens)
    save_file(
        {
            "tokens": torch.tensor(tokens, dtype=torch.int64),
            "logits": logits,
            "layer_outputs": layer_outputs,
            "selections_i64": selections.to(torch.int64),
        },
        directory / "expected" / "model.safetensors",
        metadata={"transformers_commit": TRANSFORMERS_COMMIT},  # One key: its order is random.
    )

    decisions, with_zero, tied, router_tied = selection_ties(model, tokens)
    if tied or router_tied:
        raise SystemExit(
            f"{name}: {tied} indexer and {router_tied} router top-k ties; choose another seed"
        )
    sdpa_logits, _, _ = run_stepwise(sdpa_model, tokens)
    relative = lambda a, b: ((a - b).abs().max() / logits.abs().max()).item()
    return {
        "fixture": name,
        "dtype": dtype,
        "tokens": len(tokens),
        "logit_abs_max": logits.abs().max().item(),
        "logit_top1": logits.argmax(-1).tolist(),
        "budget_decisions_past_limit": decisions,
        "budget_decisions_with_zero_score": with_zero,
        "whole_vs_stepwise_max_abs": (whole - logits).abs().max().item(),
        "whole_vs_stepwise_rel": relative(whole, logits),
        "sdpa_vs_eager_max_abs": (sdpa_logits - logits).abs().max().item(),
        "sdpa_vs_eager_rel": relative(sdpa_logits, logits),
        "weights_bytes": (directory / "model.safetensors").stat().st_size,
        "expected_bytes": (directory / "expected" / "model.safetensors").stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, default=REPO / "tests" / "golden")
    args = parser.parse_args()
    torch.set_num_threads(1)
    # 44 tokens: 11 complete groups against a budget of 2. EOS appears mid-sequence, twice in a
    # row, on a group boundary, and (second fixture) as the very first token.
    length = 44
    plans = [
        ("tiny-bf16", "bfloat16", 20261214, token_sequence(1, length, [5, 6, 19, 32])),
        ("tiny-f32", "float32", 20261211, token_sequence(2, length, [0, 9, 23, 24, 40])),
    ]
    report = [generate(name, dtype, seed, tokens, args.out) for name, dtype, seed, tokens in plans]
    for entry in report:
        entry["logit_top1"] = entry["logit_top1"][:8]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
