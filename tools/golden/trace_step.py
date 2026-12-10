#!/usr/bin/env python3
"""Dumps one layer's intermediate tensors at one step of a fixture, as exact f32 bit patterns.

Usage: trace_step.py FIXTURE_DIR STEP LAYER OUT.json

Runs the real Hugging Face modules. The block's internals are then recomputed from the captured
inputs with the same torch calls, and each recomputation is checked bit for bit against what the
module returned, so that the dump cannot silently describe a different computation.
"""

import json
import pathlib
import sys
import tempfile

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

ACT = F.silu


def bits(tensor: torch.Tensor) -> list[int]:
    """The tensor's values as f32 bit patterns; BF16 and f32 both convert to f32 exactly."""
    values = tensor.detach().to(torch.float32).flatten().numpy()
    return [int(word) for word in values.view("u4")]


def load_model(fixture: pathlib.Path):
    """Loads a fixture through `from_pretrained`, undoing the key rename."""
    with tempfile.TemporaryDirectory() as native:
        state = load_file(fixture / "model.safetensors")
        state = {key.replace("model.language_model.", "model."): value for key, value in state.items()}
        save_file(state, f"{native}/model.safetensors", metadata={"format": "pt"})
        (pathlib.Path(native) / "config.json").write_text((fixture / "config.json").read_text())
        config = json.loads((fixture / "config.json").read_text())
        return Qwen4MoeForCausalLM.from_pretrained(
            native, dtype=config["dtype"], attn_implementation="eager"
        ).eval()


def trace_residual(name, module, hyper_input, dump):
    """Recomputes `GatedResidual` op by op."""
    streams = module.hc_count
    normed = module.hc_norm(hyper_input)
    dump[f"{name}.norm"] = bits(normed)
    down = module.input_mix_weight_down(normed)
    dump[f"{name}.down"] = bits(down)
    down_scaled = down / streams
    dump[f"{name}.down_scaled"] = bits(down_scaled)
    active = F.silu(down_scaled)
    dump[f"{name}.silu"] = bits(active)
    up = module.input_mix_weight_up(active)
    dump[f"{name}.up"] = bits(up)
    gate = torch.sigmoid(up)
    dump[f"{name}.gate"] = bits(gate)
    shaped = gate.unflatten(-1, (streams, module.hidden_size))
    product = shaped * normed.unflatten(-1, (streams, module.hidden_size))
    dump[f"{name}.gated"] = bits(product)
    mixed = product.mean(dim=-2)
    dump[f"{name}.mixed"] = bits(mixed)
    if module.block_inject_weight is None:
        return mixed, None

    raw = module.block_inject_weight(normed)
    dump[f"{name}.inject_raw"] = bits(raw)
    scaled = raw / streams
    dump[f"{name}.inject_scaled"] = bits(scaled)
    squashed = torch.sigmoid(scaled)
    dump[f"{name}.inject_sigmoid"] = bits(squashed)
    weights = 2 * squashed
    dump[f"{name}.inject"] = bits(weights)
    return mixed, weights


def trace_moe(name, block, input_states, dump):
    """Recomputes the MoE block op by op, in the module's own order."""
    flat = input_states.view(-1, input_states.shape[-1])
    shared = block.shared_expert
    gate = shared.gate_proj(flat)
    dump[f"{name}.shared.gate"] = bits(gate)
    active = shared.act_fn(gate)
    dump[f"{name}.shared.silu"] = bits(active)
    up = shared.up_proj(flat)
    dump[f"{name}.shared.up"] = bits(up)
    product = active * up
    dump[f"{name}.shared.product"] = bits(product)
    shared_out = shared.down_proj(product)
    dump[f"{name}.shared.down"] = bits(shared_out)

    logits = F.linear(flat, block.gate.weight)
    dump[f"{name}.router.logits"] = bits(logits)
    probabilities = torch.softmax(logits, dtype=torch.float, dim=-1)
    dump[f"{name}.router.probabilities"] = bits(probabilities)
    top, selected = torch.topk(probabilities, block.gate.top_k, dim=-1)
    normalized = top / top.sum(dim=-1, keepdim=True)
    weights = normalized.to(logits.dtype)
    order = selected[0].sort().indices
    dump[f"{name}.router.selected"] = selected[0][order].tolist()
    dump[f"{name}.router.weights"] = bits(weights[0][order])

    total = torch.zeros_like(flat)
    experts = block.experts
    for position in order.tolist():
        expert = selected[0, position].item()
        routed_gate, routed_up = F.linear(flat, experts.gate_up_proj[expert]).chunk(2, dim=-1)
        dump[f"{name}.expert{expert}.gate"] = bits(routed_gate)
        dump[f"{name}.expert{expert}.up"] = bits(routed_up)
        active = experts.act_fn(routed_gate)
        dump[f"{name}.expert{expert}.silu"] = bits(active)
        product = active * routed_up
        dump[f"{name}.expert{expert}.product"] = bits(product)
        output = F.linear(product, experts.down_proj[expert])
        dump[f"{name}.expert{expert}.down"] = bits(output)
        scaled = output * weights[0, position]
        dump[f"{name}.expert{expert}.scaled"] = bits(scaled)
        total = total + scaled
        dump[f"{name}.expert{expert}.total"] = bits(total)

    switch_raw = block.shared_expert_gate(flat)
    dump[f"{name}.shared.switch_raw"] = bits(switch_raw)
    switch = torch.sigmoid(switch_raw)
    dump[f"{name}.shared.switch"] = bits(switch)
    shared_scaled = switch * shared_out
    dump[f"{name}.shared.scaled"] = bits(shared_scaled)
    output = total + shared_scaled
    dump[f"{name}.output"] = bits(output)
    return output


def main() -> None:
    fixture, step, layer_index, out = (
        pathlib.Path(sys.argv[1]),
        int(sys.argv[2]),
        int(sys.argv[3]),
        sys.argv[4],
    )
    torch.set_num_threads(1)
    model = load_model(fixture)
    tokens = load_file(fixture / "expected" / "model.safetensors")["tokens"].tolist()
    layer = model.model.layers[layer_index]
    captured = {}

    def capture(name):
        def hook(_module, inputs, output):
            captured[name] = (inputs, output)

        return hook

    handles = [
        layer.attn_hyper_connection.register_forward_hook(capture("attn_hc")),
        layer.mlp_hyper_connection.register_forward_hook(capture("mlp_hc")),
        layer.mlp.register_forward_hook(capture("mlp")),
        layer.register_forward_hook(capture("layer")),
        model.model.hyper_connection_mixer.register_forward_hook(capture("mixer")),
        model.lm_head.register_forward_hook(capture("head")),
    ]
    attention = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
    handles.append(attention.register_forward_hook(capture("attention")))
    states = {}
    if layer.layer_type == "linear_attention":
        # The rule's own arguments and result, and the state before and after it.
        original_rule = hf.torch_recurrent_gated_delta_rule

        def spy_rule(query, key, value, g, beta, initial_state=None, **kwargs):
            if initial_state is not None and initial_state.shape[-2:] == (key.shape[-1], value.shape[-1]):
                result = original_rule(
                    query, key, value, g=g, beta=beta, initial_state=initial_state, **kwargs
                )
                states["last"] = dict(
                    query=query,
                    key=key,
                    value=value,
                    g=g,
                    beta=beta,
                    before=initial_state.clone(),
                    after=result[1].clone(),
                    output=result[0],
                )
                states.setdefault("by_layer", []).append(states["last"])
                return result

            return original_rule(query, key, value, g=g, beta=beta, initial_state=initial_state, **kwargs)

        hf.torch_recurrent_gated_delta_rule = spy_rule

    cache = DynamicCache(config=model.config)
    with torch.no_grad():
        for token in tokens[:step + 1]:
            captured.clear()
            states.pop("by_layer", None)
            cache = model(input_ids=torch.tensor([[token]]), cache=cache, use_cache=True).cache

        dump = {}
        hc_input = captured["attn_hc"][0][0]
        dump["attn_hc.input"] = bits(hc_input)
        mixed, injection = trace_residual("attn_hc", layer.attn_hyper_connection, hc_input, dump)
        assert bits(mixed) == bits(captured["attn_hc"][1][0]), "attn_hc recomputation differs"
        assert bits(injection) == bits(captured["attn_hc"][1][2]), "attn_hc recomputation differs"

        if layer.layer_type == "linear_attention":
            gdn_index = sum(
                each.layer_type == "linear_attention" for each in model.model.layers[:layer_index]
            )
            rule = states["by_layer"][gdn_index]
            for key, value in rule.items():
                dump[f"gdn.{key}"] = bits(value)

        attention_output = captured["attention"][1]
        attention_output = attention_output[0] if isinstance(attention_output, tuple) else attention_output
        dump["attention.output"] = bits(attention_output)
        scaled = attention_output.unsqueeze(-2) * injection.unsqueeze(-1)
        dump["attn.injected"] = bits(scaled)
        after = hc_input + scaled.flatten(-2)
        dump["attn.residual"] = bits(after)

        mlp_input = captured["mlp_hc"][0][0]
        assert bits(after) == bits(mlp_input), "attention residual recomputation differs"
        mixed, injection = trace_residual("mlp_hc", layer.mlp_hyper_connection, mlp_input, dump)
        assert bits(mixed) == bits(captured["mlp_hc"][1][0]), "mlp_hc recomputation differs"

        output = trace_moe("moe", layer.mlp, mixed, dump)
        assert bits(output) == bits(captured["mlp"][1]), "MoE recomputation differs"

        scaled = output.unsqueeze(-2) * injection.unsqueeze(-1)
        dump["moe.injected"] = bits(scaled)
        final = mlp_input + scaled.flatten(-2)
        dump["moe.residual"] = bits(final)
        assert bits(final) == bits(captured["layer"][1]), "layer recomputation differs"

        mixer_input = captured["mixer"][0][0]
        mixed, _ = trace_residual("mixer", model.model.hyper_connection_mixer, mixer_input, dump)
        assert bits(mixed) == bits(captured["mixer"][1]), "mixer recomputation differs"
        dump["head"] = bits(captured["head"][1])

    pathlib.Path(out).write_text(json.dumps(dump))
    print(f"{len(dump)} tensors written, all recomputations equal the modules' outputs")


if __name__ == "__main__":
    main()
