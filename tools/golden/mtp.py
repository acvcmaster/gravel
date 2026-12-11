"""Golden values for the CPU reference of the MTP layer, from Transformers' `MtpLayerHC` on the real checkpoint.

    tools/golden/.venv/bin/python -I tools/golden/mtp.py CHECKPOINT OUTPUT.safetensors

It needs about 5 GB of RAM: the layer has 256 experts of its own, and they are widened to fp32. The inputs are made up,
with a seed and the scale of real streams. Transformers rotates by the position of the token, which is one more than that
of the streams. The golden values use the position of the streams, and the script prints how much that changes.
"""

import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig
from transformers.cache_utils import MtpCache
from transformers.masking_utils import LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING
from transformers.modeling_layers import MtpLayerHC
from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4

ROWS = 13
RENAMED = {
    "mtp.fc_embedding.": "e_proj.",
    "mtp.fc_hidden.": "h_proj.",
    "mtp.pre_fc_norm_embedding.": "enorm.",
    "mtp.pre_fc_norm_hidden.": "hnorm.",
    "mtp.hyper_connection_mixer.": "hyper_connection_mixer.",
    "mtp.layers.0.": "mtp_block.",
}


def weights(checkpoint, dtype):
    """The layer's tensors under Transformers' names."""
    state = {}
    for path in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(path, framework="pt") as file:
            for name in file.keys():
                for old, new in RENAMED.items():
                    if name.startswith(old):
                        state[new + name.removeprefix(old)] = file.get_tensor(name).to(dtype)
    return state


def build(checkpoint, dtype):
    """The layer, its rotary embedding and its configuration."""
    config = AutoConfig.from_pretrained(checkpoint).get_mtp_config()
    config._attn_implementation = "eager"
    with torch.device("meta"):
        layer = MtpLayerHC(
            config,
            qwen4.Qwen4MoeTextDecoderLayer,
            qwen4.Qwen4MoeTextRMSNorm,
            qwen4.Qwen4MoeTextGatedResidual,
            layer_idx=0,
        )
    layer.load_state_dict(weights(checkpoint, dtype), strict=True, assign=True)
    return layer.eval(), qwen4.Qwen4MoeTextRotaryEmbedding(config=config), config


def run(parts, case, offset):
    """Feeds the rows one by one."""
    layer, rotary, config = parts
    cache = MtpCache(config=config)
    streams = []
    hook = layer.mtp_block.register_forward_hook(
        lambda _m, _i, out: streams.append((out[0] if isinstance(out, tuple) else out).reshape(-1).float().clone())
    )
    hidden = []
    dtype = layer.e_proj.weight.dtype
    with torch.no_grad():
        for row in range(ROWS):
            embedding = case["embeddings"][row][None, None].to(dtype)
            before = case["streams"][row][None, None].to(dtype)
            positions = torch.tensor([[row + offset]])
            hidden.append(
                layer(
                    embedding,
                    before,
                    position_embeddings=rotary(embedding, position_ids=positions),
                    attention_mask=LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING[config.layer_types[0]](
                        config=config,
                        inputs_embeds=embedding,
                        attention_mask=None,
                        cache=cache,
                        position_ids=positions,
                        layer_idx=0,
                    ),
                    position_ids=positions,
                    cache=cache,
                )
                .reshape(-1)
                .float()
                .clone()
            )
    hook.remove()
    return {"streams": torch.stack(streams), "hidden": torch.stack(hidden)}


def main():
    """Writes the inputs and the runs."""
    checkpoint, output = map(Path, sys.argv[1:3])
    generator = torch.Generator().manual_seed(6)
    case = {
        "streams": (torch.randn(ROWS, 8192, generator=generator) * 1.5).to(torch.bfloat16),
        "embeddings": (torch.randn(ROWS, 2048, generator=generator) * 0.05).to(torch.bfloat16),
    }
    out = {f"in.{key}": value for key, value in case.items()}
    for dtype, name in [(torch.bfloat16, "bf16"), (torch.float32, "f32")]:
        parts = build(checkpoint, dtype)
        result = run(parts, case, 0)
        out |= {f"{name}.{key}": value for key, value in result.items()}
        if name == "f32":
            moved = run(parts, case, 1)["hidden"]
            print("rotating by one more moves fp32 by", float((moved - result["hidden"]).norm() / moved.norm()))
        del parts
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, output)
    for key in ("streams", "hidden"):
        exact, rounded = out[f"f32.{key}"], out[f"bf16.{key}"]
        print(key, "BF16 differs from fp32 by", float((exact - rounded).norm() / exact.norm()))


if __name__ == "__main__":
    main()
