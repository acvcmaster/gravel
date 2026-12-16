"""mlx-lm's own forward pass of the MLX checkpoint on the first 128 tokens of prose and code of the KLD baseline, compared
with the BF16 reference's stored logits, and optionally with Gravel's MLX engine (raw float32 logits written by
`mlx_logits --reference DIR --dump DIR`). A cross-check of Gravel's MLX engine, not part of it (docs/spec/macos.md).

    python tools/macos/mlx_lm_reference.py CHECKPOINT REFERENCE_DIR [GRAVEL_DUMP_DIR]

Needs mlx 0.32.5 and mlx-lm at 9e1accb (PR 2141), which runs `Qwen4-35B-A3B`.
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

VOCAB = 248320


def log_softmax(x):
    x = x.astype(np.float64)
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def kl(p, q):
    lp, lq = log_softmax(p), log_softmax(q)
    return float((np.exp(lp) * (lp - lq)).sum())


def main():
    checkpoint, reference = Path(sys.argv[1]), Path(sys.argv[2])
    dump = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    golden = Path(__file__).resolve().parents[2] / "tests/golden/kld-baseline/tokens.json"
    tokens = json.loads(golden.read_text())
    model, _ = load(str(checkpoint))
    for text in ["prose", "code"]:
        ids = tokens[text][:128]
        expected = np.frombuffer((reference / f"base-{text}-128.bf16").read_bytes(), dtype=np.uint16)
        expected = (expected.astype(np.uint32) << 16).view(np.float32).reshape(-1, VOCAB)
        cache = make_prompt_cache(model)
        mine = None
        if dump is not None:
            mine = np.fromfile(dump / f"mlx-{text}-128.f32", dtype=np.float32).reshape(-1, VOCAB)
        agree, total, agree_mine, total_mine = 0, 0.0, 0, 0.0
        for position, token in enumerate(ids):
            logits = model(mx.array([[token]]), cache=cache)[0, -1].astype(mx.float32)
            logits = np.array(logits)
            agree += int(logits.argmax() == expected[position].argmax())
            total += kl(expected[position], logits)
            if mine is not None:
                agree_mine += int(logits.argmax() == mine[position].argmax())
                total_mine += kl(logits, mine[position])
        n = len(ids)
        print(f"{text}: mlx-lm vs reference top-1 {agree}/{n} ({100 * agree / n:.1f}%), mean KL {total / n:.4f}")
        if mine is not None:
            print(f"{text}: mlx-lm vs Gravel MLX top-1 {agree_mine}/{n}, mean KL(mlx-lm || Gravel) {total_mine / n:.5f}")


if __name__ == "__main__":
    main()
