#!/usr/bin/env python3
"""Shows why a router weight can differ from the reference, from six logits alone.

The logits are step 9, layer 7 of `tests/golden/tiny-bf16`. Experts 1 and 3 win, with a logit gap
`d` of 3 BF16 ulps of the logits, so the exact weight of expert 3 is `1/2 - d/4 + d^3/48 + ...`.
`1/2 - d/4` is exactly a BF16 midpoint, and `d^3/48` is about one fp32 ulp, so the rounding depends
on the last bit of fp32. Python's f64 has ample precision to tell which side of the midpoint the
exact weight is on.
"""

import itertools
import math
import struct

import torch

BITS = [0xBEC70000, 0x3EE80000, 0xBE090000, 0x3EE20000, 0xBEF60000, 0xBE470000]
LOGITS = [struct.unpack("<f", struct.pack("<I", word))[0] for word in BITS]
MIDPOINT = 0.4970703125


def word(value: float) -> str:
    """A value's fp32 bit pattern."""
    return f"0x{struct.unpack('<I', struct.pack('<f', value))[0]:08x}"


def main() -> None:
    torch.set_num_threads(1)
    logits = torch.tensor(LOGITS).to(torch.bfloat16)
    probabilities = torch.softmax(logits, dim=-1, dtype=torch.float)
    top, _ = torch.topk(probabilities, 2)
    normalized = top / top.sum()
    print("torch p[3]:", word(probabilities[3].item()), " normalized:", word(normalized[1].item()))
    print("torch weight:", word(normalized[1].to(torch.bfloat16).float().item()))

    other = torch.tensor([0x3E838EB3, 0x3E820654], dtype=torch.uint32)
    other = torch.tensor([struct.unpack("<f", struct.pack("<I", v))[0] for v in other.tolist()])
    other_normalized = other[1] / other.sum()
    print(
        "with p[3] one ulp lower:",
        word(other_normalized.item()),
        "->",
        word(other_normalized.to(torch.bfloat16).float().item()),
    )

    gap = LOGITS[1] - LOGITS[3]
    exact = 1.0 / (1.0 + math.exp(gap))
    print(f"exact weight: {exact:.12f}, midpoint {MIDPOINT}, above it by {exact - MIDPOINT:.3e}")
    print(f"series 1/2 - d/4 = {0.5 - gap / 4}, d^3/48 = {gap**3 / 48:.3e}")
    print("exact rounded once:", word(0.498046875 if exact > MIDPOINT else 0.49609375))

    values = {
        word(torch.softmax(logits[list(order)], dim=-1, dtype=torch.float)[order.index(3)].item())
        for order in itertools.permutations(range(6))
    }
    print("torch p[3] over all input orders:", sorted(values))


if __name__ == "__main__":
    main()
