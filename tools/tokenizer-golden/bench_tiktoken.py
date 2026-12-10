#!/usr/bin/env python3
"""Measure the official tiktoken on the corpora of the gravel-tokenizer benchmark, on one thread.

Usage: .venv/bin/python -I bench_tiktoken.py TIKTOKEN_MODEL CORPUS...
"""

import sys
import time

import tiktoken
from tiktoken.load import load_tiktoken_bpe

PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
start = time.perf_counter()
encoding = tiktoken.Encoding(
    name="qwen4", pat_str=PATTERN, mergeable_ranks=load_tiktoken_bpe(sys.argv[1]), special_tokens={}
)
print(f"load {(time.perf_counter() - start) * 1e3:.1f} ms")
for path in sys.argv[2:]:
    text = open(path, encoding="utf-8").read()
    size = len(text.encode()) / 1e6
    best = float("inf")
    for _ in range(7):
        start = time.perf_counter()
        tokens = encoding.encode(text, disallowed_special=())
        best = min(best, time.perf_counter() - start)
    print(f"{path}: {size:.2f} MB, {len(tokens)} tokens, encode {size / best:.1f} MB/s")
