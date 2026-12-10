#!/usr/bin/env python3
"""Tokenizes text with the real checkpoint's `tiktoken.model`, printing ids for the real-model test.

Usage: encode_prompt.py MODEL_DIR TEXT... ; `--decode` decodes ids instead. Reads only the rank file,
so no Python from the checkpoint runs.
"""

import json
import pathlib
import sys

import tiktoken
from tiktoken.load import load_tiktoken_bpe

PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def main() -> None:
    model_dir = pathlib.Path(sys.argv[1])
    encoding = tiktoken.Encoding(
        name="qwen4",
        pat_str=PATTERN,
        mergeable_ranks=load_tiktoken_bpe(str(model_dir / "tiktoken.model")),
        special_tokens={},
    )
    if sys.argv[2] == "--decode":
        print(json.dumps([encoding.decode([int(token)]) for token in sys.argv[3:]]))
        return

    for text in sys.argv[2:]:
        print(json.dumps({"text": text, "ids": encoding.encode(text)}))


if __name__ == "__main__":
    main()
