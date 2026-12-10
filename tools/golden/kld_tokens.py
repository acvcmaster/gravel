#!/usr/bin/env python3
"""Writes `tests/golden/kld-baseline/tokens.json` from the two texts, for the rounding baseline.

Usage: kld_tokens.py MODEL_DIR CODE_FILE. The code text is a frozen copy kept only as token ids.
"""

import json
import pathlib
import sys

import tiktoken
from tiktoken.load import load_tiktoken_bpe

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from encode_prompt import PATTERN  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[2] / "tests/golden/kld-baseline"
LIMITS = {"prose": 1024, "code": 2560}


def main() -> None:
    encoding = tiktoken.Encoding(
        name="qwen4",
        pat_str=PATTERN,
        mergeable_ranks=load_tiktoken_bpe(str(pathlib.Path(sys.argv[1]) / "tiktoken.model")),
        special_tokens={},
    )
    texts = {
        "prose": (OUT / "prose.txt").read_text(),
        "code": pathlib.Path(sys.argv[2]).read_text(),
    }
    ids = {name: encoding.encode(text)[:LIMITS[name]] for name, text in texts.items()}
    for name, tokens in ids.items():
        print(name, "tokens", len(tokens), "ends with", repr(encoding.decode(tokens[-8:])))
    (OUT / "tokens.json").write_text(json.dumps(ids) + "\n")


if __name__ == "__main__":
    main()
