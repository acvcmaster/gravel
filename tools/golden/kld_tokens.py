#!/usr/bin/env python3
"""Adds texts to `tests/golden/kld-baseline/tokens.json`, the inputs of the rounding baseline.

Usage: kld_tokens.py MODEL_DIR NAME=FILE:TOKENS...

Entries that are not named stay as they are. `prose` is `prose.txt:1024`. `code` is the first 2560
tokens of `crates/gravel-metrics/src/registry.rs` as it was when the baseline ran, and is kept only as
ids. The other texts are 384 tokens each, for routing traces.
"""

import json
import pathlib
import sys

import tiktoken
from tiktoken.load import load_tiktoken_bpe

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from encode_prompt import PATTERN  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[2] / "tests/golden/kld-baseline"


def main() -> None:
    encoding = tiktoken.Encoding(
        name="qwen4",
        pat_str=PATTERN,
        mergeable_ranks=load_tiktoken_bpe(str(pathlib.Path(sys.argv[1]) / "tiktoken.model")),
        special_tokens={},
    )
    file = OUT / "tokens.json"
    ids = json.loads(file.read_text())
    for argument in sys.argv[2:]:
        name, source = argument.split("=")
        path, count = source.rsplit(":", 1)
        tokens = encoding.encode(pathlib.Path(path).read_text())
        assert len(tokens) >= int(count), f"{name} has only {len(tokens)} tokens"
        ids[name] = tokens[: int(count)]
        print(name, "has", len(tokens), "tokens, ends with", repr(encoding.decode(ids[name][-6:])))

    temporary = file.with_suffix(".part")
    temporary.write_text(json.dumps(ids) + "\n")
    temporary.replace(file)


if __name__ == "__main__":
    main()
