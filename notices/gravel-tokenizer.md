# Third-party material in `gravel-tokenizer`

## Qwen4 tokenizer sources (Apache-2.0, `Qwen4-Apache-2.0.txt`)

From the repository `RadixArk/Qwen4-35B-A3B-NVFP4`, which ships no `NOTICE` file and no copyright
line beyond the licence text.

Adapted into Rust, with these changes:

| Source | Destination | Modifications |
|---|---|---|
| `encoding_qwen4.py` | `crates/gravel-tokenizer/src/chat.rs` | Rewritten in Rust over typed structs. Training labels (`trainable`) and the unreachable default tool system turn are left out. An option that leaves the last answer open is added. |
| `encoding_qwen4.py`, `qwen4_detector.py` | `crates/gravel-tokenizer/src/parser.rs`, `call_stream.rs` | Rewritten as a streaming parser by token id. Regular expressions replaced by hand-written scans. Tool calls are delimited by control token ids, not text. Failures that raise in Python are reported as events. Arguments are streamed as JSON fragments, which the official detector does not do. |
| `tokenization_qwen4.py` | `crates/gravel-tokenizer/src/tokenizer.rs`, `pattern.rs` | Rewritten in Rust. The split pattern is replaced by a hand-written matcher. |
| `processing_qwen4.py` | `Tokenizer::expand_media` in `chat.rs` | Only the pad expansion, in Rust. |
| `tiktoken.model` (subset), `tokenizer_config.json`, `generation_config.json` | `crates/gravel-tokenizer/tests/fixtures/` | The vocabulary is cut down to the entries the fixtures use, unchanged otherwise. The JSON files are unchanged. |

The other fixtures in that directory are outputs of those sources, made by
`tools/tokenizer-golden/gen.py`.

## tiktoken (MIT, `tiktoken-MIT.txt`)

`crates/gravel-tokenizer/src/bpe.rs` follows the merge order of `tiktoken` (lowest rank first,
leftmost on ties), with its own data structures. No source was copied. The goldens come from
`tiktoken` 0.14.0.

## Unicode data (Unicode License V3, `Unicode-License-V3.txt`)

`crates/gravel-tokenizer/src/unicode_data.rs` holds the general categories and the whitespace
property, as ranges probed from `tiktoken`, whose regular expression engine carries them.
