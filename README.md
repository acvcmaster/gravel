<p align="center"><img src="docs/images/gravel.svg" width="112" alt=""></p>

<h1 align="center">Gravel</h1>

<p align="center"><b>One model. One GPU architecture. Nothing else.</b></p>
<p align="center">A from-scratch Rust and CUDA inference engine that runs Qwen4-35B-A3B on consumer NVIDIA Blackwell cards,<br>including cards that are too small to hold it.</p>

<p align="center">
  <img alt="version" src="https://img.shields.io/badge/version-0.1.0-orange">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="rust" src="https://img.shields.io/badge/rust-edition%202024-DAE516">
  <img alt="gpu" src="https://img.shields.io/badge/GPU-NVIDIA%20Blackwell-76B900">
  <img alt="platform" src="https://img.shields.io/badge/platform-Linux-lightgrey">
</p>

Gravel runs [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and no other checkpoint. Every
dimension is a compile-time constant and every kernel is written for its exact shape. The most used experts stay in VRAM, the rest go
to a second card or to system RAM, and the 20 GB n-gram table is read from the SSD as it is needed.

<p align="center"><img src="docs/images/web-chat.png" width="820" alt="The chat page of gravel serve: a question about a Rust function, its answer with a code block and a formula, and the speed of the answer"></p>

## Disclaimer

Gravel is an experiment, and it was written with AI coding agents. It has many tests, and its kernels are compared with a CPU
reference, but nobody has reviewed all of the code independently. It is version 0.1.0, formats and options can change, and you use it at your own
risk.

## Why Gravel?

- **The model doesn't have to fit.** 10,240 experts are placed by how often they are used, and the placement follows the
  conversation while it runs. A 12 GB card is enough.
- **Two different cards work together.** `--gpu 0,1` lets a second card run the experts that the first has no room for, in either order, without
  NVLink or peer-to-peer access.
- **Experts are kept byte for byte.** Their NVFP4 codes and scales come from the checkpoint unchanged, with no second rounding.
- **Both APIs.** OpenAI and Anthropic endpoints with streaming, reasoning and tool calls, tested with both official SDKs.
- **Follow-up questions are cheap.** The engine continues from the tokens it already has, so a second turn only runs what is new.
- **It tells you before it fails.** `gravel doctor` checks the machine and prints commands that fit it. A setting that cannot be
  honoured is refused at startup with the numbers, and never adjusted behind your back.
- **No Python, no async runtime.** One binary, with the kernels and the web page inside.

It is not a general inference engine. For any other model, quantization or GPU, use something else.

## Requirements

| | |
|---|---|
| GPU | NVIDIA Blackwell (`sm_120`), 12 GB or more. Tested on an RTX 5070 and an RTX 5060 Ti 16 GB |
| RAM | About 18.5 GB free, so 32 GB in total. Another 20.5 GB if you want the n-gram table in RAM |
| CPU | x86-64 with AVX2, FMA and F16C. AVX-VNNI is used if it is there |
| Disk | An SSD with about 48 GB for the pack, and as much again for the checkpoints while you convert them. Any disk will do for the pack with `--ngram-table ram` |
| System | Linux, with a recent NVIDIA driver |
| To build | [rustup](https://rustup.rs), which installs the pinned toolchain, and the CUDA toolkit with `nvcc`. Built with CUDA 13.5 |

## Quick start

```sh
# 1. Build
git clone https://github.com/acvcmaster/gravel && cd gravel
cargo build --release

# 2. Download both checkpoints (about 48 GB)
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# 3. Build the pack, once
./target/release/gravel convert \
  --checkpoint models/Qwen4-35B-A3B-NVFP4 \
  --dflash models/Qwen4-35B-A3B-Dflash2 \
  --output models/qwen4-35b-a3b.gravel

# 4. See what your machine can do
./target/release/gravel doctor --pack models/qwen4-35b-a3b.gravel

# 5. Run it, and open http://127.0.0.1:8080
./target/release/gravel serve --pack models/qwen4-35b-a3b.gravel
```

## Usage

```sh
gravel serve    --pack FILE      # HTTP server with both APIs, metrics and a chat page
gravel chat     --pack FILE      # chat in the terminal (or --url of a running server)
gravel complete --pack FILE ...  # one answer on stdout, for scripts and pipes
gravel bench    --pack FILE      # time fixed prompts, with the conditions they ran under
gravel doctor                    # check the machine, without changing anything
gravel convert                   # build the pack from the checkpoints
```

`serve`, `chat`, `complete`, `bench` and `doctor` share the options for running the model. These matter most:

| Option | Meaning |
|---|---|
| `--gpu N` or `--gpu MAIN,PEER` | The card to use, or two |
| `--peer-alloc MAIN,PEER` | The share of the experts on each of two cards, in percent. What is left runs in RAM |
| `--context TOKENS` | The longest conversation, 32,768 tokens by default |
| `--dense bf16` or `--dense int8` | How the weights outside the experts are stored. `int8` is faster, and its effect on the answers has not been measured yet |
| `--drafter dflash2` or `--drafter mtp` | Speculative decoding: a small model drafts tokens, and one step of the large one checks several. Experimental, off by default, and only with one slot |
| `--ngram-table ssd` or `--ngram-table ram` | Where the 20 GB n-gram table is while the model runs. `ssd` is the default |
| `--config FILE` | A file with any of these settings, see below |
| `--slots N` | Only for `serve`: how many requests run at the same time, 1 to 8 |

`gravel COMMAND --help` has the rest, in groups: memory, prompts and their batch sizes, CPU threads, the second card, images, defaults of requests, and limits of the
server. A setting that cannot work is refused before the model is loaded.

### With a config file

```toml
# gravel.toml, for: gravel serve --pack FILE --config gravel.toml
context = 65536
dense = "int8"
ngram-table = "ram"
prompt-chunk-tokens = 1024
default-temperature = 0.7
```

The keys are the names of the options, and an option on the command line wins over the file. [`docs/gravel.example.toml`](docs/gravel.example.toml) is a longer one with
comments. `gravel doctor --settings` prints every setting in effect and where it comes from, and
[`docs/spec/settings.md`](docs/spec/settings.md) says where each default comes from.

### In scripts

```sh
git diff --staged | gravel complete --url http://127.0.0.1:8080 --system 'Write a commit title.'
```

Only the answer goes to stdout, and the exit code says what went wrong.

### From your own code

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
model = client.models.list().data[0].id
answer = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
)
print(answer.choices[0].message.content)
```

| Endpoint | |
|---|---|
| `POST /v1/chat/completions`, `POST /v1/completions` | OpenAI |
| `POST /v1/messages` | Anthropic |
| `GET /v1/models` | The model |
| `GET /metrics`, `GET /healthz` | Prometheus metrics and a health check |
| `GET /` | The chat page. `--no-web-ui` turns it off |

The server listens on `127.0.0.1` only. Before you change that with `--listen`, set `GRAVEL_API_KEY`: without a key, anyone who reaches the
port can use the model. Connections are plain HTTP, so put a proxy with TLS in front of it on a network you don't trust.
[`docs/spec/api.md`](docs/spec/api.md) has the details.

## Speed

Measured in development, with greedy decoding, `--dense int8`, one card, and **without speculative decoding**, whose gain has not been measured yet:

| | RTX 5070, 12 GB |
|---|---|
| Decoding | about 162 tokens/s |
| Reading a long prompt | about 3,200 tokens/s |

The decoding figure comes from alternating A-B-B-A runs of 400 tokens with a context of 32,768. The prompt figure has fewer runs behind it. The
card's memory was overclocked to about 34 Gbps, so expect less at stock clocks. Two cards are not faster than one yet. The targets are higher, and
[`docs/plan.md`](docs/plan.md) has them. Run `gravel bench` for the figures of your own machine.

## Status

| | |
|---|---|
| ✅ Works | Offload to RAM, two cards, several requests at once, fast prompts, prefix reuse, both APIs, tool calls, metrics, terminal chat, web chat, a config file, the n-gram table in RAM |
| 🧪 Experimental | Speculative decoding with `--drafter`. The drafts are as good as published for DFlash 2, but one test run gave a different answer for a reason that is [not known yet](docs/spec/drafting.md) |
| 🚧 In progress | Images, a new web page with a metrics dashboard and web search (the server's side, `--web-search`, is there already) |
| 🔭 Later | Speed and accuracy tuning, a comparison with other engines |

## How it works

```
crates/
  gravel-sys        CUDA driver API, NVML, pinned memory, io_uring
  gravel-cpu        AVX2 and AVX-VNNI kernels for experts that are not on a card
  gravel-kernels    builds kernels/*.cu with nvcc and embeds them
  gravel-model      dimensions, the .gravel pack, the converter, the CPU reference
  gravel-tokenizer  tokenizer, chat format, reasoning and tool-call parsing
  gravel-core       the engine: windows, prompts, expert tiers, n-gram reads, slots
  gravel-metrics    counters and the Prometheus format
  gravel-server     HTTP, both APIs, the web page
  gravel-settings   every setting: options, config file, defaults, checks
  gravel            the command line
kernels/            CUDA C++
```

- **Experts** live in pinned RAM, with copies of the most used ones in VRAM. If one is missing, the CPU or the second card runs it, while
  the placement adapts in the background.
- **Prompts** run layer by layer, so that each missing expert is copied once for thousands of tokens and not once for each chunk.
- **The n-gram table** is read with `O_DIRECT` and `io_uring`, as soon as a token is known, through a small cache.
- **`unsafe`** is allowed in two crates only, `gravel-sys` and `gravel-cpu`, behind safe interfaces.

The design documents are in [`docs/spec/`](docs/spec), and the roadmap is in [`docs/plan.md`](docs/plan.md).

## Development

```sh
cargo test                                  # needs no GPU, no checkpoint and no network
cargo clippy --all-targets -- -D warnings
cargo fmt --check
cargo test --release -- --ignored           # needs the cards and the pack
```

Building needs `nvcc`, also for the tests that need no GPU. [`AGENTS.md`](AGENTS.md) has the rules and conventions, for people and for coding agents.

## Credits

- [Strata](https://github.com/Niko1221/Strata) (MIT): the web page is based on its web UI.
- [KaTeX](https://katex.org) (MIT) draws the formulas.
- Basalt showed that this model can run well on small cards. Gravel takes ideas from it, and no code.

The licences of everything included are in [`notices/`](notices).

## Licence

[MIT](LICENSE). The model has its own licence: see its page on Hugging Face.
