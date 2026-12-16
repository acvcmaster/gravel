<p align="center"><img src="docs/images/gravel.svg" width="112" alt=""></p>

<h1 align="center">Gravel</h1>

<p align="center"><b>One model. Nothing else.</b></p>
<p align="center">A from-scratch Rust inference engine that runs Qwen4-35B-A3B on NVIDIA cards from Pascal on (tested on Blackwell),<br>including cards that are too small to hold it. Apple Silicon and AMD cards are in progress.</p>

<p align="center">
  <img alt="version" src="https://img.shields.io/github/v/release/acvcmaster/gravel?include_prereleases&label=version&color=orange">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="rust" src="https://img.shields.io/badge/rust-edition%202024-DAE516">
  <img alt="gpu" src="https://img.shields.io/badge/GPU-NVIDIA%20sm__60%2B-76B900">
  <img alt="platform" src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows-lightgrey">
</p>

On NVIDIA cards and on the CPU, Gravel runs [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), and fine-tunes of exactly its shape and quantization such as
[Swift](#models). Macs and AMD cards will each get a pack of the same model in a format their hardware runs natively, converted from
community checkpoints (in progress). Every
dimension is a compile-time constant and every kernel is written for its exact shape. The most used experts stay in VRAM, the rest go
to a second card or to system RAM, and the 20 GB n-gram table is read from the SSD as it is needed.

<p align="center"><img src="docs/images/web-chat.png" width="820" alt="The chat page of gravel serve: a question about a Rust function, its answer with a code block and a formula, and the figures of the answer"></p>

<p align="center"><img src="docs/images/web-metrics.png" width="820" alt="The metrics view of the same page: tokens per second, power and energy, and power, memory and temperature of two cards"></p>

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
- **Both APIs.** OpenAI and Anthropic endpoints with streaming, reasoning, tool calls and images, tested with both official SDKs.
- **Follow-up questions are cheap.** The engine continues from the tokens it already has, so a second turn only runs what is new.
- **It tells you before it fails.** `gravel doctor` checks the machine and prints commands that fit it. A setting that cannot be
  honoured is refused at startup with the numbers, and never adjusted behind your back.
- **No Python, no async runtime.** One binary, with the kernels and the web page inside.

It is not a general inference engine. For any other model, use something else.

## Requirements

| | |
|---|---|
| GPU | NVIDIA, compute capability 6.0 or later (Pascal, Volta, Turing, Ampere, Ada, Hopper, Blackwell), 12 GB or more; a 6 GB card fits only with `--dense int8` (by the memory plan, never run). Tested only on Blackwell `sm_120` (an RTX 5070 and an RTX 5060 Ti 16 GB); the other architectures are compiled but untested. Below 8.0 (Pascal, Volta, Turing) there is no BF16 tensor core, so the matrix products are FP32 multiply-adds: slower, and the results differ slightly from those of newer cards (measured on `sm_120` with that code forced). `--prompt-fp4` needs `sm_120`. Kepler and Maxwell are not supported. See `docs/spec/gpu-archs.md` |
| RAM | At least about 4.8 GB free: then most experts are read from the SSD when needed, which is much slower. Each GB more keeps about 560 more experts in RAM (`--expert-ram`); with about 22.5 GB free, so 32 GB in total, all of them stay in RAM, which is the fast case. `--vision off` needs about 0.8 GB less. Another 20.5 GB if you want the n-gram table in RAM |
| CPU | x86-64 with AVX2, FMA and F16C. AVX-VNNI is used if it is there. The CPU kernels also exist for arm64 with NEON and give the same results as on x86-64 (checked under emulation and on an Apple M4); the whole model has not run on an arm64 machine yet |
| Disk | An SSD with about 48 GB for the pack, and as much again for the checkpoints if you convert them yourself. Any disk will do for the pack with `--ngram-table ram`, if all experts fit in RAM |
| System | Linux, with an NVIDIA driver for CUDA 13.0 or later (release 580); Pascal and Volta need one for CUDA 12.8 or later (release 570). Windows 10 or 11 (x86-64) is built, linted and tested on GitHub's Windows runners, and has not yet run with a card on a real machine: see [docs/spec/windows.md](docs/spec/windows.md) |
| In progress, not yet usable | **macOS on Apple Silicon** (M1 or later), with the model on the GPU through MLX and its own pack: [docs/spec/macos.md](docs/spec/macos.md). **AMD GPUs** from RDNA 2 on, on Linux through HIP/ROCm and with their own pack: [docs/spec/amd.md](docs/spec/amd.md) |
| Without a card | The experimental CPU mode, `--gpu none`: about 25 GB of RAM free with the defaults (about 23 GB with `--dense int8`) to keep all experts in RAM, or from about 7.2 GB (`--dense int8`, calculated) with most of them read from an SSD, the same CPU features, and much more patience. See below |
| To build | [rustup](https://rustup.rs), which installs the pinned toolchain, and the CUDA toolkit with `nvcc`. Built with CUDA 13.5, and CUDA 12.9's `nvcc` for Pascal and Volta (`GRAVEL_NVCC_LEGACY`, or `GRAVEL_CUDA_ARCHS` to leave them out; `docs/spec/gpu-archs.md`). On Windows also the MSVC Build Tools, which `nvcc` and Rust both use |

## Models

Ready packs are on Hugging Face. Each is one file of 44.4 GiB that only Gravel reads, with a model card that names its sources,
licences and checksum.

| Model | Pack | Built from | Served as |
|---|---|---|---|
| Qwen4-35B-A3B | [`acvcmaster/Qwen4-35B-A3B-Gravel`](https://huggingface.co/acvcmaster/Qwen4-35B-A3B-Gravel) | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and its DFlash 2 drafter | `qwen4-35b-a3b-nvfp4` |
| Swift Qwen4-35B-A3B, UkisAI's fine-tune that thinks in about half the tokens | [`acvcmaster/Swift-Qwen4-35B-A3B-Gravel`](https://huggingface.co/acvcmaster/Swift-Qwen4-35B-A3B-Gravel) | [`TheUnderscore/Swift-Qwen4-35B-A3B-NVFP4`](https://huggingface.co/TheUnderscore/Swift-Qwen4-35B-A3B-NVFP4) and the same drafter | `swift-qwen4-35b-a3b-nvfp4` |

Both packs are format version 2, which this version of Gravel reads. Swift was checked against the CPU reference on its own weights,
as the base model is; its model card has the figures and what was not measured.

## Quick start

```sh
# 1. Build
git clone https://github.com/acvcmaster/gravel && cd gravel
cargo build --release

# 2. Download a pack (44.4 GiB) and check it: the base model here, or acvcmaster/Swift-Qwen4-35B-A3B-Gravel
hf download acvcmaster/Qwen4-35B-A3B-Gravel --local-dir models
(cd models && sha256sum -c SHA256SUMS)

# 3. See what your machine can do
./target/release/gravel doctor --pack models/qwen4-35b-a3b.gravel

# 4. Run it, and open http://127.0.0.1:8080
./target/release/gravel serve --pack models/qwen4-35b-a3b.gravel
```

### On Windows

Each [release](https://github.com/acvcmaster/gravel/releases) from v0.1.2 on has
`gravel-v<version>-x86_64-pc-windows-msvc.zip`, with `gravel.exe`, the licences and a quick start, and a `.sha256` file beside it.
It needs Windows 10 or 11 (x86-64), an NVIDIA driver for CUDA 13.0 or later (12.8 for Pascal and Volta; `gravel.exe` loads the driver's `nvcuda.dll`;
nothing else needs installing), and the pack on an NVMe SSD formatted with NTFS. Then, in PowerShell:

```powershell
.\gravel.exe doctor --pack D:\packs\qwen4-35b-a3b.gravel
.\gravel.exe serve --pack D:\packs\qwen4-35b-a3b.gravel
```

The Windows build is new and has not yet run with a card on a real machine. To build it yourself, and for what differs from Linux,
see [docs/spec/windows.md](docs/spec/windows.md).

### Building a pack yourself

`gravel convert` makes the same pack from the checkpoints, about 48 GB to download. It refuses any checkpoint whose tensors do not
match the model's shape, and changes no value.

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
./target/release/gravel convert \
  --checkpoint models/Qwen4-35B-A3B-NVFP4 \
  --dflash models/Qwen4-35B-A3B-Dflash2 \
  --model-id qwen4-35b-a3b-nvfp4 --owned-by RadixArk \
  --output models/qwen4-35b-a3b.gravel
```

For Swift, download `TheUnderscore/Swift-Qwen4-35B-A3B-NVFP4` and give it with `--model-id swift-qwen4-35b-a3b-nvfp4 --owned-by TheUnderscore`.

## Usage

```sh
gravel serve    --pack FILE      # HTTP server with both APIs, metrics and a chat page
gravel chat     --pack FILE      # chat in the terminal (or --url of a running server)
gravel complete --pack FILE ...  # one answer on stdout, for scripts and pipes
gravel bench    --pack FILE      # time fixed prompts, with the conditions they ran under
gravel doctor                    # check the machine, without changing anything
gravel convert                   # build the pack from the checkpoints
```

`gravel convert --model-id ID --owned-by NAME` names the model in the pack, `qwen4-35b-a3b` of `Qwen` by default. Name a fine-tune of
the same shape there, and the APIs report its name.

`serve`, `chat`, `complete`, `bench` and `doctor` share the options for running the model. These matter most:

| Option | Meaning |
|---|---|
| `--gpu N` or `--gpu MAIN,PEER` | The card to use, or two |
| `--gpu none` | The CPU mode: the whole model on the CPU, with no card at all. Experimental and far slower, see below |
| `--peer-alloc MAIN,PEER` | The share of the experts on each of two cards, in percent. What is left runs in RAM |
| `--context TOKENS` | The longest conversation, 32,768 tokens by default |
| `--dense bf16` or `--dense int8` | How the weights outside the experts are stored. `int8` is faster, and its effect on the answers has not been measured yet |
| `--drafter dflash2` or `--drafter mtp` | Speculative decoding: a small model drafts tokens, and one step of the large one checks several. Experimental, off by default, and only with one slot |
| `--web-search ddg` or `--web-search exa` | Only for `serve`: lets the model search the web from the chat page, once its reader turns that on. Off by default. [What leaves your machine, and when](docs/spec/web-search.md) |
| `--ngram-table ssd` or `--ngram-table ram` | Where the 20 GB n-gram table is while the model runs. `ssd` is the default |
| `--expert-ram auto`, `all` or `GIB` | RAM for the 16.9 GiB of experts. `auto`, the default, keeps all of them if they fit and otherwise as many as fit, the most used; the rest are read from the SSD. `all` refuses to start without room for all. [How](docs/spec/ssd-experts.md) |
| `--config FILE` | A file with any of these settings, see below |
| `--slots N` | Only for `serve`: how many requests run at the same time, 1 to 8 |
| `--model-name ID` | Only for `serve`: the model id that the APIs report, instead of the one in the pack |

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
| `GET /` | The chat page, with a metrics view. A click on its context pie compacts a long chat into a summary. `--no-web-ui` turns it off |

The server listens on `127.0.0.1` only. Before you change that with `--listen`, set `GRAVEL_API_KEY`: without a key, anyone who reaches the
port can use the model. Connections are plain HTTP, so put a proxy with TLS in front of it on a network you don't trust.
[`docs/spec/api.md`](docs/spec/api.md) has the details.

### Without a card

`--gpu none` runs the whole model on the CPU from the same pack, with the same commands, APIs, web page and metrics. It is
**experimental** and far slower than any card (figures below), runs one request at a time, and has no drafting and no images. Without a
usable card Gravel does not switch to it by itself: it refuses to start and names it. `gravel doctor --gpu none` says whether your RAM
holds it and prints the commands. As with a card, `--expert-ram` keeps only some experts in RAM and reads the rest from the SSD; with
the default `auto` that happens only when all of them do not fit, and every token then waits for reads. [How it works and what it
refuses](docs/spec/cpu-mode.md).

```sh
./target/release/gravel chat --pack models/qwen4-35b-a3b.gravel --gpu none --dense int8
```

On an i9-12900KS limited to 120 W (provisional): about 70 tokens/s reading a prompt, and 4.5 (BF16) or 7 (`--dense int8`) tokens/s
answering, bound by the RAM's bandwidth.

## Speed

Decoding, in tokens per second, with `--dense int8`. Each figure is the median of six answers of up to 512 tokens, from `gravel bench` in the order
A-B-B-A with a new engine each time:

| | RTX 5070 alone | RTX 5070 alone, `--drafter dflash2` | RTX 5070 and 5060 Ti | RTX 5070 and 5060 Ti, `--drafter dflash2` |
|---|---|---|---|---|
| Prose | 151 | 162 | 157 | **177** |
| Code | 127 | 171 | 138 | **314** |
| Structured output | 146 | 321 | 152 | **608** |

- **Conditions:** commit "docs: describe drafting and the web search in the readme", context 69,632, one request at a time, default sampling, no reasoning, an i9-12900KS limited to 120 W that ran hot, and cards at
  their standard power limits with their **memory overclocked to about 34 Gbps**. Expect less at stock clocks.
- **Run-to-run spread** (highest to lowest, as a share of the median) is 2 to 5% without drafting and 8 to 24% with it, because how many drafts are kept depends on the text.
- **Every prompt ran once before it was measured.** A conversation that changes its topic is slower, above all on one card, where experts that are not on it run on the CPU.
- **Reading a long prompt** took the RTX 5070 about 3,200 tokens/s in fewer and older runs.

Two cards hold all experts, so none has to run on the CPU. The targets in [`docs/plan.md`](docs/plan.md) are higher, and none of them is met yet. Run `gravel bench` for the figures of your own machine.

## Status

| | |
|---|---|
| ✅ Works | Offload to RAM, two cards, several requests at once, fast prompts, prefix reuse, both APIs, tool calls, images, metrics, terminal chat, web chat with images, a metrics view and tools for the time and web search, a config file, the n-gram table in RAM |
| 🧪 Experimental | The CPU mode, `--gpu none`: the whole model without a card, one request at a time, [far slower](docs/spec/cpu-mode.md) |
| ❔ Untested | Every NVIDIA architecture other than Blackwell (compiled, never run; below Ampere the results differ slightly, [measured with that code forced](docs/spec/gpu-archs.md)), and Windows with a card |
| 🚧 In progress | macOS on Apple Silicon through MLX, and AMD cards through HIP, each with its own pack |
| 🧪 Experimental | Speculative decoding with `--drafter`. The drafts are as good as published for DFlash 2, but one test run gave a different answer for a reason that is [not known yet](docs/spec/drafting.md) |
| 🧪 Experimental | Compacting a chat in the web page: a click on the context pie replaces the earlier turns with a summary that the model writes. Tested in parts, not yet with a real model in a browser ([how it works](docs/spec/web-ui.md#compaction)) |
| 🔭 Later | Speed and accuracy tuning, a comparison with other engines |

## How it works

```
crates/
  gravel-sys        CUDA driver and HIP runtime, MLX on macOS, NVML, pinned memory, direct reads, the Linux, Windows and macOS layer
  gravel-cpu        AVX2 and AVX-VNNI (x86-64) and NEON (arm64) kernels for experts that are not on a card
  gravel-kernels    builds kernels/nvidia/ with nvcc (and kernels/amd/ with ROCm's clang), one variant per architecture, and embeds them
  gravel-model      dimensions, the .gravel pack, the converter, the CPU reference
  gravel-tokenizer  tokenizer, chat format, reasoning and tool-call parsing
  gravel-core       the engine: windows, prompts, expert tiers, n-gram reads, slots
  gravel-metrics    counters and the Prometheus format
  gravel-server     HTTP, both APIs, the web page
  gravel-settings   every setting: options, config file, defaults, checks
  gravel            the command line
kernels/nvidia/common/  CUDA C++, shared by every NVIDIA variant and, through kernels/amd/, by the AMD ones
```

- **Experts** live in pinned RAM, with copies of the most used ones in VRAM. If one is missing, the CPU or the second card runs it, while
  the placement adapts in the background. With less RAM, only the most used experts stay in it and the others are read from the pack on the
  SSD when needed.
- **Prompts** run layer by layer, so that each missing expert is copied once for thousands of tokens and not once for each chunk.
- **The n-gram table** is read past the page cache as soon as a token is known, through a small cache: with `O_DIRECT` and `io_uring` on
  Linux, unbuffered overlapped reads on Windows, and a pool of readers with `F_NOCACHE` on macOS.
- **`unsafe`** is allowed in two crates only, `gravel-sys` and `gravel-cpu`, behind safe interfaces.

The design documents are in [`docs/spec/`](docs/spec), and the roadmap is in [`docs/plan.md`](docs/plan.md).

## Development

```sh
cargo test                                  # needs no GPU, no checkpoint and no network
cargo clippy --all-targets -- -D warnings
cargo fmt --check
cargo test --release -- --ignored           # needs the cards and the pack
```

GitHub runs the first three for every push to `main`, and builds and publishes a release for every version tag (Linux and Windows).
The Windows, macOS and AMD checks (`windows.yml`, `macos.yml`, `amd.yml`) are started by hand. Building on Linux or Windows needs `nvcc`, also
for the tests that need no GPU; the AMD variants are built only where ROCm is installed. [`AGENTS.md`](AGENTS.md) has the rules and conventions, for people and for coding agents.

## Credits

- [Strata](https://github.com/Niko1221/Strata) (MIT): the web page is based on its web UI.
- [KaTeX](https://katex.org) (MIT) draws the formulas.
- Basalt showed that this model can run well on small cards. Gravel takes ideas from it, and no code.

The licences of everything included are in [`notices/`](notices).

## Licence

[MIT](LICENSE). The model has its own licence: see its page on Hugging Face.
