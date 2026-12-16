//! Compares the CPU mode's logits with the CPU reference's stored logits and with the engine on a card.
//!
//! ```text
//! cargo run --release -p gravel-core --example cpu_accuracy -- reference REFERENCE_DIR [--pack PATH] [--int8]
//!     [--positions TEXT:COUNT,...] [--samples TEXT:LENGTH,...]
//! cargo run --release -p gravel-core --example cpu_accuracy -- gpu-record OUT [--pack PATH] [--int8] [--card N]
//!     [--frozen] [--texts TEXT,...] [--prompt TOKENS] [--tokens COUNT]
//! cargo run --release -p gravel-core --example cpu_accuracy -- gpu-compare OUT [--pack PATH] [--int8]
//! cargo run --release -p gravel-core --example cpu_accuracy -- gpu-positions REFERENCE_DIR [--pack PATH] [--int8]
//!     [--card N] [--positions TEXT:COUNT,...]
//! cargo run --release -p gravel-core --example cpu_accuracy -- gpu-replay OUT [--pack PATH] [--int8] [--card N]
//!     [--frozen] [--texts TEXT,...]
//! ```
//!
//! `reference`: `REFERENCE_DIR` holds the reference's logits of every position of the texts of
//! `tests/golden/kld-baseline/tokens.json`, as `base-TEXT-COUNT.bf16` (BF16 `[COUNT, 248320]`). `--positions` feeds the
//! first COUNT tokens of a text one at a time, each forced, and compares the logits of every position. `--samples` feeds
//! the first LENGTH tokens as one prompt, in chunks, and compares the logits of its last token, longest first so that no
//! prompt reuses another.
//!
//! `gpu-record` runs on a card: for each text, its first `--prompt` tokens as a prompt and `--tokens` greedy tokens after
//! it, and writes the tokens and the logits that chose each of them to `OUT`. `gpu-compare` feeds the same prompts and
//! tokens to the CPU mode, each token forced, and compares the logits that choose each one. `gpu-positions` does what
//! `reference --positions` does, on a card, as the yardstick for the CPU mode's figures. `gpu-replay` does what
//! `gpu-compare` does with the engine on a card instead of the CPU mode: run with `GRAVEL_KERNELS=sm_120_fp32`, it
//! measures the portable kernels below `sm_80` against the native ones that recorded (`docs/spec/gpu-archs.md`).
//! `--frozen` keeps the experts where the engine placed them at the start, as `answer_bits` does: otherwise the swaps
//! follow the timing, the CPU runs other experts from run to run, and even the same kernels do not give the same logits.
//!
//! Figures: agreement of the top token, and the mean Kullback-Leibler divergence `KL(reference || CPU)` or
//! `KL(card || CPU)` in nats, with softmax in `f64`.

#![allow(
    clippy::cast_precision_loss,
    clippy::unwrap_used,
    reason = "an example, which may stop on a bad argument"
)]

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gravel_core::backend::{CardOptions, RequestSettings, Runner};
use gravel_core::cpu::CpuRunner;
use gravel_core::decode::{
    Engine, EngineConfig, Generation, GenerationOptions, HostRequest, HostWeights, PromptSize,
    open_card,
};
use gravel_core::vision::PromptImages;
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_model::geometry::{LAYERS, VOCAB};
use gravel_model::pack::Pack;

/// Writes one line to stdout.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*).unwrap()
    };
}

/// The value after an option.
fn option<'a>((arguments, name): (&'a [String], &str)) -> Option<&'a str> {
    let at = arguments.iter().position(|argument| argument == name)?;
    arguments.get(at + 1).map(String::as_str)
}

/// The repository's root.
fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The first `count` token ids of a text of the KLD baseline.
fn text_tokens((text, count): (&str, usize)) -> Vec<u32> {
    let file = repository().join("tests/golden/kld-baseline/tokens.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let all = json[text].as_array().unwrap();
    assert!(all.len() >= count, "{text} has {} tokens", all.len());
    all.iter()
        .take(count)
        .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
        .collect()
}

/// BF16 bytes as `f32`.
fn widen(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
        .collect()
}

/// The reference's logits at one position of a text, from the largest file of it in the directory.
fn reference_row((directory, text, position): (&Path, &str, usize)) -> Vec<f32> {
    let prefix = format!("base-{text}-");
    let file = std::fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            name.starts_with(&prefix)
                && path
                    .extension()
                    .is_some_and(|extension| extension == "bf16")
        })
        .max_by_key(|path| std::fs::metadata(path).unwrap().len())
        .unwrap();
    let row_bytes = VOCAB * 2;
    let mut reader = std::fs::File::open(&file).unwrap();
    reader
        .seek(SeekFrom::Start((position * row_bytes) as u64))
        .unwrap();
    let mut bytes = vec![0u8; row_bytes];
    reader.read_exact(&mut bytes).unwrap();
    widen(&bytes)
}

/// Log-probabilities in `f64`.
fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let largest = logits
        .iter()
        .fold(f64::NEG_INFINITY, |most, value| most.max(f64::from(*value)));
    let total: f64 = logits
        .iter()
        .map(|value| (f64::from(*value) - largest).exp())
        .sum();
    let offset = largest + total.ln();
    logits
        .iter()
        .map(|value| f64::from(*value) - offset)
        .collect()
}

/// `KL(p || q)` in nats.
fn divergence((p, q): (&[f32], &[f32])) -> f64 {
    let (p, q) = (log_softmax(p), log_softmax(q));
    p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum()
}

/// The index of the largest value; ties go to the lowest index.
fn top(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (index, value)| {
            if *value > best.1 {
                (index, *value)
            } else {
                best
            }
        })
        .0
}

/// Summed figures.
#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    /// Comparisons.
    count: usize,
    /// Those whose top tokens agree.
    agree: usize,
    /// The sum of the divergences.
    divergence: f64,
    /// The largest divergence.
    worst: f64,
}

impl Tally {
    /// Adds one comparison of `expected` with the CPU's `found`.
    fn add(&mut self, (expected, found): (&[f32], &[f32])) -> (bool, f64) {
        let agrees = top(expected) == top(found);
        let apart = divergence((expected, found));
        self.count += 1;
        self.agree += usize::from(agrees);
        self.divergence += apart;
        self.worst = self.worst.max(apart);
        (agrees, apart)
    }

    /// A line of the figures.
    fn line(&self) -> String {
        format!(
            "top-1 agrees in {} of {} ({:.1}%), mean KL {:.5}, largest {:.4}",
            self.agree,
            self.count,
            100.0 * self.agree as f64 / self.count.max(1) as f64,
            self.divergence / self.count.max(1) as f64,
            self.worst
        )
    }
}

/// Pairs `TEXT:NUMBER` of an option.
fn pairs(text: &str) -> Vec<(String, usize)> {
    text.split(',')
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            let (text, count) = pair.split_once(':').unwrap();
            (text.to_owned(), count.parse().unwrap())
        })
        .collect()
}

/// The CPU mode with one slot, `snapshots` of them, and chunks of 512.
fn cpu((pack, format, snapshots): (&Path, WeightFormat, usize)) -> CpuRunner {
    let options = CardOptions {
        pack: pack.to_owned(),
        card: None,
        peer: None,
        engine: EngineConfig {
            format,
            snapshots,
            ..EngineConfig::new(8192)
        },
        keep_free: 1 << 30,
        expert_ram: gravel_core::ram::ExpertRam::Auto,
        readers: 6,
        requests: RequestSettings::default(),
    };
    let opened = Pack::open(pack).unwrap();
    let start = std::time::Instant::now();
    let runner = CpuRunner::load((&options, &opened)).unwrap();
    say!(
        "loaded the CPU mode in {:.1} s",
        start.elapsed().as_secs_f64()
    );
    runner
}

/// Greedy options for some tokens.
fn greedy(max_tokens: usize) -> GenerationOptions {
    GenerationOptions {
        sampling: Sampling::GREEDY,
        seed: 0,
        max_tokens,
        stop: Vec::new(),
        images: Arc::new(PromptImages::default()),
    }
}

/// Feeds a prompt and then each of `forced`, and passes the logits that chose each of them to `check`.
fn forced_run(
    (runner, prompt, forced): (&mut CpuRunner, &[u32], &[u32]),
    check: &mut dyn FnMut(usize, &[f32]),
) {
    runner.begin((0, prompt, greedy(forced.len()))).unwrap();
    let mut index = 0;
    while index < forced.len() {
        runner.force((0, forced[index]));
        let step = runner.step(&[0]).remove(0).unwrap();
        if let Some(token) = step.token {
            assert_eq!(token, forced[index]);
            check(index, runner.last_logits());
            index += 1;
        }
    }

    runner.end(0);
}

/// Compares with the reference's logits.
fn reference((arguments, pack, format): (&[String], &Path, WeightFormat)) {
    let directory = PathBuf::from(&arguments[1]);
    let positions = pairs(option((arguments, "--positions")).unwrap_or("prose:128,code:128"));
    let samples = pairs(option((arguments, "--samples")).unwrap_or(""));
    let mut runner = cpu((pack, format, 0));
    for (text, count) in &positions {
        let tokens = text_tokens((text, count + 1));
        let mut tally = Tally::default();
        let start = std::time::Instant::now();
        forced_run(
            (&mut runner, &tokens[..1], &tokens[1..]),
            &mut |index, logits| {
                let expected = reference_row((&directory, text, index));
                let (agrees, apart) = tally.add((&expected, logits));
                if !agrees || apart > 0.1 {
                    say!(
                        "{text} position {index}: top {} against the reference's {}, KL {apart:.4}",
                        top(logits),
                        top(&expected)
                    );
                }
            },
        );
        say!(
            "{text}, positions 0 to {}, one token at a time ({:.1} s): {}",
            count - 1,
            start.elapsed().as_secs_f64(),
            tally.line()
        );
    }

    let mut ordered = samples.clone();
    ordered.sort_by_key(|(_, length)| std::cmp::Reverse(*length));
    let mut tally = Tally::default();
    for (text, length) in &ordered {
        let tokens = text_tokens((text, *length));
        let start = std::time::Instant::now();
        let mut logits = Vec::new();
        forced_run((&mut runner, &tokens, &[0]), &mut |_, found| {
            logits = found.to_vec();
        });
        let expected = reference_row((&directory, text, length - 1));
        let (agrees, apart) = tally.add((&expected, &logits));
        say!(
            "{text}:{length} as one prompt ({:.1} s): top {} against the reference's {}, KL {apart:.5}{}",
            start.elapsed().as_secs_f64(),
            top(&logits),
            top(&expected),
            if agrees { "" } else { ", DIFFERENT" }
        );
    }

    if !ordered.is_empty() {
        say!("prompts: {}", tally.line());
    }
}

/// The texts and prompt sizes of the card's recording.
fn recorded(arguments: &[String]) -> (Vec<String>, usize, usize) {
    let texts = option((arguments, "--texts"))
        .unwrap_or("chat,technical,mathematics,portuguese,story,table")
        .split(',')
        .map(str::to_owned)
        .collect();
    let prompt = option((arguments, "--prompt")).map_or(200, |count| count.parse().unwrap());
    let tokens = option((arguments, "--tokens")).map_or(128, |count| count.parse().unwrap());
    (texts, prompt, tokens)
}

/// The engine on a card, with chunks of 512 and passes of 4,096.
fn card_engine((arguments, pack_path, format): (&[String], &Path, WeightFormat)) -> Engine {
    let pack = Pack::open(pack_path).unwrap();
    let card = option((arguments, "--card")).map_or(0, |card| card.parse().unwrap());
    let context = open_card(card).unwrap();
    let host = Arc::new(
        HostWeights::load(&HostRequest {
            pack: &pack,
            context: &context,
            keep_free: 1 << 30,
            threads: 6,
            layers: LAYERS,
            snapshots: 0,
        })
        .unwrap(),
    );
    let config = EngineConfig {
        format,
        prompt: Some(PromptSize {
            chunk: 512,
            pass: 4096,
            ring: 288,
            shortest: 320,
            fp4: false,
        }),
        copies_per_window: if arguments.iter().any(|argument| argument == "--frozen") {
            0
        } else {
            EngineConfig::new(8192).copies_per_window
        },
        ..EngineConfig::new(8192)
    };
    let engine = Engine::load((&context, &pack, &host, &config)).unwrap();
    say!(
        "{}, kernels {}, {format:?} dense weights",
        context.device().name().unwrap(),
        gravel_kernels::arch::Variant::for_context(&context).unwrap()
    );
    engine
}

/// The logits of a card's last window, widened.
fn card_logits(engine: &Engine) -> Vec<f32> {
    engine
        .logits(0)
        .unwrap()
        .iter()
        .map(|half| f32::from_bits(u32::from(*half) << 16))
        .collect()
}

/// Compares the card's logits of every position with the reference's, each token forced, as `reference` does for the CPU
/// mode.
fn gpu_positions((arguments, pack_path, format): (&[String], &Path, WeightFormat)) {
    let directory = PathBuf::from(&arguments[1]);
    let positions = pairs(option((arguments, "--positions")).unwrap_or("prose:128,code:128"));
    let mut engine = card_engine((arguments, pack_path, format));
    for (text, count) in &positions {
        let tokens = text_tokens((text, count + 1));
        let mut tally = Tally::default();
        let mut generation =
            Generation::start((&mut engine, &tokens[..1], greedy(*count))).unwrap();
        for index in 0..*count {
            generation.force(tokens[index + 1]);
            let token = generation.next_token(&mut engine).unwrap().unwrap();
            assert_eq!(token, tokens[index + 1]);
            let expected = reference_row((&directory, text, index));
            tally.add((&expected, &card_logits(&engine)));
        }

        say!(
            "{text}, positions 0 to {}, on the card: {}",
            count - 1,
            tally.line()
        );
    }
}

/// Records greedy answers and their logits on a card.
fn gpu_record((arguments, pack_path, format): (&[String], &Path, WeightFormat)) {
    let out = PathBuf::from(&arguments[1]);
    std::fs::create_dir_all(&out).unwrap();
    let (texts, prompt_length, count) = recorded(arguments);
    let mut engine = card_engine((arguments, pack_path, format));
    for text in &texts {
        let prompt = text_tokens((text, prompt_length));
        let mut generation = Generation::start((&mut engine, &prompt, greedy(count))).unwrap();
        let mut tokens = Vec::with_capacity(count);
        let mut logits: Vec<u8> = Vec::with_capacity(count * VOCAB * 2);
        let mut keep = |engine: &Engine| {
            for half in engine.logits(0).unwrap() {
                logits.extend(half.to_le_bytes());
            }
        };
        keep(&engine);
        while let Some(token) = generation.next_token(&mut engine).unwrap() {
            if !tokens.is_empty() {
                keep(&engine);
            }

            tokens.push(token);
        }

        std::fs::write(out.join(format!("{text}.logits.bf16")), &logits).unwrap();
        let json = serde_json::json!({ "prompt": prompt, "tokens": tokens });
        std::fs::write(out.join(format!("{text}.tokens.json")), json.to_string()).unwrap();
        say!("{text}: {} tokens recorded", tokens.len());
    }
}

/// Feeds a card what a card recorded, each token forced, and compares the logits that choose each token: the kernels
/// of this process's variant against those that recorded.
fn gpu_replay((arguments, pack_path, format): (&[String], &Path, WeightFormat)) {
    let out = PathBuf::from(&arguments[1]);
    let (texts, _, _) = recorded(arguments);
    let mut engine = card_engine((arguments, pack_path, format));
    let mut all = Tally::default();
    for text in &texts {
        let json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(out.join(format!("{text}.tokens.json"))).unwrap(),
        )
        .unwrap();
        let ids = |name: &str| -> Vec<u32> {
            json[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
                .collect()
        };
        let (prompt, tokens) = (ids("prompt"), ids("tokens"));
        let logits = std::fs::read(out.join(format!("{text}.logits.bf16"))).unwrap();
        let mut tally = Tally::default();
        let mut first_different = None;
        let start = std::time::Instant::now();
        let mut generation =
            Generation::start((&mut engine, &prompt, greedy(tokens.len()))).unwrap();
        for (index, &forced) in tokens.iter().enumerate() {
            generation.force(forced);
            let token = generation.next_token(&mut engine).unwrap().unwrap();
            assert_eq!(token, forced);
            let expected = widen(&logits[index * VOCAB * 2..][..VOCAB * 2]);
            let found = card_logits(&engine);
            let (agrees, _) = tally.add((&expected, &found));
            all.add((&expected, &found));
            if !agrees && first_different.is_none() {
                first_different = Some(index);
            }
        }

        say!(
            "{text}: {} prompt tokens, {} answer tokens ({:.1} s): {}; first different top token at {}",
            prompt.len(),
            tokens.len(),
            start.elapsed().as_secs_f64(),
            tally.line(),
            first_different.map_or("none".to_owned(), |index| index.to_string())
        );
    }

    say!("all: {}", all.line());
}

/// Compares the CPU mode with what a card recorded.
fn gpu_compare((arguments, pack, format): (&[String], &Path, WeightFormat)) {
    let out = PathBuf::from(&arguments[1]);
    let (texts, _, _) = recorded(arguments);
    let mut runner = cpu((pack, format, 0));
    let mut all = Tally::default();
    for text in &texts {
        let json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(out.join(format!("{text}.tokens.json"))).unwrap(),
        )
        .unwrap();
        let ids = |name: &str| -> Vec<u32> {
            json[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
                .collect()
        };
        let (prompt, tokens) = (ids("prompt"), ids("tokens"));
        let logits = std::fs::read(out.join(format!("{text}.logits.bf16"))).unwrap();
        let mut tally = Tally::default();
        let mut first_different = None;
        let start = std::time::Instant::now();
        forced_run((&mut runner, &prompt, &tokens), &mut |index, found| {
            let expected = widen(&logits[index * VOCAB * 2..][..VOCAB * 2]);
            let (agrees, _) = tally.add((&expected, found));
            all.add((&expected, found));
            if !agrees && first_different.is_none() {
                first_different = Some(index);
            }
        });
        say!(
            "{text}: {} prompt tokens, {} answer tokens ({:.1} s): {}; first different top token at {}",
            prompt.len(),
            tokens.len(),
            start.elapsed().as_secs_f64(),
            tally.line(),
            first_different.map_or("none".to_owned(), |index| index.to_string())
        );
    }

    say!("all: {}", all.line());
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let pack = option((&arguments, "--pack")).map_or_else(
        || repository().join("models/qwen4-35b-a3b.v2.gravel"),
        PathBuf::from,
    );
    let format = if arguments.iter().any(|argument| argument == "--int8") {
        WeightFormat::Int8Rows
    } else {
        WeightFormat::Bf16
    };
    say!("pack {}, {format:?} dense weights", pack.display());
    match arguments[0].as_str() {
        "reference" => reference((&arguments, &pack, format)),
        "gpu-record" => gpu_record((&arguments, &pack, format)),
        "gpu-compare" => gpu_compare((&arguments, &pack, format)),
        "gpu-positions" => gpu_positions((&arguments, &pack, format)),
        "gpu-replay" => gpu_replay((&arguments, &pack, format)),
        other => panic!("unknown mode {other}"),
    }
}
