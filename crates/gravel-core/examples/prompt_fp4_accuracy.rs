//! Compares the logits after a prompt, with the FP4 experts of `--prompt-fp4` off and on, with the CPU reference's.
//!
//! ```text
//! cargo run --release -p gravel-core --example prompt_fp4_accuracy -- REFERENCE_DIR [--pack PATH] [--card N]
//!     [--bf16] [--samples TEXT:LENGTH,...]
//! ```
//!
//! `REFERENCE_DIR` holds the reference's logits of every position of the texts of
//! `tests/golden/kld-baseline/tokens.json`, as `base-TEXT-COUNT.bf16` (BF16 `[COUNT, 248320]`), which
//! `gravel-model`'s example `kld_baseline` writes. A sample `TEXT:LENGTH` feeds the first LENGTH tokens of a text as one
//! prompt through the prompt path and compares the logits of its last token, which choose the next one, with the
//! reference's at that position. Every sample runs on a new sequence, first on an engine with FP4 off, then on one
//! with it on. The figures are printed for each sample and summed up: agreement of the top token, and the mean
//! Kullback-Leibler divergence `KL(reference || engine)` in nats, with softmax in `f64`.

#![allow(
    clippy::cast_precision_loss,
    clippy::unwrap_used,
    reason = "an example, which may stop on a bad argument"
)]

use gravel_core::decode::{
    Engine, EngineConfig, HostRequest, HostWeights, PromptRequest, PromptSize, open_card,
};
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_model::geometry::{LAYERS, VOCAB};
use gravel_model::pack::Pack;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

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
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
        .collect()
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

/// The logits of the last token of a prompt fed as a new sequence.
fn last_logits((engine, tokens): (&mut Engine, &[u32])) -> Vec<f32> {
    engine.begin_sequence().unwrap();
    let pass = engine.prompt_size().unwrap().pass;
    let count = tokens.chunks(pass).count();
    for (index, part) in tokens.chunks(pass).enumerate() {
        let request = PromptRequest {
            tokens: part,
            choose: (index + 1 == count).then_some((Sampling::GREEDY, 0.0)),
        };
        engine.prompt(&request).unwrap();
    }

    engine
        .logits(0)
        .unwrap()
        .iter()
        .map(|half| f32::from_bits(u32::from(*half) << 16))
        .collect()
}

/// One sample's figures for one setting.
#[derive(Clone, Copy, Debug, Default)]
struct Figures {
    /// Whether the top token is the reference's.
    agrees: bool,
    /// `KL(reference || engine)`.
    divergence: f64,
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str| option((&arguments, name));
    let directory = PathBuf::from(&arguments[0]);
    let pack = Pack::open(
        get("--pack")
            .unwrap_or("models/qwen4-35b-a3b.v2.gravel")
            .as_ref(),
    )
    .unwrap();
    let samples: Vec<(String, usize)> = get("--samples")
        .unwrap_or(
            "prose:1024,code:1024,code:1280,code:1536,code:1792,code:2048,code:2304,code:2560",
        )
        .split(',')
        .map(|sample| {
            let (text, length) = sample.split_once(':').unwrap();
            (text.to_owned(), length.parse().unwrap())
        })
        .collect();
    let format = if arguments.iter().any(|argument| argument == "--bf16") {
        WeightFormat::Bf16
    } else {
        WeightFormat::Int8Rows
    };
    let context = open_card(get("--card").map_or(0, |card| card.parse().unwrap())).unwrap();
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
    say!(
        "{}, {format:?} dense weights",
        context.device().name().unwrap()
    );
    let mut logits: Vec<[Vec<f32>; 2]> = vec![[Vec::new(), Vec::new()]; samples.len()];
    for fp4 in [false, true] {
        let prompt = PromptSize {
            chunk: 512,
            pass: 4096,
            ring: 288,
            shortest: 1,
            fp4,
        };
        let config = EngineConfig {
            format,
            prompt: Some(prompt),
            ..EngineConfig::new(32_768)
        };
        let mut engine = Engine::load((&context, &pack, &host, &config)).unwrap();
        for ((text, length), place) in samples.iter().zip(&mut logits) {
            let tokens = text_tokens((text, *length));
            place[usize::from(fp4)] = last_logits((&mut engine, &tokens));
        }
    }

    let mut sums = [(0usize, 0.0f64); 2];
    let mut between = (0usize, 0.0f64);
    for ((text, length), [off, on]) in samples.iter().zip(&logits) {
        let reference = reference_row((&directory, text, length - 1));
        let figures = [off, on].map(|engine| Figures {
            agrees: top(engine) == top(&reference),
            divergence: divergence((&reference, engine)),
        });
        for (sum, one) in sums.iter_mut().zip(figures) {
            sum.0 += usize::from(one.agrees);
            sum.1 += one.divergence;
        }

        let apart = divergence((off, on));
        between.0 += usize::from(top(off) == top(on));
        between.1 += apart;
        say!(
            "{text}:{length}: reference top {}; off top {} KL {:.5}; on top {} KL {:.5}; off against on KL {apart:.5}",
            top(&reference),
            top(off),
            figures[0].divergence,
            top(on),
            figures[1].divergence
        );
    }

    let count = samples.len() as f64;
    for (name, (agree, total)) in ["off", "on"].iter().zip(sums) {
        say!(
            "FP4 {name}: top-1 agrees with the reference in {agree} of {}, mean KL {:.5}",
            samples.len(),
            total / count
        );
    }

    say!(
        "FP4 on against off: top-1 agrees in {} of {}, mean KL {:.5}",
        between.0,
        samples.len(),
        between.1 / count
    );
}
