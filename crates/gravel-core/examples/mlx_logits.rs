//! KL divergence and top-1 agreement of the MLX engine (Mac pack, `mlx-affine4`) against logits recorded elsewhere, such
//! as the NVFP4 engine on a card (`prompt_logits --bf16 --lengths 16,64,200`, one file per text).
//!
//! ```text
//! cargo run --release -p gravel-core --features mlx --example mlx_logits -- PACK RECORDED_DIR [--lengths 16,64,200]
//!     [--texts chat,mathematics,...]
//! ```
//!
//! With `--reference DIR [--dump DIR]` instead, the BF16 reference's stored logits `DIR/base-{prose,code}-128.bf16` of every position
//! of the first 128 tokens of `tokens.json` are the yardstick, position by position.
//!
//! For each text of `tests/golden/kld-baseline/`, its tokens (from the pack's tokenizer) are fed one at a time, and the
//! logits after each length are compared with `RECORDED_DIR/nvfp4-TEXT.bf16` (BF16 `[lengths, 248320]`): the top token
//! of each, and `KL(recorded || MLX)` in nats with the softmax in `f64`.

#![cfg(all(target_os = "macos", feature = "mlx"))]
#![allow(
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    reason = "an example, which may stop on a bad argument"
)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use gravel_core::apple::MlxModel;
use gravel_model::geometry::VOCAB;
use gravel_model::pack::{Pack, SectionKind};
use gravel_tokenizer::{Tokenizer, TokenizerAssets};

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

/// The pack's tokenizer.
fn tokenizer(pack: &Pack) -> Tokenizer {
    let read = |name: &str| {
        let location = pack.tensor((SectionKind::Blobs, name)).unwrap();
        let mut bytes = vec![0; usize::try_from(location.range.length).unwrap()];
        pack.read((location.range.offset, &mut bytes)).unwrap();
        bytes
    };
    Tokenizer::load(TokenizerAssets {
        tiktoken_model: &read("tiktoken.model"),
        tokenizer_config: &read("tokenizer_config.json"),
    })
    .unwrap()
}

/// `log softmax` in `f64`.
fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let largest = logits.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
    let total: f64 = logits
        .iter()
        .map(|logit| (f64::from(*logit) - f64::from(largest)).exp())
        .sum();
    let log_total = total.ln() + f64::from(largest);
    logits
        .iter()
        .map(|logit| f64::from(*logit) - log_total)
        .collect()
}

/// `KL(p || q)` of two sets of logits.
fn divergence((p, q): (&[f32], &[f32])) -> f64 {
    let (p, q) = (log_softmax(p), log_softmax(q));
    p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum()
}

/// The index of the largest logit.
fn top(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map_or(0, |(index, _)| index)
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str| option((&arguments, name));
    let pack_path = PathBuf::from(&arguments[0]);
    let recorded = PathBuf::from(&arguments[1]);
    let lengths: Vec<usize> = get("--lengths")
        .unwrap_or("16,64,200")
        .split(',')
        .map(|length| length.parse().unwrap())
        .collect();
    let texts: Vec<String> = get("--texts")
        .unwrap_or("chat,mathematics,portuguese,prose,story,table,technical")
        .split(',')
        .map(str::to_owned)
        .collect();
    let tokenizer = tokenizer(&Pack::open(&pack_path).unwrap());
    let started = Instant::now();
    let mut model = MlxModel::open(&pack_path).unwrap();
    say!("loaded in {:.1} s", started.elapsed().as_secs_f64());
    let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/kld-baseline");
    if let Some(reference) = get("--reference") {
        let dump = get("--dump").map(PathBuf::from);
        compare_reference(
            (&mut model, &golden),
            (Path::new(reference), dump.as_deref()),
        );
        return;
    }

    if recorded.as_os_str() == "-" {
        // A quick look: greedy tokens after a prompt.
        let mut tokens =
            tokenizer.encode_text(get("--prompt").unwrap_or("The capital of France is"));
        let mut logits = Vec::new();
        for token in &tokens {
            logits = model.step(*token).unwrap();
        }

        for _ in 0..12 {
            let next = u32::try_from(top(&logits)).unwrap();
            tokens.push(next);
            logits = model.step(next).unwrap();
        }

        say!("{}", tokenizer.decode(&tokens).unwrap());
        return;
    }

    let (mut agree, mut count, mut total_kl) = (0usize, 0usize, 0.0f64);
    say!("text          length  top MLX  top rec  KL");
    for text in &texts {
        let tokens = tokenizer
            .encode_text(&std::fs::read_to_string(golden.join(format!("{text}.txt"))).unwrap());
        let bytes = std::fs::read(recorded.join(format!("nvfp4-{text}.bf16"))).unwrap();
        model.reset().unwrap();
        let longest = lengths.iter().copied().max().unwrap_or(0).min(tokens.len());
        let started = Instant::now();
        let mut kept = 0;
        for (position, token) in tokens[..longest].iter().enumerate() {
            let logits = model.step(*token).unwrap();
            let length = position + 1;
            let Some(slot) = lengths.iter().position(|wanted| *wanted == length) else {
                continue;
            };
            let row = &bytes[slot * VOCAB * 2..][..VOCAB * 2];
            let expected: Vec<f32> = row
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
                .collect();
            let kl = divergence((&expected, &logits));
            let (mine, theirs) = (top(&logits), top(&expected));
            agree += usize::from(mine == theirs);
            count += 1;
            total_kl += kl;
            kept += 1;
            say!("{text:<12} {length:>7} {mine:>8} {theirs:>8}  {kl:.4}");
        }

        say!(
            "{text}: {longest} tokens in {:.1} s ({kept} compared)",
            started.elapsed().as_secs_f64()
        );
    }

    say!(
        "top-1 agreement {agree} of {count} ({:.1}%), mean KL {:.4} nats",
        100.0 * agree as f64 / count.max(1) as f64,
        total_kl / count.max(1) as f64
    );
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

/// Every position of the first 128 tokens of prose and code against the BF16 reference's stored logits.
fn compare_reference(
    (model, golden): (&mut MlxModel, &Path),
    (reference, dump): (&Path, Option<&Path>),
) {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(golden.join("tokens.json")).unwrap())
            .unwrap();
    let (mut agree, mut count, mut total_kl) = (0usize, 0usize, 0.0f64);
    for text in ["prose", "code"] {
        let tokens: Vec<u32> = json[text]
            .as_array()
            .unwrap()
            .iter()
            .take(128)
            .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
            .collect();
        let bytes = std::fs::read(reference.join(format!("base-{text}-128.bf16"))).unwrap();
        model.reset().unwrap();
        let (mut text_agree, mut text_kl) = (0usize, 0.0f64);
        let mut raw: Vec<u8> = Vec::new();
        for (position, token) in tokens.iter().enumerate() {
            let logits = model.step(*token).unwrap();
            if dump.is_some() {
                raw.extend(logits.iter().flat_map(|value| value.to_le_bytes()));
            }

            let expected = widen(&bytes[position * VOCAB * 2..][..VOCAB * 2]);
            let kl = divergence((&expected, &logits));
            text_agree += usize::from(top(&logits) == top(&expected));
            text_kl += kl;
        }

        if let Some(dump) = dump {
            std::fs::write(dump.join(format!("mlx-{text}-128.f32")), &raw).unwrap();
        }

        say!(
            "{text}: top-1 {text_agree} of {} ({:.1}%), mean KL {:.4}",
            tokens.len(),
            100.0 * text_agree as f64 / tokens.len() as f64,
            text_kl / tokens.len() as f64
        );
        agree += text_agree;
        count += tokens.len();
        total_kl += text_kl;
    }

    say!(
        "against the BF16 reference: top-1 {agree} of {count} ({:.1}%), mean KL {:.4} nats",
        100.0 * agree as f64 / count.max(1) as f64,
        total_kl / count.max(1) as f64
    );
}
