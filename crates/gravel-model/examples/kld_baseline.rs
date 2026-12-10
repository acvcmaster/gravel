//! Measures how far harmless rounding changes move the real model; see "KLD baseline for rounding
//! noise" in `docs/plan.md`, and `main` for the modes.

#![allow(clippy::unwrap_used, reason = "a measurement tool fails by panicking")]

use gravel_model::reference::{Nvfp4Weights, ReferenceModel, Shape, Variation};
use gravel_model::safetensors::SafetensorsIndex;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The repository root.
fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Loads the real model.
fn load() -> ReferenceModel {
    let dir = repository().join("models/Qwen4-35B-A3B-NVFP4");
    let shape = Shape::from_dir(&dir).unwrap();
    let weights = Nvfp4Weights::open((&dir, &shape)).unwrap();
    ReferenceModel::load((Box::new(weights), shape)).unwrap()
}

/// Reruns the prompts of the real fixture and requires every logit to have the stored bits.
fn verify(steps: usize) {
    let stored = repository().join("models/reference-logits/qwen4-35b-a3b-nvfp4");
    let stored = SafetensorsIndex::open(&stored).unwrap();
    let model = load();
    let vocab = model.shape().vocab;
    for prompt in ["capital", "counting", "fibonacci"] {
        let name = format!("{prompt}.tokens");
        let mut bytes = vec![0; stored.tensor(&name).unwrap().byte_len];
        stored.read((&name, &mut bytes)).unwrap();
        let tokens: Vec<u32> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| u32::try_from(i64::from_le_bytes(*word)).unwrap())
            .take(steps)
            .collect();
        let mut state = model.new_state();
        let started = Instant::now();
        let mut differing = 0;
        for (step, token) in tokens.iter().enumerate() {
            let logits = model.step((&mut state, *token)).unwrap();
            let mut want = vec![0; vocab * 4];
            let name = format!("{prompt}.logits");
            stored
                .read_range((&name, step * want.len(), &mut want))
                .unwrap();
            differing += logits
                .iter()
                .zip(want.as_chunks::<4>().0)
                .filter(|(got, want)| got.to_le_bytes() != **want)
                .count();
        }

        let seconds = started.elapsed().as_secs_f64();
        writeln!(
            std::io::stdout().lock(),
            "{prompt}: {} steps in {seconds:.1} s, {differing} of {} logits differ",
            tokens.len(),
            tokens.len() * vocab
        )
        .unwrap();
        assert_eq!(differing, 0, "the reference no longer reproduces {prompt}");
    }
}

/// One run's inputs and outputs.
struct Run {
    /// `prose` or `code`.
    text: String,
    /// The tokens to feed.
    tokens: Vec<u32>,
    /// Where results go.
    output: PathBuf,
}

impl Run {
    /// Reads `TEXT TOKENS OUTPUT_DIR`.
    fn parse(arguments: &[String]) -> Self {
        let file = repository().join("tests/golden/kld-baseline/tokens.json");
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
        let count: usize = arguments[1].parse().unwrap();
        let tokens: Vec<u32> = json[&arguments[0]]
            .as_array()
            .unwrap()
            .iter()
            .take(count)
            .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(tokens.len(), count, "the text is too short");
        Self {
            text: arguments[0].clone(),
            tokens,
            output: PathBuf::from(&arguments[2]),
        }
    }

    /// A result's path, or `None` if a previous run finished it. A result is written under a
    /// temporary name and renamed at the end.
    fn pending(&self, name: &str) -> Option<(PathBuf, PathBuf)> {
        std::fs::create_dir_all(&self.output).unwrap();
        let path = self.output.join(name);
        (!path.exists()).then(|| (self.output.join(format!("{name}.part")), path))
    }

    /// The stem of the unchanged run's files.
    fn base(&self) -> String {
        format!("base-{}-{}", self.text, self.tokens.len())
    }
}

/// The two largest values' indices, best first; ties go to the lowest index.
fn top_two(logits: &[f32]) -> (usize, usize) {
    let mut best = (0, 1);
    if logits[1] > logits[0] {
        best = (1, 0);
    }

    for (index, value) in logits.iter().enumerate().skip(2) {
        if *value > logits[best.0] {
            best = (index, best.0);
            continue;
        }

        if *value > logits[best.1] {
            best.1 = index;
        }
    }

    best
}

/// The log-softmax in `f64`.
fn log_probabilities(logits: &[f32]) -> Vec<f64> {
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let shifted: Vec<f64> = logits
        .iter()
        .map(|value| f64::from(*value) - f64::from(maximum))
        .collect();
    let total: f64 = shifted.iter().map(|value| value.exp()).sum();
    shifted.iter().map(|value| value - total.ln()).collect()
}

/// `KL(reference || varied)` in nats, over the whole vocabulary.
fn divergence((reference, varied): (&[f32], &[f32])) -> f64 {
    log_probabilities(reference)
        .into_iter()
        .zip(log_probabilities(varied))
        .map(|(p, q)| p.exp() * (p - q))
        .sum()
}

/// The unchanged run: stores the logits as BF16 and the routing as `route_trace` does.
fn base(run: &Run) {
    let stem = run.base();
    let Some((logits_part, logits_path)) = run.pending(&format!("{stem}.bf16")) else {
        return;
    };
    let (routing_part, routing_path) = (
        run.output.join(format!("{stem}.routing.part")),
        run.output.join(format!("{stem}.routing.jsonl")),
    );
    let model = load();
    let mut state = model.new_state();
    state.enable_trace();
    let mut logits_file = std::io::BufWriter::new(std::fs::File::create(&logits_part).unwrap());
    let mut routing_file = std::fs::File::create(&routing_part).unwrap();
    for (position, token) in run.tokens.iter().enumerate() {
        let logits = model.step((&mut state, *token)).unwrap();
        for value in &logits {
            assert_eq!(value.to_bits() & 0xffff, 0, "logits are not BF16");
            logits_file.write_all(&value.to_le_bytes()[2..]).unwrap();
        }

        let trace = state.trace().unwrap();
        let line = serde_json::json!({
            "sequence": run.text,
            "position": position,
            "token": token,
            "top1": top_two(&logits).0,
            "routing": trace.routing,
            "routing_ties": trace.routing_ties,
        });
        writeln!(routing_file, "{line}").unwrap();
    }

    logits_file.flush().unwrap();
    std::fs::rename(routing_part, routing_path).unwrap();
    std::fs::rename(logits_part, logits_path).unwrap();
}

/// A varied run: compares each token's logits with the unchanged run's.
fn vary((run, name, seed): (&Run, &str, u64)) {
    let off = Variation {
        seed,
        ..Variation::default()
    };
    let variation = match name {
        "ties" => Variation {
            tied_choices: true,
            ..off
        },
        "dots" => Variation {
            dot_order: true,
            ..off
        },
        "order" => Variation {
            expert_order: true,
            ..off
        },
        "partials" => Variation {
            partial_sums: true,
            ..off
        },
        "all" => Variation {
            seed,
            tied_choices: true,
            dot_order: true,
            expert_order: true,
            partial_sums: true,
        },
        "none" => off,
        _ => panic!("unknown variation {name}"),
    };
    let stem = format!("{name}-{seed}-{}-{}", run.text, run.tokens.len());
    let Some((part, path)) = run.pending(&format!("{stem}.jsonl")) else {
        return;
    };
    let mut model = load();
    model.set_variation(variation);
    let mut state = model.new_state();
    let mut stored = std::fs::File::open(run.output.join(format!("{}.bf16", run.base()))).unwrap();
    let mut output = std::fs::File::create(&part).unwrap();
    let mut bytes = vec![0; model.shape().vocab * 2];
    for (position, token) in run.tokens.iter().enumerate() {
        let varied = model.step((&mut state, *token)).unwrap();
        stored.read_exact(&mut bytes).unwrap();
        let reference: Vec<f32> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f32::from_le_bytes([0, 0, pair[0], pair[1]]))
            .collect();
        let (first, second) = top_two(&reference);
        let varied_first = top_two(&varied).0;
        let differing = reference
            .iter()
            .zip(&varied)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let largest = reference
            .iter()
            .zip(&varied)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        let line = serde_json::json!({
            "position": position,
            "kld": divergence((&reference, &varied)),
            "top1": first,
            "varied_top1": varied_first,
            "margin": reference[first] - reference[second],
            "top1_probability": log_probabilities(&reference)[first].exp(),
            "differing": differing,
            "largest_difference": largest,
        });
        writeln!(output, "{line}").unwrap();
    }

    std::fs::rename(part, path).unwrap();
}

/// `verify [STEPS]` compares with the stored real logits.
///
/// `base TEXT TOKENS OUTPUT_DIR` runs the unchanged reference, and
/// `vary TEXT TOKENS OUTPUT_DIR VARIATION SEED` compares a variation with it. `VARIATION` is `ties`,
/// `dots`, `order`, `partials`, `all` or `none`. Finished results are skipped, so a script can be
/// interrupted and run again. Needs 10 GB of RAM.
fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.first().map(String::as_str) {
        Some("verify") => verify(arguments.get(1).map_or(usize::MAX, |n| n.parse().unwrap())),
        Some("base") => base(&Run::parse(&arguments[1..])),
        Some("vary") => vary((
            &Run::parse(&arguments[1..]),
            &arguments[4],
            arguments[5].parse().unwrap(),
        )),
        _ => panic!("the first argument must be verify, base or vary"),
    }
}
