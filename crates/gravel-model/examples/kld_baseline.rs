//! Measures how far harmless rounding changes move the real model; see "KLD baseline for rounding
//! noise" in `docs/plan.md`, and `main` for the modes.

#![allow(clippy::unwrap_used, reason = "a measurement tool fails by panicking")]

use gravel_model::reference::{Nvfp4Weights, ReferenceModel, Shape, State, Trace, Variation};
use gravel_model::safetensors::SafetensorsIndex;
use std::fs::File;
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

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

/// The variation called `name` on the command line.
fn variation((name, seed): (&str, u64)) -> Variation {
    let mut variation = Variation {
        seed,
        ..Variation::default()
    };
    let all = ["all", "rounding"].contains(&name);
    variation.tied_choices = name == "all" || name == "ties";
    variation.dot_order = all || name == "dots";
    variation.expert_order = all || name == "order";
    variation.partial_sums = all || name == "partials";
    assert!(
        [
            "all", "rounding", "ties", "dots", "order", "partials", "none"
        ]
        .contains(&name),
        "unknown variation {name}"
    );
    variation
}

/// A sequence that can stop after a time limit and continue in another process.
struct Session {
    /// The model, with its variation set.
    model: ReferenceModel,
    /// The sequence so far.
    state: State,
    /// Where an interrupted state is kept.
    saved: PathBuf,
    /// When to stop.
    deadline: Instant,
}

impl Session {
    /// Loads the model and continues from a saved state, if there is one.
    fn open((run, stem, variation): (&Run, &str, Variation)) -> Self {
        let limit = std::env::var("BASELINE_SECONDS").map_or(2100, |text| text.parse().unwrap());
        let deadline = Instant::now() + Duration::from_secs(limit);
        let mut model = load();
        model.set_variation(variation);
        let saved = run.output.join(format!("{stem}.state"));
        let state = if saved.exists() {
            model
                .restore_state(&std::fs::read(&saved).unwrap())
                .unwrap()
        } else {
            model.new_state()
        };
        Self {
            model,
            state,
            saved,
            deadline,
        }
    }

    /// Saves the state and ends the process with status 3, if the time is up or a file called
    /// `pause` exists in the output directory. Output is written without buffering, so it is
    /// complete up to this token.
    fn stop_if_late(&self) {
        if Instant::now() < self.deadline && !self.saved.with_file_name("pause").exists() {
            return;
        }

        let part = self.saved.with_extension("state-part");
        std::fs::write(&part, self.model.save_state(&self.state)).unwrap();
        std::fs::rename(part, &self.saved).unwrap();
        std::process::exit(3);
    }
}

/// Opens a partial result for appending, after cutting it to the `keep` bytes that belong to the
/// saved state. Anything after them was written by a process that died, and will be written again.
fn continue_file((path, keep): (&Path, u64)) -> File {
    let mut file = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .unwrap();
    assert!(
        file.metadata().unwrap().len() >= keep,
        "{} is shorter than the saved state",
        path.display()
    );
    file.set_len(keep).unwrap();
    file.seek(SeekFrom::End(0)).unwrap();
    file
}

/// The bytes of a file's first `lines` lines; 0 for a file that does not exist.
fn length_of_lines((path, lines): (&Path, usize)) -> u64 {
    std::fs::read_to_string(path).map_or(0, |text| {
        text.split_inclusive('\n')
            .take(lines)
            .map(|line| line.len() as u64)
            .sum()
    })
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
    let mut session = Session::open((run, &stem, Variation::default()));
    session.state.enable_trace();
    let start = session.state.position();
    let logits_bytes = (start * session.model.shape().vocab * 2) as u64;
    let mut logits_file = continue_file((&logits_part, logits_bytes));
    let mut routing_file = continue_file((&routing_part, length_of_lines((&routing_part, start))));
    for (position, token) in run.tokens.iter().enumerate().skip(start) {
        session.stop_if_late();
        let logits = session.model.step((&mut session.state, *token)).unwrap();
        assert!(
            logits
                .iter()
                .all(|value| value.to_bits().trailing_zeros() >= 16),
            "logits are not BF16"
        );
        let bytes: Vec<u8> = logits
            .iter()
            .flat_map(|value| {
                let [_, _, low, high] = value.to_le_bytes();
                [low, high]
            })
            .collect();
        logits_file.write_all(&bytes).unwrap();
        let trace = session.state.trace().unwrap();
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

    std::fs::rename(routing_part, routing_path).unwrap();
    std::fs::rename(logits_part, logits_path).unwrap();
    let _ = std::fs::remove_file(session.saved);
}

/// The bytes of one token's streams after every layer, in BF16.
fn streams_bytes(model: &ReferenceModel) -> usize {
    model.shape().layers() * model.shape().stream_width() * 2
}

/// The unchanged run again, storing the streams after every layer as BF16 `[tokens, layers, width]`.
fn streams(run: &Run) {
    let stem = format!("{}-streams", run.base());
    let Some((part, path)) = run.pending(&format!("{stem}.bf16")) else {
        return;
    };
    let mut session = Session::open((run, &stem, Variation::default()));
    session.state.enable_trace();
    let start = session.state.position();
    let mut output = continue_file((&part, (start * streams_bytes(&session.model)) as u64));
    for token in run.tokens.iter().skip(start) {
        session.stop_if_late();
        session.model.step((&mut session.state, *token)).unwrap();
        let layers = &session.state.trace().unwrap().layer_outputs;
        let bytes: Vec<u8> = layers
            .iter()
            .flatten()
            .flat_map(|value| {
                assert!(
                    value.to_bits().trailing_zeros() >= 16,
                    "streams are not BF16"
                );
                let [_, _, low, high] = value.to_le_bytes();
                [low, high]
            })
            .collect();
        output.write_all(&bytes).unwrap();
    }

    std::fs::rename(part, path).unwrap();
    let _ = std::fs::remove_file(session.saved);
}

/// What [`streams`] and [`base`] stored about the unchanged run's layers.
struct Layers {
    /// The stored streams.
    streams: File,
    /// Each token's expert set per layer, in ascending order.
    experts: Vec<Vec<Vec<u64>>>,
}

impl Layers {
    /// Opens the stored layers at a position, or returns `None` if [`streams`] has not run.
    fn open((run, position, model): (&Run, usize, &ReferenceModel)) -> Option<Self> {
        let path = run.output.join(format!("{}-streams.bf16", run.base()));
        let mut streams = File::open(path).ok()?;
        streams
            .seek(SeekFrom::Start((position * streams_bytes(model)) as u64))
            .unwrap();
        let routing = run.output.join(format!("{}.routing.jsonl", run.base()));
        let experts = std::fs::read_to_string(routing)
            .unwrap()
            .lines()
            .map(|line| {
                let row: serde_json::Value = serde_json::from_str(line).unwrap();
                let layers: Vec<Vec<(u64, f32)>> =
                    serde_json::from_value(row["routing"].clone()).unwrap();
                layers
                    .iter()
                    .map(|layer| layer.iter().map(|(expert, _)| *expert).collect())
                    .collect()
            })
            .collect();
        Some(Self { streams, experts })
    }

    /// For each layer, `|varied - reference| / |reference|` over all stream values, and whether the
    /// layer chose another expert set.
    fn compare(&mut self, (position, trace): (usize, &Trace)) -> (Vec<f64>, Vec<bool>) {
        let drift = trace
            .layer_outputs
            .iter()
            .map(|varied| {
                let mut bytes = vec![0; varied.len() * 2];
                self.streams.read_exact(&mut bytes).unwrap();
                let (mut difference, mut norm) = (0.0, 0.0);
                for (pair, value) in bytes.as_chunks::<2>().0.iter().zip(varied) {
                    let reference = f64::from(f32::from_le_bytes([0, 0, pair[0], pair[1]]));
                    difference += (f64::from(*value) - reference).powi(2);
                    norm += reference.powi(2);
                }

                (difference / norm).sqrt()
            })
            .collect();
        let changed = trace
            .routing
            .iter()
            .zip(&self.experts[position])
            .map(|(varied, reference)| {
                !varied
                    .iter()
                    .map(|(expert, _)| *expert as u64)
                    .eq(reference.iter().copied())
            })
            .collect();
        (drift, changed)
    }
}

/// A varied run: compares each token's logits with the unchanged run's, and its layers too if
/// [`streams`] has stored them.
fn vary((run, name, seed): (&Run, &str, u64)) {
    let stem = format!("{name}-{seed}-{}-{}", run.text, run.tokens.len());
    let Some((part, path)) = run.pending(&format!("{stem}.jsonl")) else {
        return;
    };
    let mut session = Session::open((run, &stem, variation((name, seed))));
    let start = session.state.position();
    let mut bytes = vec![0; session.model.shape().vocab * 2];
    let mut stored = File::open(run.output.join(format!("{}.bf16", run.base()))).unwrap();
    stored
        .seek(SeekFrom::Start((start * bytes.len()) as u64))
        .unwrap();
    let mut output = continue_file((&part, length_of_lines((&part, start))));
    let mut layers = Layers::open((run, start, &session.model));
    if layers.is_some() {
        session.state.enable_trace();
    }

    for (position, token) in run.tokens.iter().enumerate().skip(start) {
        session.stop_if_late();
        let varied = session.model.step((&mut session.state, *token)).unwrap();
        stored.read_exact(&mut bytes).unwrap();
        let reference: Vec<f32> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f32::from_le_bytes([0, 0, pair[0], pair[1]]))
            .collect();
        let mut line = compare((position, &reference, &varied));
        if let Some(layers) = &mut layers {
            let (drift, changed) = layers.compare((position, session.state.trace().unwrap()));
            line["drift"] = serde_json::json!(drift);
            line["experts_changed"] = serde_json::json!(changed);
        }

        writeln!(output, "{line}").unwrap();
    }

    std::fs::rename(part, path).unwrap();
    let _ = std::fs::remove_file(session.saved);
}

/// One token's comparison, as a JSON object.
fn compare((position, reference, varied): (usize, &[f32], &[f32])) -> serde_json::Value {
    let (first, second) = top_two(reference);
    let pairs = || reference.iter().zip(varied);
    serde_json::json!({
        "position": position,
        "kld": divergence((reference, varied)),
        "top1": first,
        "varied_top1": top_two(varied).0,
        "margin": reference[first] - reference[second],
        "top1_probability": log_probabilities(reference)[first].exp(),
        "differing": pairs().filter(|(a, b)| a.to_bits() != b.to_bits()).count(),
        "largest_difference": pairs().map(|(a, b)| (a - b).abs()).fold(0.0, f32::max),
    })
}

/// `verify [STEPS]` compares with the stored real logits.
///
/// `base TEXT TOKENS OUTPUT_DIR` runs the unchanged reference, `streams TEXT TOKENS OUTPUT_DIR` runs it
/// again to store the streams after each layer, and
/// `vary TEXT TOKENS OUTPUT_DIR VARIATION SEED` compares a variation with it. `VARIATION` is `ties`,
/// `dots`, `order`, `partials`, `all` of them, `rounding` (all but `ties`, which kernels must not
/// change) or `none`. Finished results are skipped. A run that takes more
/// than `BASELINE_SECONDS` (2100) saves its state and ends with status 3, and the same command
/// continues it. Creating a file called `pause` in `OUTPUT_DIR` does the same at the next token. Needs 10 GB of RAM.
fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.first().map(String::as_str) {
        Some("verify") => verify(arguments.get(1).map_or(usize::MAX, |n| n.parse().unwrap())),
        Some("base") => base(&Run::parse(&arguments[1..])),
        Some("streams") => streams(&Run::parse(&arguments[1..])),
        Some("vary") => vary((
            &Run::parse(&arguments[1..]),
            &arguments[4],
            arguments[5].parse().unwrap(),
        )),
        _ => panic!("the first argument must be verify, base, streams or vary"),
    }
}
