//! The real-checkpoint run: slow, needs the NVFP4 download, and writes logit fixtures.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::math::float;
use super::{Nvfp4Weights, ReferenceModel, Shape};

/// A prompt, in ids from the checkpoint's `tiktoken.model` (`tools/golden/encode_prompt.py`).
struct Prompt {
    /// The fixture's name for it.
    name: &'static str,
    /// The text, for the record.
    text: &'static str,
    /// The token ids.
    ids: &'static [u32],
    /// The continuation any sensible model picks, and its text.
    expected: (u32, &'static str),
}

/// The prompts, each with an obvious next token.
const PROMPTS: [Prompt; 3] = [
    Prompt {
        name: "capital",
        text: "The capital of France is",
        ids: &[760, 6511, 314, 9338, 369],
        expected: (PARIS, " Paris"),
    },
    Prompt {
        name: "counting",
        text: "One, two, three, four, five, six,",
        ids: &[3833, 11, 1330, 11, 2250, 11, 2943, 11, 4097, 11, 4590, 11],
        expected: (SEVEN, " seven"),
    },
    Prompt {
        name: "fibonacci",
        text: "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
        ids: &[
            727, 73111, 1393, 1590, 198, 262, 413, 307, 361, 220, 17, 25, 198, 285, 460, 307, 198,
            262, 460,
        ],
        expected: (FIBONACCI, " fibonacci"),
    },
];

/// The id of " Paris".
const PARIS: u32 = 11751;
/// The id of " seven".
const SEVEN: u32 = 7840;
/// The id of " fibonacci", the name the prompt defines.
const FIBONACCI: u32 = 73111;
/// Greedy tokens generated after each prompt.
const GENERATED: usize = 8;
/// How many top logits go in the committed fixture.
const TOP: usize = 100;

/// The repository root.
fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The peak resident memory of this process, from `/proc`.
fn peak_rss_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap()
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|rest| {
            rest.split_whitespace()
                .next()
                .map(|value| value.parse().unwrap())
        })
        .unwrap()
}

/// The indices of the largest values, best first; ties go to the lowest index.
fn top_indices((logits, count): (&[f32], usize)) -> Vec<usize> {
    let mut ranked: Vec<usize> = (0..logits.len()).collect();
    ranked.sort_by(|left, right| logits[*right].total_cmp(&logits[*left]));
    ranked.truncate(count);
    ranked
}

/// Tensors to save: dtype, shape and little-endian bytes.
type Tensors = BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>;

/// Writes a `model.safetensors` that `SafetensorsIndex::open` reads.
fn write_safetensors((dir, tensors): (&Path, &Tensors)) {
    std::fs::create_dir_all(dir).unwrap();
    let mut offset = 0;
    let mut header = serde_json::Map::new();
    for (name, (dtype, shape, bytes)) in tensors {
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + bytes.len()],
            }),
        );
        offset += bytes.len();
    }

    let mut header = serde_json::to_string(&header).unwrap();
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }

    let mut file = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    file.write_all(&u64::try_from(header.len()).unwrap().to_le_bytes())
        .unwrap();
    file.write_all(header.as_bytes()).unwrap();
    for (_, _, bytes) in tensors.values() {
        file.write_all(bytes).unwrap();
    }
}

/// Little-endian bytes of `i64` values.
fn integer_bytes(values: &[i64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Little-endian bytes of `f32` values.
fn float_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Runs the prompts on the real NVFP4 checkpoint. Run it with:
/// `cargo test --release -p gravel-model real_prompts -- --ignored --nocapture`.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "a linear script of a slow, manual run"
)]
#[ignore = "needs the complete NVFP4 checkpoint and about 20 GB of RAM; run in release mode"]
fn real_prompts_continue_plausibly() {
    let dir = repository().join("models/Qwen4-35B-A3B-NVFP4");
    for shard in 1..=11 {
        let name = format!("model-{shard:05}-of-00011.safetensors");
        assert!(
            dir.join(&name).exists(),
            "checkpoint incomplete: {name} is missing"
        );
    }

    let shape = Shape::from_dir(&dir).unwrap();
    let vocab = shape.vocab;
    let started = Instant::now();
    let weights = Nvfp4Weights::open((&dir, &shape)).unwrap();
    let model = ReferenceModel::load((Box::new(weights), shape)).unwrap();
    println!(
        "loaded in {:.1} s, peak RSS {} KiB",
        started.elapsed().as_secs_f32(),
        peak_rss_kib()
    );

    let mut full = Tensors::new();
    let mut top = Tensors::new();
    let mut report = String::new();
    let mut failures = Vec::new();
    for prompt in &PROMPTS {
        let mut state = model.new_state();
        state.enable_trace();
        let mut tokens: Vec<u32> = prompt.ids.to_vec();
        let mut logits_all = Vec::new();
        let mut top_ids = Vec::new();
        let mut top_logits = Vec::new();
        let mut generated = Vec::new();
        let mut routing_ties = 0;
        let run_started = Instant::now();
        let steps = prompt.ids.len() + GENERATED;
        for step in 0..steps {
            let logits = model.step((&mut state, tokens[step])).unwrap();
            routing_ties += state.trace().unwrap().routing_ties;
            let ranked = top_indices((&logits, TOP));
            assert!(
                logits.iter().all(|value| value.is_finite()),
                "non-finite logits"
            );
            top_ids.extend(ranked.iter().map(|index| i64::try_from(*index).unwrap()));
            top_logits.extend(ranked.iter().map(|index| logits[*index]));
            logits_all.extend_from_slice(&logits);
            if tokens.len() == step + 1 {
                let next = u32::try_from(ranked[0]).unwrap();
                generated.push(next);
                tokens.push(next);
                let shown: Vec<(usize, f32)> = ranked
                    .iter()
                    .take(5)
                    .map(|index| (*index, logits[*index]))
                    .collect();
                println!("{}: step {step}: top-5 {shown:?}", prompt.name);
            }

            std::io::stdout().flush().unwrap();
        }

        let seconds = run_started.elapsed().as_secs_f32();
        let first = generated[0];
        writeln!(
            report,
            "{}: {steps} steps in {seconds:.1} s ({:.2} s/token), first token {first} (expected \
             {} {:?}), generated {generated:?}, router ties {routing_ties} of {} decisions",
            prompt.name,
            seconds / float(steps),
            prompt.expected.0,
            prompt.expected.1,
            steps * model.shape().layers(),
        )
        .unwrap();
        if first != prompt.expected.0 {
            failures.push(format!(
                "{:?}: got {first}, wanted {}",
                prompt.text, prompt.expected.0
            ));
        }

        let name = prompt.name;
        let fed: Vec<i64> = tokens[..steps]
            .iter()
            .map(|token| i64::from(*token))
            .collect();
        for tensors in [&mut full, &mut top] {
            tensors.insert(
                format!("{name}.tokens"),
                ("I64", vec![steps], integer_bytes(&fed)),
            );
        }

        full.insert(
            format!("{name}.logits"),
            ("F32", vec![steps, vocab], float_bytes(&logits_all)),
        );
        top.insert(
            format!("{name}.top_ids"),
            ("I64", vec![steps, TOP], integer_bytes(&top_ids)),
        );
        top.insert(
            format!("{name}.top_logits"),
            ("F32", vec![steps, TOP], float_bytes(&top_logits)),
        );
    }

    write_safetensors((
        &repository().join("models/reference-logits/qwen4-35b-a3b-nvfp4"),
        &full,
    ));
    write_safetensors((&repository().join("tests/golden/real-nvfp4"), &top));
    println!("{report}peak RSS {} KiB", peak_rss_kib());
    assert!(
        failures.is_empty(),
        "implausible continuations: {failures:?}"
    );
}
