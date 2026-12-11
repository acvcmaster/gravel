//! Checks on the real checkpoints. They are slow, so they run explicitly.

use std::path::{Path, PathBuf};

use super::{
    BLOCK_ROWS, CANDIDATES, Candidates, ContextState, Dflash, ExpertFormat, FEATURE_WIDTH, Mtp,
    MtpState,
};
use crate::geometry::{HIDDEN, STREAM_WIDTH};
use crate::reference::Precision;
use crate::safetensors::{Dtype, SafetensorsIndex};

/// The repository.
fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Reads tensors that `tools/golden/dflash.py` wrote.
struct Golden(SafetensorsIndex);

impl Golden {
    /// The bytes of a tensor and its dtype.
    fn bytes(&self, name: &str) -> (Vec<u8>, Dtype) {
        let info = self.0.tensor(name).unwrap_or_else(|| panic!("no {name}"));
        let mut bytes = vec![0; info.byte_len];
        self.0.read((name, &mut bytes)).unwrap();
        (bytes, info.dtype)
    }

    /// A floating-point tensor.
    fn floats(&self, name: &str) -> Vec<f32> {
        let (bytes, dtype) = self.bytes(name);
        match dtype {
            Dtype::Bf16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
                .collect(),
            Dtype::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect(),
            other => panic!("{name} is {other:?}"),
        }
    }

    /// An integer tensor.
    fn integers(&self, name: &str) -> Vec<u32> {
        let (bytes, dtype) = self.bytes(name);
        assert_eq!(dtype, Dtype::I32);
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect()
    }
}

/// The error norm relative to the expected values' norm.
fn distance((actual, expected): (&[f32], &[f32])) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let square = |value: f32| f64::from(value) * f64::from(value);
    let error: f64 = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| square(a - b))
        .sum();
    let size: f64 = expected.iter().map(|value| square(*value)).sum();
    (error / size).sqrt()
}

/// What one case gives, in the order of [`PARTS`].
fn run((model, golden, case): (&Dflash, &Golden, &str)) -> [Vec<f32>; 4] {
    let count = golden.integers(&format!("{case}.context"))[0] as usize;
    let start = golden.integers(&format!("{case}.start"))[0] as usize;
    let rows = golden.floats(&format!("{case}.rows"));
    let mut state = ContextState::after(start);
    let mut context = Vec::new();
    for position in 0..count {
        let sign = if (position / 12).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let features: Vec<f32> = rows[position % 12 * FEATURE_WIDTH..][..FEATURE_WIDTH]
            .iter()
            .map(|value| value * sign)
            .collect();
        model.follow((&mut state, &features));
        if position + 1 == count {
            context = model.context(&features);
        }
    }

    let embeddings: Vec<Vec<f32>> = golden
        .floats(&format!("{case}.embeddings"))
        .chunks(HIDDEN)
        .map(<[f32]>::to_vec)
        .collect();
    let mut steps = model.block((&state, &embeddings));
    let hidden = steps.pop().unwrap();
    let ids = golden.integers(&format!("{case}.candidates"));
    let unary = golden.floats(&format!("{case}.unary"));
    let anchor = golden.integers(&format!("{case}.anchor"))[0];
    let scores = (0..BLOCK_ROWS - 1)
        .flat_map(|slot| {
            let candidates = Candidates {
                ids: ids[slot * CANDIDATES..][..CANDIDATES].to_vec(),
                values: unary[slot * CANDIDATES..][..CANDIDATES].to_vec(),
            };
            let before = match slot.checked_sub(1) {
                Some(slot) => ids[slot * CANDIDATES..][..CANDIDATES].to_vec(),
                None => vec![anchor; CANDIDATES],
            };
            model
                .scores((&hidden[slot + 1], &before, &candidates))
                .concat()
        })
        .map(|score| {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "scores are compared in fp32"
            )]
            let score = score as f32;
            score
        })
        .collect();
    let layers = steps.iter().flatten().flatten().copied().collect();
    [context, layers, hidden.concat(), scores]
}

/// The golden file's names for what [`run`] returns.
const PARTS: [&str; 4] = ["context", "layers", "hidden", "scores"];

#[test]
#[ignore = "needs models/Qwen4-35B-A3B-Dflash2, takes about a minute"]
fn dflash_matches_the_published_implementation() {
    let golden = Golden(SafetensorsIndex::open(&repository().join("tests/golden/dflash")).unwrap());
    let directory = repository().join("models/Qwen4-35B-A3B-Dflash2");
    for (precision, name) in [(Precision::F32, "f32"), (Precision::Bf16, "bf16")] {
        let model = Dflash::load((&directory, precision)).unwrap();
        for case in ["short", "long"] {
            for (part, actual) in PARTS.iter().zip(run((&model, &golden, case))) {
                let exact = golden.floats(&format!("{case}.f32.{part}"));
                let error = distance((&actual, &exact));
                let theirs = distance((&golden.floats(&format!("{case}.{name}.{part}")), &exact));
                println!("{case} {name} {part}: {error:.2e}, theirs {theirs:.2e}");
                // In fp32 only the order of sums differs. In BF16 both round, in different places.
                let limit = if precision == Precision::F32 {
                    2e-5
                } else {
                    1.25 * theirs
                };
                assert!(
                    error < limit,
                    "{case} {name} {part}: {error:e} is above {limit:e}"
                );
            }
        }
    }
}

/// The streams and the hidden rows that the MTP layer gives for the golden inputs, and the rows whose router had a
/// tie at the cut.
fn run_mtp((model, golden): (&Mtp, &Golden)) -> ([Vec<f32>; 2], Vec<usize>) {
    let mut state = MtpState::default();
    let (mut streams, mut hidden, mut tied) = (Vec::new(), Vec::new(), Vec::new());
    let before = golden.floats("in.streams");
    let embeddings = golden.floats("in.embeddings");
    let rows = before.chunks(STREAM_WIDTH).zip(embeddings.chunks(HIDDEN));
    for (row, (before, embedding)) in rows.enumerate() {
        let step = model.step((&mut state, before, embedding)).unwrap();
        streams.extend(step.streams);
        hidden.extend(step.hidden);
        if step.routing.tied {
            tied.push(row);
        }
    }

    ([streams, hidden], tied)
}

/// The rows of `values` that are not in `left_out`.
fn without((values, width, left_out): (&[f32], usize, &[usize])) -> Vec<f32> {
    values
        .chunks(width)
        .enumerate()
        .filter(|(row, _)| !left_out.contains(row))
        .flat_map(|(_, values)| values.to_vec())
        .collect()
}

#[test]
#[ignore = "needs models/Qwen4-35B-A3B-NVFP4"]
fn mtp_matches_transformers() {
    let golden = Golden(SafetensorsIndex::open(&repository().join("tests/golden/mtp")).unwrap());
    let directory = repository().join("models/Qwen4-35B-A3B-NVFP4");
    for (precision, format, name) in [
        (Precision::F32, ExpertFormat::Bf16, "f32"),
        (Precision::Bf16, ExpertFormat::Bf16, "bf16"),
        (Precision::F32, ExpertFormat::Nvfp4, "f32"),
    ] {
        let model = Mtp::load((&directory, format, precision)).unwrap();
        let (parts, tied) = run_mtp((&model, &golden));
        // `torch.topk` leaves a tie undefined and the reference takes the lowest expert, so such a row can run other
        // experts and says nothing about the rounding. Seen once in these rows.
        assert!(tied.len() <= 2, "{} tied rows", tied.len());
        let shapes = [("streams", STREAM_WIDTH), ("hidden", HIDDEN)];
        for ((part, width), actual) in shapes.into_iter().zip(parts) {
            let rows = |values: &[f32]| without((values, width, &tied));
            let exact = rows(&golden.floats(&format!("f32.{part}")));
            let error = distance((&rows(&actual), &exact));
            let theirs = rows(&golden.floats(&format!("{name}.{part}")));
            let theirs = distance((&theirs, &exact));
            println!(
                "{precision:?} {format:?} {part}: {error:.2e}, theirs {theirs:.2e}, tied {tied:?}"
            );
            // The rounded experts may move the output by much more than BF16 does, but not change it altogether.
            let limit = match (format, precision) {
                (ExpertFormat::Nvfp4, _) => 0.15,
                (_, Precision::F32) => 2e-5,
                (_, Precision::Bf16) => 1.25 * theirs,
            };
            assert!(error < limit, "{part}: {error:e} is above {limit:e}");
        }
    }
}
