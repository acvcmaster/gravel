//! Checks on the real checkpoints. They are slow, so they run explicitly.

use std::path::{Path, PathBuf};

use super::{BLOCK_ROWS, CANDIDATES, Candidates, ContextState, Dflash, FEATURE_WIDTH};
use crate::geometry::HIDDEN;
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
