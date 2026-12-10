//! Compares the reference against the Hugging Face goldens under `tests/golden/`.

use std::path::PathBuf;

use super::weights::{read_integers, read_tensor};
use super::{PlainWeights, Precision, ReferenceModel, Shape};
use crate::safetensors::SafetensorsIndex;

/// A fixture's directory.
fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/golden")
        .join(name)
}

/// The largest differences found.
#[derive(Debug, Default, Clone, Copy)]
struct Gap {
    /// The largest absolute difference.
    absolute: f32,
    /// How many values differ at all.
    differing: usize,
    /// How many values were compared.
    total: usize,
    /// The first step with a difference.
    first_step: Option<usize>,
}

impl Gap {
    /// Merges in one comparison.
    fn record(&mut self, (step, expected, actual): (usize, &[f32], &[f32])) {
        assert_eq!(expected.len(), actual.len());
        for (want, got) in expected.iter().zip(actual) {
            let differs = want.to_bits() != got.to_bits();
            if differs && self.first_step.is_none() {
                self.first_step = Some(step);
            }

            self.absolute = self.absolute.max((want - got).abs());
            self.differing += usize::from(differs);
            self.total += 1;
        }
    }
}

/// Runs one fixture, comparing every layer's output, selection and logit at every step.
fn run_fixture(name: &str) -> (Gap, Gap) {
    let dir = fixture(name);
    let shape = Shape::from_dir(&dir).unwrap();
    let expected = SafetensorsIndex::open(&dir.join("expected")).unwrap();
    let tokens = read_integers((&expected, "tokens")).unwrap();
    let logits = read_tensor((&expected, "logits")).unwrap();
    let layer_outputs = read_tensor((&expected, "layer_outputs")).unwrap();
    let selections = read_integers((&expected, "selections_i64")).unwrap();
    let per_step = selections.len() / tokens.len();
    let per_layer = per_step / shape.is_gdn.iter().filter(|gdn| !**gdn).count();

    let weights = PlainWeights::open((&dir, &shape)).unwrap();
    let model = ReferenceModel::load((Box::new(weights), shape.clone())).unwrap();
    let mut state = model.new_state();
    state.enable_trace();

    let mut logit_gap = Gap::default();
    let mut layer_gap = Gap::default();
    let width = shape.stream_width();
    for (step, token) in tokens.iter().enumerate() {
        let got = model
            .step((&mut state, u32::try_from(*token).unwrap()))
            .unwrap();
        let want = &logits.data[step * shape.vocab..(step + 1) * shape.vocab];
        logit_gap.record((step, want, &got));

        let trace = state.trace().unwrap();
        for (layer, output) in trace.layer_outputs.iter().enumerate() {
            let start = (step * shape.layers() + layer) * width;
            let wanted = &layer_outputs.data[start..start + width];
            let differing = wanted
                .iter()
                .zip(output)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            if differing > 0 && shape.precision == Precision::Bf16 {
                println!("{name}: step {step}, layer {layer}: {differing} of {width} differ");
            }

            layer_gap.record((step, wanted, output));
        }

        for (qsa, cells) in trace.selections.iter().enumerate() {
            let start = step * per_step + qsa * per_layer;
            let mut want_cells: Vec<usize> = selections[start..start + per_layer]
                .iter()
                .filter(|cell| **cell >= 0)
                .map(|cell| usize::try_from(*cell).unwrap())
                .collect();
            let mut got_cells = cells.clone();
            want_cells.sort_unstable();
            got_cells.sort_unstable();
            assert_eq!(
                want_cells, got_cells,
                "{name}: step {step}, QSA layer {qsa}"
            );
        }
    }

    println!("{name}: logits {logit_gap:?}");
    println!("{name}: layer outputs {layer_gap:?}");
    (logit_gap, layer_gap)
}

/// BF16: every cast is mirrored, so all but a few values must match to the last bit. What remains
/// are rare near-ties, where torch's fp32 sum lands on the other side of a BF16 rounding boundary
/// from the exact sum here, moving a value by one ulp. `0.0078125` is one ulp in `[1, 2)`.
#[test]
fn matches_the_bf16_golden() {
    let (logits, layers) = run_fixture("tiny-bf16");
    assert!(logits.absolute <= 0.007_812_5, "{logits:?}");
    assert!(layers.absolute <= 0.007_812_5, "{layers:?}");
    assert!(logits.differing * 100 <= logits.total, "{logits:?}");
    assert!(layers.differing * 100 <= layers.total, "{layers:?}");
}

/// Fp32: nothing is rounded, so only the order of summation and libm's last bit differ.
#[test]
fn matches_the_f32_golden() {
    let (logits, layers) = run_fixture("tiny-f32");
    assert!(logits.absolute <= 5e-6, "{logits:?}");
    assert!(layers.absolute <= 2e-5, "{layers:?}");
}

/// Each fixture must select the dtype it was generated with.
#[test]
fn fixtures_declare_their_precision() {
    assert_eq!(
        Shape::from_dir(&fixture("tiny-bf16")).unwrap().precision,
        Precision::Bf16
    );
    assert_eq!(
        Shape::from_dir(&fixture("tiny-f32")).unwrap().precision,
        Precision::F32
    );
}
