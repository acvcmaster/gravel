//! Compares the reference against the Hugging Face goldens under `tests/golden/`.

use std::path::PathBuf;

use super::weights::{read_integers, read_tensor};
use super::{PlainWeights, Precision, ReferenceModel, Shape, Variation};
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

/// BF16: every value at every step must match to the last bit. Other seeds do show single-ulp
/// flips, where torch's fp32 intermediate lands on the other side of a BF16 midpoint. They are not
/// listed here because this fixture has none; see "Where HF and the reference may differ" in the
/// spec before relaxing this.
#[test]
fn matches_the_bf16_golden_exactly() {
    let (logits, layers) = run_fixture("tiny-bf16");
    assert_eq!(logits.differing, 0, "{logits:?}");
    assert_eq!(layers.differing, 0, "{layers:?}");
}

/// Fp32: nothing is rounded to BF16, so only summation order and libm's last bit differ. The bounds
/// are just above what was measured: 2.35e-6 on logits of up to 1.90, 6.8e-6 on layer outputs.
#[test]
fn matches_the_f32_golden() {
    let (logits, layers) = run_fixture("tiny-f32");
    assert!(logits.absolute <= 3e-6, "{logits:?}");
    assert!(layers.absolute <= 1e-5, "{layers:?}");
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

/// The logits of every step of a fixture under a variation.
fn varied_logits((name, variation): (&str, Variation)) -> Vec<f32> {
    let dir = fixture(name);
    let shape = Shape::from_dir(&dir).unwrap();
    let expected = SafetensorsIndex::open(&dir.join("expected")).unwrap();
    let weights = PlainWeights::open((&dir, &shape)).unwrap();
    let mut model = ReferenceModel::load((Box::new(weights), shape)).unwrap();
    model.set_variation(variation);
    let mut state = model.new_state();
    read_integers((&expected, "tokens"))
        .unwrap()
        .iter()
        .flat_map(|token| {
            model
                .step((&mut state, u32::try_from(*token).unwrap()))
                .unwrap()
        })
        .collect()
}

/// Every option that has something to change on this model must change bits, stay close, and give
/// the same bits again for the same seed. The fixtures have no ties and select only 2 experts, whose
/// sum does not depend on order, so `tied_choices` and `expert_order` must not change anything; unit
/// tests in `variation.rs` and `moe.rs` show what they do.
/// Summation order is checked on the fp32 model, where rounding to BF16 cannot absorb it: in 32
/// dimensions it rarely moves a value across a BF16 midpoint.
#[test]
fn variations_are_small_seeded_and_effective() {
    let off = Variation {
        seed: 3,
        ..Variation::default()
    };
    for (name, model, variation, changes) in [
        ("none", "tiny-bf16", off, false),
        (
            "tied",
            "tiny-bf16",
            Variation {
                tied_choices: true,
                ..off
            },
            false,
        ),
        (
            "dot",
            "tiny-f32",
            Variation {
                dot_order: true,
                ..off
            },
            true,
        ),
        (
            "order",
            "tiny-bf16",
            Variation {
                expert_order: true,
                ..off
            },
            false,
        ),
        (
            "partial",
            "tiny-bf16",
            Variation {
                partial_sums: true,
                ..off
            },
            true,
        ),
    ] {
        let plain = varied_logits((model, Variation::default()));
        let varied = varied_logits((model, variation));
        let largest = plain
            .iter()
            .zip(&varied)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        println!("{name}: largest difference {largest}");
        assert_eq!(largest > 0.0, changes, "{name}: {largest}");
        assert!(largest < 0.5, "{name}: {largest}");
        let again = varied_logits((model, variation));
        assert!(
            varied
                .iter()
                .zip(&again)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{name} is not reproducible"
        );
    }
}

/// Saving and restoring between any two tokens must not change a bit, including inside an indexer
/// group. A truncated state must be refused.
#[test]
fn a_restored_state_continues_with_the_same_bits() {
    let dir = fixture("tiny-bf16");
    let shape = Shape::from_dir(&dir).unwrap();
    let expected = SafetensorsIndex::open(&dir.join("expected")).unwrap();
    let weights = PlainWeights::open((&dir, &shape)).unwrap();
    let model = ReferenceModel::load((Box::new(weights), shape)).unwrap();
    let mut plain = model.new_state();
    let mut restored = model.new_state();
    for token in read_integers((&expected, "tokens")).unwrap() {
        let token = u32::try_from(token).unwrap();
        let want = model.step((&mut plain, token)).unwrap();
        let got = model.step((&mut restored, token)).unwrap();
        assert!(
            want.iter()
                .zip(&got)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let saved = model.save_state(&restored);
        assert!(model.restore_state(&saved[..saved.len() - 1]).is_err());
        restored = model.restore_state(&saved).unwrap();
    }
}
