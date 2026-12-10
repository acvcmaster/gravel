//! Parity of the linear layers with exact sums over the real weights and their real inputs.
//!
//! # Tolerances
//!
//! FP32 output is checked against the exact `f64` sum with the bound of `tests/parity.rs`,
//! `(additions + 18) * 2^-24 * sum_k |w_k * x_k|`, where the additions are the tensor core steps of a
//! tile, whatever number of warps shares them. BF16 output must be the BF16 rounding of some value
//! within that bound of the exact sum.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(clippy::print_stdout, reason = "tests report their measured errors")]

mod dense_support;

use dense_support::{
    Card, Case, PREFIX, TOKENS, cards, collect_final, collect_layer, fetch, real, to_bf16, ulps,
    vectors,
};
use gravel_kernels::dense::{
    Activations, DenseKernels, Linear, LinearShape, Output, Product, RowRange, Uploader,
    WeightFormat,
};
use gravel_kernels::fixture::{
    Rng, bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits,
};
use gravel_model::reference::{Matrix, Weights as _};
use gravel_sys::cuda::DeviceBuffer;

/// The unit roundoff of FP32.
const FP32_ROUNDOFF: f64 = 1.0 / 16_777_216.0;
/// Layers with a GDN, the PLE, a QSA, and the last one.
const LAYERS: [usize; 4] = [0, 1, 3, 39];
/// Both formats.
const FORMATS: [WeightFormat; 2] = [WeightFormat::Bf16, WeightFormat::Int8Rows];

/// The int8 rounding rule in scalar form: codes `[rows, cols]` and one scale per row.
#[expect(clippy::cast_possible_truncation, reason = "codes are clamped to i8")]
fn round_rows(matrix: &Matrix) -> (Vec<i8>, Vec<f32>) {
    let scales: Vec<f32> = matrix
        .rows_iter()
        .map(|row| row.iter().fold(0f32, |most, value| most.max(value.abs())) / 127.0)
        .collect();
    let codes = matrix
        .rows_iter()
        .zip(&scales)
        .flat_map(|(row, scale)| {
            row.iter().map(move |value| match *scale {
                0.0 => 0,
                scale => (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8,
            })
        })
        .collect();
    (codes, scales)
}

/// The matrix a format really multiplies by, in `f64`.
fn effective((matrix, format): (&Matrix, WeightFormat)) -> Vec<f64> {
    match format {
        WeightFormat::Bf16 => matrix.data.iter().map(|value| f64::from(*value)).collect(),
        WeightFormat::Int8Rows => {
            let (codes, scales) = round_rows(matrix);
            codes
                .chunks_exact(matrix.cols)
                .zip(scales)
                .flat_map(|(row, scale)| {
                    row.iter()
                        .map(move |code| f64::from(*code) * f64::from(scale))
                })
                .collect()
        }
    }
}

/// Exact sums and the sums of magnitudes, `[tokens, rows]`, computed on several threads.
fn exact((weights, cols, inputs): (&[f64], usize, &[f32])) -> Vec<(f64, f64)> {
    let tokens: Vec<Vec<f64>> = inputs
        .chunks_exact(cols)
        .map(|token| token.iter().map(|value| f64::from(*value)).collect())
        .collect();
    std::thread::scope(|scope| {
        let jobs: Vec<_> = tokens
            .iter()
            .map(|token| {
                scope.spawn(move || {
                    weights
                        .chunks_exact(cols)
                        .map(|row| {
                            row.iter()
                                .zip(token)
                                .fold((0.0, 0.0), |(sum, mass), (w, x)| {
                                    (sum + w * x, mass + (w * x).abs())
                                })
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        jobs.into_iter()
            .flat_map(|job| job.join().unwrap())
            .collect()
    })
}

/// What a comparison found.
#[derive(Default)]
struct Worst {
    /// The largest FP32 error in units of its bound.
    ratio: f64,
    /// FP32 values compared.
    count: usize,
    /// BF16 values off by one step from the rounded exact sum.
    one_ulp: usize,
    /// BF16 values compared.
    rounded: usize,
}

impl Worst {
    /// Checks FP32 outputs.
    fn check_f32(
        &mut self,
        (label, actual, expected, steps): (&str, &[f32], &[(f64, f64)], usize),
    ) {
        assert_eq!(actual.len(), expected.len());
        for (index, (value, (sum, mass))) in actual.iter().zip(expected).enumerate() {
            let allowed = bound((steps, *mass));
            let error = (f64::from(*value) - sum).abs();
            assert!(
                error <= allowed,
                "{label}: output {index} is {value}, not {sum}"
            );
            self.count += 1;
            if allowed > 0.0 {
                self.ratio = self.ratio.max(error / allowed);
            }
        }
    }

    /// Checks BF16 outputs.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "comparing after rounding is the point"
    )]
    fn check_bf16(
        &mut self,
        (label, actual, expected, steps): (&str, &[u16], &[(f64, f64)], usize),
    ) {
        for (index, (bits, (sum, mass))) in actual.iter().zip(expected).enumerate() {
            let allowed = bound((steps, *mass));
            let low = f32_to_bf16_bits((sum - allowed) as f32);
            let high = f32_to_bf16_bits((sum + allowed) as f32);
            let value = bf16_bits_to_f32(*bits);
            assert!(
                bf16_bits_to_f32(low) <= value && value <= bf16_bits_to_f32(high),
                "{label}: output {index} is {value}, not {sum}"
            );
            self.rounded += 1;
            self.one_ulp += usize::from(ulps((*bits, f32_to_bf16_bits(*sum as f32))) > 0);
        }
    }

    /// Prints the result.
    fn finish(&self, label: &str) {
        println!(
            "{label}: {} FP32 values, worst {:.3} of the bound; {} of {} BF16 values differ from the rounded exact sum",
            self.count, self.ratio, self.one_ulp, self.rounded
        );
    }
}

/// The allowed FP32 error of one output.
fn bound((steps, mass): (usize, f64)) -> f64 {
    #[expect(clippy::cast_precision_loss, reason = "step counts are small")]
    let rounds = (steps + 18) as f64;
    rounds * FP32_ROUNDOFF * mass
}

/// A card with the kernels and an uploader with a small staging buffer, so uploads take many parts.
struct Dense {
    /// The card.
    card: Card,
    /// The kernels.
    kernels: DenseKernels,
    /// The uploader.
    uploader: Uploader,
}

/// Opens both cards.
fn dense() -> Vec<Dense> {
    cards()
        .into_iter()
        .map(|card| {
            let kernels = DenseKernels::load(&card.context).unwrap();
            let uploader = Uploader::new((&card.context, &kernels, 3 << 20)).unwrap();
            Dense {
                card,
                kernels,
                uploader,
            }
        })
        .collect()
}

impl Dense {
    /// Uploads a weight. The buffer keeps it alive.
    fn upload(
        &self,
        (rows, cols, bytes, format): (usize, usize, &[u8], WeightFormat),
    ) -> (DeviceBuffer, Linear) {
        let shape = LinearShape {
            rows: u32::try_from(rows).unwrap(),
            cols: u32::try_from(cols).unwrap(),
        };
        let buffer = self.card.context.alloc(shape.device_bytes(format)).unwrap();
        let weight = Linear::at((buffer.ptr(), shape, format)).unwrap();
        let range = RowRange {
            weight,
            first_row: 0,
            bytes,
        };
        self.uploader.upload((&self.card.stream, &range)).unwrap();
        (buffer, weight)
    }

    /// Runs one weight on `tokens` tokens into FP32 and BF16, and checks that a guard zone after each
    /// output is untouched.
    fn run(&self, (weight, inputs, tokens): (Linear, Activations, usize)) -> (Vec<f32>, Vec<u16>) {
        let count = tokens * weight.shape().rows as usize;
        let wide = self.card.store(&vec![7.5f32; count + 64]);
        let narrow = self.card.store(&vec![0x1234u16; count + 64]);
        for output in [Output::F32(wide.ptr()), Output::Bf16(narrow.ptr())] {
            let product = Product {
                weight,
                inputs,
                output,
                tokens: u32::try_from(tokens).unwrap(),
            };
            self.kernels.product((&self.card.stream, &product)).unwrap();
        }

        self.card.stream.sync().unwrap();
        let mut wide: Vec<f32> = fetch((&wide, count + 64));
        let mut narrow: Vec<u16> = fetch((&narrow, count + 64));
        assert!(
            wide[count..]
                .iter()
                .all(|value| value.to_bits() == 7.5f32.to_bits())
        );
        assert!(narrow[count..].iter().all(|bits| *bits == 0x1234));
        wide.truncate(count);
        narrow.truncate(count);
        (wide, narrow)
    }

    /// Checks one real layer in one format, for every window size and the whole batch.
    fn check(&self, (case, format, worst): (&Case, WeightFormat, &mut Worst)) {
        let (rows, cols) = (case.matrix.rows, case.matrix.cols);
        let (_buffer, weight) = self.upload((rows, cols, &case.bytes, format));
        let expected = exact((&effective((&case.matrix, format)), cols, &case.inputs));
        let inputs = self.card.store(&to_bf16(&case.inputs));
        for tokens in (1..=8).chain([TOKENS]) {
            let (wide, narrow) = self.run((weight, Activations::Bf16(inputs.ptr()), tokens));
            let label = format!("{} {} {format:?} T={tokens}", self.card.name, case.name);
            let expected = &expected[..tokens * rows];
            worst.check_f32((&label, &wide, expected, cols / 16));
            worst.check_bf16((&label, &narrow, expected, cols / 16));
        }
    }
}

#[test]
#[ignore = "needs both GPUs and the checkpoint"]
fn real_layers_match_the_exact_sums_in_both_formats() {
    let cards = dense();
    let found = LAYERS
        .iter()
        .map(|layer| collect_layer(*layer))
        .flat_map(|found| found.cases)
        .chain(
            collect_final()
                .cases
                .into_iter()
                .filter(|case| case.name != "lm_head"),
        );
    for case in found {
        for format in FORMATS {
            let mut worst = Worst::default();
            for card in &cards {
                card.check((&case, format, &mut worst));
            }

            worst.finish(&format!("{} {format:?}", case.name));
        }
    }
}

/// A synthetic BF16 matrix with a zero row, as values and bytes.
fn synthetic((rows, cols, seed): (usize, usize, u64)) -> (Matrix, Vec<u8>) {
    let mut rng = Rng::new(seed);
    let data: Vec<f32> = (0..rows * cols)
        .map(|index| match index / cols {
            1 => 0.0,
            _ => bf16_bits_to_f32(f32_to_bf16_bits(rng.normal() * 0.03)),
        })
        .collect();
    let bytes = to_bf16(&data)
        .iter()
        .flat_map(|bits| bits.to_le_bytes())
        .collect();
    (Matrix { rows, cols, data }, bytes)
}

#[test]
#[ignore = "needs both GPUs"]
fn odd_shapes_and_large_batches_match_in_both_activation_types() {
    for card in dense() {
        for (rows, cols, tokens) in [(1, 2048, 5), (17, 96, 9), (40, 32, 1024), (33, 1376, 37)] {
            let (matrix, bytes) = synthetic((rows, cols, 5));
            let mut rng = Rng::new(6);
            let values: Vec<f32> = (0..tokens * cols).map(|_| rng.normal()).collect();
            let half: Vec<u16> = values.iter().map(|value| f32_to_f16_bits(*value)).collect();
            let brain = to_bf16(&values);
            let half_values: Vec<f32> = half.iter().map(|bits| f16_bits_to_f32(*bits)).collect();
            let brain_values: Vec<f32> = brain.iter().map(|bits| bf16_bits_to_f32(*bits)).collect();
            let (half, brain) = (card.card.store(&half), card.card.store(&brain));
            for format in FORMATS {
                let (_buffer, weight) = card.upload((rows, cols, &bytes, format));
                let weights = effective((&matrix, format));
                for (inputs, values) in [
                    (Activations::F16(half.ptr()), &half_values),
                    (Activations::Bf16(brain.ptr()), &brain_values),
                ] {
                    let expected = exact((&weights, cols, values));
                    let (wide, narrow) = card.run((weight, inputs, tokens));
                    let label =
                        format!("{} [{rows}, {cols}] {format:?} T={tokens}", card.card.name);
                    let mut worst = Worst::default();
                    // FP16 activations take two steps per 16 columns with BF16 weights.
                    worst.check_f32((&label, &wide, &expected, cols / 8));
                    worst.check_bf16((&label, &narrow, &expected, cols / 8));
                    worst.finish(&label);
                }
            }
        }
    }
}

#[test]
#[ignore = "needs both GPUs"]
fn int8_weights_hold_the_scalar_codes_and_scales_in_tile_order() {
    let (rows, cols) = (40usize, 96usize);
    let (matrix, bytes) = synthetic((rows, cols, 11));
    let (codes, scales) = round_rows(&matrix);
    for card in dense() {
        let (buffer, _) = card.upload((rows, cols, &bytes, WeightFormat::Int8Rows));
        let stored: Vec<i8> = fetch((&buffer, 48 * cols));
        for (index, code) in stored.iter().enumerate() {
            // The order `dense_tile.cuh` documents: tile, chunk, thread, group, pair of columns, row.
            let (tile, chunk) = (index / (16 * cols), index / 512 % (cols / 32));
            let (thread, byte) = (index / 16 % 32, index % 16);
            let row = tile * 16 + thread / 4 * 2 + byte % 2;
            let column = chunk * 32 + byte / 8 * 16 + thread % 4 * 4 + byte % 8 / 2;
            let expected = if row < rows {
                codes[row * cols + column]
            } else {
                0
            };
            assert_eq!(*code, expected, "{} byte {index}", card.card.name);
        }

        let mut stored = vec![0f32; rows];
        buffer.read((48 * cols, &mut stored)).unwrap();
        assert_eq!(stored, scales);
    }
}

#[test]
#[ignore = "needs both GPUs"]
fn stacked_weights_equal_separate_ones() {
    let (first, second) = (synthetic((32, 64, 1)), synthetic((20, 64, 2)));
    let shape = LinearShape { rows: 52, cols: 64 };
    let input = vec![0x3f80u16; 3 * 64];
    for card in dense() {
        let inputs = card.card.store(&input);
        for format in FORMATS {
            let buffer = card.card.context.alloc(shape.device_bytes(format)).unwrap();
            let weight = Linear::at((buffer.ptr(), shape, format)).unwrap();
            for (first_row, bytes) in [(0, &first.1), (32, &second.1)] {
                let range = RowRange {
                    weight,
                    first_row,
                    bytes,
                };
                card.uploader.upload((&card.card.stream, &range)).unwrap();
            }

            let run = |weight| card.run((weight, Activations::Bf16(inputs.ptr()), 3)).0;
            let stacked = run(weight);
            let (_a, top) = card.upload((32, 64, &first.1, format));
            let (_b, bottom) = card.upload((20, 64, &second.1, format));
            let (top, bottom) = (run(top), run(bottom));
            for token in 0..3 {
                let row = &stacked[token * 52..][..52];
                assert_eq!(row[..32], top[token * 32..][..32]);
                assert_eq!(row[32..], bottom[token * 20..][..20]);
            }
        }
    }
}

#[test]
#[ignore = "needs both GPUs"]
fn parameter_structs_have_the_compiled_sizes() {
    for card in dense() {
        for (function, size) in card.kernels.param_sizes() {
            assert_eq!(function.param_bytes(), size, "{}", function.name());
        }
    }
}

/// The root mean square of `left - right` over that of `right`, over all values and for the worst
/// token of `width` values.
fn relative_error((left, right, width): (&[f32], &[f32], usize)) -> (f64, f64) {
    let ratio = |left: &[f32], right: &[f32]| {
        let (error, size) = left
            .iter()
            .zip(right)
            .fold((0.0, 0.0), |(error, size), (a, b)| {
                let (a, b) = (f64::from(*a), f64::from(*b));
                (error + (a - b).powi(2), size + b * b)
            });
        (error / size).sqrt()
    };
    let worst = vectors((left, width))
        .zip(vectors((right, width)))
        .map(|(left, right)| ratio(left, right))
        .fold(0.0, f64::max);
    (ratio(left, right), worst)
}

#[test]
#[ignore = "needs both GPUs and the checkpoint; a measurement, not a check"]
fn int8_output_error_per_layer() {
    let card = dense().remove(0);
    let found = LAYERS
        .iter()
        .map(|layer| collect_layer(*layer))
        .flat_map(|found| found.cases)
        .chain(collect_final().cases)
        // The router keeps its checkpoint type.
        .filter(|case| !case.name.ends_with("mlp.gate"));
    println!("layer | int8, all tokens | int8, worst token | rounding a BF16 output alone");
    for case in found {
        let (rows, cols) = (case.matrix.rows, case.matrix.cols);
        let inputs = card.card.store(&to_bf16(&case.inputs));
        let run = |format| {
            let (_buffer, weight) = card.upload((rows, cols, &case.bytes, format));
            card.run((weight, Activations::Bf16(inputs.ptr()), TOKENS))
                .0
        };
        let exact = run(WeightFormat::Bf16);
        let (all, worst) = relative_error((&run(WeightFormat::Int8Rows), &exact, rows));
        let rounded: Vec<f32> = to_bf16(&exact)
            .iter()
            .map(|bits| bf16_bits_to_f32(*bits))
            .collect();
        let (rounding, _) = relative_error((&rounded, &exact, rows));
        println!(
            "{} | {:.3}% | {:.3}% | {:.3}%",
            case.name,
            all * 100.0,
            worst * 100.0,
            rounding * 100.0
        );
        assert!(all.is_finite());
    }
}

/// Makes or reloads the reference run the other tests use. Run this one first, outside the GPU lock
/// and under the RAM lock: it takes minutes and about 10 GB the first time.
#[test]
#[ignore = "needs the checkpoint and, the first time, 10 GB of RAM"]
fn the_reference_run_starts_from_the_embedding_and_stays_finite() {
    let first = real().streams(0);
    let mut row = vec![0.0; 2048];
    let name = format!("{PREFIX}embed_tokens.weight");
    let id = real().ids[0] as usize;
    real().weights.row((&name, id, &mut row)).unwrap();
    assert!(vectors((&first[..8192], 2048)).all(|stream| stream == row));
    assert!((0..=40).all(|layer| real().streams(layer).iter().all(|value| value.is_finite())));
}
