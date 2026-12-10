//! Parity of every kernel against a scalar Rust computation, on both cards.
//!
//! # Tolerances
//!
//! The tensor core accumulates in FP32 in an order it does not specify. A kernel output is checked
//! against the exact `f64` sum with this bound, per output value:
//!
//! `|gpu - exact| <= (steps + 18) * 2^-24 * sum_k |w_k * x_k| * |factor|`
//!
//! which allows every one of the step's internal additions and the final multiply one FP32 rounding
//! at the largest partial sum. A stage that takes a previous stage's GPU output is compared on those
//! exact GPU values, so errors do not compound, and code conversions are compared byte for byte.
//!
//! The W4A4 rounding rule: `y = x * (1 / input_scale)` in FP32. Each block of 16 values takes the
//! E4M3 scale nearest `max|y| * (1 / 6)` in FP32, ties to even, saturating at 448. A code is the E2M1
//! value nearest `y / scale` in FP32, ties to the even code, saturating at +-6, keeping the sign of
//! zero; a zero scale gives codes of +0.
//!
//! That rule is inferred, not read from a specification: `input_scale` in the checkpoint is near
//! 0.002, so a single-scale reading would saturate every code of an activation near 1, while
//! `input_scale * 6 * 448` gives a plausible calibrated maximum between 4 and 20. The tensor core
//! takes a block scale for B, which fits that reading.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(clippy::print_stdout, reason = "tests report their measured errors")]

use gravel_kernels::Kernels;
use gravel_kernels::expert::{Batch, ExpertOnDevice, Trace, WeightShape, tile_weights};
use gravel_kernels::fixture::{
    self, Expert, Rng, ScaleRange, bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits,
    f32_to_f16_bits,
};
use gravel_kernels::params::{
    DOWN_ROW_BYTES, DOWN_SCALE_BYTES, EXPERT_HIDDEN, EXPERT_INPUT, GATE_ROW_BYTES,
    GATE_SCALE_BYTES, GemmBf16Params, HostTrafficParams, QuantizeF16Params, TiledEntry,
    TiledGroupParams,
};
use gravel_model::geometry;
use gravel_model::nvfp4::{decode_e2m1, decode_e4m3, split_codes};
use gravel_sys::cuda::{Context, Device, Pod, Stream};

/// The unit roundoff of FP32.
const FP32_ROUNDOFF: f64 = 1.0 / 16_777_216.0;

/// A card with everything loaded.
struct Card {
    /// The context.
    context: Context,
    /// The kernels.
    kernels: Kernels,
    /// A stream.
    stream: Stream,
    /// The card's name.
    name: String,
}

/// Opens both cards.
fn cards() -> Vec<Card> {
    (0..2)
        .map(|ordinal| {
            let device = Device::get(ordinal).unwrap();
            let context = Context::new(&device).unwrap();
            Card {
                kernels: Kernels::load(&context).unwrap(),
                stream: context.stream().unwrap(),
                name: device.name().unwrap(),
                context,
            }
        })
        .collect()
}

/// Reads a whole buffer.
fn read_all<T: Pod + Default>(buffer: &gravel_sys::cuda::DeviceBuffer) -> Vec<T> {
    let mut out = vec![T::default(); buffer.len() / size_of::<T>()];
    buffer.read((0, out.as_mut_slice())).unwrap();
    out
}

/// A weight matrix decoded to `f64`, without its global scale.
struct Decoded {
    /// Rows.
    rows: usize,
    /// Columns.
    cols: usize,
    /// `[rows, cols]`.
    values: Vec<f64>,
}

/// Decodes a projection's codes and block scales.
fn decode_matrix(
    (codes, scales, rows, row_bytes, scale_bytes): (&[u8], &[u8], usize, usize, usize),
) -> Decoded {
    let cols = row_bytes * 2;
    let mut values = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for byte in 0..row_bytes {
            let scale = f64::from(decode_e4m3(scales[row * scale_bytes + byte / 8]));
            let (low, high) = split_codes(codes[row * row_bytes + byte]);
            values.push(f64::from(decode_e2m1(low)) * scale);
            values.push(f64::from(decode_e2m1(high)) * scale);
        }
    }

    Decoded { rows, cols, values }
}

/// One output of a matrix product: the exact value and the sum of magnitudes for the tolerance.
fn dot(row: &[f64], input: &[f64]) -> (f64, f64) {
    row.iter()
        .zip(input)
        .fold((0.0, 0.0), |(sum, mass), (w, x)| {
            (sum + w * x, mass + (w * x).abs())
        })
}

/// The tolerance for one output, given the tile steps of its product.
fn tolerance((mass, factor, steps): (f64, f64, usize)) -> f64 {
    #[expect(clippy::cast_precision_loss, reason = "step counts are small")]
    let rounds = (steps + 18) as f64;
    rounds * FP32_ROUNDOFF * mass * factor.abs()
}

/// Worst error found while comparing, in units of the tolerance.
#[derive(Default)]
struct Worst {
    /// The largest `error / tolerance`.
    ratio: f64,
    /// Values compared.
    count: usize,
    /// Values outside tolerance.
    failures: usize,
}

impl Worst {
    /// Records one comparison.
    fn add(&mut self, (actual, expected, allowed): (f64, f64, f64)) {
        let error = (actual - expected).abs();
        self.count += 1;
        if allowed > 0.0 {
            self.ratio = self.ratio.max(error / allowed);
        }

        if error > allowed {
            self.failures += 1;
        }
    }

    /// Prints the result and asserts nothing was outside tolerance.
    fn finish(&self, label: &str) {
        println!(
            "{label}: {} values, worst {:.3} of tolerance, {} outside",
            self.count, self.ratio, self.failures
        );
        assert_eq!(self.failures, 0, "{label}: values outside tolerance");
    }
}

/// Compares a whole product, `[tokens, rows]`, against the exact sums over inputs `[tokens, cols]`.
fn compare_product(
    worst: &mut Worst,
    (matrix, inputs, factor, steps, actual): (&Decoded, &[f64], f64, usize, &[f32]),
) {
    let tokens = inputs.len() / matrix.cols;
    for token in 0..tokens {
        let input = &inputs[token * matrix.cols..(token + 1) * matrix.cols];
        for row in 0..matrix.rows {
            let weights = &matrix.values[row * matrix.cols..(row + 1) * matrix.cols];
            let (sum, mass) = dot(weights, input);
            let allowed = tolerance((mass, factor, steps));
            worst.add((
                f64::from(actual[token * matrix.rows + row]),
                sum * factor,
                allowed,
            ));
        }
    }
}

/// `silu(gate) * up`, in `f64`.
fn gated(gate: f64, up: f64) -> f64 {
    gate / (1.0 + (-gate).exp()) * up
}

/// Rounds to the nearest E2M1 code as `cvt.rn.satfinite` does.
fn round_e2m1(value: f32) -> u8 {
    let sign = if value.is_sign_negative() { 8 } else { 0 };
    let magnitude = f64::from(value.abs());
    let code = (0..8u8)
        .map(|code| (f64::from(decode_e2m1(code)), code))
        .fold(
            (f64::INFINITY, 0u8),
            |(best, best_code), (candidate, code)| {
                let distance = (candidate - magnitude).abs();
                let closer = distance < best;
                let tied_even = (distance - best).abs() == 0.0 && code % 2 == 0;
                if closer || tied_even {
                    (distance, code)
                } else {
                    (best, best_code)
                }
            },
        )
        .1;
    sign | code
}

/// Rounds a non-negative value to the nearest E4M3 byte as `cvt.rn.satfinite` does.
fn round_e4m3(value: f32) -> u8 {
    let magnitude = f64::from(value);
    (0..=0x7eu8)
        .map(|byte| (f64::from(decode_e4m3(byte)), byte))
        .fold(
            (f64::INFINITY, 0u8),
            |(best, best_byte), (candidate, byte)| {
                let distance = (candidate - magnitude).abs();
                let closer = distance < best;
                let tied_even = (distance - best).abs() == 0.0 && byte % 2 == 0;
                if closer || tied_even {
                    (distance, byte)
                } else {
                    (best, best_byte)
                }
            },
        )
        .1
}

/// Quantizes activations under the rule in the module documentation.
fn quantize(values: &[f32], input_scale: f32) -> (Vec<u8>, Vec<u8>) {
    let inverse = input_scale.recip();
    let mut codes = Vec::with_capacity(values.len() / 2);
    let mut block_scales = Vec::with_capacity(values.len() / 16);
    for block in values.chunks(16) {
        let divided: Vec<f32> = block.iter().map(|value| value * inverse).collect();
        let largest = divided
            .iter()
            .fold(0f32, |largest, value| largest.max(value.abs()));
        let byte = round_e4m3(largest * (1.0f32 / 6.0f32));
        let decoded = decode_e4m3(byte);
        block_scales.push(byte);
        let relative: Vec<u8> = divided
            .iter()
            .map(|value| {
                if decoded > 0.0 {
                    round_e2m1(value / decoded)
                } else {
                    0
                }
            })
            .collect();
        codes.extend(relative.chunks(2).map(|pair| pair[0] | (pair[1] << 4)));
    }

    (codes, block_scales)
}

/// Decodes quantized activations to `f64`, without `input_scale`.
fn decode_inputs((codes, scales): (&[u8], &[u8])) -> Vec<f64> {
    let mut values = Vec::with_capacity(codes.len() * 2);
    for (index, byte) in codes.iter().enumerate() {
        let scale = f64::from(decode_e4m3(scales[index / 8]));
        let (low, high) = split_codes(*byte);
        values.push(f64::from(decode_e2m1(low)) * scale);
        values.push(f64::from(decode_e2m1(high)) * scale);
    }

    values
}

/// The three decoded matrices of an expert.
fn decode_expert(expert: &Expert) -> (Decoded, Decoded, Decoded) {
    let gate = (
        expert.gate.codes.as_slice(),
        expert.gate.scales.as_slice(),
        EXPERT_HIDDEN,
        GATE_ROW_BYTES,
        GATE_SCALE_BYTES,
    );
    let up = (
        expert.up.codes.as_slice(),
        expert.up.scales.as_slice(),
        EXPERT_HIDDEN,
        GATE_ROW_BYTES,
        GATE_SCALE_BYTES,
    );
    let down = (
        expert.down.codes.as_slice(),
        expert.down.scales.as_slice(),
        EXPERT_INPUT,
        DOWN_ROW_BYTES,
        DOWN_SCALE_BYTES,
    );
    (decode_matrix(gate), decode_matrix(up), decode_matrix(down))
}

/// Runs the decode-shape expert on one card and compares every stage.
fn check_e2m1(card: &Card, (expert, tokens, seed): (&Expert, usize, u64)) {
    let activations = fixture::activations((seed, tokens));
    let on_device = ExpertOnDevice::upload(&card.context, expert).unwrap();
    let batch = Batch::new(&card.context, &activations).unwrap();
    card.kernels
        .queue_expert_e2m1((&card.stream, &on_device, &batch, Trace::On))
        .unwrap();
    card.stream.sync().unwrap();

    let (gate, up, down) = decode_expert(expert);
    let inputs: Vec<f64> = activations
        .iter()
        .map(|bits| f64::from(f16_bits_to_f32(*bits)))
        .collect();
    let label = format!("{} e2m1 T={tokens}", card.name);

    let gate_out = read_all::<f32>(&batch.trace_gate);
    let up_out = read_all::<f32>(&batch.trace_up);
    let mut worst = Worst::default();
    compare_product(
        &mut worst,
        (
            &gate,
            &inputs,
            f64::from(expert.gate.global),
            128,
            &gate_out,
        ),
    );
    compare_product(
        &mut worst,
        (&up, &inputs, f64::from(expert.up.global), 128, &up_out),
    );
    worst.finish(&format!("{label} gate+up"));

    // The gated unit, on the GPU's own gate and up, in FP32 then rounded to FP16. One FP16 unit in
    // the last place covers FP32 noise from `expf` and the division at a rounding boundary.
    let hidden = read_all::<u16>(&batch.hidden_f16);
    let mut worst = Worst::default();
    for (index, bits) in hidden.iter().enumerate() {
        let expected = gated(f64::from(gate_out[index]), f64::from(up_out[index]));
        let actual = f16_bits_to_f32(*bits);
        let unit = f64::from(f16_unit(expected));
        worst.add((f64::from(actual), expected, unit));
    }
    worst.finish(&format!("{label} silu*up"));

    let hidden_values: Vec<f64> = hidden
        .iter()
        .map(|bits| f64::from(f16_bits_to_f32(*bits)))
        .collect();
    let output = read_all::<f32>(&batch.output);
    let mut worst = Worst::default();
    compare_product(
        &mut worst,
        (
            &down,
            &hidden_values,
            f64::from(expert.down.global),
            32,
            &output,
        ),
    );
    worst.finish(&format!("{label} down"));

    // End to end against a wholly scalar run: hidden rounded to FP16 by the scalar model.
    let mut worst = Worst::default();
    for token in 0..tokens {
        let input = &inputs[token * EXPERT_INPUT..(token + 1) * EXPERT_INPUT];
        let scalar_hidden: Vec<f64> = (0..EXPERT_HIDDEN)
            .map(|row| {
                let g = dot(
                    &gate.values[row * EXPERT_INPUT..(row + 1) * EXPERT_INPUT],
                    input,
                )
                .0 * f64::from(expert.gate.global);
                let u = dot(
                    &up.values[row * EXPERT_INPUT..(row + 1) * EXPERT_INPUT],
                    input,
                )
                .0 * f64::from(expert.up.global);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "FP32 is the kernel's format"
                )]
                let rounded = f16_bits_to_f32(f32_to_f16_bits(gated(g, u) as f32));
                f64::from(rounded)
            })
            .collect();
        for row in 0..EXPERT_INPUT {
            let weights = &down.values[row * EXPERT_HIDDEN..(row + 1) * EXPERT_HIDDEN];
            let (sum, mass) = dot(weights, &scalar_hidden);
            let global = f64::from(expert.down.global);
            let spread: f64 = weights
                .iter()
                .zip(&scalar_hidden)
                .map(|(w, h)| w.abs() * f64::from(f16_unit(*h)))
                .sum();
            let allowed = tolerance((mass, global, 32)) + spread * global.abs();
            worst.add((
                f64::from(output[token * EXPERT_INPUT + row]),
                sum * global,
                allowed,
            ));
        }
    }
    worst.finish(&format!("{label} end to end"));
}

/// Returns the spacing of FP16 values around `value`.
fn f16_unit(value: f64) -> f32 {
    #[expect(clippy::cast_possible_truncation, reason = "only the exponent matters")]
    let bits = f32_to_f16_bits(value as f32) & 0x7fff;
    let next = f16_bits_to_f32((bits + 1).min(0x7bff));
    let this = f16_bits_to_f32(bits.min(0x7bfe));
    (next - this).abs().max(2f32.powi(-24))
}

/// Runs the W4A4 expert on one card and compares every stage.
fn check_fp4(card: &Card, (expert, tokens, seed): (&Expert, usize, u64)) {
    let activations = fixture::activations((seed, tokens));
    let on_device = ExpertOnDevice::upload(&card.context, expert).unwrap();
    let batch = Batch::new(&card.context, &activations).unwrap();
    card.kernels
        .queue_expert_fp4((&card.stream, &on_device, &batch, Trace::On))
        .unwrap();
    card.stream.sync().unwrap();

    let (gate, up, down) = decode_expert(expert);
    let widened: Vec<f32> = activations
        .iter()
        .map(|bits| f16_bits_to_f32(*bits))
        .collect();
    let label = format!("{} fp4 T={tokens}", card.name);

    // Quantizing the activations is deterministic, so it must match byte for byte.
    let (gate_codes, gate_scales) = quantize(&widened, expert.gate.input_scale);
    let (up_codes, up_scales) = quantize(&widened, expert.up.input_scale);
    assert_eq!(
        read_all::<u8>(&batch.gate_inputs),
        gate_codes,
        "{label}: gate codes"
    );
    assert_eq!(
        read_all::<u8>(&batch.gate_input_scales),
        gate_scales,
        "{label}: gate scales"
    );
    if expert.up.input_scale.to_bits() != expert.gate.input_scale.to_bits() {
        assert_eq!(
            read_all::<u8>(&batch.up_inputs),
            up_codes,
            "{label}: up codes"
        );
        assert_eq!(
            read_all::<u8>(&batch.up_input_scales),
            up_scales,
            "{label}: up scales"
        );
    }

    println!(
        "{label} quantize: {} code bytes identical",
        gate_codes.len() + up_codes.len()
    );

    let gate_inputs = decode_inputs((&gate_codes, &gate_scales));
    let up_inputs = decode_inputs((&up_codes, &up_scales));
    let gate_factor = f64::from(expert.gate.global * expert.gate.input_scale);
    let up_factor = f64::from(expert.up.global * expert.up.input_scale);
    let gate_out = read_all::<f32>(&batch.trace_gate);
    let up_out = read_all::<f32>(&batch.trace_up);
    let mut worst = Worst::default();
    compare_product(
        &mut worst,
        (&gate, &gate_inputs, gate_factor, 32, &gate_out),
    );
    compare_product(&mut worst, (&up, &up_inputs, up_factor, 32, &up_out));
    worst.finish(&format!("{label} gate+up"));

    let hidden = read_all::<f32>(&batch.hidden_f32);
    let mut worst = Worst::default();
    for (index, value) in hidden.iter().enumerate() {
        let expected = gated(f64::from(gate_out[index]), f64::from(up_out[index]));
        worst.add((
            f64::from(*value),
            expected,
            expected.abs() * 16.0 * FP32_ROUNDOFF + 1e-37,
        ));
    }
    worst.finish(&format!("{label} silu*up"));

    // Quantizing the GPU's own hidden values must also match byte for byte.
    let (hidden_codes, hidden_scales) = quantize(&hidden, expert.down.input_scale);
    assert_eq!(
        read_all::<u8>(&batch.hidden_codes),
        hidden_codes,
        "{label}: hidden codes"
    );
    assert_eq!(
        read_all::<u8>(&batch.hidden_scales),
        hidden_scales,
        "{label}: hidden scales"
    );
    println!(
        "{label} quantize hidden: {} code bytes identical",
        hidden_codes.len()
    );

    let down_inputs = decode_inputs((&hidden_codes, &hidden_scales));
    let down_factor = f64::from(expert.down.global * expert.down.input_scale);
    let output = read_all::<f32>(&batch.output);
    let mut worst = Worst::default();
    compare_product(&mut worst, (&down, &down_inputs, down_factor, 8, &output));
    worst.finish(&format!("{label} down"));
}

/// Checks that the sizes the driver reads from the compiled kernels equal the Rust structs'.
#[test]
#[ignore = "needs both GPUs"]
fn compiled_kernels_take_the_rust_parameter_sizes() {
    for card in cards() {
        for (function, size) in card.kernels.param_sizes() {
            assert_eq!(function.param_bytes(), size, "{}", function.name());
        }
    }
}

/// Checks the shared constants against the model geometry.
#[test]
fn constants_match_the_model_geometry() {
    assert_eq!(EXPERT_INPUT, geometry::HIDDEN);
    assert_eq!(EXPERT_HIDDEN, geometry::EXPERT_INTERMEDIATE);
}

/// E2M1 decode with FP16 activations, whole expert, assorted batch sizes.
#[test]
#[ignore = "needs both GPUs"]
fn e2m1_expert_matches_scalar_on_both_cards() {
    let expert = fixture::expert((1, ScaleRange::CHECKPOINT));
    for card in cards() {
        for (tokens, seed) in [(1, 11), (3, 12), (8, 13), (17, 14)] {
            check_e2m1(&card, (&expert, tokens, seed));
        }
    }
}

/// The tile-major group kernels: several experts in one launch, each with its own tokens picked from
/// a shared window, against the scalar computation.
#[test]
#[ignore = "needs both GPUs"]
fn tiled_group_matches_scalar_on_both_cards() {
    let experts: Vec<Expert> = (0..3)
        .map(|seed| fixture::expert((90 + seed, ScaleRange::CHECKPOINT)))
        .collect();
    let window = 8;
    let activations = fixture::activations((91, window));
    let widened: Vec<f64> = activations
        .iter()
        .map(|bits| f64::from(f16_bits_to_f32(*bits)))
        .collect();
    let choices: [&[u32]; 3] = [&[5], &[7, 0, 3], &[0, 1, 2, 3, 4, 5, 6, 7]];
    for card in cards() {
        let input = card.context.alloc(window * 4096).unwrap();
        input.write((0, activations.as_slice())).unwrap();
        let weights = card.context.alloc(experts.len() * 3 * 589_824).unwrap();
        let hidden = card.context.alloc(experts.len() * 8 * 1024).unwrap();
        let output = card.context.alloc(experts.len() * 8 * 8192).unwrap();
        let mut entries = Vec::new();
        for (index, expert) in experts.iter().enumerate() {
            let upload = |slot: usize, projection: &fixture::Projection, shape: WeightShape| {
                let at = (index * 3 + slot) * 589_824;
                let tiled = tile_weights((&projection.codes, &projection.scales, shape));
                weights.write((at, tiled.as_slice())).unwrap();
                weights.ptr().0 + at as u64
            };
            let mut rows = [0u32; 8];
            rows[..choices[index].len()].copy_from_slice(choices[index]);
            entries.push(TiledEntry {
                gate: upload(0, &expert.gate, WeightShape::GATE_UP),
                up: upload(1, &expert.up, WeightShape::GATE_UP),
                down: upload(2, &expert.down, WeightShape::DOWN),
                hidden: hidden.ptr().0 + (index * 8 * 1024) as u64,
                output: output.ptr().0 + (index * 8 * 8192) as u64,
                gate_global: expert.gate.global,
                up_global: expert.up.global,
                down_global: expert.down.global,
                tokens: u32::try_from(choices[index].len()).unwrap(),
                rows,
            });
        }

        let table = card.context.alloc(size_of_val(entries.as_slice())).unwrap();
        table.write_structs((0, entries.as_slice())).unwrap();
        let params = TiledGroupParams {
            table: table.ptr().0,
            activations: input.ptr().0,
        };
        card.kernels
            .tiled_gate_up((&card.stream, &params, 3))
            .unwrap();
        card.kernels.tiled_down((&card.stream, &params, 3)).unwrap();
        card.stream.sync().unwrap();

        let all_hidden = read_all::<u16>(&hidden);
        let all_output = read_all::<f32>(&output);
        for (index, expert) in experts.iter().enumerate() {
            let (gate, up, down) = decode_expert(expert);
            let mut worst = Worst::default();
            for (column, row_index) in choices[index].iter().enumerate() {
                let start = *row_index as usize * EXPERT_INPUT;
                let token = &widened[start..start + EXPERT_INPUT];
                let mut hidden_values = Vec::with_capacity(EXPERT_HIDDEN);
                for row in 0..EXPERT_HIDDEN {
                    let g_row = &gate.values[row * EXPERT_INPUT..(row + 1) * EXPERT_INPUT];
                    let u_row = &up.values[row * EXPERT_INPUT..(row + 1) * EXPERT_INPUT];
                    let (g_sum, g_mass) = dot(g_row, token);
                    let (u_sum, u_mass) = dot(u_row, token);
                    let (g, u) = (
                        g_sum * f64::from(expert.gate.global),
                        u_sum * f64::from(expert.up.global),
                    );
                    let bits = all_hidden[(index * 8 + column) * EXPERT_HIDDEN + row];
                    let actual = f64::from(f16_bits_to_f32(bits));
                    let sensitivity = tolerance((u_mass, f64::from(expert.up.global), 128))
                        * g.abs()
                        + tolerance((g_mass, f64::from(expert.gate.global), 128)) * (u.abs() + 1.0);
                    let expected = gated(g, u);
                    worst.add((
                        actual,
                        expected,
                        f64::from(f16_unit(expected)) + sensitivity,
                    ));
                    hidden_values.push(actual);
                }

                for row in 0..EXPERT_INPUT {
                    let weights_row = &down.values[row * EXPERT_HIDDEN..(row + 1) * EXPERT_HIDDEN];
                    let (sum, mass) = dot(weights_row, &hidden_values);
                    let global = f64::from(expert.down.global);
                    let actual = all_output[(index * 8 + column) * EXPERT_INPUT + row];
                    worst.add((
                        f64::from(actual),
                        sum * global,
                        tolerance((mass, global, 32)),
                    ));
                }
            }

            worst.finish(&format!("{} tiled expert {index}", card.name));
        }
    }
}

/// E2M1 decode over every finite non-negative block scale, subnormals included.
#[test]
#[ignore = "needs both GPUs"]
fn e2m1_expert_handles_every_scale_byte() {
    let expert = fixture::expert((2, ScaleRange::FULL));
    for card in cards() {
        check_e2m1(&card, (&expert, 9, 21));
    }
}

/// W4A4, whole expert, assorted batch sizes.
#[test]
#[ignore = "needs both GPUs"]
fn fp4_expert_matches_scalar_w4a4_on_both_cards() {
    let expert = fixture::expert((3, ScaleRange::CHECKPOINT));
    for card in cards() {
        for (tokens, seed) in [(1, 31), (3, 32), (8, 33), (17, 34)] {
            check_fp4(&card, (&expert, tokens, seed));
        }
    }
}

/// W4A4 over every finite non-negative block scale, subnormals included.
#[test]
#[ignore = "needs both GPUs"]
fn fp4_expert_handles_every_scale_byte() {
    let expert = fixture::expert((4, ScaleRange::FULL));
    for card in cards() {
        check_fp4(&card, (&expert, 9, 41));
    }
}

/// W4A4 with gate and up on different `input_scale`s, which the checkpoint never has but the two-scale
/// quantization launch supports.
#[test]
#[ignore = "needs both GPUs"]
fn fp4_expert_quantizes_two_scales_at_once() {
    let mut expert = fixture::expert((8, ScaleRange::CHECKPOINT));
    expert.up.input_scale = expert.gate.input_scale * 1.5;
    for card in cards() {
        check_fp4(&card, (&expert, 8, 81));
    }
}

/// FP16 subnormal activations survive the tensor core, which a large-mass product cannot show: here
/// one weight meets one subnormal, so a flush to zero would read as a total loss.
#[test]
#[ignore = "needs both GPUs"]
fn e2m1_keeps_subnormal_activations() {
    let mut expert = fixture::expert((9, ScaleRange::CHECKPOINT));
    expert.gate.codes.fill(0);
    expert.up.codes.fill(0);
    // Row 3, value 40 of each matrix: code 1.0 in the low nibble of byte 20.
    expert.gate.codes[3 * GATE_ROW_BYTES + 20] = 0x2;
    expert.gate.scales[3 * GATE_SCALE_BYTES + 2] = 0x38;
    expert.gate.global = 1.0;
    expert.up.codes[3 * GATE_ROW_BYTES + 20] = 0x2;
    expert.up.scales[3 * GATE_SCALE_BYTES + 2] = 0x38;
    expert.up.global = 1.0;
    let mut activations = vec![0u16; EXPERT_INPUT];
    activations[40] = 0x0003;
    for card in cards() {
        let on_device = ExpertOnDevice::upload(&card.context, &expert).unwrap();
        let batch = Batch::new(&card.context, &activations).unwrap();
        card.kernels
            .queue_expert_e2m1((&card.stream, &on_device, &batch, Trace::On))
            .unwrap();
        card.stream.sync().unwrap();
        let gate = read_all::<f32>(&batch.trace_gate);
        assert_eq!(gate[3], f16_bits_to_f32(0x0003), "{}", card.name);
        assert_eq!(gate[4], 0.0, "{}", card.name);
    }
}

/// W4A4 against a fully scalar run: hidden quantized from scalar values, not the GPU's. Rounding noise
/// in FP32 can move a value across a quantization boundary, so this reports flipped codes and bounds
/// the output's relative error rather than asserting identity.
#[test]
#[ignore = "needs both GPUs"]
fn fp4_end_to_end_stays_near_a_fully_scalar_run() {
    let expert = fixture::expert((5, ScaleRange::CHECKPOINT));
    let tokens = 8;
    let activations = fixture::activations((51, tokens));
    let widened: Vec<f32> = activations
        .iter()
        .map(|bits| f16_bits_to_f32(*bits))
        .collect();
    let (gate, up, down) = decode_expert(&expert);
    let gate_inputs = {
        let (codes, scales) = quantize(&widened, expert.gate.input_scale);
        decode_inputs((&codes, &scales))
    };
    let up_inputs = {
        let (codes, scales) = quantize(&widened, expert.up.input_scale);
        decode_inputs((&codes, &scales))
    };
    let gate_factor = f64::from(expert.gate.global * expert.gate.input_scale);
    let up_factor = f64::from(expert.up.global * expert.up.input_scale);
    let mut scalar_hidden = Vec::with_capacity(tokens * EXPERT_HIDDEN);
    for token in 0..tokens {
        let g_in = &gate_inputs[token * EXPERT_INPUT..(token + 1) * EXPERT_INPUT];
        let u_in = &up_inputs[token * EXPERT_INPUT..(token + 1) * EXPERT_INPUT];
        for row in 0..EXPERT_HIDDEN {
            let g = dot(
                &gate.values[row * EXPERT_INPUT..(row + 1) * EXPERT_INPUT],
                g_in,
            )
            .0 * gate_factor;
            let u = dot(
                &up.values[row * EXPERT_INPUT..(row + 1) * EXPERT_INPUT],
                u_in,
            )
            .0 * up_factor;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "FP32 is the kernel's format"
            )]
            scalar_hidden.push(gated(g, u) as f32);
        }
    }

    let (hidden_codes, hidden_scales) = quantize(&scalar_hidden, expert.down.input_scale);
    let down_inputs = decode_inputs((&hidden_codes, &hidden_scales));
    let down_factor = f64::from(expert.down.global * expert.down.input_scale);
    let mut scalar_output = Vec::with_capacity(tokens * EXPERT_INPUT);
    for token in 0..tokens {
        let input = &down_inputs[token * EXPERT_HIDDEN..(token + 1) * EXPERT_HIDDEN];
        for row in 0..EXPERT_INPUT {
            let weights = &down.values[row * EXPERT_HIDDEN..(row + 1) * EXPERT_HIDDEN];
            scalar_output.push(dot(weights, input).0 * down_factor);
        }
    }

    for card in cards() {
        let on_device = ExpertOnDevice::upload(&card.context, &expert).unwrap();
        let batch = Batch::new(&card.context, &activations).unwrap();
        card.kernels
            .queue_expert_fp4((&card.stream, &on_device, &batch, Trace::Off))
            .unwrap();
        card.stream.sync().unwrap();
        let codes = read_all::<u8>(&batch.hidden_codes);
        let flipped = codes
            .iter()
            .zip(&hidden_codes)
            .filter(|(a, b)| a != b)
            .count();
        let output = read_all::<f32>(&batch.output);
        let error: f64 = output
            .iter()
            .zip(&scalar_output)
            .map(|(a, b)| (f64::from(*a) - b).powi(2))
            .sum();
        let power: f64 = scalar_output.iter().map(|value| value * value).sum();
        let relative = (error / power).sqrt();
        println!(
            "{} fp4 end to end: {flipped} of {} hidden bytes differ, relative error {relative:.2e}",
            card.name,
            codes.len()
        );
        assert!(relative < 1e-2, "relative error {relative}");
    }
}

/// The FP4 path at the rounding boundaries: exact ties, saturation, signed zero, a zero block.
#[test]
#[ignore = "needs both GPUs"]
fn fp4_quantize_rounds_ties_and_saturates_as_documented() {
    // With input_scale 1 and a block maximum of 6, the block scale is exactly 1 and values map to
    // codes unscaled, exposing every tie of the E2M1 grid.
    let mut values = vec![0f32; 2048];
    let ties = [
        6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -5.0, 5.5, 0.26, -0.0, 0.0, 1.0,
    ];
    values[..16].copy_from_slice(&ties);
    values[16] = 60000.0;
    values[17] = -60000.0;
    for (index, value) in values.iter_mut().enumerate().skip(32) {
        // Scan a dense range of magnitudes through the rest of the token.
        #[expect(clippy::cast_precision_loss, reason = "indexes are small")]
        let offset = index as f32;
        *value = (offset - 1000.0) * 0.0171;
    }

    let halves: Vec<u16> = values.iter().map(|value| f32_to_f16_bits(*value)).collect();
    let widened: Vec<f32> = halves.iter().map(|bits| f16_bits_to_f32(*bits)).collect();
    let (codes, scales) = quantize(&widened, 1.0);
    assert_eq!(scales[0], 0x38, "a block maximum of 6 has scale 1");
    // By hand, low nibble first: 6>7, 0.25>0 | 0.75>2, 1.25>2 | 1.75>4, 2.5>4 | 3.5>6, 5>6 |
    // -0.25>8, -0.75>a | -5>e, 5.5>7 | 0.26>1, -0>8 | 0>0, 1>2.
    assert_eq!(codes[..8], [0x07, 0x22, 0x44, 0x66, 0xa8, 0x7e, 0x81, 0x20]);
    assert_eq!(scales[1], 0x7e, "a huge block saturates its scale at 448");
    assert_eq!(codes[8], 0xf7, "and its values saturate at +-6");

    for card in cards() {
        let input = card.context.alloc(4096).unwrap();
        input.write((0, halves.as_slice())).unwrap();
        let out_codes = card.context.alloc(1024).unwrap();
        let out_scales = card.context.alloc(128).unwrap();
        card.kernels
            .quantize_f16((
                &card.stream,
                &QuantizeF16Params {
                    input: input.ptr().0,
                    codes: out_codes.ptr().0,
                    scales: out_scales.ptr().0,
                    inverse_scale: 1.0,
                    values: 2048,
                    ..QuantizeF16Params::default()
                },
                1,
            ))
            .unwrap();
        card.stream.sync().unwrap();
        assert_eq!(read_all::<u8>(&out_codes), codes, "{}", card.name);
        assert_eq!(read_all::<u8>(&out_scales), scales, "{}", card.name);
    }
}

/// The dense BF16 product, including row and token counts that do not fill a tile.
#[test]
#[ignore = "needs both GPUs"]
fn bf16_gemm_matches_scalar_on_both_cards() {
    for (rows, cols, tokens) in [
        (37usize, 64usize, 11usize),
        (512, 2048, 8),
        (1, 2048, 3),
        (640, 2048, 1),
    ] {
        let mut rng = Rng::new(61);
        let weights: Vec<u16> = (0..rows * cols)
            .map(|_| f32_to_bf16_bits(rng.normal() * 0.05))
            .collect();
        let inputs: Vec<u16> = (0..tokens * cols)
            .map(|_| f32_to_bf16_bits(rng.normal()))
            .collect();
        let matrix = Decoded {
            rows,
            cols,
            values: weights
                .iter()
                .map(|bits| f64::from(bf16_bits_to_f32(*bits)))
                .collect(),
        };
        let exact_inputs: Vec<f64> = inputs
            .iter()
            .map(|bits| f64::from(bf16_bits_to_f32(*bits)))
            .collect();
        for card in cards() {
            let weight_buffer = card.context.alloc(rows * cols * 2).unwrap();
            weight_buffer.write((0, weights.as_slice())).unwrap();
            let input_buffer = card.context.alloc(tokens * cols * 2).unwrap();
            input_buffer.write((0, inputs.as_slice())).unwrap();
            let output = card.context.alloc(tokens * rows * 4).unwrap();
            card.kernels
                .gemm_bf16((
                    &card.stream,
                    &GemmBf16Params {
                        weights: weight_buffer.ptr().0,
                        inputs: input_buffer.ptr().0,
                        output: output.ptr().0,
                        rows: u32::try_from(rows).unwrap(),
                        cols: u32::try_from(cols).unwrap(),
                        tokens: u32::try_from(tokens).unwrap(),
                        reserved: 0,
                    },
                ))
                .unwrap();
            card.stream.sync().unwrap();
            let mut worst = Worst::default();
            let actual = read_all::<f32>(&output);
            compare_product(
                &mut worst,
                (&matrix, &exact_inputs, 1.0, cols / 16, &actual),
            );
            worst.finish(&format!("{} bf16 {rows}x{cols} T={tokens}", card.name));
        }
    }
}

/// A captured graph computes the same bytes as direct launches.
#[test]
#[ignore = "needs both GPUs"]
fn captured_graph_reproduces_direct_launches() {
    let expert = fixture::expert((7, ScaleRange::CHECKPOINT));
    let activations = fixture::activations((71, 8));
    for card in cards() {
        let on_device = ExpertOnDevice::upload(&card.context, &expert).unwrap();
        let direct = Batch::new(&card.context, &activations).unwrap();
        card.kernels
            .queue_expert_e2m1((&card.stream, &on_device, &direct, Trace::Off))
            .unwrap();
        card.stream.sync().unwrap();

        let captured = Batch::new(&card.context, &activations).unwrap();
        let capture = card.stream.begin_capture().unwrap();
        card.kernels
            .queue_expert_e2m1((&card.stream, &on_device, &captured, Trace::Off))
            .unwrap();
        let graph = capture.end().unwrap();
        let exec = graph.instantiate().unwrap();
        for _ in 0..3 {
            card.stream.launch_graph(&exec).unwrap();
        }

        card.stream.sync().unwrap();
        assert_eq!(
            read_all::<f32>(&direct.output)
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            read_all::<f32>(&captured.output)
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "{}",
            card.name
        );
        println!(
            "{}: graph of 2 launches ran 3 times with identical output",
            card.name
        );
    }
}

/// A launch right after an upload sees the uploaded bytes. `cuMemcpyHtoD` from pageable memory may
/// return before its DMA finishes, and these streams do not order themselves after it, so the
/// wrapper has to wait. Each round uploads a new value and has a kernel read it back at once.
#[test]
#[ignore = "needs both GPUs"]
fn a_launch_sees_the_upload_before_it() {
    const ROUNDS: u32 = 20_000;
    for card in cards() {
        for lines in [256usize, 1024] {
            let region = card.context.alloc(lines * 64).unwrap();
            let sink = card.context.alloc(lines * 8).unwrap();
            let params = HostTrafficParams {
                region: region.ptr().0,
                sink: sink.ptr().0,
                sink_words: u32::try_from(lines).unwrap(),
                write: 0,
                access_bytes: 4,
                reserved: 0,
            };
            let mut data = vec![0u32; lines * 16];
            let mut stale = 0usize;
            for round in 1..=ROUNDS {
                for line in data.as_chunks_mut::<16>().0 {
                    line[0] = round;
                }

                region.write((0, data.as_slice())).unwrap();
                card.kernels
                    .host_traffic((&card.stream, &params, lines * 64))
                    .unwrap();
                card.stream.sync().unwrap();
                let seen = read_all::<u64>(&sink);
                stale += usize::from(seen.iter().any(|value| *value != u64::from(round)));
            }

            println!(
                "{}: {lines} lines, {stale} of {ROUNDS} rounds read stale data",
                card.name
            );
            assert_eq!(stale, 0, "{}", card.name);
        }
    }
}
