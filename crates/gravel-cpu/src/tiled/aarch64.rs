//! The tile kernels with NEON. See [`super`] for the layout.
//!
//! The x86-64 kernels split an activation into three unsigned byte planes and multiply bytes; the integers they add are
//! still exact sums of `2 * e2m1 * fixed` over fixed groups of columns. This kernel keeps each fixed-point activation as
//! an `i32` and multiplies it by the widened weight, which gives the same integers. Per step and row pair it forms the
//! same four lanes as one 128-bit half of an x86-64 quad, `[even a, odd a, even b, odd b]`, where `a` is columns 0 to 3
//! and 8 to 11 and `b` columns 4 to 7 and 12 to 15, converts them to `f32` (to nearest, ties to even, as `vcvtdq2ps`)
//! and adds them times the block scale with one fused multiply-add per lane. A row is `a + b` at the end. The other
//! operations (`exp`, the BF16 roundings, the conversion to fixed point) are the same operations in the same order.
//! So the results have the bits of the x86-64 kernels, which a test checks with hashes recorded on x86-64.
//!
//! No sum overflows: a lane adds 8 products of at most `12 * 2^23`.

#![allow(
    clippy::cast_precision_loss,
    reason = "the only integer converted to `f32` is a power of two"
)]
#![allow(
    clippy::wildcard_imports,
    reason = "this module uses dozens of intrinsics"
)]

use super::{
    Hidden, OFFSET, QUADS, SMALLEST_PEAK, STEP_BYTES, STEP_CODE_BYTES, STEPS_PER_PASS,
    TOKENS_PER_PASS, TileJob, TileOut,
};
use crate::format::E2M1_DOUBLED;
use std::arch::aarch64::*;
use std::iter::zip;

/// Pairs of rows in a tile.
const PAIRS: usize = QUADS * 2;

/// The 16 activations of one step as signed fixed-point numbers, in column order.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub struct StepInput {
    /// The values.
    fixed: [i32; 16],
}

impl StepInput {
    /// An input of zeros.
    pub const ZERO: Self = Self { fixed: [0; 16] };
}

/// Two rows of one step, decoded: the weights of each lane's columns and the scales of the lanes.
#[derive(Clone, Copy)]
struct PairWeights {
    /// `2 * e2m1`: even row columns 0-3, odd row 0-3, even 4-7, odd 4-7, then the same for columns 8 to 15.
    weights: [int8x16_t; 2],
    /// The block scales `[even, odd, even, odd]`.
    scale: float32x4_t,
}

/// Loads four floats from an array.
#[inline]
#[target_feature(enable = "neon")]
fn load_floats(values: &[f32; 4]) -> float32x4_t {
    // SAFETY: the array holds the four values read.
    unsafe { vld1q_f32(values.as_ptr()) }
}

/// Stores four floats to an array.
#[inline]
#[target_feature(enable = "neon")]
fn store_floats((values, out): (float32x4_t, &mut [f32; 4])) {
    // SAFETY: the array holds the four values written.
    unsafe { vst1q_f32(out.as_mut_ptr(), values) };
}

/// `e^x` of each lane, the polynomial of the x86-64 kernel with the same operations in the same order.
#[inline]
#[target_feature(enable = "neon")]
fn exp_lanes(x: float32x4_t) -> float32x4_t {
    let x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0)), vdupq_n_f32(-87.0));
    let whole = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(std::f32::consts::LOG2_E)));
    // `x - whole * c` with one rounding, which is `vfnmadd` on x86-64.
    let r = vfmsq_f32(x, whole, vdupq_n_f32(0.693_359_4));
    let r = vfmsq_f32(r, whole, vdupq_n_f32(-2.121_944_4e-4));
    let mut poly = vdupq_n_f32(1.0 / 5040.0);
    for coefficient in [
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        poly = vfmaq_f32(vdupq_n_f32(coefficient), poly, r);
    }

    let exponent = vaddq_s32(vcvtnq_s32_f32(whole), vdupq_n_s32(127));
    vmulq_f32(poly, vreinterpretq_f32_s32(vshlq_n_s32::<23>(exponent)))
}

/// The largest magnitude of a vector, or `None` if a value is not finite.
#[target_feature(enable = "neon")]
fn peak(values: &[f32]) -> Option<f32> {
    let infinity = vdupq_n_f32(f32::INFINITY);
    let mut largest = vdupq_n_f32(0.0);
    let mut good = vdupq_n_u32(u32::MAX);
    for chunk in values.as_chunks::<4>().0 {
        let magnitude = vabsq_f32(load_floats(chunk));
        // False for infinities and NaN, as the x86-64 kernel's "not less than infinity" is true for them.
        good = vandq_u32(good, vcltq_f32(magnitude, infinity));
        largest = vmaxq_f32(largest, magnitude);
    }

    if vminvq_u32(good) == 0 {
        return None;
    }

    let mut lanes = [0.0; 4];
    store_floats((largest, &mut lanes));
    Some(lanes.into_iter().fold(0.0, f32::max))
}

/// Decodes four unsigned E4M3 scales to `f32`, bit for bit as the x86-64 kernel. `0x7f` decodes as 480.
#[inline]
#[target_feature(enable = "neon")]
fn decode_scales(bytes: uint32x4_t) -> float32x4_t {
    let shifted = vshlq_n_u32::<20>(bytes);
    let normal = vaddq_u32(shifted, vdupq_n_u32(120 << 23));
    // A subnormal is `mantissa * 2^-9`, read here as `2^-6 * (1 + mantissa / 8) - 2^-6`.
    let raised = vreinterpretq_f32_u32(vaddq_u32(shifted, vdupq_n_u32(121 << 23)));
    let subnormal = vsubq_f32(raised, vdupq_n_f32(0.015_625));
    let is_subnormal = vcltq_u32(bytes, vdupq_n_u32(8));
    vbslq_f32(is_subnormal, subnormal, vreinterpretq_f32_u32(normal))
}

/// Widens four bytes, lanes 0 to 3 of a vector of 16, to `u32`.
#[inline]
#[target_feature(enable = "neon")]
fn widen_bytes(bytes: uint8x16_t) -> [uint32x4_t; 4] {
    let low = vmovl_u8(vget_low_u8(bytes));
    let high = vmovl_high_u8(bytes);
    [
        vmovl_u16(vget_low_u16(low)),
        vmovl_high_u16(low),
        vmovl_u16(vget_low_u16(high)),
        vmovl_high_u16(high),
    ]
}

/// Widens 16 signed bytes to four vectors of `i32`, four bytes each.
#[inline]
#[target_feature(enable = "neon")]
fn widen_weights(bytes: int8x16_t) -> [int32x4_t; 4] {
    let low = vmovl_s8(vget_low_s8(bytes));
    let high = vmovl_high_s8(bytes);
    [
        vmovl_s16(vget_low_s16(low)),
        vmovl_high_s16(low),
        vmovl_s16(vget_low_s16(high)),
        vmovl_high_s16(high),
    ]
}

/// Decodes the eight row pairs of one step.
#[inline]
#[target_feature(enable = "neon")]
fn decode_step(step: &[u8; STEP_BYTES]) -> [PairWeights; PAIRS] {
    // SAFETY: the table holds the sixteen bytes read.
    let table = unsafe { vld1q_s8(E2M1_DOUBLED.as_ptr()) };
    // SAFETY: a step has 16 scale bytes after its 128 code bytes.
    let scale_bytes = unsafe { vld1q_u8(step[STEP_CODE_BYTES..].as_ptr()) };
    let scales = widen_bytes(scale_bytes).map(|bytes| decode_scales(bytes));
    let mask = vdupq_n_u8(0x0f);
    let (codes, _) = step[..STEP_CODE_BYTES].as_chunks::<16>();
    std::array::from_fn(|pair| {
        // SAFETY: the chunk holds the sixteen bytes read.
        let bytes = unsafe { vld1q_u8(codes[pair].as_ptr()) };
        let low = vqtbl1q_s8(table, vandq_u8(bytes, mask));
        let high = vqtbl1q_s8(table, vshrq_n_u8::<4>(bytes));
        // Rows `4q` to `4q + 3` have scales in one vector; this pair takes its two as `[even, odd, even, odd]`.
        let four = vreinterpretq_f64_f32(scales[pair / 2]);
        let scale = vreinterpretq_f32_f64(if pair % 2 == 0 {
            vdupq_laneq_f64::<0>(four)
        } else {
            vdupq_laneq_f64::<1>(four)
        });
        PairWeights {
            weights: [vzip1q_s8(low, high), vzip2q_s8(low, high)],
            scale,
        }
    })
}

/// Adds one decoded row pair times one step's input to the pair's four lane sums.
#[inline]
#[target_feature(enable = "neon")]
fn add_pair((pair, input): (&PairWeights, &[int32x4_t; 4]), sum: float32x4_t) -> float32x4_t {
    let [g0, g1, g2, g3] = widen_weights(pair.weights[0]);
    let [h0, h1, h2, h3] = widen_weights(pair.weights[1]);
    let even_a = vmlaq_s32(vmulq_s32(g0, input[0]), h0, input[2]);
    let odd_a = vmlaq_s32(vmulq_s32(g1, input[0]), h1, input[2]);
    let even_b = vmlaq_s32(vmulq_s32(g2, input[1]), h2, input[3]);
    let odd_b = vmlaq_s32(vmulq_s32(g3, input[1]), h3, input[3]);
    let lanes = vpaddq_s32(vpaddq_s32(even_a, odd_a), vpaddq_s32(even_b, odd_b));
    vfmaq_f32(sum, vcvtq_f32_s32(lanes), pair.scale)
}

/// Loads a step's input as columns 0-3, 4-7, 8-11 and 12-15.
#[inline]
#[target_feature(enable = "neon")]
fn load_input(input: &StepInput) -> [int32x4_t; 4] {
    // SAFETY: the array holds 16 values, so each load of four from a multiple of four is in bounds.
    std::array::from_fn(|quarter| unsafe { vld1q_s32(input.fixed[4 * quarter..].as_ptr()) })
}

/// Adds the two lanes of each row and puts the 16 rows in order.
#[inline]
#[target_feature(enable = "neon")]
fn collect_rows((sums, out): ([float32x4_t; PAIRS], &mut TileOut)) {
    for (pair, sum) in sums.iter().enumerate() {
        let rows = vadd_f32(vget_low_f32(*sum), vget_high_f32(*sum));
        out[2 * pair] = vget_lane_f32::<0>(rows);
        out[2 * pair + 1] = vget_lane_f32::<1>(rows);
    }
}

/// One tile for one token, decoding as it goes.
#[inline]
#[target_feature(enable = "neon")]
fn alone((steps, inputs): (&[[u8; STEP_BYTES]], &[StepInput]), out: &mut TileOut) {
    let mut sums = [vdupq_n_f32(0.0); PAIRS];
    for (step, input) in zip(steps, inputs) {
        let pairs = decode_step(step);
        let input = load_input(input);
        for (pair, sum) in zip(&pairs, &mut sums) {
            *sum = add_pair((pair, &input), *sum);
        }
    }

    collect_rows((sums, out));
}

/// One tile for every token of the job.
#[target_feature(enable = "neon")]
pub fn tile_neon(job: TileJob<'_>) {
    let TileJob {
        steps,
        inputs,
        tokens,
        out,
    } = job;
    let count = steps.len();
    let input = |token: &u32| &inputs[*token as usize * count..][..count];
    if let ([token], [out]) = (tokens, &mut *out) {
        alone((steps, input(token)), out);
        return;
    }

    let empty = PairWeights {
        weights: [vdupq_n_s8(0); 2],
        scale: vdupq_n_f32(0.0),
    };
    let mut decoded = [[empty; PAIRS]; STEPS_PER_PASS];
    for (tokens, out) in zip(
        tokens.chunks(TOKENS_PER_PASS),
        out.chunks_mut(TOKENS_PER_PASS),
    ) {
        let mut sums = [[vdupq_n_f32(0.0); PAIRS]; TOKENS_PER_PASS];
        for (pass, steps) in steps.chunks(STEPS_PER_PASS).enumerate() {
            let decoded = &mut decoded[..steps.len()];
            for (step, pairs) in zip(steps, decoded.iter_mut()) {
                *pairs = decode_step(step);
            }

            let start = pass * STEPS_PER_PASS;
            for (token, sums) in zip(tokens, &mut sums) {
                for (pairs, step_input) in zip(&*decoded, &input(token)[start..][..steps.len()]) {
                    let step_input = load_input(step_input);
                    for (pair, sum) in zip(pairs, sums.iter_mut()) {
                        *sum = add_pair((pair, &step_input), *sum);
                    }
                }
            }
        }

        for (sums, out) in zip(sums, out) {
            collect_rows((sums, out));
        }
    }
}

/// Rounds each lane to BF16, to nearest with ties to even, and keeps it as `f32`.
#[inline]
#[target_feature(enable = "neon")]
fn round_bf16(values: float32x4_t) -> float32x4_t {
    let bits = vreinterpretq_u32_f32(values);
    let odd = vandq_u32(vshrq_n_u32::<16>(bits), vdupq_n_u32(1));
    let raised = vaddq_u32(vaddq_u32(bits, vdupq_n_u32(0x7fff)), odd);
    vreinterpretq_f32_u32(vandq_u32(raised, vdupq_n_u32(!0xffff)))
}

/// `silu(gate) * up` with gate, up, silu and the product each rounded to BF16, as the x86-64 kernel does. Lengths are
/// multiples of 8.
#[target_feature(enable = "neon")]
pub fn hidden_bf16(job: Hidden<'_>) {
    let Hidden { gate, up, out } = job;
    let one = vdupq_n_f32(1.0);
    let inputs = zip(gate.as_chunks::<4>().0, up.as_chunks::<4>().0);
    for ((gate, up), out) in zip(inputs, out.as_chunks_mut::<4>().0) {
        let gate = round_bf16(load_floats(gate));
        let up = round_bf16(load_floats(up));
        let negated = vsubq_f32(vdupq_n_f32(0.0), gate);
        let silu = round_bf16(vdivq_f32(gate, vaddq_f32(one, exp_lanes(negated))));
        store_floats((round_bf16(vmulq_f32(silu, up)), out));
    }
}

/// Converts a vector to fixed point, as the x86-64 kernel does. Returns the factor to multiply a sum of
/// `2 * e2m1 * fixed` by, or `None` if a value is not finite. A vector whose peak is below `2^-100` counts as zero.
///
/// A value that rounds to exactly `2^23` (an `f32` peak whose significand is all ones) wraps to `-2^23`, because that
/// is what the x86-64 kernel's three byte planes hold for it; keeping it keeps the bits of the two kernels equal.
#[target_feature(enable = "neon")]
pub fn quantize((values, out): (&[f32], &mut [StepInput])) -> Option<f32> {
    let largest = peak(values)?;
    let usable = largest >= SMALLEST_PEAK;
    // The power of two below the peak, so that every value is below 2^23 after scaling.
    let power = f32::from_bits(largest.to_bits() & 0x7f80_0000);
    let scale = if usable {
        (OFFSET / 2) as f32 / power
    } else {
        0.0
    };
    let scale = vdupq_n_f32(scale);
    let offset = vdupq_n_s32(OFFSET);
    // The 24 bits that the planes keep.
    let planes = vdupq_n_s32((1 << 24) - 1);
    for (columns, step) in zip(values.as_chunks::<16>().0, out) {
        let (quarters, _) = columns.as_chunks::<4>();
        let (targets, _) = step.fixed.as_chunks_mut::<4>();
        for (quarter, target) in zip(quarters, targets) {
            let fixed = vcvtnq_s32_f32(vmulq_f32(load_floats(quarter), scale));
            let kept = vsubq_s32(vandq_s32(vaddq_s32(fixed, offset), planes), offset);
            // SAFETY: the array holds the four values written.
            unsafe { vst1q_s32(target.as_mut_ptr(), kept) };
        }
    }

    Some(if usable {
        power / (OFFSET / 2) as f32 * 0.5
    } else {
        0.0
    })
}

/// Converts BF16 bit patterns to `f32`. The length is a multiple of 8.
#[target_feature(enable = "neon")]
pub fn bf16_to_f32((source, out): (&[u16], &mut [f32])) {
    for (values, floats) in zip(source.as_chunks::<4>().0, out.as_chunks_mut::<4>().0) {
        // SAFETY: the array holds the four values read.
        let loaded = unsafe { vld1_u16(values.as_ptr()) };
        store_floats((vreinterpretq_f32_u32(vshll_n_u16::<16>(loaded)), floats));
    }
}
