//! The NVFP4 element and scale formats, verified against the checkpoint.
//!
//! A value is `e2m1(code) * e4m3(block_scale) * global_scale`. Each byte holds two codes, **low
//! nibble first**: on layer 0, expert 0, this order gives a normalized squared error of 0.0078
//! against the BF16 weights, and the opposite order 2.05. Each block of 16 consecutive values in a
//! row shares one scale. Shapes are in `docs/spec/text-decoder.md`.
//!
//! The same E4M3 bit pattern is read two ways, so each has its own decoder:
//!
//! - **Expert block scales are unsigned UE4M3.** The tensor core ignores the sign bit and reads
//!   `0x7f` as NaN, so only `0x00..=0x7e` mean the same to Rust and to the hardware. Use
//!   [`decode_ue4m3`], which refuses everything else. The converter refuses those bytes too.
//! - **N-gram values are signed FP8 E4M3.** Negative values are legitimate and `0x7f` and `0xff`
//!   are the NaN codes. Use [`decode_e4m3`].

use std::cmp::Ordering;

/// Magnitudes of the E2M1 format, indexed by the low three bits of a code.
const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Values sharing one block scale.
pub const BLOCK_VALUES: usize = 16;

/// Decodes a 4-bit E2M1 code, in which bit 3 is the sign.
#[must_use]
pub fn decode_e2m1(code: u8) -> f32 {
    let magnitude = E2M1_MAGNITUDES[usize::from(code & 0x7)];
    match code & 0x8 {
        0 => magnitude,
        _ => -magnitude,
    }
}

/// Whether a byte is one of signed E4M3's two NaN codes, `0x7f` and `0xff`.
#[must_use]
pub const fn is_e4m3_nan(byte: u8) -> bool {
    byte & 0x7f == 0x7f
}

/// Whether a byte is an expert block scale on which Rust and the tensor core agree: `0x00..=0x7e`.
#[must_use]
pub const fn is_valid_block_scale(byte: u8) -> bool {
    byte < 0x7f
}

/// Decodes an expert block scale as unsigned UE4M3, or returns `None` for a byte the hardware would
/// read differently: `0x7f` is NaN, and a set sign bit would be ignored.
#[must_use]
pub fn decode_ue4m3(byte: u8) -> Option<f32> {
    is_valid_block_scale(byte).then(|| decode_e4m3(byte))
}

/// Decodes a signed FP8 E4M3 value: exponent bias 7, subnormals, a maximum magnitude of 448, and NaN
/// for `0x7f` and `0xff`. This is for n-gram values; expert block scales use [`decode_ue4m3`].
#[must_use]
pub fn decode_e4m3(byte: u8) -> f32 {
    if is_e4m3_nan(byte) {
        return f32::NAN;
    }

    let exponent = i32::from((byte >> 3) & 0xf);
    let mantissa = f32::from(byte & 0x7) / 8.0;
    let magnitude = match exponent {
        0 => mantissa * 2f32.powi(-6),
        _ => (1.0 + mantissa) * 2f32.powi(exponent - 7),
    };
    match byte & 0x80 {
        0 => magnitude,
        _ => -magnitude,
    }
}

/// Splits a packed byte into its two codes, in value order.
#[must_use]
pub fn split_codes(byte: u8) -> (u8, u8) {
    (byte & 0xf, byte >> 4)
}

/// The largest finite E4M3 value.
const E4M3_MAX: f32 = 448.0;

/// Rounds a value to the nearest E2M1 code as `cvt.rn.satfinite.e2m1x2.f32` does: ties go to the even code,
/// magnitudes above 6 saturate to 6, and the sign is kept, also that of zero.
#[must_use]
pub fn round_e2m1(value: f32) -> u8 {
    let sign = if value.is_sign_negative() { 8 } else { 0 };
    let magnitude = value.abs();
    let (code, _) = E2M1_MAGNITUDES.iter().zip(0u8..).fold(
        (0u8, f32::INFINITY),
        |(best, distance), (candidate, code)| {
            let gap = (candidate - magnitude).abs();
            match gap.total_cmp(&distance) {
                Ordering::Less => (code, gap),
                Ordering::Equal if code % 2 == 0 => (code, gap),
                _ => (best, distance),
            }
        },
    );
    sign | code
}

/// Rounds a non-negative value to the nearest E4M3 byte as `cvt.rn.satfinite.e4m3x2.f32` does: ties go to the
/// even byte, and values from 448 up, infinity too, saturate to 448. NaN gives the NaN byte `0x7f`.
#[must_use]
pub fn round_e4m3(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7f;
    }

    if value >= E4M3_MAX {
        return 0x7e;
    }

    let (byte, _) = (0..=0x7eu8).fold((0u8, f32::INFINITY), |(best, distance), byte| {
        let gap = (decode_e4m3(byte) - value).abs();
        match gap.total_cmp(&distance) {
            Ordering::Less => (byte, gap),
            Ordering::Equal if byte % 2 == 0 => (byte, gap),
            _ => (best, distance),
        }
    });
    byte
}

/// Activations rounded to NVFP4 for the FP4 tensor core: codes packed low nibble first, and one E4M3 scale for each
/// block of [`BLOCK_VALUES`]. A value is `e2m1(code) * e4m3(scale) * input_scale`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Activations {
    /// Two codes per byte.
    pub codes: Vec<u8>,
    /// One per block.
    pub scales: Vec<u8>,
}

/// Rounds activations to NVFP4 (W4A4) with a projection's `input_scale`.
///
/// The rule: `y = x * (1 / input_scale)` in FP32. Each block of 16 values takes the E4M3 scale nearest to
/// `max|y| * (1 / 6)` ([`round_e4m3`]), and each value the E2M1 code nearest to `y / scale` ([`round_e2m1`]); a scale
/// of zero gives codes of +0. Every step is one FP32 operation, rounded to nearest, as the kernels compute it.
///
/// **This rule is inferred, not documented by the checkpoint's makers.** The checkpoint has one `input_scale` per
/// projection, near 0.002 for gate and up. A single global scale would saturate every activation near 1, while
/// `input_scale * 6 * 448` is a plausible calibrated maximum, so `input_scale` reads as the global scale of the
/// activations, as `weight_scale_2` is the weights' one, and the tensor core takes a block scale for them. Basalt's
/// prompt kernels round activations the same way (`docs/spec/basalt-notes.md`), which is evidence, not a source.
///
/// A slice whose length is not a multiple of 16 has its last block padded with zeros.
#[must_use]
pub fn quantize_activations((values, input_scale): (&[f32], f32)) -> Activations {
    let inverse = input_scale.recip();
    let mut codes = Vec::with_capacity(values.len().div_ceil(2));
    let mut scales = Vec::with_capacity(values.len().div_ceil(BLOCK_VALUES));
    for block in values.chunks(BLOCK_VALUES) {
        let divided: Vec<f32> = block.iter().map(|value| value * inverse).collect();
        let largest = divided
            .iter()
            .fold(0f32, |largest, value| largest.max(value.abs()));
        let scale = round_e4m3(largest * (1.0 / 6.0));
        let decoded = decode_e4m3(scale);
        scales.push(scale);
        let block_codes: Vec<u8> = divided
            .iter()
            .map(|value| {
                if decoded > 0.0 {
                    round_e2m1(value / decoded)
                } else {
                    0
                }
            })
            .collect();
        codes.extend(
            block_codes
                .chunks(2)
                .map(|pair| pair[0] | (pair.get(1).copied().unwrap_or(0) << 4)),
        );
    }

    Activations { codes, scales }
}

impl Activations {
    /// The values the tensor core multiplies, `e2m1 * e4m3`, without `input_scale`. Each is exact in FP32.
    #[must_use]
    pub fn values(&self) -> Vec<f32> {
        self.codes
            .iter()
            .enumerate()
            .flat_map(|(index, byte)| {
                let scale = decode_e4m3(self.scales[index * 2 / BLOCK_VALUES]);
                let (low, high) = split_codes(*byte);
                [decode_e2m1(low) * scale, decode_e2m1(high) * scale]
            })
            .collect()
    }

    /// The activations as the rounding leaves them, `e2m1 * e4m3 * input_scale`, with one FP32 rounding each.
    #[must_use]
    pub fn dequantized(&self, input_scale: f32) -> Vec<f32> {
        self.values()
            .into_iter()
            .map(|value| value * input_scale)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        decode_e2m1, decode_e4m3, decode_ue4m3, is_e4m3_nan, is_valid_block_scale,
        quantize_activations, round_e2m1, round_e4m3, split_codes,
    };

    mod round_e2m1_values {
        use super::{decode_e2m1, round_e2m1};

        #[test]
        fn rounds_to_nearest_with_ties_to_the_even_code() {
            assert_eq!(round_e2m1(0.25), 0x0);
            assert_eq!(round_e2m1(0.75), 0x2);
            assert_eq!(round_e2m1(1.25), 0x2);
            assert_eq!(round_e2m1(2.5), 0x4);
            assert_eq!(round_e2m1(5.0), 0x6);
            assert_eq!(round_e2m1(1.3), 0x3);
        }

        #[test]
        fn saturates_and_keeps_the_sign() {
            assert_eq!(round_e2m1(6.4), 0x7);
            assert_eq!(round_e2m1(-100.0), 0xf);
            assert_eq!(round_e2m1(-0.0), 0x8);
            assert_eq!(round_e2m1(-0.1), 0x8);
            assert!((decode_e2m1(round_e2m1(-3.2)) + 3.0).abs() < f32::EPSILON);
        }
    }

    mod round_e4m3_values {
        use super::{decode_e4m3, round_e4m3};

        #[test]
        fn returns_every_byte_for_its_own_value() {
            for byte in 0..=0x7eu8 {
                assert_eq!(round_e4m3(decode_e4m3(byte)), byte);
            }
        }

        #[test]
        fn rounds_midpoints_to_the_even_byte_and_saturates() {
            // 1.0 is 0x38 and 1.125 is 0x39: their midpoint goes to 0x38.
            assert_eq!(round_e4m3(1.0625), 0x38);
            assert_eq!(round_e4m3(1.0626), 0x39);
            assert_eq!(round_e4m3(500.0), 0x7e);
            assert_eq!(round_e4m3(f32::INFINITY), 0x7e);
            assert_eq!(round_e4m3(f32::NAN), 0x7f);
            assert_eq!(round_e4m3(2f32.powi(-11)), 0x00);
        }
    }

    mod quantize_activations_blocks {
        use super::{decode_e4m3, quantize_activations};

        #[test]
        fn scales_each_block_by_its_largest_value_over_six() {
            let mut values = vec![0.0f32; 32];
            values[0] = 6.0 * 0.002;
            values[1] = -3.0 * 0.002;
            values[16] = 1.5 * 0.002;
            let rounded = quantize_activations((&values, 0.002));
            assert_eq!(rounded.codes.len(), 16);
            assert_eq!(rounded.scales.len(), 2);
            assert!((decode_e4m3(rounded.scales[0]) - 1.0).abs() < 1e-6);
            assert!((decode_e4m3(rounded.scales[1]) - 0.25).abs() < 1e-6);
            assert_eq!(rounded.codes[0], 0x7 | (0xd << 4));
            assert_eq!(rounded.codes[8], 0x7);
            let back = rounded.dequantized(0.002);
            assert!((back[0] - 0.012).abs() < 1e-6 && (back[1] + 0.006).abs() < 1e-6);
            assert!((back[16] - 0.003).abs() < 1e-6);
        }

        #[test]
        fn gives_zero_codes_for_a_block_of_zeros() {
            let rounded = quantize_activations((&[0.0; 16], 0.002));
            assert_eq!(rounded.scales, vec![0]);
            assert_eq!(rounded.codes, vec![0; 8]);
            assert!(rounded.values().iter().all(|value| *value == 0.0));
        }
    }

    mod decode_e2m1_codes {
        use super::decode_e2m1;

        #[test]
        fn covers_the_format_extremes_and_sign() {
            assert!((decode_e2m1(0x0)).abs() < f32::EPSILON);
            assert!((decode_e2m1(0x7) - 6.0).abs() < f32::EPSILON);
            assert!((decode_e2m1(0xf) + 6.0).abs() < f32::EPSILON);
        }
    }

    mod decode_e4m3_scales {
        use super::decode_e4m3;

        #[test]
        fn decodes_one_and_the_maximum() {
            assert!((decode_e4m3(0x38) - 1.0).abs() < f32::EPSILON);
            assert!((decode_e4m3(0x7e) - 448.0).abs() < f32::EPSILON);
        }

        #[test]
        fn decodes_negative_values() {
            assert!((decode_e4m3(0xb8) + 1.0).abs() < f32::EPSILON);
            assert!((decode_e4m3(0xfe) + 448.0).abs() < f32::EPSILON);
        }

        #[test]
        fn returns_nan_for_exactly_the_two_nan_codes() {
            for byte in 0..=255u8 {
                assert_eq!(
                    decode_e4m3(byte).is_nan(),
                    byte == 0x7f || byte == 0xff,
                    "{byte:#x}"
                );
            }
        }
    }

    mod decode_ue4m3_scales {
        use super::{decode_e4m3, decode_ue4m3};

        #[test]
        fn accepts_the_range_and_matches_signed_decoding_there() {
            for byte in 0..=0x7eu8 {
                let value = decode_ue4m3(byte).unwrap();
                assert_eq!(value.to_bits(), decode_e4m3(byte).to_bits(), "{byte:#x}");
                assert!(value >= 0.0 && value.is_finite(), "{byte:#x}");
            }
        }

        #[test]
        fn refuses_nan_and_every_sign_bit_byte() {
            for byte in 0x7f..=0xffu8 {
                assert_eq!(decode_ue4m3(byte), None, "{byte:#x}");
            }
        }

        #[test]
        fn keeps_the_boundaries() {
            assert_eq!(decode_ue4m3(0x00), Some(0.0));
            assert_eq!(decode_ue4m3(0x7e), Some(448.0));
        }
    }

    mod is_e4m3_nan_codes {
        use super::is_e4m3_nan;

        #[test]
        fn matches_only_the_two_codes() {
            let codes: Vec<u8> = (0..=255u8).filter(|byte| is_e4m3_nan(*byte)).collect();
            assert_eq!(codes, [0x7f, 0xff]);
        }
    }

    mod is_valid_block_scale_bytes {
        use super::is_valid_block_scale;

        #[test]
        fn accepts_exactly_up_to_0x7e() {
            let count = (0..=255u8)
                .filter(|byte| is_valid_block_scale(*byte))
                .count();
            assert_eq!(count, 0x7f);
            assert!(is_valid_block_scale(0x7e) && !is_valid_block_scale(0x7f));
        }
    }

    mod split_codes_order {
        use super::split_codes;

        #[test]
        fn returns_the_low_nibble_first() {
            assert_eq!(split_codes(0xab), (0xb, 0xa));
        }
    }
}
