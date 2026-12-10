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

#[cfg(test)]
mod tests {
    use super::{
        decode_e2m1, decode_e4m3, decode_ue4m3, is_e4m3_nan, is_valid_block_scale, split_codes,
    };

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
