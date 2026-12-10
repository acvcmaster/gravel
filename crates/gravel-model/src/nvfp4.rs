//! The NVFP4 element and scale formats, verified against the checkpoint.
//!
//! A value is `e2m1(code) * e4m3(block_scale) * global_scale`. Each byte holds two codes, **low
//! nibble first**: on layer 0, expert 0, this order gives a normalized squared error of 0.0078
//! against the BF16 weights, and the opposite order 2.05. Each block of 16 consecutive values in a
//! row shares one E4M3 scale. Shapes are in `docs/spec/text-decoder.md`.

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

/// Decodes an FP8 E4M3 scale: exponent bias 7, subnormals, and a maximum of 448.
#[must_use]
pub fn decode_e4m3(byte: u8) -> f32 {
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
    use super::{decode_e2m1, decode_e4m3, split_codes};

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
    }

    mod split_codes_order {
        use super::split_codes;

        #[test]
        fn returns_the_low_nibble_first() {
            assert_eq!(split_codes(0xab), (0xb, 0xa));
        }
    }
}
