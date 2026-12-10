//! Compile-time shapes and decode tables of the routed-expert NVFP4 tensors.
//!
//! The element and scale formats are those of `gravel_model::nvfp4`; a test checks every table
//! entry against it. The integer kernels work on `2 * e2m1`, which is an integer in `-12..=12`,
//! and split each E4M3 scale into an integer mantissa and a power of two.
//!
//! E4M3 has no infinity, and `0x7f` and `0xff` are NaN. Weights are assumed validated: the checkpoint
//! has no such scale and the converter refuses one, so no kernel checks for it. [`E4M3_VALUES`] holds
//! NaN for those two bytes, and [`SCALE_FOLDED`], an integer table, holds a meaningless finite value.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "const tables built from small integers, in `const fn`s where `From` is unavailable"
)]

/// Hidden size of the text decoder. A test checks it against `gravel_model::geometry`.
pub const HIDDEN: usize = 2048;
/// Width of an expert's intermediate layer. A test checks it against `gravel_model::geometry`.
pub const EXPERT_INTERMEDIATE: usize = 512;
/// Values sharing one block scale. A test checks it against `gravel_model::nvfp4`.
pub const BLOCK_VALUES: usize = 16;

/// Rows of the gate and up matrices.
pub const GATE_UP_ROWS: usize = EXPERT_INTERMEDIATE;
/// Rows of the down matrix.
pub const DOWN_ROWS: usize = HIDDEN;
/// Block scales in one gate or up row.
pub const GATE_UP_BLOCKS: usize = HIDDEN / BLOCK_VALUES;
/// Block scales in one down row.
pub const DOWN_BLOCKS: usize = EXPERT_INTERMEDIATE / BLOCK_VALUES;
/// Code bytes per block of 16 values.
pub const BLOCK_BYTES: usize = BLOCK_VALUES / 2;
/// Code bytes in the gate or up tensor.
pub const GATE_UP_CODE_BYTES: usize = GATE_UP_ROWS * GATE_UP_BLOCKS * BLOCK_BYTES;
/// Scale bytes in the gate or up tensor.
pub const GATE_UP_SCALE_BYTES: usize = GATE_UP_ROWS * GATE_UP_BLOCKS;
/// Code bytes in the down tensor.
pub const DOWN_CODE_BYTES: usize = DOWN_ROWS * DOWN_BLOCKS * BLOCK_BYTES;
/// Scale bytes in the down tensor.
pub const DOWN_SCALE_BYTES: usize = DOWN_ROWS * DOWN_BLOCKS;

/// `2 * e2m1(code)` for each 4-bit code, in the layout `vpshufb` looks up.
pub const E2M1_DOUBLED: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Number of power-of-two groups an E4M3 scale can belong to. Subnormals share the lowest.
pub const SCALE_GROUPS: usize = 15;

/// Sets `2^exponent` for an exponent in the normal range of `f32`.
const fn pow2(exponent: i32) -> f32 {
    f32::from_bits(((exponent + 127) as u32) << 23)
}

/// Decodes an E4M3 byte exactly as `gravel_model::nvfp4::decode_e4m3` does.
const fn e4m3(byte: u8) -> f32 {
    if byte & 0x7f == 0x7f {
        return f32::NAN;
    }

    let mantissa = (byte & 7) as i32;
    let exponent = ((byte >> 3) & 0xf) as i32;
    let magnitude = match exponent {
        0 => mantissa as f32 * pow2(-9),
        _ => (8 + mantissa) as f32 * pow2(exponent - 10),
    };
    match byte & 0x80 {
        0 => magnitude,
        _ => -magnitude,
    }
}

/// Builds [`E4M3_VALUES`].
const fn e4m3_table() -> [f32; 256] {
    let mut table = [0.0; 256];
    let mut byte = 0;
    while byte < 256 {
        table[byte] = e4m3(byte as u8);
        byte += 1;
    }
    table
}

/// Builds [`SCALE_FOLDED`].
const fn folded_table() -> [i32; 256] {
    let mut table = [0; 256];
    let mut byte = 0;
    while byte < 256 {
        let mantissa = (byte & 7) as i32;
        let exponent = ((byte >> 3) & 0xf) as u32;
        let magnitude = match exponent {
            0 => mantissa,
            _ => (8 + mantissa) << (exponent - 1),
        };
        table[byte] = match byte & 0x80 {
            0 => magnitude,
            _ => -magnitude,
        };
        byte += 1;
    }
    table
}

/// Builds [`GROUP_FACTOR`].
const fn group_factor_table() -> [f32; SCALE_GROUPS] {
    let mut table = [0.0; SCALE_GROUPS];
    let mut group = 0;
    while group < SCALE_GROUPS {
        table[group] = pow2(group as i32 - 9);
        group += 1;
    }
    table
}

/// Every E4M3 byte decoded to `f32`.
pub static E4M3_VALUES: [f32; 256] = e4m3_table();
/// An E4M3 byte as a signed integer in units of `2^-9`, the smallest step of the format.
pub static SCALE_FOLDED: [i32; 256] = folded_table();
/// `2^(group - 9)`: the value of one unit of a row folded down to its lowest group.
pub static GROUP_FACTOR: [f32; SCALE_GROUPS] = group_factor_table();

/// Sixteen quantized values, aligned for a 256-bit load.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub struct Block16(pub [i16; 16]);

/// Eight `f32` values, aligned for a 256-bit load.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub struct F32x8(pub [f32; 8]);

#[cfg(test)]
#[allow(dead_code, reason = "the tests use only a few constants")]
#[path = "../../gravel-model/src/geometry.rs"]
mod model_geometry;

#[cfg(test)]
#[allow(dead_code, reason = "the tests use only the decoders")]
#[path = "../../gravel-model/src/nvfp4.rs"]
mod model_nvfp4;

#[cfg(test)]
mod tests {
    use super::model_nvfp4::{decode_e2m1, decode_e4m3};
    use super::{
        BLOCK_VALUES, E2M1_DOUBLED, E4M3_VALUES, EXPERT_INTERMEDIATE, GROUP_FACTOR, HIDDEN,
        SCALE_FOLDED, model_geometry, model_nvfp4,
    };

    mod shapes {
        use super::{BLOCK_VALUES, EXPERT_INTERMEDIATE, HIDDEN, model_geometry, model_nvfp4};

        #[test]
        fn match_the_model_crate() {
            assert_eq!(HIDDEN, model_geometry::HIDDEN);
            assert_eq!(EXPERT_INTERMEDIATE, model_geometry::EXPERT_INTERMEDIATE);
            assert_eq!(BLOCK_VALUES, model_nvfp4::BLOCK_VALUES);
        }
    }

    mod tables {
        use super::{
            E2M1_DOUBLED, E4M3_VALUES, GROUP_FACTOR, SCALE_FOLDED, decode_e2m1, decode_e4m3,
        };

        #[test]
        fn e2m1_matches_the_model_crate() {
            for code in 0u8..16 {
                assert_eq!(
                    f32::from(E2M1_DOUBLED[usize::from(code)]),
                    2.0 * decode_e2m1(code)
                );
            }
        }

        #[test]
        fn e4m3_matches_the_model_crate() {
            for byte in 0..=255u8 {
                assert_eq!(
                    E4M3_VALUES[usize::from(byte)].to_bits(),
                    decode_e4m3(byte).to_bits()
                );
            }
        }

        #[test]
        fn folded_integer_in_units_of_the_lowest_factor_is_the_scale() {
            for byte in (0..=255u8).filter(|byte| byte & 0x7f != 0x7f) {
                let folded = SCALE_FOLDED[usize::from(byte)] as f32;
                let rebuilt = folded * GROUP_FACTOR[0];
                assert_eq!(rebuilt.abs(), decode_e4m3(byte).abs());
                assert_eq!(rebuilt < 0.0, decode_e4m3(byte) < 0.0 && rebuilt != 0.0);
            }
        }
    }
}
