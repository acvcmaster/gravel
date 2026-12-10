//! Compile-time shapes of the routed-expert NVFP4 matrices and the table that decodes their codes.

use gravel_model::geometry::{EXPERT_INTERMEDIATE, HIDDEN};
use gravel_model::nvfp4::BLOCK_VALUES;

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

/// `2 * e2m1(code)` for each 4-bit code, in the layout `vpshufb` looks up.
pub const E2M1_DOUBLED: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

#[cfg(test)]
mod tests {
    use super::E2M1_DOUBLED;
    use gravel_model::nvfp4::decode_e2m1;

    mod e2m1_table {
        use super::{E2M1_DOUBLED, decode_e2m1};

        #[test]
        fn matches_the_model_crate() {
            for code in 0u8..16 {
                assert_eq!(
                    f32::from(E2M1_DOUBLED[usize::from(code)]),
                    2.0 * decode_e2m1(code)
                );
            }
        }
    }
}
