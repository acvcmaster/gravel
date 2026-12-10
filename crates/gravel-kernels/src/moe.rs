//! The kernels of the expert block. See `docs/spec/decode-contract.md`.

pub mod mailbox;

use crate::expert::TILED_STEP_BYTES;

/// Bytes of one tile-major matrix of an expert.
pub const MATRIX_BYTES: usize = 4096 * TILED_STEP_BYTES;
/// Offset of the six FP32 scalars in a slot, in the pack's order: gate global, gate input, up global,
/// up input, down global, down input.
pub const SLOT_SCALARS: usize = 3 * MATRIX_BYTES;
/// Distance between two slots: gate, up and down tile-major, the scalars, then zeros up to a page.
pub const SLOT_STRIDE: usize = 433 * 4096;
/// The residency table's value for an expert without a slot.
pub const NOT_RESIDENT: u32 = u32::MAX;

#[cfg(test)]
mod tests {
    use super::{SLOT_SCALARS, SLOT_STRIDE};
    use gravel_model::pack;

    mod slot_layout {
        use super::{SLOT_SCALARS, SLOT_STRIDE, pack};

        #[test]
        fn has_the_packs_stride_and_scalar_offset() {
            assert_eq!(SLOT_STRIDE, pack::EXPERT_STRIDE);
            assert_eq!(SLOT_SCALARS, pack::EXPERT_PAYLOAD_BYTES);
            assert_eq!(SLOT_SCALARS, pack::Projection::Gate.scalars_offset());
        }
    }
}
