//! Rounds the MTP layer's BF16 experts to NVFP4, in the pack's expert layout.
//!
//! The checkpoint has no NVFP4 version of them. Each matrix gets the global scale that puts its largest block scale
//! at the top of UE4M3, each block of 16 the scale that puts its largest value at 6, the largest of E2M1, and each
//! value the nearest code. This is for drafts only, whose rounding can't change what the model writes.

use crate::geometry::{EXPERT_INTERMEDIATE, HIDDEN};
use crate::nvfp4::{BLOCK_VALUES, decode_e4m3};
use crate::pack::{EXPERT_STRIDE, Projection};

/// Bytes of one expert's gate and up together, BF16 `[1024, 2048]`.
pub const GATE_UP_BYTES: usize = 2 * EXPERT_INTERMEDIATE * HIDDEN * 2;
/// Bytes of one expert's down, BF16 `[2048, 512]`.
pub const DOWN_BYTES: usize = HIDDEN * EXPERT_INTERMEDIATE * 2;
/// The largest UE4M3 value.
const LARGEST_SCALE: f32 = 448.0;
/// Its encoding.
const LARGEST_CODE: u8 = 0x7e;
/// The largest E2M1 value.
const LARGEST_VALUE: f32 = 6.0;
/// Where a magnitude becomes the next E2M1 value: halfway between them.
const THRESHOLDS: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];

/// The E2M1 code nearest to a value.
fn encode_e2m1(value: f32) -> u8 {
    let magnitude = value.abs();
    let code = THRESHOLDS
        .iter()
        .fold(0, |code, threshold| code + u8::from(magnitude > *threshold));
    code | (u8::from(value < 0.0) << 3)
}

/// The UE4M3 byte nearest to a value of 0 to 448.
fn encode_scale(value: f32) -> u8 {
    let above = (0..=LARGEST_CODE)
        .collect::<Vec<u8>>()
        .partition_point(|byte| decode_e4m3(*byte) < value);
    let above = u8::try_from(above)
        .unwrap_or(LARGEST_CODE)
        .min(LARGEST_CODE);
    let below = above.saturating_sub(1);
    if value - decode_e4m3(below) < decode_e4m3(above) - value {
        return below;
    }

    above
}

/// The largest magnitude.
fn largest(values: &[f32]) -> f32 {
    values
        .iter()
        .fold(0.0, |so_far: f32, value| so_far.max(value.abs()))
}

/// Rounds one matrix into the codes and block scales of an expert, and returns its global scale.
fn matrix((values, codes, scales): (&[f32], &mut [u8], &mut [u8])) -> f32 {
    let most = largest(values);
    let global = if most > 0.0 {
        most / LARGEST_VALUE / LARGEST_SCALE
    } else {
        1.0
    };
    let blocks = values
        .as_chunks::<BLOCK_VALUES>()
        .0
        .iter()
        .zip(codes.as_chunks_mut::<{ BLOCK_VALUES / 2 }>().0)
        .zip(scales);
    for ((block, codes), scale) in blocks {
        *scale = encode_scale(largest(block) / LARGEST_VALUE / global);
        let step = decode_e4m3(*scale) * global;
        let inverse = if step > 0.0 { 1.0 / step } else { 0.0 };
        for (pair, byte) in block.as_chunks::<2>().0.iter().zip(codes) {
            *byte = encode_e2m1(pair[0] * inverse) | (encode_e2m1(pair[1] * inverse) << 4);
        }
    }

    global
}

/// Widens little-endian BF16.
fn widen(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
        .collect()
}

/// Rounds one expert, given as its rows of `gate_up_proj` and `down_proj`. The result has the pack's layout, with
/// every `input_scale` 1. Returns `None` if a part has the wrong length.
#[must_use]
pub fn expert((gate_up, down): (&[u8], &[u8])) -> Option<Vec<u8>> {
    if gate_up.len() != GATE_UP_BYTES || down.len() != DOWN_BYTES {
        return None;
    }

    let (gate, up) = gate_up.split_at(GATE_UP_BYTES / 2);
    let mut out = vec![0u8; EXPERT_STRIDE];
    for (projection, bytes) in Projection::ALL.into_iter().zip([gate, up, down]) {
        let values = widen(bytes);
        let mut codes = vec![0u8; values.len() / 2];
        let mut scales = vec![0u8; values.len() / BLOCK_VALUES];
        let global = matrix((&values, &mut codes, &mut scales));
        out[projection.codes_offset()..][..codes.len()].copy_from_slice(&codes);
        out[projection.scales_offset()..][..scales.len()].copy_from_slice(&scales);
        let scalars = &mut out[projection.scalars_offset()..][..8];
        scalars[..4].copy_from_slice(&global.to_le_bytes());
        scalars[4..].copy_from_slice(&1f32.to_le_bytes());
    }

    Some(out)
}

#[cfg(test)]
mod tests {
    mod encode_e2m1 {
        use super::super::encode_e2m1;
        use crate::nvfp4::decode_e2m1;

        #[test]
        fn gives_back_every_code_and_the_nearest_for_the_rest() {
            for code in 0..16u8 {
                let value = decode_e2m1(code);
                assert!((decode_e2m1(encode_e2m1(value)) - value).abs() < f32::EPSILON);
            }

            assert!((decode_e2m1(encode_e2m1(2.6)) - 3.0).abs() < f32::EPSILON);
            assert!((decode_e2m1(encode_e2m1(-9.0)) + 6.0).abs() < f32::EPSILON);
        }
    }

    mod encode_scale {
        use super::super::encode_scale;
        use crate::nvfp4::decode_e4m3;

        #[test]
        fn finds_the_nearest_byte() {
            for byte in 0..=0x7e {
                assert_eq!(encode_scale(decode_e4m3(byte)), byte);
            }

            assert_eq!(encode_scale(1.07), 0x39, "1.125 is nearer than 1");
            assert_eq!(encode_scale(1.05), 0x38);
            assert_eq!(encode_scale(1000.0), 0x7e);
        }
    }

    mod expert {
        use super::super::{DOWN_BYTES, GATE_UP_BYTES, expert};
        use crate::pack::Projection;

        #[test]
        fn places_codes_and_scales_like_the_pack() {
            let one = 0x3f80u16.to_le_bytes();
            let mut gate_up = vec![0u8; GATE_UP_BYTES];
            // The gate's second value is 1 and everything else 0.
            gate_up[2..4].copy_from_slice(&one);
            let out = expert((&gate_up, &vec![0; DOWN_BYTES])).unwrap();
            assert_eq!(out[0], 0x70, "the second value is in the high nibble");
            assert_eq!(out[Projection::Gate.scales_offset()], 0x7e);
            let at = Projection::Gate.scalars_offset();
            let global = f32::from_le_bytes(out[at..at + 4].try_into().unwrap());
            assert!((global * 6.0 * 448.0 - 1.0).abs() < 1e-6);
            assert!(expert((&gate_up[1..], &vec![0; DOWN_BYTES])).is_none());
        }
    }
}
