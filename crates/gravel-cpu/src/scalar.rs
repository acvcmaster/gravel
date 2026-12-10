//! The scalar reference: each weight decoded to its value and accumulated in `f64`.
//!
//! This follows the definition in `docs/spec/text-decoder.md` directly and is the parity target of
//! the SIMD variants. It is far too slow for production.

#![allow(
    clippy::cast_possible_truncation,
    reason = "the reference narrows its `f64` results to `f32` on purpose"
)]

use crate::expert::{Hidden, MatVec};
use crate::format::{BLOCK_BYTES, E2M1_DOUBLED, E4M3_VALUES};
use std::iter::zip;

/// Computes one matrix times every token's vector, into `out[row][token]`.
pub fn matvec<const BLOCKS: usize>(job: MatVec<'_>) {
    let MatVec {
        codes,
        scales,
        floats,
        factors,
        out,
        ..
    } = job;
    let columns = BLOCKS * 16;
    let codes = codes.chunks_exact(BLOCKS * BLOCK_BYTES);
    let scales = scales.as_chunks::<BLOCKS>().0;
    for ((codes, scales), out) in zip(zip(codes, scales), out.chunks_exact_mut(factors.len())) {
        for (token, value) in out.iter_mut().enumerate() {
            let x = &floats[token * columns..(token + 1) * columns];
            let sum = row_dot((codes, scales), x);
            *value = (sum * f64::from(factors[token])) as f32;
        }
    }
}

/// The exact dot product of one row and one vector, before the global scale.
fn row_dot((codes, scales): (&[u8], &[u8]), x: &[f32]) -> f64 {
    let mut total = 0.0;
    let blocks = zip(codes.as_chunks::<BLOCK_BYTES>().0, x.as_chunks::<16>().0);
    for ((block, x), scale) in zip(blocks, scales) {
        let mut sum = 0.0;
        for (byte, pair) in zip(block, x.as_chunks::<2>().0) {
            let low = E2M1_DOUBLED[usize::from(byte & 0xf)];
            let high = E2M1_DOUBLED[usize::from(byte >> 4)];
            sum += f64::from(low) * f64::from(pair[0]) + f64::from(high) * f64::from(pair[1]);
        }

        total += 0.5 * sum * f64::from(E4M3_VALUES[usize::from(*scale)]);
    }

    total
}

/// `silu(gate) * up` over a whole buffer, in `f64`.
pub fn hidden(job: Hidden<'_>) {
    let Hidden { gate, up, out } = job;
    for ((gate, up), out) in zip(zip(gate, up), out) {
        let gate = f64::from(*gate);
        *out = (gate / (1.0 + (-gate).exp()) * f64::from(*up)) as f32;
    }
}

/// Decodes an IEEE half-precision value.
pub fn half_to_f32(half: u16) -> f32 {
    let sign = if half & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((half >> 10) & 0x1f);
    let mantissa = f32::from(half & 0x3ff);
    match exponent {
        0 => sign * mantissa * 2f32.powi(-24),
        31 if mantissa == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::half_to_f32;

    mod half_to_f32_values {
        use super::half_to_f32;

        #[test]
        fn decodes_known_values() {
            assert_eq!(half_to_f32(0x3c00), 1.0);
            assert_eq!(half_to_f32(0xc000), -2.0);
            assert_eq!(half_to_f32(0x0001), 2f32.powi(-24));
            assert_eq!(half_to_f32(0x7c00), f32::INFINITY);
            assert!(half_to_f32(0x7e00).is_nan());
        }
    }
}
