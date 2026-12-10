//! Deterministic synthetic experts and activations with the checkpoint's real shapes and ranges.
//!
//! Tests and benchmarks use these so neither needs the checkpoint. Ranges come from sampling about
//! 100 real experts: scale bytes 76 to 126, globals near 1e-4, `input_scale` near 0.002 to 0.007.
//! A full header scan shows `input_scale` from 0.0016 to 0.077, one value per layer and projection.

use std::cmp::Ordering;

use crate::params::{
    DOWN_ROW_BYTES, DOWN_SCALE_BYTES, EXPERT_HIDDEN, EXPERT_INPUT, GATE_ROW_BYTES, GATE_SCALE_BYTES,
};

/// A small deterministic generator (`SplitMix64`).
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// Creates a generator from a seed.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Returns the next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mixed = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    /// Returns a value uniform in `[0, 1)`.
    #[expect(
        clippy::cast_precision_loss,
        reason = "losing low bits of a random value is fine"
    )]
    pub fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / 16_777_216.0
    }

    /// Returns an approximately standard normal value, as a sum of uniforms.
    pub fn normal(&mut self) -> f32 {
        (0..12).map(|_| self.uniform()).sum::<f32>() - 6.0
    }

    /// Returns one random byte.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "keeping the low byte is the intent"
    )]
    pub fn byte(&mut self) -> u8 {
        self.next_u64() as u8
    }
}

/// One weight matrix in checkpoint form.
#[derive(Clone, Debug)]
pub struct Projection {
    /// Packed E2M1 codes, low nibble first.
    pub codes: Vec<u8>,
    /// E4M3 block scales.
    pub scales: Vec<u8>,
    /// `weight_scale_2`.
    pub global: f32,
    /// `input_scale`.
    pub input_scale: f32,
}

/// The inclusive range of scale bytes to generate.
#[derive(Clone, Copy, Debug)]
pub struct ScaleRange {
    /// The smallest byte.
    pub low: u8,
    /// The largest byte.
    pub high: u8,
}

impl ScaleRange {
    /// The range seen in the checkpoint.
    pub const CHECKPOINT: Self = Self { low: 76, high: 126 };
    /// Every finite non-negative E4M3 value, subnormals included.
    pub const FULL: Self = Self { low: 0, high: 126 };
}

/// One routed expert.
#[derive(Clone, Debug)]
pub struct Expert {
    /// `gate_proj`.
    pub gate: Projection,
    /// `up_proj`.
    pub up: Projection,
    /// `down_proj`.
    pub down: Projection,
}

/// Generates one weight matrix.
fn projection(
    rng: &mut Rng,
    (rows, row_bytes, scale_bytes, range): (usize, usize, usize, ScaleRange),
) -> Projection {
    let span = u64::from(range.high - range.low) + 1;
    Projection {
        codes: (0..rows * row_bytes).map(|_| rng.byte()).collect(),
        scales: (0..rows * scale_bytes)
            .map(|_| {
                let offset = u8::try_from(rng.next_u64() % span).unwrap_or(0);
                range.low + offset
            })
            .collect(),
        global: 5e-5 + rng.uniform() * 2.5e-4,
        input_scale: 0.0015 + rng.uniform() * 0.0055,
    }
}

/// Generates one expert.
#[must_use]
pub fn expert((seed, range): (u64, ScaleRange)) -> Expert {
    let mut rng = Rng::new(seed);
    let gate_shape = (EXPERT_HIDDEN, GATE_ROW_BYTES, GATE_SCALE_BYTES, range);
    let gate = projection(&mut rng, gate_shape);
    let mut up = projection(&mut rng, gate_shape);
    // In the checkpoint, every expert's gate and up share one `input_scale` per layer.
    up.input_scale = gate.input_scale;
    let down_shape = (EXPERT_INPUT, DOWN_ROW_BYTES, DOWN_SCALE_BYTES, range);
    Expert {
        gate,
        up,
        down: projection(&mut rng, down_shape),
    }
}

/// Generates FP16 activations `[tokens, 2048]` shaped like normalized hidden states: unit-scale
/// normal values, some blocks all zero, some tiny values in the FP16 subnormal range.
#[must_use]
pub fn activations((seed, tokens): (u64, usize)) -> Vec<u16> {
    let mut rng = Rng::new(seed);
    (0..tokens * EXPERT_INPUT)
        .map(|index| {
            let value = rng.normal() * 0.5;
            let scaled = match rng.next_u64() % 64 {
                0 => value * 1e-5,
                1 => value * 8.0,
                _ => value,
            };
            match (index / 16) % 61 {
                7 => 0,
                _ => f32_to_f16_bits(scaled),
            }
        })
        .collect()
}

/// Rounds to FP16 bits, to nearest with ties to even.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the masked fields fit 16 bits"
)]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = i32::try_from((bits >> 23) & 0xff).unwrap_or(0);
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        let quiet: u16 = if mantissa == 0 { 0 } else { 0x200 };
        return sign | 0x7c00 | quiet;
    }

    let biased = exponent - 127 + 15;
    if biased >= 31 {
        return sign | 0x7c00;
    }

    // Bits of the 24-bit significand to drop: 13 for a normal half, more for a subnormal one.
    let drop = if biased >= 1 { 13 } else { 14 - biased };
    if drop >= 25 {
        return sign;
    }

    let significand = mantissa | 0x80_0000;
    let kept = significand >> drop;
    let remainder = significand & ((1 << drop) - 1);
    let rounded = match remainder.cmp(&(1u32 << (drop - 1))) {
        Ordering::Greater => kept + 1,
        Ordering::Equal => kept + (kept & 1),
        Ordering::Less => kept,
    };
    if biased >= 1 {
        // A carry out of the mantissa moves into the exponent by construction of this sum.
        let exponent_bits = u32::try_from(biased).unwrap_or(0) << 10;
        return sign | (exponent_bits + rounded - 0x400) as u16;
    }

    sign | rounded as u16
}

/// Widens FP16 bits to `f32`, which is exact for every value.
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0f32 } else { -1.0 };
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = f32::from(bits & 0x3ff);
    match exponent {
        0 => sign * mantissa * 2f32.powi(-24),
        0x1f if mantissa == 0.0 => sign * f32::INFINITY,
        0x1f => f32::NAN,
        _ => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(i32::from(exponent) - 15),
    }
}

/// Rounds to `BFloat16` bits, to nearest with ties to even.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the shifted value fits 16 bits"
)]
pub fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let kept = bits >> 16;
    let remainder = bits & 0xffff;
    let rounded = match remainder.cmp(&0x8000) {
        Ordering::Greater => kept + 1,
        Ordering::Equal => kept + (kept & 1),
        Ordering::Less => kept,
    };
    rounded as u16
}

/// Widens `BFloat16` bits to `f32`, which is exact for every value.
#[must_use]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[cfg(test)]
mod tests {
    use super::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};

    mod f32_to_f16_bits_rounding {
        use super::{f16_bits_to_f32, f32_to_f16_bits};

        #[test]
        fn round_trips_every_finite_half() {
            for bits in 0..=u16::MAX {
                if (bits >> 10) & 0x1f == 0x1f {
                    continue;
                }

                assert_eq!(f32_to_f16_bits(f16_bits_to_f32(bits)), bits, "{bits:#x}");
            }
        }

        #[test]
        fn rounds_ties_to_even_and_overflows_to_infinity() {
            assert_eq!(f32_to_f16_bits(1.0 + 2f32.powi(-11)), 0x3c00);
            assert_eq!(f32_to_f16_bits(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
            assert_eq!(f32_to_f16_bits(2f32.powi(-25)), 0);
            assert_eq!(f32_to_f16_bits(3.0 * 2f32.powi(-25)), 2);
            assert_eq!(f32_to_f16_bits(1e6), 0x7c00);
            assert_eq!(f32_to_f16_bits(-1e6), 0xfc00);
        }
    }

    mod f32_to_bf16_bits_rounding {
        use super::{bf16_bits_to_f32, f32_to_bf16_bits};

        #[test]
        fn rounds_to_nearest_and_round_trips() {
            for bits in [0x3f80u16, 0xbf80, 0x0001, 0x7f7f] {
                assert_eq!(f32_to_bf16_bits(bf16_bits_to_f32(bits)), bits);
            }

            let halfway = f32::from_bits(0x3f80_8000);
            assert_eq!(f32_to_bf16_bits(halfway), 0x3f80);
        }
    }
}
