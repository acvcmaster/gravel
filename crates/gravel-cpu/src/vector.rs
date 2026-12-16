//! Small vector kernels of the CPU mode: the delta rule of a GDN head, and the dot products and weighted sums of
//! attention. They are plain loops compiled for AVX2 and FMA on x86-64 and for NEON on arm64, which the compiler
//! vectorizes; `mul_add` is one fused instruction on both, so they give the same bits; a sum is kept in 8 lanes
//! and added up in a fixed order at the end, so a result never depends on the thread or the batch it ran in.

use std::iter::zip;

use crate::error::{ExpertError, check_len};
use crate::partial::KernelVariant;

/// Lanes of a sum.
const LANES: usize = 8;
/// Keys and values of one GDN head.
pub const DELTA_DIM: usize = 128;

/// Proof that this CPU has AVX2, FMA and F16C on x86-64, or NEON on arm64. Every kernel here takes it.
#[derive(Clone, Copy, Debug)]
pub struct Simd(());

/// One step of the delta rule of one head: `S *= decay; m = kᵀS; S += k ⊗ ((v - m) β); out = qᵀS`.
pub struct DeltaStep<'a> {
    /// `S`, `[128, 128]`, key dimension first.
    pub state: &'a mut [f32],
    /// The query, normalized and scaled.
    pub query: &'a [f32],
    /// The key, normalized.
    pub key: &'a [f32],
    /// The value.
    pub value: &'a [f32],
    /// `β`.
    pub beta: f32,
    /// `exp(g)`.
    pub decay: f32,
    /// Receives the output, 128 values.
    pub out: &'a mut [f32],
}

impl Simd {
    /// The proof, if this CPU has the features.
    #[must_use]
    pub fn detect() -> Option<Self> {
        KernelVariant::BASELINE.is_supported().then_some(Self(()))
    }

    /// The proof, or the error that names what is missing.
    ///
    /// # Errors
    ///
    /// [`ExpertError::Unsupported`] without AVX2, FMA and F16C on x86-64, or NEON on arm64.
    pub fn require() -> Result<Self, ExpertError> {
        Self::detect().ok_or(ExpertError::Unsupported(KernelVariant::BASELINE))
    }

    /// `Σ a b`. The lengths are equal by their type.
    #[must_use]
    pub fn dot<const N: usize>(self, (left, right): (&[f32; N], &[f32; N])) -> f32 {
        // SAFETY: `self` proves the features.
        unsafe { dot((left, right)) }
    }

    /// `Σ a²`, the [`Simd::dot`] of a vector of any length with itself.
    #[must_use]
    pub fn squares(self, values: &[f32]) -> f32 {
        // SAFETY: `self` proves the features.
        unsafe { dot((values, values)) }
    }

    /// `Σ a b` with `b` as BF16 bit patterns. The lengths are equal by their type.
    #[must_use]
    pub fn dot_bf16<const N: usize>(self, (left, right): (&[f32; N], &[u16; N])) -> f32 {
        // SAFETY: `self` proves the features.
        unsafe { dot_bf16((left, right)) }
    }

    /// `sum += weight * row` with `row` as BF16 bit patterns. The lengths are equal by their type.
    pub fn add_scaled_bf16<const N: usize>(
        self,
        (sum, weight, row): (&mut [f32; N], f32, &[u16; N]),
    ) {
        // SAFETY: `self` proves the features.
        unsafe { add_scaled_bf16((sum, weight, row)) };
    }

    /// One step of the delta rule.
    ///
    /// # Errors
    ///
    /// [`ExpertError::BadLength`] if a buffer is not of the head's size.
    pub fn delta_step(self, step: DeltaStep<'_>) -> Result<(), ExpertError> {
        check_len(("delta state", step.state.len()), DELTA_DIM * DELTA_DIM)?;
        for (what, length) in [
            ("delta query", step.query.len()),
            ("delta key", step.key.len()),
            ("delta value", step.value.len()),
            ("delta output", step.out.len()),
        ] {
            check_len((what, length), DELTA_DIM)?;
        }

        // SAFETY: `self` proves the features.
        unsafe { delta_step(step) };
        Ok(())
    }
}

/// Adds the lanes in a fixed order.
fn total(lanes: [f32; LANES]) -> f32 {
    let quads = [
        lanes[0] + lanes[4],
        lanes[1] + lanes[5],
        lanes[2] + lanes[6],
        lanes[3] + lanes[7],
    ];
    (quads[0] + quads[2]) + (quads[1] + quads[3])
}

/// Widens a BF16 bit pattern.
#[inline]
fn widen(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// See [`Simd::dot`].
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
fn dot((left, right): (&[f32], &[f32])) -> f32 {
    let mut lanes = [0.0f32; LANES];
    let (left, left_rest) = left.as_chunks::<LANES>();
    let (right, right_rest) = right.as_chunks::<LANES>();
    for (a, b) in zip(left, right) {
        for ((lane, a), b) in zip(zip(&mut lanes, a), b) {
            *lane = a.mul_add(*b, *lane);
        }
    }

    let rest: f32 = zip(left_rest, right_rest).map(|(a, b)| a * b).sum();
    total(lanes) + rest
}

/// See [`Simd::dot_bf16`].
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
fn dot_bf16((left, right): (&[f32], &[u16])) -> f32 {
    let mut lanes = [0.0f32; LANES];
    let (left, left_rest) = left.as_chunks::<LANES>();
    let (right, right_rest) = right.as_chunks::<LANES>();
    for (a, b) in zip(left, right) {
        for ((lane, a), b) in zip(zip(&mut lanes, a), b) {
            *lane = a.mul_add(widen(*b), *lane);
        }
    }

    let rest: f32 = zip(left_rest, right_rest).map(|(a, b)| a * widen(*b)).sum();
    total(lanes) + rest
}

/// See [`Simd::add_scaled_bf16`].
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
fn add_scaled_bf16((sum, weight, row): (&mut [f32], f32, &[u16])) {
    for (sum, value) in zip(sum, row) {
        *sum = weight.mul_add(widen(*value), *sum);
    }
}

/// See [`Simd::delta_step`].
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
fn delta_step(step: DeltaStep<'_>) {
    let DeltaStep {
        state,
        query,
        key,
        value,
        beta,
        decay,
        out,
    } = step;
    let mut memory = [0.0f32; DELTA_DIM];
    for (row, component) in zip(state.as_chunks_mut::<DELTA_DIM>().0.iter_mut(), key) {
        for (cell, memory) in zip(row.iter_mut(), &mut memory) {
            *cell *= decay;
            *memory = component.mul_add(*cell, *memory);
        }
    }

    let mut delta = [0.0f32; DELTA_DIM];
    for ((delta, value), memory) in zip(zip(&mut delta, value), &memory) {
        *delta = (value - memory) * beta;
    }

    out.fill(0.0);
    for ((row, component), query) in zip(
        zip(state.as_chunks_mut::<DELTA_DIM>().0.iter_mut(), key),
        query,
    ) {
        for ((cell, delta), out) in zip(zip(row.iter_mut(), &delta), out.iter_mut()) {
            *cell = component.mul_add(*delta, *cell);
            *out = query.mul_add(*cell, *out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DELTA_DIM, DeltaStep, Simd};

    /// Values in `[-1, 1)`.
    fn values(count: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f32::from(u16::try_from(state >> 16).unwrap()) / 32_768.0 - 1.0
            })
            .collect()
    }

    mod delta_step {
        use super::*;

        #[test]
        fn follows_the_reference_recurrence() {
            let simd = Simd::detect().unwrap();
            let mut state = values(DELTA_DIM * DELTA_DIM, 1);
            let mut expected: Vec<f64> = state.iter().map(|value| f64::from(*value)).collect();
            for step in 0..3u32 {
                let (query, key, value) = (
                    values(DELTA_DIM, 10 + step),
                    values(DELTA_DIM, 20 + step),
                    values(DELTA_DIM, 30 + step),
                );
                let (beta, decay) = (0.75f32, 0.9f32);
                let mut out = vec![0.0; DELTA_DIM];
                simd.delta_step(DeltaStep {
                    state: &mut state,
                    query: &query,
                    key: &key,
                    value: &value,
                    beta,
                    decay,
                    out: &mut out,
                })
                .unwrap();
                // The recurrence of `reference::Gdn` in `f64`.
                for cell in &mut expected {
                    *cell *= f64::from(decay);
                }

                let memory: Vec<f64> = (0..DELTA_DIM)
                    .map(|column| {
                        (0..DELTA_DIM)
                            .map(|row| f64::from(key[row]) * expected[row * DELTA_DIM + column])
                            .sum()
                    })
                    .collect();
                for row in 0..DELTA_DIM {
                    for column in 0..DELTA_DIM {
                        let change = (f64::from(value[column]) - memory[column]) * f64::from(beta);
                        expected[row * DELTA_DIM + column] += f64::from(key[row]) * change;
                    }
                }

                for column in 0..DELTA_DIM {
                    let read: f64 = (0..DELTA_DIM)
                        .map(|row| f64::from(query[row]) * expected[row * DELTA_DIM + column])
                        .sum();
                    assert!(
                        (f64::from(out[column]) - read).abs() < 1e-3,
                        "{step} {column}"
                    );
                }
            }
        }

        #[test]
        fn refuses_a_state_of_another_size() {
            let simd = Simd::detect().unwrap();
            let small = vec![0.0; DELTA_DIM];
            let mut state = vec![0.0; 3];
            let mut out = vec![0.0; DELTA_DIM];
            let step = DeltaStep {
                state: &mut state,
                query: &small,
                key: &small,
                value: &small,
                beta: 1.0,
                decay: 1.0,
                out: &mut out,
            };
            assert!(simd.delta_step(step).is_err());
        }
    }

    mod dot_bf16 {
        use super::*;

        /// Compares the three kernels with sums in `f64` for vectors of `N` values.
        fn check<const N: usize>() {
            let simd = Simd::detect().unwrap();
            let left: [f32; N] = values(N, 3).try_into().unwrap();
            let right: [u16; N] = values(N, 4)
                .iter()
                .map(|value| u16::try_from(value.to_bits() >> 16).unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let widened = right.map(|bits| f32::from_bits(u32::from(bits) << 16));
            let exact: f64 = left
                .iter()
                .zip(&widened)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            assert!((f64::from(simd.dot_bf16((&left, &right))) - exact).abs() < 1e-4);
            assert!((f64::from(simd.dot((&left, &widened))) - exact).abs() < 1e-4);
            let mut sum = [1.0; N];
            simd.add_scaled_bf16((&mut sum, 2.0, &right));
            for (sum, value) in sum.iter().zip(&widened) {
                assert_eq!(*sum, 2.0f32.mul_add(*value, 1.0));
            }
        }

        #[test]
        fn matches_the_sum_of_products() {
            check::<8>();
            check::<13>();
            check::<256>();
        }
    }

    mod squares {
        use super::*;

        #[test]
        fn is_the_dot_product_of_a_vector_with_itself() {
            let simd = Simd::detect().unwrap();
            let left: [f32; 13] = values(13, 5).try_into().unwrap();
            assert_eq!(
                simd.squares(&left).to_bits(),
                simd.dot((&left, &left)).to_bits()
            );
        }
    }
}
