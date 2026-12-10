//! Scalar building blocks: BF16 rounding, activations, norms, rotary embedding and convolution.

use std::collections::VecDeque;

/// The dtype the Hugging Face graph computes in, which decides where values get rounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// Results of tensor operations are rounded to BF16.
    Bf16,
    /// Results stay fp32.
    F32,
}

impl Precision {
    /// Rounds one operation's result.
    #[must_use]
    pub fn round(self, value: f32) -> f32 {
        match self {
            Self::Bf16 => bf16_round(value),
            Self::F32 => value,
        }
    }

    /// Rounds a value computed in `f64` once, directly to this dtype. Going through `f32` first
    /// would round twice, which gives the wrong BF16 next to a rounding boundary.
    #[must_use]
    pub fn round_exact(self, value: f64) -> f32 {
        match self {
            Self::Bf16 => bf16_round(round_to_odd(value)),
            Self::F32 => narrow(value),
        }
    }

    /// Applies an elementwise operation and rounds each result.
    pub fn map<F: Fn(f32) -> f32>(self, (values, operation): (&[f32], F)) -> Vec<f32> {
        values
            .iter()
            .map(|value| self.round(operation(*value)))
            .collect()
    }

    /// Multiplies two vectors elementwise, rounding each product.
    #[must_use]
    pub fn multiply(self, (left, right): (&[f32], &[f32])) -> Vec<f32> {
        left.iter()
            .zip(right)
            .map(|(a, b)| self.round(a * b))
            .collect()
    }

    /// Adds two vectors elementwise, rounding each sum.
    #[must_use]
    pub fn plus(self, (left, right): (&[f32], &[f32])) -> Vec<f32> {
        left.iter()
            .zip(right)
            .map(|(a, b)| self.round(a + b))
            .collect()
    }

    /// A bias-free linear layer: the matrix product, each output rounded.
    #[must_use]
    pub fn linear(self, (matrix, input): (&crate::reference::Matrix, &[f32])) -> Vec<f32> {
        matrix
            .rows_iter()
            .map(|row| self.round(narrow(dot((row, input)))))
            .collect()
    }
}

/// Rounds to BF16 with ties to even, as `c10::detail::round_to_nearest_even` does.
#[must_use]
pub fn bf16_round(value: f32) -> f32 {
    if value.is_nan() {
        return f32::NAN;
    }

    let raw = value.to_bits();
    let rounding = 0x7fff + ((raw >> 16) & 1);
    f32::from_bits((raw.wrapping_add(rounding) >> 16) << 16)
}

/// Converts to `f32` rounding to odd: truncate and, if inexact, set the lowest bit. A later rounding
/// to fewer bits then gives what rounding the original value directly would.
#[must_use]
fn round_to_odd(value: f64) -> f32 {
    let nearest = narrow(value);
    if f64::from(nearest).to_bits() == value.to_bits() {
        return nearest;
    }

    let truncated = if f64::from(nearest).abs() > value.abs() {
        // Sign and magnitude: one less in the bits is one step towards zero, for either sign.
        f32::from_bits(nearest.to_bits() - 1)
    } else {
        nearest
    };
    f32::from_bits(truncated.to_bits() | 1)
}

/// Converts a sum back to `f32`, the precision every result has at most.
#[allow(
    clippy::cast_possible_truncation,
    reason = "narrowing is this function's purpose"
)]
#[must_use]
pub fn narrow(value: f64) -> f32 {
    value as f32
}

/// Converts a small count to `f32`.
#[allow(
    clippy::cast_precision_loss,
    reason = "dimensions and positions below 2^24 are exact"
)]
#[must_use]
pub fn float(count: usize) -> f32 {
    count as f32
}

/// The inner product, accumulated in `f64` so that it does not depend on term order.
#[must_use]
pub fn dot((left, right): (&[f32], &[f32])) -> f64 {
    left.iter()
        .zip(right)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum()
}

/// The logistic function.
#[must_use]
pub fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

/// `x * sigmoid(x)`, written as torch computes it.
#[must_use]
pub fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// `log(1 + exp(x))`, switching to the identity above torch's threshold of 20.
#[must_use]
pub fn softplus(value: f32) -> f32 {
    if value > 20.0 {
        return value;
    }

    value.exp().ln_1p()
}

/// `exp(x - max(x))` for each value: proportional to the softmax, and exact to `f64` rounding.
#[must_use]
pub fn relative_exponentials(values: &[f32]) -> Vec<f64> {
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    values
        .iter()
        .map(|value| (f64::from(*value) - f64::from(maximum)).exp())
        .collect()
}

/// The softmax, as exact as `f64` allows. Callers round each result once with
/// [`Precision::round_exact`]. torch instead sums in fp32, in an order that depends on the input's
/// order, and rounds twice; see "Softmax" in `docs/spec/text-decoder.md`.
#[must_use]
pub fn softmax(values: &[f32]) -> Vec<f64> {
    let exponentials = relative_exponentials(values);
    let total: f64 = exponentials.iter().sum();
    exponentials.iter().map(|value| value / total).collect()
}

/// `RMSNorm`: computed in fp32, per group, with the output rounded.
#[derive(Debug)]
pub struct RmsNorm {
    /// The learned weight `w` of `(1 + w)`.
    pub weight: Vec<f32>,
    /// The values per group.
    pub group: usize,
    /// The variance floor.
    pub epsilon: f32,
    /// The graph's dtype.
    pub precision: Precision,
}

impl RmsNorm {
    /// `x * rsqrt(mean(x²) + eps) * (1 + w)` for each group of `input`.
    #[must_use]
    pub fn apply(&self, input: &[f32]) -> Vec<f32> {
        input
            .chunks_exact(self.group)
            .zip(self.weight.chunks_exact(self.group))
            .flat_map(|(values, weights)| {
                let scale = inverse_rms((values, self.epsilon));
                values
                    .iter()
                    .zip(weights)
                    .map(move |(value, weight)| (value * scale) * (1.0 + weight))
                    .map(|value| self.precision.round(value))
                    .collect::<Vec<f32>>()
            })
            .collect()
    }
}

/// `rsqrt(mean(x²) + eps)`.
#[must_use]
pub fn inverse_rms((values, epsilon): (&[f32], f32)) -> f32 {
    let mean = narrow(dot((values, values)) / f64::from(float(values.len())));
    1.0 / (mean + epsilon).sqrt()
}

/// One position's rotary cosines and sines, each covering half of the rotated dimensions.
#[derive(Debug, Clone)]
pub struct Rotation {
    /// The cosines, rounded to the graph's dtype.
    pub cosines: Vec<f32>,
    /// The sines, rounded to the graph's dtype.
    pub sines: Vec<f32>,
    /// The graph's dtype.
    pub precision: Precision,
}

impl Rotation {
    /// Rotates the leading dimensions of one head in place: `(a, b) → (a cos - b sin, b cos + a sin)`.
    pub fn rotate(&self, head: &mut [f32]) {
        let half = self.cosines.len();
        let (first, rest) = head.split_at_mut(half);
        let round = |value| self.precision.round(value);
        first
            .iter_mut()
            .zip(rest.iter_mut())
            .zip(self.cosines.iter().zip(&self.sines))
            .for_each(|((a, b), (cosine, sine))| {
                let (old_a, old_b) = (*a, *b);
                *a = round(round(old_a * cosine) + round(-old_b * sine));
                *b = round(round(old_b * cosine) + round(old_a * sine));
            });
    }
}

/// The rotary embedding's inverse frequencies.
#[derive(Debug)]
pub struct Rope {
    /// `theta^(-2i/dim)` for each pair of rotated dimensions.
    inverse_frequencies: Vec<f32>,
    /// The graph's dtype.
    precision: Precision,
}

impl Rope {
    /// Computes the frequencies for `dim` rotated dimensions.
    #[must_use]
    pub fn new((theta, dim, precision): (f32, usize, Precision)) -> Self {
        let inverse_frequencies = (0..dim / 2)
            .map(|i| 1.0 / theta.powf(float(2 * i) / float(dim)))
            .collect();
        Self {
            inverse_frequencies,
            precision,
        }
    }

    /// The rotation at a position. The angle is computed in fp32 and then rounded, as in the graph.
    #[must_use]
    pub fn at(&self, position: usize) -> Rotation {
        let angles: Vec<f32> = self
            .inverse_frequencies
            .iter()
            .map(|frequency| float(position) * frequency)
            .collect();
        Rotation {
            cosines: self.precision.map((&angles, f32::cos)),
            sines: self.precision.map((&angles, f32::sin)),
            precision: self.precision,
        }
    }
}

/// A depthwise causal convolution with weight `[channels, 1, kernel]`.
#[derive(Debug)]
pub struct DepthwiseConv {
    /// The weights, `kernel` per channel; the last one multiplies the current input.
    pub weight: Vec<f32>,
    /// The kernel length.
    pub kernel: usize,
    /// The distance between tapped inputs.
    pub dilation: usize,
    /// The graph's dtype.
    pub precision: Precision,
}

impl DepthwiseConv {
    /// The zeroed history this convolution starts from.
    #[must_use]
    pub fn empty_history(&self) -> VecDeque<Vec<f32>> {
        let channels = self.weight.len() / self.kernel;
        std::iter::repeat_with(|| vec![0.0; channels])
            .take((self.kernel - 1) * self.dilation)
            .collect()
    }

    /// Convolves the current input with its history and then appends it to the history.
    pub fn step(&self, (history, input): (&mut VecDeque<Vec<f32>>, &[f32])) -> Vec<f32> {
        let output = self
            .weight
            .chunks_exact(self.kernel)
            .enumerate()
            .map(|(channel, weights)| {
                let total: f64 = weights
                    .iter()
                    .enumerate()
                    .map(|(tap, weight)| {
                        let back = (self.kernel - 1 - tap) * self.dilation;
                        let value = match back {
                            0 => input[channel],
                            _ => history[history.len() - back][channel],
                        };
                        f64::from(*weight) * f64::from(value)
                    })
                    .sum();
                self.precision.round(narrow(total))
            })
            .collect();
        history.push_back(input.to_vec());
        history.pop_front();
        output
    }
}

#[cfg(test)]
mod tests {
    use super::{DepthwiseConv, Precision, Rope, bf16_round, round_to_odd, softmax};
    use std::collections::VecDeque;

    mod bf16_round_values {
        use super::bf16_round;

        #[test]
        fn keeps_representable_values() {
            assert_eq!(bf16_round(1.5).to_bits(), 1.5f32.to_bits());
        }

        #[test]
        fn rounds_ties_to_even() {
            let one = 1.0f32.to_bits();
            assert_eq!(bf16_round(f32::from_bits(one + 0x8000)).to_bits(), one);
            let odd = one + 0x1_0000;
            assert_eq!(
                bf16_round(f32::from_bits(odd + 0x8000)).to_bits(),
                one + 0x2_0000
            );
        }

        #[test]
        fn rounds_down_below_and_up_above_the_tie() {
            let one = 1.0f32.to_bits();
            assert_eq!(bf16_round(f32::from_bits(one + 0x7fff)).to_bits(), one);
            assert_eq!(
                bf16_round(f32::from_bits(one + 0x8001)).to_bits(),
                one + 0x1_0000
            );
        }
    }

    mod softmax_values {
        use super::softmax;

        #[test]
        fn sums_to_one_and_keeps_order() {
            let probabilities = softmax(&[1.0, 2.0, 3.0]);
            assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(probabilities[2] > probabilities[1] && probabilities[1] > probabilities[0]);
        }

        #[test]
        fn does_not_depend_on_input_order() {
            let forward = softmax(&[0.25, -0.5, 1.5, 0.125, -3.0, 0.75]);
            let backward = softmax(&[0.75, -3.0, 0.125, 1.5, -0.5, 0.25]);
            assert_eq!(forward[2].to_bits(), backward[3].to_bits());
        }
    }

    mod round_exact_values {
        use super::Precision;

        #[test]
        fn rounds_a_value_just_above_a_bf16_midpoint_up() {
            // 0x3efe8000 is the midpoint between two BF16 values. Rounding through f32 would land
            // on it and then go to the even neighbour, 0x3efe0000.
            let just_above = f64::from(f32::from_bits(0x3efe_8000)) + 1e-12;
            assert_eq!(
                Precision::Bf16.round_exact(just_above).to_bits(),
                0x3eff_0000
            );
        }

        #[test]
        fn rounds_an_exact_midpoint_to_even() {
            let midpoint = f64::from(f32::from_bits(0x3efe_8000));
            assert_eq!(Precision::Bf16.round_exact(midpoint).to_bits(), 0x3efe_0000);
        }

        #[test]
        fn rounds_negative_values_by_magnitude() {
            let just_above = -f64::from(f32::from_bits(0x3efe_8000)) - 1e-12;
            assert_eq!(
                Precision::Bf16.round_exact(just_above).to_bits(),
                0xbeff_0000
            );
        }
    }

    mod round_to_odd_values {
        use super::round_to_odd;

        #[test]
        fn keeps_exact_values_and_marks_inexact_ones() {
            assert_eq!(round_to_odd(1.5).to_bits(), 1.5f32.to_bits());
            assert_eq!(round_to_odd(1.0 + 1e-12).to_bits(), 1.0f32.to_bits() | 1);
            assert_eq!(round_to_odd(1.0 - 1e-12).to_bits() & 1, 1);
            assert!(round_to_odd(1.0 - 1e-12) < 1.0);
        }
    }

    mod rope_at {
        use super::{Precision, Rope};

        #[test]
        fn is_the_identity_at_position_zero() {
            let mut head = vec![1.0, 2.0, 3.0, 4.0, 5.0];
            Rope::new((1e7, 4, Precision::F32)).at(0).rotate(&mut head);
            assert_eq!(head, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        }
    }

    mod depthwise_conv_step {
        use super::{DepthwiseConv, Precision, VecDeque};

        #[test]
        fn taps_dilated_history_with_the_last_weight_on_the_current_input() {
            let conv = DepthwiseConv {
                weight: vec![1000.0, 100.0, 10.0, 1.0],
                kernel: 4,
                dilation: 3,
                precision: Precision::F32,
            };
            let mut history: VecDeque<Vec<f32>> = conv.empty_history();
            assert_eq!(history.len(), 9);
            let outputs: Vec<f32> = (1..=10)
                .map(|t| conv.step((&mut history, &[f32::from(u8::try_from(t).unwrap())]))[0])
                .collect();
            assert!((outputs[9] - (1000.0 + 400.0 + 70.0 + 10.0)).abs() < 1e-3);
        }
    }
}
