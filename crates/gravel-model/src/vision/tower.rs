//! A CPU reference of the vision tower, in FP32 over the checkpoint's BF16 weights.
//!
//! It does not mirror the roundings of a BF16 run, unlike the text model's reference: the official BF16 run of the
//! tower is off by 2% from the official FP32 run, so the exact result is the one to be close to. Every part is public,
//! so that a kernel can be compared with it on the same inputs. Nothing but tests should use this.

use std::thread;

use super::{
    BLOCKS, Grid, HEAD_DIM, HEADS, MERGED, MLP, NORM_EPSILON, PATCH_VALUES, POSITION_SIDE, PREFIX,
    WIDTH, axial_angles, position_taps,
};
use crate::geometry::HIDDEN;
use crate::pack::{Pack, SectionKind};
use crate::reference::bf16_round;
use crate::safetensors::{self, Dtype};

/// Threads of a product.
const THREADS: usize = 4;
/// Partial sums of a dot product, so that the compiler can vectorize it.
const LANES: usize = 16;

/// A tower that could not be read.
#[derive(Debug, thiserror::Error)]
pub enum TowerError {
    /// The pack could not be read.
    #[error(transparent)]
    Pack(#[from] safetensors::Error),
    /// A tensor is missing or has another form.
    #[error("{0} is not in the pack as BF16 with the expected size")]
    Tensor(String),
}

/// Reads a BF16 tensor of the tower as FP32.
fn read((pack, name, values): (&Pack, &str, usize)) -> Result<Vec<f32>, TowerError> {
    let name = format!("{PREFIX}{name}");
    let location = pack
        .tensor((SectionKind::Vision, &name))
        .filter(|found| found.dtype == Dtype::Bf16 && found.range.length == values as u64 * 2)
        .ok_or(TowerError::Tensor(name))?;
    let mut bytes = vec![0; values * 2];
    pack.read((location.range.offset, &mut bytes))?;
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|half| f32::from_bits(u32::from(u16::from_le_bytes(*half)) << 16))
        .collect())
}

/// The inner product.
fn dot((left, right): (&[f32], &[f32])) -> f32 {
    let (left, left_rest) = left.as_chunks::<LANES>();
    let (right, right_rest) = right.as_chunks::<LANES>();
    let mut sums = [0f32; LANES];
    for (a, b) in left.iter().zip(right) {
        for lane in 0..LANES {
            sums[lane] += a[lane] * b[lane];
        }
    }

    let rest: f32 = left_rest.iter().zip(right_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}

/// Fills `output`, which has rows of `width` values, from each row's index, on several threads.
fn each_row<F: Fn(usize, &mut [f32]) + Sync>((output, width): (&mut [f32], usize), fill: F) {
    let share = (output.len() / width).div_ceil(THREADS).max(1);
    let fill = &fill;
    thread::scope(|scope| {
        for (part, rows) in output.chunks_mut(share * width).enumerate() {
            scope.spawn(move || {
                for (index, row) in rows.chunks_mut(width).enumerate() {
                    fill(part * share + index, row);
                }
            });
        }
    });
}

/// A linear layer with a bias.
#[derive(Debug)]
pub struct Linear {
    /// The weights, `[outputs, inputs]`.
    pub weight: Vec<f32>,
    /// The bias, `[outputs]`.
    pub bias: Vec<f32>,
}

impl Linear {
    /// Reads one, `(outputs, inputs)`.
    fn load((pack, name, size): (&Pack, &str, (usize, usize))) -> Result<Self, TowerError> {
        Ok(Self {
            weight: read((pack, &format!("{name}.weight"), size.0 * size.1))?,
            bias: read((pack, &format!("{name}.bias"), size.0))?,
        })
    }

    /// `W x + b` for every row of `input`.
    #[must_use]
    pub fn apply(&self, input: &[f32]) -> Vec<f32> {
        let outputs = self.bias.len();
        let inputs = self.weight.len() / outputs;
        let mut output = vec![0.0; input.len() / inputs * outputs];
        each_row((&mut output, outputs), |row, out| {
            let values = &input[row * inputs..(row + 1) * inputs];
            let weights = self.weight.chunks_exact(inputs);
            for ((value, weight), bias) in out.iter_mut().zip(weights).zip(&self.bias) {
                *value = dot((weight, values)) + bias;
            }
        });
        output
    }
}

/// A layer norm over [`WIDTH`] values.
#[derive(Debug)]
pub struct Norm {
    /// The weight.
    pub weight: Vec<f32>,
    /// The bias.
    pub bias: Vec<f32>,
}

impl Norm {
    /// Reads one.
    fn load((pack, name): (&Pack, &str)) -> Result<Self, TowerError> {
        Ok(Self {
            weight: read((pack, &format!("{name}.weight"), WIDTH))?,
            bias: read((pack, &format!("{name}.bias"), WIDTH))?,
        })
    }

    /// Normalizes every row.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "the sums are FP64 and the values FP32"
    )]
    pub fn apply(&self, input: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0; input.len()];
        each_row((&mut output, WIDTH), |row, out| {
            let values = &input[row * WIDTH..(row + 1) * WIDTH];
            let count = WIDTH as f64;
            let mean = values.iter().map(|value| f64::from(*value)).sum::<f64>() / count;
            let squares = values
                .iter()
                .map(|value| (f64::from(*value) - mean).powi(2))
                .sum::<f64>();
            let scale = (squares / count + f64::from(NORM_EPSILON)).sqrt();
            let learned = self.weight.iter().zip(&self.bias);
            for ((value, input), (weight, bias)) in out.iter_mut().zip(values).zip(learned) {
                *value = ((f64::from(*input) - mean) / scale) as f32 * weight + bias;
            }
        });
        output
    }
}

/// The tanh approximation of GELU.
fn gelu_tanh(value: f32) -> f32 {
    let x = f64::from(value);
    let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x * x * x);
    narrow(0.5 * x * (1.0 + inner.tanh()))
}

/// GELU, `x` times the normal distribution's integral up to it. The series has only positive terms, so nothing cancels
/// but the last subtraction, which is exact enough where the result is not tiny.
fn gelu_exact(value: f32) -> f32 {
    let x = f64::from(value);
    if x.abs() > 8.0 {
        return value.max(0.0);
    }

    // Φ(x) = 1/2 + φ(x) (x + x³/3 + x⁵/(3·5) + ...)
    let mut term = x;
    let mut sum = x;
    let mut odd = 3.0;
    while term.abs() > 1e-18 * sum.abs() {
        term *= x * x / odd;
        sum += term;
        odd += 2.0;
    }

    let density = (-x * x / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
    narrow(x * (0.5 + density * sum))
}

/// Converts to FP32.
#[expect(
    clippy::cast_possible_truncation,
    reason = "narrowing is this function's purpose"
)]
fn narrow(value: f64) -> f32 {
    value as f32
}

/// Attention over the patches of one image.
#[derive(Debug)]
pub struct Attention {
    /// Queries, keys and values, in this order.
    pub qkv: Linear,
    /// The output projection.
    pub proj: Linear,
}

impl Attention {
    /// Turns the heads of a row by its place.
    fn rotate((row, place): (&mut [f32], (usize, usize))) {
        let turns = axial_angles(place).map(f32::sin_cos);
        for head in row.as_chunks_mut::<HEAD_DIM>().0.iter_mut() {
            let (first, second) = head.split_at_mut(HEAD_DIM / 2);
            for ((a, b), (sine, cosine)) in first.iter_mut().zip(second).zip(&turns) {
                (*a, *b) = (*a * cosine - *b * sine, *b * cosine + *a * sine);
            }
        }
    }

    /// Splits the projection into rotated queries, rotated keys, and values, each `[patches, 1152]`.
    #[must_use]
    pub fn project(&self, (input, grid): (&[f32], Grid)) -> [Vec<f32>; 3] {
        let projected = self.qkv.apply(input);
        let mut parts = [0, 1, 2].map(|part| {
            projected
                .as_chunks::<{ 3 * WIDTH }>()
                .0
                .iter()
                .flat_map(|row| &row[part * WIDTH..(part + 1) * WIDTH])
                .copied()
                .collect::<Vec<f32>>()
        });
        for part in &mut parts[..2] {
            for (index, row) in part.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
                Self::rotate((row, grid.place(index)));
            }
        }

        parts
    }

    /// What the heads read, before the output projection.
    #[must_use]
    pub fn attend([queries, keys, values]: &[Vec<f32>; 3]) -> Vec<f32> {
        let mut output = vec![0.0; queries.len()];
        let scale = 1.0 / 72f32.sqrt();
        each_row((&mut output, WIDTH), |row, out| {
            for head in 0..HEADS {
                let of = |row: usize| {
                    let start = row * WIDTH + head * HEAD_DIM;
                    start..start + HEAD_DIM
                };
                let query = &queries[of(row)];
                let scores: Vec<f32> = (0..keys.len() / WIDTH)
                    .map(|key| dot((query, &keys[of(key)])) * scale)
                    .collect();
                let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f64> = scores
                    .iter()
                    .map(|score| f64::from(score - top).exp())
                    .collect();
                let total: f64 = weights.iter().sum();
                let out = &mut out[head * HEAD_DIM..(head + 1) * HEAD_DIM];
                for (key, weight) in weights.iter().enumerate() {
                    let share = narrow(weight / total);
                    for (value, read) in out.iter_mut().zip(&values[of(key)]) {
                        *value += share * read;
                    }
                }
            }
        });
        output
    }
}

/// A block.
#[derive(Debug)]
pub struct Block {
    /// Before attention.
    pub norm1: Norm,
    /// Attention.
    pub attention: Attention,
    /// Before the hidden layer.
    pub norm2: Norm,
    /// Into the hidden layer.
    pub fc1: Linear,
    /// Out of it.
    pub fc2: Linear,
}

/// Adds two sets of rows.
fn add((left, right): (&[f32], &[f32])) -> Vec<f32> {
    left.iter().zip(right).map(|(a, b)| a + b).collect()
}

impl Block {
    /// Reads one.
    fn load((pack, index): (&Pack, usize)) -> Result<Self, TowerError> {
        let name = |suffix: &str| format!("blocks.{index}.{suffix}");
        Ok(Self {
            norm1: Norm::load((pack, &name("norm1")))?,
            attention: Attention {
                qkv: Linear::load((pack, &name("attn.qkv"), (3 * WIDTH, WIDTH)))?,
                proj: Linear::load((pack, &name("attn.proj"), (WIDTH, WIDTH)))?,
            },
            norm2: Norm::load((pack, &name("norm2")))?,
            fc1: Linear::load((pack, &name("mlp.linear_fc1"), (MLP, WIDTH)))?,
            fc2: Linear::load((pack, &name("mlp.linear_fc2"), (WIDTH, MLP)))?,
        })
    }

    /// Runs it over an image's patches, `[patches, 1152]`.
    #[must_use]
    pub fn forward(&self, (input, grid): (&[f32], Grid)) -> Vec<f32> {
        self.forward_with((input, grid, |_: &mut [f32]| {}))
    }

    /// As [`Self::forward`], with every operand of a product rounded to BF16, as the kernels and the official BF16 run have them.
    /// The difference is what those roundings cost, whoever makes them.
    #[must_use]
    pub fn forward_with_bf16_operands(&self, (input, grid): (&[f32], Grid)) -> Vec<f32> {
        self.forward_with((input, grid, |operand: &mut [f32]| {
            for value in operand {
                *value = bf16_round(*value);
            }
        }))
    }

    /// Runs it, with `round` applied to every operand of a product.
    fn forward_with<F: Fn(&mut [f32])>(&self, (input, grid, round): (&[f32], Grid, F)) -> Vec<f32> {
        let rounded = |mut operand: Vec<f32>| {
            round(&mut operand);
            operand
        };
        let normed = rounded(self.norm1.apply(input));
        let parts = self.attention.project((&normed, grid)).map(rounded);
        let read = rounded(Attention::attend(&parts));
        let middle = add((input, &self.attention.proj.apply(&read)));
        let mut hidden = self.fc1.apply(&rounded(self.norm2.apply(&middle)));
        for value in &mut hidden {
            *value = gelu_tanh(*value);
        }

        add((&middle, &self.fc2.apply(&rounded(hidden))))
    }
}

/// The tower. It takes 1.7 GB.
#[derive(Debug)]
pub struct Tower {
    /// The patch embedding, a convolution whose windows do not overlap.
    pub patch: Linear,
    /// The learned positions, `[48 * 48, 1152]`.
    pub positions: Vec<f32>,
    /// The blocks.
    pub blocks: Vec<Block>,
    /// The merger's norm.
    pub norm: Norm,
    /// The merger's hidden layer.
    pub fc1: Linear,
    /// The merger's output.
    pub fc2: Linear,
}

impl Tower {
    /// Reads it from a pack.
    ///
    /// # Errors
    ///
    /// Fails if the pack cannot be read or lacks a tensor.
    pub fn load(pack: &Pack) -> Result<Self, TowerError> {
        Ok(Self {
            patch: Linear::load((pack, "patch_embed.proj", (WIDTH, PATCH_VALUES)))?,
            positions: read((
                pack,
                "pos_embed.weight",
                POSITION_SIDE * POSITION_SIDE * WIDTH,
            ))?,
            blocks: (0..BLOCKS)
                .map(|index| Block::load((pack, index)))
                .collect::<Result<_, _>>()?,
            norm: Norm::load((pack, "merger.norm"))?,
            fc1: Linear::load((pack, "merger.linear_fc1", (MERGED, MERGED)))?,
            fc2: Linear::load((pack, "merger.linear_fc2", (HIDDEN, MERGED)))?,
        })
    }

    /// Embeds patches, `[patches, 1536]` in the tower's order, and adds their positions.
    #[must_use]
    pub fn embed(&self, (patches, grid): (&[f32], Grid)) -> Vec<f32> {
        let mut rows = self.patch.apply(patches);
        let (height, width) = grid.patch_sides();
        for (index, row) in rows.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
            let place = grid.place(index);
            let mut position = vec![0f32; WIDTH];
            for (above, vertical) in position_taps((place.0, height)) {
                for (left, horizontal) in position_taps((place.1, width)) {
                    let learned = &self.positions[(above * POSITION_SIDE + left) * WIDTH..];
                    for (sum, value) in position.iter_mut().zip(learned) {
                        *sum += value * (vertical * horizontal);
                    }
                }
            }

            for (value, position) in row.iter_mut().zip(&position) {
                *value += position;
            }
        }

        rows
    }

    /// Merges the last block's output into rows of the text model, `[tokens, 2048]`.
    #[must_use]
    pub fn merge(&self, rows: &[f32]) -> Vec<f32> {
        let mut hidden = self.fc1.apply(&self.norm.apply(rows));
        for value in &mut hidden {
            *value = gelu_exact(*value);
        }

        self.fc2.apply(&hidden)
    }

    /// Runs an image's patches through the whole tower.
    #[must_use]
    pub fn forward(&self, (patches, grid): (&[f32], Grid)) -> Vec<f32> {
        let rows = self.embed((patches, grid));
        let rows = self
            .blocks
            .iter()
            .fold(rows, |rows, block| block.forward((&rows, grid)));
        self.merge(&rows)
    }
}

/// The largest and the median relative error of rows of `width` values, for tests.
#[must_use]
pub fn relative_error((got, want, width): (&[f32], &[f32], usize)) -> (f32, f32) {
    let norm = |values: &mut dyn Iterator<Item = f64>| {
        values.map(|value| value * value).sum::<f64>().sqrt()
    };
    let mut errors: Vec<f32> = got
        .chunks_exact(width)
        .zip(want.chunks_exact(width))
        .map(|(got, want)| {
            let mut gaps = got
                .iter()
                .zip(want)
                .map(|(a, b)| f64::from(*a) - f64::from(*b));
            let mut values = want.iter().map(|value| f64::from(*value));
            narrow(norm(&mut gaps) / norm(&mut values))
        })
        .collect();
    // A NaN sorts last and so becomes the largest.
    errors.sort_by(f32::total_cmp);
    (
        errors.last().copied().unwrap_or(f32::NAN),
        errors.get(errors.len() / 2).copied().unwrap_or(f32::NAN),
    )
}

#[cfg(test)]
mod tests {
    mod gelu_exact {
        #[test]
        fn matches_known_values() {
            // x * Φ(x), from tables of the normal distribution.
            for (x, want) in [
                (0.0f32, 0.0f32),
                (1.0, 0.841_344_8),
                (-1.0, -0.158_655_25),
                (2.5, 2.484_475_8),
                (-3.0, -0.004_049_694),
                (9.0, 9.0),
                (-9.0, 0.0),
            ] {
                let got = super::super::gelu_exact(x);
                assert!((got - want).abs() < 1e-6, "{x}: {got} for {want}");
            }
        }
    }

    mod relative_error {
        #[test]
        fn reports_the_worst_and_the_middle_row() {
            let want = [1.0, 0.0, 2.0, 0.0, 1.0, 0.0];
            let got = [1.0, 0.0, 2.0, 1.0, 1.1, 0.0];
            let (worst, middle) = super::super::relative_error((&got, &want, 2));
            assert!((worst - 0.5).abs() < 1e-6 && (middle - 0.1).abs() < 1e-6);
        }
    }
}
