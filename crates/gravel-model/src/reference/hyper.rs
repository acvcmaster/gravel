//! Hyper-connections (`GatedResidual`) and the matrices they are built from.

use super::math::{RmsNorm, dot, float, narrow, sigmoid, silu};
use super::{Error, Matrix, Precision, Shape, Weights};

/// Reads a `[rows, cols]` matrix, checking its shape.
pub(crate) fn load_matrix(
    (weights, name, rows, cols): (&dyn Weights, &str, usize, usize),
) -> Result<Matrix, Error> {
    let tensor = weights.tensor(name)?;
    match tensor.shape.as_slice() {
        [found_rows, found_cols] if *found_rows == rows && *found_cols == cols => Ok(Matrix {
            rows,
            cols,
            data: tensor.data,
        }),
        other => Err(Error::Tensor {
            name: name.to_owned(),
            reason: format!("shape {other:?}, expected [{rows}, {cols}]"),
        }),
    }
}

/// Reads a 1-D tensor, checking its length.
pub(crate) fn load_vector(
    (weights, name, length): (&dyn Weights, &str, usize),
) -> Result<Vec<f32>, Error> {
    let tensor = weights.tensor(name)?;
    match tensor.shape.as_slice() {
        [found] if *found == length => Ok(tensor.data),
        other => Err(Error::Tensor {
            name: name.to_owned(),
            reason: format!("shape {other:?}, expected [{length}]"),
        }),
    }
}

/// Reads an `RMSNorm` module.
pub(crate) fn load_norm(
    (weights, name, length, group, shape): (&dyn Weights, &str, usize, usize, &Shape),
) -> Result<RmsNorm, Error> {
    Ok(RmsNorm {
        weight: load_vector((weights, &format!("{name}.weight"), length))?,
        group,
        epsilon: shape.epsilon,
        precision: shape.precision,
    })
}

/// What a hyper-connection hands to the block and to the residual.
#[derive(Debug)]
pub struct Mixed {
    /// The block's input.
    pub mixed: Vec<f32>,
    /// One injection weight per stream; empty for the final mixer.
    pub injection: Vec<f32>,
}

/// A `GatedResidual`.
#[derive(Debug)]
pub struct GatedResidual {
    /// The per-stream norm.
    norm: RmsNorm,
    /// `input_mix_weight_down`.
    down: Matrix,
    /// `input_mix_weight_up`.
    up: Matrix,
    /// `block_inject_weight`, absent on the final mixer.
    inject: Option<Matrix>,
    /// Number of streams.
    streams: usize,
    /// The graph's dtype.
    precision: Precision,
}

impl GatedResidual {
    /// Loads the module at `name`.
    ///
    /// # Errors
    ///
    /// Returns an error if a tensor cannot be read or has the wrong shape.
    pub fn load(
        (weights, name, shape, with_injection): (&dyn Weights, &str, &Shape, bool),
    ) -> Result<Self, Error> {
        let width = shape.stream_width();
        let inject = if with_injection {
            Some(load_matrix((
                weights,
                &format!("{name}.block_inject_weight.weight"),
                shape.streams,
                width,
            ))?)
        } else {
            None
        };
        Ok(Self {
            norm: load_norm((
                weights,
                &format!("{name}.hc_norm"),
                width,
                shape.hidden,
                shape,
            ))?,
            down: load_matrix((
                weights,
                &format!("{name}.input_mix_weight_down.weight"),
                shape.mix_rank,
                width,
            ))?,
            up: load_matrix((
                weights,
                &format!("{name}.input_mix_weight_up.weight"),
                width,
                shape.mix_rank,
            ))?,
            inject,
            streams: shape.streams,
            precision: shape.precision,
        })
    }

    /// Mixes the streams down to one vector and computes the injection weights.
    #[must_use]
    pub fn forward(&self, input: &[f32]) -> Mixed {
        let precision = self.precision;
        let streams = float(self.streams);
        let normed = self.norm.apply(input);

        let low_rank = precision.linear((&self.down, &normed));
        let low_rank = precision.map((&low_rank, |value| value / streams));
        let low_rank = precision.map((&low_rank, silu));
        let gate = precision.linear((&self.up, &low_rank));
        let gate = precision.map((&gate, sigmoid));
        let gated = precision.multiply((&gate, &normed));

        let hidden = gated.len() / self.streams;
        let mixed = (0..hidden)
            .map(|index| {
                let total: f64 = gated
                    .chunks_exact(hidden)
                    .map(|stream| f64::from(stream[index]))
                    .sum();
                precision.round(narrow(total / f64::from(streams)))
            })
            .collect();

        let injection = self.inject.as_ref().map_or_else(Vec::new, |inject| {
            let raw = precision.linear((inject, &normed));
            let raw = precision.map((&raw, |value| value / streams));
            let raw = precision.map((&raw, sigmoid));
            precision.map((&raw, |value| 2.0 * value))
        });
        Mixed { mixed, injection }
    }

    /// The residual: `X + concat_s(block_output * injection[s])`.
    #[must_use]
    pub fn inject(&self, (input, output, injection): (&[f32], &[f32], &[f32])) -> Vec<f32> {
        let scaled: Vec<f32> = injection
            .iter()
            .flat_map(|weight| {
                output
                    .iter()
                    .map(move |value| self.precision.round(value * weight))
            })
            .collect();
        self.precision.plus((input, &scaled))
    }
}

/// The sum of `left * right`, each product rounded and the sum rounded.
#[must_use]
pub(crate) fn rounded_inner((precision, left, right): (Precision, &[f32], &[f32])) -> f32 {
    let products = precision.multiply((left, right));
    let ones = vec![1.0; products.len()];
    precision.round(narrow(dot((&products, &ones))))
}
