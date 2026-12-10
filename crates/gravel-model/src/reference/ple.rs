//! The per-layer n-gram embedding (PLE).

use std::collections::VecDeque;

use super::hyper::{load_matrix, load_norm, rounded_inner};
use super::math::{DepthwiseConv, RmsNorm, float, sigmoid, silu};
use super::{Error, Matrix, NgramHash, Precision, Shape, Weights};

/// The sequence state PLE keeps.
#[derive(Debug, Clone)]
pub struct PleState {
    /// The preceding tokens, oldest first, EOS-filled at the start.
    pub context: Vec<u32>,
    /// Past normalized gated values for the dilated convolution.
    pub history: VecDeque<Vec<f32>>,
}

/// A `PLELayer`.
#[derive(Debug)]
pub struct Ple {
    /// The n-gram hash.
    hash: NgramHash,
    /// `key_proj`.
    key_proj: Matrix,
    /// `value_proj`.
    value_proj: Matrix,
    /// `norm_key`.
    norm_key: RmsNorm,
    /// `norm_query`.
    norm_query: RmsNorm,
    /// `norm_conv`.
    norm_conv: RmsNorm,
    /// `conv1d`.
    conv: DepthwiseConv,
    /// Values per table row.
    row_values: usize,
    /// Hidden size.
    hidden: usize,
    /// Tokens of context.
    context_len: usize,
    /// The end-of-sequence token.
    eos: u32,
    /// The graph's dtype.
    precision: Precision,
}

impl Ple {
    /// Loads the block at `name` and checks the hash against the checkpoint's buffers.
    ///
    /// # Errors
    ///
    /// Returns an error if a tensor cannot be read, has the wrong shape, or disagrees with the hash.
    pub fn load((weights, name, shape): (&dyn Weights, &str, &Shape)) -> Result<Self, Error> {
        let (width, hidden, embed) = (shape.stream_width(), shape.hidden, shape.ple_embed);
        let hash = NgramHash::new(shape);
        hash.verify((weights, &format!("{name}.ple_embedding.")))?;
        Ok(Self {
            hash,
            key_proj: load_matrix((weights, &format!("{name}.key_proj.weight"), width, embed))?,
            value_proj: load_matrix((
                weights,
                &format!("{name}.value_proj.weight"),
                hidden,
                embed,
            ))?,
            norm_key: load_norm((weights, &format!("{name}.norm_key"), width, hidden, shape))?,
            norm_query: load_norm((weights, &format!("{name}.norm_query"), width, hidden, shape))?,
            norm_conv: load_norm((weights, &format!("{name}.norm_conv"), width, hidden, shape))?,
            conv: DepthwiseConv {
                weight: load_conv((
                    weights,
                    &format!("{name}.conv1d.weight"),
                    width,
                    shape.ple_kernel,
                ))?,
                kernel: shape.ple_kernel,
                dilation: shape.ngram_size,
                precision: shape.precision,
            },
            row_values: shape.ngram_row_values(),
            hidden,
            context_len: shape.ngram_size - 1,
            eos: shape.eos,
            precision: shape.precision,
        })
    }

    /// Adds the block's output to the stream vector.
    #[must_use]
    pub fn sum(&self, (streams, addition): (&[f32], &[f32])) -> Vec<f32> {
        self.precision.plus((streams, addition))
    }

    /// The state at the start of a sequence.
    #[must_use]
    pub fn new_state(&self) -> PleState {
        PleState {
            context: vec![self.eos; self.context_len],
            history: self.conv.empty_history(),
        }
    }

    /// Runs the block: the addition to the stream vector for this token.
    ///
    /// # Errors
    ///
    /// Returns an error if a table row cannot be read.
    pub fn forward(
        &self,
        (weights, state, input, token): (&dyn Weights, &mut PleState, &[f32], u32),
    ) -> Result<Vec<f32>, Error> {
        let precision = self.precision;
        let rows = self.hash.rows((&state.context, token));
        state.context.remove(0);
        state.context.push(token);

        let mut embedding = vec![0.0; rows.len() * self.row_values];
        embedding
            .chunks_exact_mut(self.row_values)
            .zip(rows)
            .try_for_each(|(out, row)| weights.ngram_row((row, out)))?;

        let keys = self
            .norm_key
            .apply(&precision.linear((&self.key_proj, &embedding)));
        let value = precision.linear((&self.value_proj, &embedding));
        let queries = self.norm_query.apply(input);
        let scale = float(self.hidden).sqrt();
        let floor = precision.round(1e-6);
        let gated: Vec<f32> = keys
            .chunks_exact(self.hidden)
            .zip(queries.chunks_exact(self.hidden))
            .flat_map(|(key, query)| {
                let inner = precision.round(rounded_inner((precision, key, query)) / scale);
                let magnitude = precision.round(inner.abs().max(floor).sqrt());
                let signed = match inner {
                    0.0 => 0.0,
                    _ => precision.round(magnitude * inner.signum()),
                };
                let gate = precision.round(sigmoid(signed));
                precision.map((&value, move |item| gate * item))
            })
            .collect();

        let normed = self.norm_conv.apply(&gated);
        let convolved = self.conv.step((&mut state.history, &normed));
        let activated = precision.map((&convolved, silu));
        Ok(precision.plus((&gated, &activated)))
    }
}

/// Reads a depthwise convolution's weight `[channels, 1, kernel]`.
pub(crate) fn load_conv(
    (weights, name, channels, kernel): (&dyn Weights, &str, usize, usize),
) -> Result<Vec<f32>, Error> {
    let tensor = weights.tensor(name)?;
    match tensor.shape.as_slice() {
        [found_channels, 1, found_kernel]
            if *found_channels == channels && *found_kernel == kernel =>
        {
            Ok(tensor.data)
        }
        other => Err(Error::Tensor {
            name: name.to_owned(),
            reason: format!("shape {other:?}, expected [{channels}, 1, {kernel}]"),
        }),
    }
}
