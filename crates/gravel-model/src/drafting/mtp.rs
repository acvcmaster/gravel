//! The MTP layer: one QSA layer that drafts the token after the next from the target's streams.

use std::path::Path;

use super::quantize;
use crate::geometry::{EXPERT_INTERMEDIATE, HC_STREAMS, HIDDEN, STREAM_WIDTH};
use crate::nvfp4::{BLOCK_VALUES, decode_e2m1, decode_e4m3, split_codes};
use crate::pack::Projection;
use crate::reference::{
    Error, ExpertWeights, GatedResidual, Matrix, Moe, Precision, Qsa, QsaState, RmsNorm, Rope,
    Routing, Shape, Tensor, Weights,
};
use crate::safetensors::{Dtype, SafetensorsIndex};

/// The layer's tensors.
const LAYER: &str = "mtp.layers.0";

/// Which form of the layer's experts to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertFormat {
    /// The checkpoint's values.
    Bf16,
    /// Rounded by [`quantize::expert`], as the engine runs them.
    Nvfp4,
}

/// The MTP tensors of a checkpoint.
#[derive(Debug)]
struct MtpWeights {
    /// The checkpoint.
    index: SafetensorsIndex,
    /// How experts are given.
    format: ExpertFormat,
}

/// An error about one tensor.
fn failed((name, reason): (&str, &str)) -> Error {
    Error::Tensor {
        name: name.to_owned(),
        reason: reason.to_owned(),
    }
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

/// Decodes one matrix of an expert in the pack's layout.
fn decode((expert, projection): (&[u8], Projection)) -> Matrix {
    let [rows, row_bytes] = projection.codes_shape();
    let codes = &expert[projection.codes_offset()..][..rows * row_bytes];
    let at = projection.scalars_offset();
    let global = f32::from_bits(u32::from_le_bytes([
        expert[at],
        expert[at + 1],
        expert[at + 2],
        expert[at + 3],
    ]));
    let data = codes
        .as_chunks::<{ BLOCK_VALUES / 2 }>()
        .0
        .iter()
        .zip(&expert[projection.scales_offset()..])
        .flat_map(|(block, scale)| {
            let step = decode_e4m3(*scale) * global;
            block.iter().flat_map(move |byte| {
                let (low, high) = split_codes(*byte);
                [decode_e2m1(low) * step, decode_e2m1(high) * step]
            })
        })
        .collect();
    Matrix {
        rows,
        cols: row_bytes * 2,
        data,
    }
}

impl MtpWeights {
    /// Reads part of a BF16 tensor.
    fn bytes(&self, (name, offset, length): (&str, usize, usize)) -> Result<Vec<u8>, Error> {
        let known = self
            .index
            .tensor(name)
            .is_some_and(|info| info.dtype == Dtype::Bf16);
        if !known {
            return Err(failed((name, "missing, or not BF16")));
        }

        let mut bytes = vec![0; length];
        self.index.read_range((name, offset, &mut bytes))?;
        Ok(bytes)
    }
}

impl Weights for MtpWeights {
    fn tensor(&self, name: &str) -> Result<Tensor, Error> {
        let info = self
            .index
            .tensor(name)
            .ok_or_else(|| failed((name, "not in the checkpoint")))?;
        Ok(Tensor {
            shape: info.shape.clone(),
            data: widen(&self.bytes((name, 0, info.byte_len))?),
        })
    }

    fn integers(&self, name: &str) -> Result<Vec<i64>, Error> {
        Err(failed((name, "the MTP layer has no integers")))
    }

    fn row(&self, (name, row, out): (&str, usize, &mut [f32])) -> Result<(), Error> {
        let length = out.len() * 2;
        out.copy_from_slice(&widen(&self.bytes((name, row * length, length))?));
        Ok(())
    }

    fn ngram_row(&self, (row, _): (usize, &mut [f32])) -> Result<(), Error> {
        Err(failed((
            &format!("n-gram row {row}"),
            "the MTP layer has no n-gram block",
        )))
    }

    fn expert(&self, (_, expert): (usize, usize)) -> Result<ExpertWeights, Error> {
        let part = |name: &str, length: usize| {
            self.bytes((
                &format!("{LAYER}.mlp.experts.{name}"),
                expert * length,
                length,
            ))
        };
        let gate_up = part("gate_up_proj", quantize::GATE_UP_BYTES)?;
        let down = part("down_proj", quantize::DOWN_BYTES)?;
        if self.format == ExpertFormat::Nvfp4 {
            let packed = quantize::expert((&gate_up, &down))
                .ok_or_else(|| failed((LAYER, "an expert has the wrong size")))?;
            return Ok(ExpertWeights {
                gate: decode((&packed, Projection::Gate)),
                up: decode((&packed, Projection::Up)),
                down: decode((&packed, Projection::Down)),
            });
        }

        let matrix = |rows: usize, cols: usize, bytes: &[u8]| Matrix {
            rows,
            cols,
            data: widen(bytes),
        };
        let (gate, up) = gate_up.split_at(gate_up.len() / 2);
        Ok(ExpertWeights {
            gate: matrix(EXPERT_INTERMEDIATE, HIDDEN, gate),
            up: matrix(EXPERT_INTERMEDIATE, HIDDEN, up),
            down: matrix(HIDDEN, EXPERT_INTERMEDIATE, &down),
        })
    }
}

/// The layer's attention state: cell `i` holds the target's streams at position `i` and the token at `i + 1`.
#[derive(Debug, Clone, Default)]
pub struct MtpState(QsaState);

impl MtpState {
    /// Cells so far.
    #[must_use]
    pub fn count(&self) -> usize {
        self.0.count
    }
}

/// What one step of the layer gives.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpStep {
    /// The streams after the projections, which the layer reads.
    pub fused: Vec<f32>,
    /// The streams that the layer leaves. The next step of a chain takes them instead of the target's.
    pub streams: Vec<f32>,
    /// The mixer's output, for the target's head.
    pub hidden: Vec<f32>,
    /// The experts that ran.
    pub routing: Routing,
}

/// The drafter, without the target's embedding and head.
#[derive(Debug)]
pub struct Mtp {
    /// Reads experts.
    weights: MtpWeights,
    /// `pre_fc_norm_embedding`.
    embedding_norm: RmsNorm,
    /// `pre_fc_norm_hidden`, per stream.
    hidden_norm: RmsNorm,
    /// `fc_embedding`.
    embedding_projection: Matrix,
    /// `fc_hidden`.
    hidden_projection: Matrix,
    /// Around attention.
    attention_mix: GatedResidual,
    /// Attention.
    attention: Qsa,
    /// Around the experts.
    expert_mix: GatedResidual,
    /// The experts.
    experts: Moe,
    /// The final mixer.
    mixer: GatedResidual,
    /// The rotary embedding.
    rope: Rope,
    /// The graph's dtype.
    precision: Precision,
}

impl Mtp {
    /// Loads the layer from the checkpoint in `directory`. The model is BF16; fp32 is for comparing the maths with other
    /// implementations, without their rounding.
    ///
    /// # Errors
    ///
    /// Fails if a tensor is missing, has another shape or cannot be read.
    pub fn load(
        (directory, format, precision): (&Path, ExpertFormat, Precision),
    ) -> Result<Self, Error> {
        let shape = Shape {
            precision,
            ..Shape::from_dir(directory)?
        };
        let weights = MtpWeights {
            index: SafetensorsIndex::open(directory)?,
            format,
        };
        let vector =
            |name: &str| Ok::<_, Error>(weights.tensor(&format!("mtp.{name}.weight"))?.data);
        let norm = |name: &str| {
            Ok::<_, Error>(RmsNorm {
                weight: vector(name)?,
                group: HIDDEN,
                epsilon: shape.epsilon,
                precision,
            })
        };
        let matrix = |name: &str| {
            Ok::<_, Error>(Matrix {
                rows: HIDDEN,
                cols: HIDDEN,
                data: vector(name)?,
            })
        };
        Ok(Self {
            embedding_norm: norm("pre_fc_norm_embedding")?,
            hidden_norm: norm("pre_fc_norm_hidden")?,
            embedding_projection: matrix("fc_embedding")?,
            hidden_projection: matrix("fc_hidden")?,
            attention_mix: GatedResidual::load((
                &weights,
                &format!("{LAYER}.attn_hyper_connection"),
                &shape,
                true,
            ))?,
            attention: Qsa::load((&weights, &format!("{LAYER}.self_attn"), &shape))?,
            expert_mix: GatedResidual::load((
                &weights,
                &format!("{LAYER}.mlp_hyper_connection"),
                &shape,
                true,
            ))?,
            experts: Moe::load((&weights, &format!("{LAYER}.mlp"), 0, &shape))?,
            mixer: GatedResidual::load((&weights, "mtp.hyper_connection_mixer", &shape, false))?,
            rope: Rope::new((shape.rope_theta, shape.rope_dim, precision)),
            precision,
            weights,
        })
    }

    /// Runs the layer on the streams of a position and the embedding of the token after it.
    ///
    /// # Errors
    ///
    /// Fails if an expert cannot be read.
    pub fn step(
        &self,
        (state, streams, embedding): (&mut MtpState, &[f32], &[f32]),
    ) -> Result<MtpStep, Error> {
        let place = [state.0.count; 3];
        self.step_at((state, (streams, embedding), place))
    }

    /// As [`Self::step`], at a rotary position in time, rows and columns instead of the cell's number, as after an image.
    /// The embedding may be an image's row instead of a token's.
    ///
    /// # Errors
    ///
    /// Fails if an expert cannot be read.
    pub fn step_at(
        &self,
        (state, (streams, embedding), place): (&mut MtpState, (&[f32], &[f32]), [usize; 3]),
    ) -> Result<MtpStep, Error> {
        let token = self.precision.linear((
            &self.embedding_projection,
            &self.embedding_norm.apply(embedding),
        ));
        let fused: Vec<f32> = self
            .hidden_norm
            .apply(streams)
            .as_chunks::<HIDDEN>()
            .0
            .iter()
            .flat_map(|stream| {
                self.precision.plus((
                    &self.precision.linear((&self.hidden_projection, stream)),
                    &token,
                ))
            })
            .collect();
        debug_assert_eq!(fused.len(), STREAM_WIDTH);
        debug_assert_eq!(STREAM_WIDTH, HC_STREAMS * HIDDEN);
        let rotation = self.rope.at_place(place);
        let read = self.attention_mix.forward(&fused);
        let (output, _) = self
            .attention
            .forward((&mut state.0, &read.mixed, &rotation));
        let after = self
            .attention_mix
            .inject((&fused, &output, &read.injection));
        let read = self.expert_mix.forward(&after);
        let routing = self.experts.route(&read.mixed);
        let output = self
            .experts
            .forward((&self.weights, &routing, &read.mixed))?;
        let streams = self.expert_mix.inject((&after, &output, &read.injection));
        Ok(MtpStep {
            hidden: self.mixer.forward(&streams).mixed,
            fused,
            streams,
            routing,
        })
    }
}
