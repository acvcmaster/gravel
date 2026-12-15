//! The dense weights of the CPU mode, read from the pack into RAM: BF16 as they are, or int8 rows.
//!
//! The routers, `in_proj_b` and `in_proj_a` of GDN, the shared experts' switch and the n-gram projections stay BF16 in
//! either format, as they do on a card (`docs/spec/decode-contract.md`). Norm weights, convolutions, `A_log` and
//! `dt_bias` are widened to `f32` once.

use std::iter::zip;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use gravel_cpu::dense::PIECE_BYTES;
use gravel_cpu::topology::confine_current_thread;
use gravel_cpu::{DenseFormat, DenseMatrix, Topology};
use gravel_model::geometry::{
    CONV_KERNEL, EXPERT_INTERMEDIATE, EXPERTS_PER_LAYER, GDN_HEAD_DIM, GDN_VALUE_HEADS, HC_RANK,
    HC_STREAMS, HIDDEN, INDEXER_HEAD_DIM, INDEXER_QUERY_HEADS, LAYERS, PLE_LAYER, QSA_HEAD_DIM,
    QSA_INTERVAL, QSA_KV_HEADS, QSA_QUERY_HEADS, STREAM_WIDTH, VOCAB,
};
use gravel_model::pack::{Pack, SectionKind};
use gravel_model::safetensors::Dtype;

use crate::decode::DecodeError;

/// The prefix of the text decoder's tensors.
const PREFIX: &str = "model.language_model.";
/// Width of the GDN projection of queries, keys and values.
pub(super) const GDN_QKV: usize = 8192;
/// Width of the GDN gate and output.
pub(super) const GDN_VALUES: usize = GDN_VALUE_HEADS * GDN_HEAD_DIM;
/// Width of the QSA query projection: a query and a gate for each head.
pub(super) const QSA_Q: usize = QSA_QUERY_HEADS * QSA_HEAD_DIM * 2;
/// Width of the QSA key or value projection.
pub(super) const QSA_KV: usize = QSA_KV_HEADS * QSA_HEAD_DIM;
/// Width of the QSA output's input.
pub(super) const QSA_OUT: usize = QSA_QUERY_HEADS * QSA_HEAD_DIM;
/// Width of the indexer's projection: its query heads and one key.
pub(super) const INDEX_OUT: usize = (INDEXER_QUERY_HEADS + 1) * INDEXER_HEAD_DIM;
/// Width of the shared expert.
pub(super) const SHARED: usize = EXPERT_INTERMEDIATE;
/// Taps of the PLE convolution.
pub(super) const PLE_TAPS: usize = 4;

/// Whether a layer is a QSA layer.
pub(super) const fn is_qsa(layer: usize) -> bool {
    (layer + 1).is_multiple_of(QSA_INTERVAL)
}

/// A hyper-connection.
pub(super) struct Hyper {
    /// `1 + w` of its norm, per stream.
    pub norm: Vec<f32>,
    /// `[256, 8192]`.
    pub down: DenseMatrix,
    /// `[8192, 256]`.
    pub up: DenseMatrix,
    /// `[4, 8192]`, absent on the final mixer.
    pub inject: Option<DenseMatrix>,
}

/// A Gated `DeltaNet` block.
pub(super) struct Gdn {
    /// `[8192, 2048]`.
    pub qkv: DenseMatrix,
    /// `[4096, 2048]`.
    pub z: DenseMatrix,
    /// `[32, 2048]`, BF16.
    pub b: DenseMatrix,
    /// `[32, 2048]`, BF16.
    pub a: DenseMatrix,
    /// `[8192, 4]`.
    pub conv: Vec<f32>,
    /// `-exp(A_log)` of each head.
    pub decay_rate: Vec<f32>,
    /// `dt_bias` of each head.
    pub dt_bias: Vec<f32>,
    /// The gated norm's weight, without `1 +`.
    pub norm: Vec<f32>,
    /// `[2048, 4096]`.
    pub out: DenseMatrix,
}

/// A QSA block.
pub(super) struct Qsa {
    /// `[8192, 2048]`: query and gate of each head.
    pub q: DenseMatrix,
    /// `[512, 2048]`.
    pub k: DenseMatrix,
    /// `[512, 2048]`.
    pub v: DenseMatrix,
    /// `[2048, 4096]`.
    pub o: DenseMatrix,
    /// `1 + w` of the query norm.
    pub q_norm: Vec<f32>,
    /// `1 + w` of the key norm.
    pub k_norm: Vec<f32>,
    /// `[640, 2048]`.
    pub index: DenseMatrix,
    /// `1 + w` of the indexer's query norm.
    pub index_q_norm: Vec<f32>,
    /// `1 + w` of the indexer's key norm.
    pub index_k_norm: Vec<f32>,
}

/// A layer's attention.
pub(super) enum Attention {
    /// GDN.
    Gdn(Gdn),
    /// QSA.
    Qsa(Qsa),
}

/// The router and the shared expert of a layer.
pub(super) struct Moe {
    /// `[256, 2048]`, BF16.
    pub router: DenseMatrix,
    /// `[512, 2048]`.
    pub gate: DenseMatrix,
    /// `[512, 2048]`.
    pub up: DenseMatrix,
    /// `[2048, 512]`.
    pub down: DenseMatrix,
    /// `[1, 2048]`, BF16.
    pub switch: DenseMatrix,
}

/// The n-gram block of layer 1.
pub(super) struct Ple {
    /// `[8192, 2048]`, BF16.
    pub key: DenseMatrix,
    /// `[2048, 2048]`, BF16.
    pub value: DenseMatrix,
    /// `1 + w` of the key norm.
    pub norm_key: Vec<f32>,
    /// `1 + w` of the query norm.
    pub norm_query: Vec<f32>,
    /// `1 + w` of the norm before the convolution.
    pub norm_conv: Vec<f32>,
    /// `[8192, 4]`.
    pub conv: Vec<f32>,
}

/// One layer.
pub(super) struct Layer {
    /// Around attention.
    pub attention_mix: Hyper,
    /// Attention.
    pub attention: Attention,
    /// Around the experts.
    pub moe_mix: Hyper,
    /// The router and the shared expert.
    pub moe: Moe,
}

/// Every dense weight.
pub(super) struct CpuWeights {
    /// The embedding, BF16 `[vocab, 2048]`.
    pub embedding: Vec<u16>,
    /// The n-gram block.
    pub ple: Ple,
    /// The layers.
    pub layers: Vec<Layer>,
    /// The final hyper-connection.
    pub mixer: Hyper,
    /// `[vocab, 2048]`.
    pub head: DenseMatrix,
}

/// Reads tensors of the pack.
#[derive(Clone, Copy)]
struct Reader<'a> {
    /// The pack.
    pack: &'a Pack,
    /// The format of the large matrices.
    format: DenseFormat,
}

impl Reader<'_> {
    /// A BF16 tensor of the text decoder, of so many values, as bit patterns.
    fn bf16(&self, (name, values): (&str, usize)) -> Result<Vec<u16>, DecodeError> {
        self.bf16_named((&format!("{PREFIX}{name}"), values))
    }

    /// Where a BF16 tensor of so many values begins in the pack, by its full name.
    fn locate(&self, (full, values): (&str, usize)) -> Result<u64, DecodeError> {
        let failed = |reason: String| DecodeError::Tensor {
            name: full.to_owned(),
            reason,
        };
        let location = self
            .pack
            .tensor((SectionKind::Dense, full))
            .ok_or_else(|| failed("not in the pack".to_owned()))?;
        let length = usize::try_from(location.range.length).unwrap_or(usize::MAX);
        if location.dtype != Dtype::Bf16 || length != values * 2 {
            return Err(failed(format!(
                "{:?} {:?}, expected {values} BF16 values",
                location.dtype, location.shape
            )));
        }

        Ok(location.range.offset)
    }

    /// Reads BF16 values from an offset of the pack into their place, through at most [`PIECE_BYTES`] of bytes.
    fn read_into(&self, (offset, out): (u64, &mut [u16])) -> Result<(), DecodeError> {
        let per_piece = PIECE_BYTES / 2;
        let mut bytes = vec![0u8; out.len().min(per_piece) * 2];
        out.chunks_mut(per_piece)
            .zip((offset..).step_by(PIECE_BYTES))
            .try_for_each(|(piece, at)| {
                let bytes = &mut bytes[..piece.len() * 2];
                self.pack.read((at, bytes))?;
                for (value, pair) in zip(piece, bytes.as_chunks::<2>().0) {
                    *value = u16::from_le_bytes(*pair);
                }

                Ok(())
            })
    }

    /// A BF16 tensor by its full name.
    fn bf16_named(&self, (full, values): (&str, usize)) -> Result<Vec<u16>, DecodeError> {
        let offset = self.locate((full, values))?;
        let mut out = vec![0; values];
        self.read_into((offset, &mut out))?;
        Ok(out)
    }

    /// A BF16 tensor widened to `f32`.
    fn floats(&self, (name, values): (&str, usize)) -> Result<Vec<f32>, DecodeError> {
        Ok(self
            .bf16((name, values))?
            .into_iter()
            .map(|bits| f32::from_bits(u32::from(bits) << 16))
            .collect())
    }

    /// `1 + w` of a norm's weight.
    fn norm(&self, (name, values): (&str, usize)) -> Result<Vec<f32>, DecodeError> {
        let weight = self.floats((&format!("{name}.weight"), values))?;
        Ok(weight.into_iter().map(|value| 1.0 + value).collect())
    }

    /// A matrix in the reader's format.
    fn matrix(&self, (name, rows, cols): (&str, usize, usize)) -> Result<DenseMatrix, DecodeError> {
        self.matrix_as((name, rows, cols, self.format))
    }

    /// A matrix in a given format.
    fn matrix_as(
        &self,
        (name, rows, cols, format): (&str, usize, usize, DenseFormat),
    ) -> Result<DenseMatrix, DecodeError> {
        self.matrix_named((&format!("{PREFIX}{name}.weight"), rows, cols, format))
    }

    /// A matrix in a given format by the full name of its tensor, read in pieces into its place, so that loading takes
    /// little memory beyond the weights: at most two pieces of [`PIECE_BYTES`] per thread.
    fn matrix_named(
        &self,
        (full, rows, cols, format): (&str, usize, usize, DenseFormat),
    ) -> Result<DenseMatrix, DecodeError> {
        let offset = self.locate((full, rows * cols))?;
        DenseMatrix::read((rows, cols, format), |(first, piece)| {
            self.read_into((offset + (first * cols * 2) as u64, piece))
        })
    }

    /// A hyper-connection.
    fn hyper(&self, (name, inject): (&str, bool)) -> Result<Hyper, DecodeError> {
        Ok(Hyper {
            norm: self.norm((&format!("{name}.hc_norm"), STREAM_WIDTH))?,
            down: self.matrix((
                &format!("{name}.input_mix_weight_down"),
                HC_RANK,
                STREAM_WIDTH,
            ))?,
            up: self.matrix((
                &format!("{name}.input_mix_weight_up"),
                STREAM_WIDTH,
                HC_RANK,
            ))?,
            inject: inject
                .then(|| {
                    self.matrix((
                        &format!("{name}.block_inject_weight"),
                        HC_STREAMS,
                        STREAM_WIDTH,
                    ))
                })
                .transpose()?,
        })
    }

    /// A GDN block.
    fn gdn(&self, name: &str) -> Result<Gdn, DecodeError> {
        let bf16 = DenseFormat::Bf16;
        let a_log = self.floats((&format!("{name}.A_log"), GDN_VALUE_HEADS))?;
        Ok(Gdn {
            qkv: self.matrix((&format!("{name}.in_proj_qkv"), GDN_QKV, HIDDEN))?,
            z: self.matrix((&format!("{name}.in_proj_z"), GDN_VALUES, HIDDEN))?,
            b: self.matrix_as((&format!("{name}.in_proj_b"), GDN_VALUE_HEADS, HIDDEN, bf16))?,
            a: self.matrix_as((&format!("{name}.in_proj_a"), GDN_VALUE_HEADS, HIDDEN, bf16))?,
            conv: self.floats((&format!("{name}.conv1d.weight"), GDN_QKV * CONV_KERNEL))?,
            decay_rate: a_log.into_iter().map(|value| -value.exp()).collect(),
            dt_bias: self.floats((&format!("{name}.dt_bias"), GDN_VALUE_HEADS))?,
            norm: self.floats((&format!("{name}.norm.weight"), GDN_HEAD_DIM))?,
            out: self.matrix((&format!("{name}.out_proj"), HIDDEN, GDN_VALUES))?,
        })
    }

    /// A QSA block.
    fn qsa(&self, name: &str) -> Result<Qsa, DecodeError> {
        let index = format!("{name}.indexer");
        Ok(Qsa {
            q: self.matrix((&format!("{name}.q_proj"), QSA_Q, HIDDEN))?,
            k: self.matrix((&format!("{name}.k_proj"), QSA_KV, HIDDEN))?,
            v: self.matrix((&format!("{name}.v_proj"), QSA_KV, HIDDEN))?,
            o: self.matrix((&format!("{name}.o_proj"), HIDDEN, QSA_OUT))?,
            q_norm: self.norm((&format!("{name}.q_norm"), QSA_HEAD_DIM))?,
            k_norm: self.norm((&format!("{name}.k_norm"), QSA_HEAD_DIM))?,
            index: self.matrix((&format!("{index}.index_qk_proj"), INDEX_OUT, HIDDEN))?,
            index_q_norm: self.norm((&format!("{index}.q_layernorm"), INDEXER_HEAD_DIM))?,
            index_k_norm: self.norm((&format!("{index}.k_layernorm"), INDEXER_HEAD_DIM))?,
        })
    }

    /// The router and the shared expert.
    fn moe(&self, name: &str) -> Result<Moe, DecodeError> {
        let shared = format!("{name}.shared_expert");
        let bf16 = DenseFormat::Bf16;
        Ok(Moe {
            router: self.matrix_as((&format!("{name}.gate"), EXPERTS_PER_LAYER, HIDDEN, bf16))?,
            gate: self.matrix((&format!("{shared}.gate_proj"), SHARED, HIDDEN))?,
            up: self.matrix((&format!("{shared}.up_proj"), SHARED, HIDDEN))?,
            down: self.matrix((&format!("{shared}.down_proj"), HIDDEN, SHARED))?,
            switch: self.matrix_as((&format!("{name}.shared_expert_gate"), 1, HIDDEN, bf16))?,
        })
    }

    /// A layer.
    fn layer(&self, layer: usize) -> Result<Layer, DecodeError> {
        let name = format!("layers.{layer}");
        let attention = if is_qsa(layer) {
            Attention::Qsa(self.qsa(&format!("{name}.self_attn"))?)
        } else {
            Attention::Gdn(self.gdn(&format!("{name}.linear_attn"))?)
        };
        Ok(Layer {
            attention_mix: self.hyper((&format!("{name}.attn_hyper_connection"), true))?,
            attention,
            moe_mix: self.hyper((&format!("{name}.mlp_hyper_connection"), true))?,
            moe: self.moe(&format!("{name}.mlp"))?,
        })
    }

    /// The n-gram block.
    fn ple(&self) -> Result<Ple, DecodeError> {
        let name = format!("layers.{PLE_LAYER}.ple");
        let bf16 = DenseFormat::Bf16;
        Ok(Ple {
            key: self.matrix_as((&format!("{name}.key_proj"), STREAM_WIDTH, HIDDEN, bf16))?,
            value: self.matrix_as((&format!("{name}.value_proj"), HIDDEN, HIDDEN, bf16))?,
            norm_key: self.norm((&format!("{name}.norm_key"), STREAM_WIDTH))?,
            norm_query: self.norm((&format!("{name}.norm_query"), STREAM_WIDTH))?,
            norm_conv: self.norm((&format!("{name}.norm_conv"), STREAM_WIDTH))?,
            conv: self.floats((&format!("{name}.conv1d.weight"), STREAM_WIDTH * PLE_TAPS))?,
        })
    }
}

/// What one loading thread makes.
enum Piece {
    /// A layer.
    Layer(usize, Box<Layer>),
    /// The head.
    Head(DenseMatrix),
    /// The embedding.
    Embedding(Vec<u16>),
    /// The n-gram block and the final mixer.
    Rest(Box<(Ple, Hyper)>),
}

impl CpuWeights {
    /// Bytes that one loading thread takes beyond the weights, at most: a piece of bytes read from the pack, and in
    /// int8 a piece of BF16 values to round. No row is larger than a piece.
    #[must_use]
    pub const fn load_bytes_per_thread(format: DenseFormat) -> u64 {
        let pieces = match format {
            DenseFormat::Bf16 => 1,
            DenseFormat::Int8Rows => 2,
        };
        (pieces * PIECE_BYTES) as u64
    }

    /// Bytes of RAM that the weights take in a format, the embedding included.
    #[must_use]
    pub fn bytes(format: DenseFormat) -> u64 {
        let matrix = |rows: usize, cols: usize| DenseMatrix::bytes_of((rows, cols, format));
        let bf16 = |rows: usize, cols: usize| rows * cols * 2;
        let hyper = |inject: usize| {
            matrix(HC_RANK, STREAM_WIDTH)
                + matrix(STREAM_WIDTH, HC_RANK)
                + matrix(inject, STREAM_WIDTH)
        };
        let gdn = matrix(GDN_QKV, HIDDEN)
            + matrix(GDN_VALUES, HIDDEN)
            + 2 * bf16(GDN_VALUE_HEADS, HIDDEN)
            + matrix(HIDDEN, GDN_VALUES);
        let qsa = matrix(QSA_Q, HIDDEN)
            + 2 * matrix(QSA_KV, HIDDEN)
            + matrix(HIDDEN, QSA_OUT)
            + matrix(INDEX_OUT, HIDDEN);
        let moe = bf16(EXPERTS_PER_LAYER, HIDDEN)
            + 2 * matrix(SHARED, HIDDEN)
            + matrix(HIDDEN, SHARED)
            + bf16(1, HIDDEN);
        let layers: usize = (0..LAYERS)
            .map(|layer| {
                let attention = if is_qsa(layer) { qsa } else { gdn };
                2 * hyper(HC_STREAMS) + attention + moe
            })
            .sum();
        let ple = bf16(STREAM_WIDTH, HIDDEN) + bf16(HIDDEN, HIDDEN);
        let total = layers + ple + hyper(0) + matrix(VOCAB, HIDDEN) + bf16(VOCAB, HIDDEN);
        total as u64
    }

    /// Reads every dense weight on `threads` threads.
    ///
    /// # Errors
    ///
    /// Fails if a tensor is missing, has another shape or cannot be read.
    pub fn load((pack, format, threads): (&Pack, DenseFormat, usize)) -> Result<Self, DecodeError> {
        let reader = Reader { pack, format };
        let jobs = LAYERS + 3;
        let next = AtomicUsize::new(0);
        let pieces = Mutex::new(Vec::with_capacity(jobs));
        // Nothing else runs yet, so loading may use every CPU, even if the caller was pinned before.
        let everywhere = Topology::detect().map(|topology| topology.all());
        let run = || -> Result<(), DecodeError> {
            if let Ok(cpus) = &everywhere {
                drop(confine_current_thread(cpus));
            }

            loop {
                let job = next.fetch_add(1, Ordering::Relaxed);
                let piece = match job {
                    _ if job >= jobs => return Ok(()),
                    _ if job == LAYERS => Piece::Head(reader.matrix_named((
                        "lm_head.weight",
                        VOCAB,
                        HIDDEN,
                        format,
                    ))?),
                    _ if job == LAYERS + 1 => {
                        Piece::Embedding(reader.bf16(("embed_tokens.weight", VOCAB * HIDDEN))?)
                    }
                    _ if job == LAYERS + 2 => Piece::Rest(Box::new((
                        reader.ple()?,
                        reader.hyper(("hyper_connection_mixer", false))?,
                    ))),
                    layer => Piece::Layer(layer, Box::new(reader.layer(layer)?)),
                };
                pieces
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(piece);
            }
        };
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..threads.max(1)).map(|_| scope.spawn(run)).collect();
            workers
                .into_iter()
                .try_for_each(|worker| match worker.join() {
                    Ok(result) => result,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
        })?;
        let pieces = pieces
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::assemble(pieces)
    }

    /// Puts the pieces in their places.
    fn assemble(pieces: Vec<Piece>) -> Result<Self, DecodeError> {
        let mut layers: Vec<Option<Layer>> = (0..LAYERS).map(|_| None).collect();
        let (mut head, mut embedding, mut rest) = (None, None, None);
        // A loop: `clippy::needless_for_each` refuses an adapter here.
        for piece in pieces {
            match piece {
                Piece::Layer(index, layer) => layers[index] = Some(*layer),
                Piece::Head(matrix) => head = Some(matrix),
                Piece::Embedding(values) => embedding = Some(values),
                Piece::Rest(both) => rest = Some(*both),
            }
        }

        let lost = DecodeError::Misuse("a part of the dense weights was not loaded");
        let layers =
            layers
                .into_iter()
                .collect::<Option<Vec<Layer>>>()
                .ok_or(DecodeError::Misuse(
                    "a layer of the dense weights was not loaded",
                ))?;
        let (ple, mixer) = rest.ok_or(DecodeError::Misuse(
            "the n-gram block or the mixer was not loaded",
        ))?;
        Ok(Self {
            embedding: embedding.ok_or(DecodeError::Misuse("the embedding was not loaded"))?,
            ple,
            layers,
            mixer,
            head: head.ok_or(lost)?,
        })
    }
}

#[cfg(test)]
mod tests {
    mod bytes {
        use super::super::CpuWeights;
        use gravel_cpu::DenseFormat;

        #[test]
        fn are_those_of_the_checkpoint_in_bf16_and_about_half_in_int8() {
            let bf16 = CpuWeights::bytes(DenseFormat::Bf16);
            let int8 = CpuWeights::bytes(DenseFormat::Int8Rows);
            // The dense total of `docs/plan.md`, 5.26 GiB, has the conv weights, norms and n-gram heads too.
            assert!((5_500_000_000..5_700_000_000).contains(&bf16), "{bf16}");
            assert!(int8 * 10 < bf16 * 7 && int8 * 2 > bf16, "{int8}");
        }
    }
}
