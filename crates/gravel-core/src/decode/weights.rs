//! Reads the dense weights from the pack and uploads them to one card.

use gravel_kernels::dense::{Linear, LinearShape, RowRange, Uploader, WeightFormat};
use gravel_kernels::gdn::{GdnLayer, GdnTensors, GdnUpload};
use gravel_kernels::head::HEAD_SHAPE;
use gravel_kernels::hyper::HyperWeights;
use gravel_kernels::moe::{MoeLayer, MoeUpload, MoeWeights};
use gravel_kernels::ple::{PleTensors, PleWeights};
use gravel_kernels::qsa;
use gravel_model::geometry::{HIDDEN, PLE_LAYER, QSA_INTERVAL, STREAM_WIDTH, VOCAB};
use gravel_model::pack::{Pack, SectionKind};
use gravel_model::safetensors::Dtype;
use gravel_sys::cuda::{Context, DeviceBuffer, HostView, Stream};

use super::error::{DecodeError, Result};

/// The prefix of the text decoder's tensors.
const PREFIX: &str = "model.language_model.";
/// Device memory that uploads are staged in.
pub(super) const STAGING_BYTES: usize = 64 << 20;
/// Bytes of the embedding table.
pub(super) const EMBEDDING_BYTES: usize = VOCAB * HIDDEN * 2;
/// Bytes of the embedding copied at a time.
const EMBEDDING_STEP: usize = 16 << 20;

/// Whether a layer's attention is QSA rather than GDN.
pub(super) const fn is_qsa(layer: usize) -> bool {
    (layer + 1).is_multiple_of(QSA_INTERVAL)
}

/// Where weights go.
#[derive(Clone, Copy)]
pub(super) struct Target<'a> {
    /// The pack they come from.
    pub pack: &'a Pack,
    /// The card.
    pub context: &'a Context,
    /// A stream for the conversion.
    pub stream: &'a Stream,
    /// The converter.
    pub uploader: &'a Uploader,
    /// How matrices are stored, where the family has a choice.
    pub format: WeightFormat,
}

impl Target<'_> {
    /// Reads a BF16 tensor that must have `values` values.
    fn read(&self, (name, values): (&str, usize)) -> Result<Vec<u8>> {
        let failed = |reason: String| DecodeError::Tensor {
            name: name.to_owned(),
            reason,
        };
        let location = self
            .pack
            .tensor((SectionKind::Dense, name))
            .ok_or_else(|| failed("not in the pack".to_owned()))?;
        let length = usize::try_from(location.range.length).unwrap_or(usize::MAX);
        if location.dtype != Dtype::Bf16 || length != values * 2 {
            return Err(failed(format!(
                "{:?} {:?}, expected {values} BF16 values",
                location.dtype, location.shape
            )));
        }

        let mut bytes = vec![0; length];
        self.pack.read((location.range.offset, &mut bytes))?;
        Ok(bytes)
    }

    /// As [`Self::read`], as BF16 bits.
    fn read_bits(&self, tensor: (&str, usize)) -> Result<Vec<u16>> {
        let bytes = self.read(tensor)?;
        let (pairs, _) = bytes.as_chunks::<2>();
        Ok(pairs.iter().map(|pair| u16::from_le_bytes(*pair)).collect())
    }

    /// Stores rows in a weight.
    fn store(&self, (weight, first_row, bytes): (Linear, u32, &[u8])) -> Result<()> {
        let range = RowRange {
            weight,
            first_row,
            bytes,
        };
        Ok(self.uploader.upload((self.stream, &range))?)
    }
}

/// One hyper-connection and its memory.
pub(super) struct Hyper {
    /// The weights.
    pub weights: HyperWeights,
    /// `down`, `up` and the norm, one after the other.
    _memory: DeviceBuffer,
}

impl Hyper {
    /// Device bytes of one.
    pub fn device_bytes((down, format): (LinearShape, WeightFormat)) -> usize {
        down.device_bytes(format) + HyperWeights::UP.device_bytes(format) + STREAM_WIDTH * 2
    }

    /// Uploads one. The final mixer is the one whose `down` has no injection rows.
    fn upload((target, name, down_shape): (&Target<'_>, &str, LinearShape)) -> Result<Self> {
        let format = target.format;
        let memory = target
            .context
            .alloc(Self::device_bytes((down_shape, format)))?;
        let base = memory.ptr();
        let down_bytes = down_shape.device_bytes(format);
        let down = Linear::at((base, down_shape, format))?;
        let up = Linear::at((base.offset(down_bytes), HyperWeights::UP, format))?;
        let norm = down_bytes + HyperWeights::UP.device_bytes(format);
        let rank = HyperWeights::DOWN_OF_MIXER.rows;
        let values = rank as usize * STREAM_WIDTH;
        let tensor = |suffix: &str| format!("{PREFIX}{name}.{suffix}.weight");
        let bytes = target.read((&tensor("input_mix_weight_down"), values))?;
        target.store((down, 0, &bytes))?;
        if down_shape.rows > rank {
            let injected = (down_shape.rows - rank) as usize * STREAM_WIDTH;
            let bytes = target.read((&tensor("block_inject_weight"), injected))?;
            target.store((down, rank, &bytes))?;
        }

        let bytes = target.read((&tensor("input_mix_weight_up"), values))?;
        target.store((up, 0, &bytes))?;
        memory.write((
            norm,
            target.read((&tensor("hc_norm"), STREAM_WIDTH))?.as_slice(),
        ))?;
        Ok(Self {
            weights: HyperWeights::new((down, up, base.offset(norm)))?,
            _memory: memory,
        })
    }
}

/// A layer's attention weights.
pub(super) enum Attention {
    /// Gated `DeltaNet`.
    Gdn(GdnLayer),
    /// Qwen Sparse Attention.
    Qsa(qsa::Layer),
}

/// One layer's dense weights.
pub(super) struct Layer {
    /// The hyper-connection around attention.
    pub attention_mix: Hyper,
    /// Attention.
    pub attention: Attention,
    /// The hyper-connection around the experts.
    pub expert_mix: Hyper,
    /// The router and the shared expert.
    pub experts: MoeLayer,
}

/// Uploads a GDN layer.
fn gdn((target, layer): (&Target<'_>, usize)) -> Result<GdnLayer> {
    let read = |suffix: &str, values: usize| {
        target.read((
            &format!("{PREFIX}layers.{layer}.linear_attn.{suffix}"),
            values,
        ))
    };
    let tensors = GdnTensors {
        in_qkv: &read("in_proj_qkv.weight", 8192 * HIDDEN)?,
        in_z: &read("in_proj_z.weight", 4096 * HIDDEN)?,
        in_b: &read("in_proj_b.weight", 32 * HIDDEN)?,
        in_a: &read("in_proj_a.weight", 32 * HIDDEN)?,
        conv: &read("conv1d.weight", 8192 * 4)?,
        a_log: &read("A_log", 32)?,
        dt_bias: &read("dt_bias", 32)?,
        norm: &read("norm.weight", 128)?,
        out: &read("out_proj.weight", HIDDEN * 4096)?,
    };
    let to = GdnUpload {
        context: target.context,
        stream: target.stream,
        uploader: target.uploader,
        format: target.format,
    };
    Ok(GdnLayer::upload((to, &tensors))?)
}

/// Uploads a QSA layer.
fn sparse((target, layer): (&Target<'_>, usize)) -> Result<qsa::Layer> {
    let read = |suffix: &str, values: usize| {
        target.read((
            &format!("{PREFIX}layers.{layer}.self_attn.{suffix}.weight"),
            values,
        ))
    };
    let tensors = qsa::Tensors {
        q_proj: &read("q_proj", 8192 * HIDDEN)?,
        k_proj: &read("k_proj", 512 * HIDDEN)?,
        v_proj: &read("v_proj", 512 * HIDDEN)?,
        index_qk_proj: &read("indexer.index_qk_proj", 640 * HIDDEN)?,
        o_proj: &read("o_proj", HIDDEN * 4096)?,
        q_norm: &read("q_norm", 256)?,
        k_norm: &read("k_norm", 256)?,
        index_q_norm: &read("indexer.q_layernorm", 128)?,
        index_k_norm: &read("indexer.k_layernorm", 128)?,
    };
    let to = qsa::Target {
        context: target.context,
        stream: target.stream,
        uploader: target.uploader,
        format: target.format,
    };
    Ok(qsa::Layer::upload((&to, &tensors))?)
}

/// Uploads a layer's router, which is BF16 in every format, and its shared expert.
fn experts((target, layer): (&Target<'_>, usize)) -> Result<MoeLayer> {
    let read = |suffix: &str, values: usize| {
        target.read((
            &format!("{PREFIX}layers.{layer}.mlp.{suffix}.weight"),
            values,
        ))
    };
    let weights = MoeWeights {
        router: &read("gate", 256 * HIDDEN)?,
        shared_gate: &read("shared_expert.gate_proj", 512 * HIDDEN)?,
        shared_up: &read("shared_expert.up_proj", 512 * HIDDEN)?,
        shared_down: &read("shared_expert.down_proj", HIDDEN * 512)?,
        shared_switch: &read("shared_expert_gate", HIDDEN)?,
    };
    let index = u32::try_from(layer).unwrap_or(u32::MAX);
    let to = MoeUpload {
        context: target.context,
        stream: target.stream,
        uploader: target.uploader,
        format: target.format,
    };
    Ok(MoeLayer::upload_as(&to, (index, &weights))?)
}

/// Uploads the n-gram block, which is BF16 in every format.
fn ple(target: &Target<'_>) -> Result<PleWeights> {
    let read = |suffix: &str, values: usize| {
        target.read_bits((
            &format!("{PREFIX}layers.{PLE_LAYER}.ple.{suffix}.weight"),
            values,
        ))
    };
    let tensors = PleTensors {
        key_proj: &read("key_proj", STREAM_WIDTH * HIDDEN)?,
        value_proj: &read("value_proj", HIDDEN * HIDDEN)?,
        norm_key: &read("norm_key", STREAM_WIDTH)?,
        norm_query: &read("norm_query", STREAM_WIDTH)?,
        norm_conv: &read("norm_conv", STREAM_WIDTH)?,
        conv: &read("conv1d", STREAM_WIDTH * 4)?,
        scale: target.pack.ngram().scale,
    };
    Ok(PleWeights::upload((target.context, &tensors))?)
}

/// The dense weights of the first layers, the n-gram block and the output side.
pub(super) struct DenseWeights {
    /// The layers.
    pub layers: Vec<Layer>,
    /// The n-gram block of layer 1.
    pub ple: PleWeights,
    /// The final hyper-connection.
    pub mixer: Hyper,
    /// The output head.
    pub head: Linear,
    /// The head's memory.
    _head_memory: DeviceBuffer,
}

impl DenseWeights {
    /// Uploads everything for the first `layers` layers.
    pub fn load((target, layers): (&Target<'_>, usize)) -> Result<Self> {
        let around = HyperWeights::DOWN_AND_INJECT;
        let layers = (0..layers)
            .map(|index| {
                let name = format!("layers.{index}");
                let attention = if is_qsa(index) {
                    Attention::Qsa(sparse((target, index))?)
                } else {
                    Attention::Gdn(gdn((target, index))?)
                };
                Ok(Layer {
                    attention_mix: Hyper::upload((
                        target,
                        &format!("{name}.attn_hyper_connection"),
                        around,
                    ))?,
                    attention,
                    expert_mix: Hyper::upload((
                        target,
                        &format!("{name}.mlp_hyper_connection"),
                        around,
                    ))?,
                    experts: experts((target, index))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let ple = ple(target)?;
        let mixer = Hyper::upload((
            target,
            "hyper_connection_mixer",
            HyperWeights::DOWN_OF_MIXER,
        ))?;
        let head_memory = target
            .context
            .alloc(HEAD_SHAPE.device_bytes(target.format))?;
        let head = Linear::at((head_memory.ptr(), HEAD_SHAPE, target.format))?;
        target.store((head, 0, &target.read(("lm_head.weight", VOCAB * HIDDEN))?))?;
        Ok(Self {
            layers,
            ple,
            mixer,
            head,
            _head_memory: head_memory,
        })
    }
}

/// Copies the embedding table into mapped memory.
pub(super) fn load_embedding((pack, out): (&Pack, &HostView)) -> Result<()> {
    let name = format!("{PREFIX}embed_tokens.weight");
    let location = pack
        .tensor((SectionKind::Dense, &name))
        .filter(|found| found.dtype == Dtype::Bf16 && found.range.length == EMBEDDING_BYTES as u64)
        .ok_or_else(|| DecodeError::Tensor {
            name: name.clone(),
            reason: "missing, or not the BF16 embedding".to_owned(),
        })?;
    let mut buffer = vec![0u8; EMBEDDING_STEP];
    for offset in (0..EMBEDDING_BYTES).step_by(EMBEDDING_STEP) {
        let part = &mut buffer[..EMBEDDING_STEP.min(EMBEDDING_BYTES - offset)];
        pack.read((location.range.offset + offset as u64, part))?;
        out.write((offset, &*part))?;
    }

    Ok(())
}
