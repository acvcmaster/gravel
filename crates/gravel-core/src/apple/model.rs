//! The forward pass on MLX, one token at a time. The arithmetic is the reference's (`docs/spec/text-decoder.md`) on the
//! weights of the `mlx-affine4` pack, in `float32` on the GPU: MLX dequantizes the affine 4-bit weights inside its
//! products. Unlike the CPU mode, nothing is rounded to BF16 between operations, so the results are compared by KL and
//! top-1, never by bits.
//!
//! Norm weights of the form `1 + w` are stored already added by mlx-lm's conversion (`q_norm`, `k_norm`, `hc_norm`,
//! `norm_key`, `norm_query`, `norm_conv`; GDN's gated norm is not one), and each hyper-connection's
//! `input_mix_weight_down` holds its 256 rows and then the 4 rows of `block_inject_weight` (mlx-lm's `sanitize`, PR
//! 2141 at 9e1accb).

use std::path::Path;

use gravel_model::geometry::{
    EXPERTS_PER_LAYER, EXPERTS_PER_TOKEN, GDN_HEAD_DIM, GDN_KEY_HEADS, GDN_VALUE_HEADS, HC_RANK,
    HC_STREAMS, HIDDEN, LAYERS, NGRAM_ROW_VALUES, PLE_LAYER, QSA_HEAD_DIM, QSA_INTERVAL,
    QSA_KV_HEADS, QSA_QUERY_HEADS, STREAM_WIDTH, VOCAB,
};
use gravel_model::pack::{Pack, SectionKind};
use gravel_model::recipe::{MLX_NGRAM_ROW_BYTES, MlxExpert, Recipe};
use gravel_model::reference::bf16_round;
use gravel_sys::mlx::{Array, Dtype, MlxError, Quantized, Stream, concatenate, eval};

use crate::ngram::NgramContext;

/// The most tokens a sequence may have here: up to 2,048 cells QSA attends to all of them, so the indexer's selection is
/// not needed.
pub const SHORT_CONTEXT: usize = 2048;
/// `ε` of every norm.
const EPSILON: f32 = 1e-6;
/// Values per group of MLX's affine quantization.
const GROUP: usize = 64;
/// Frequencies of the rotary embedding.
const FREQUENCIES: usize = 32;
/// Rows of GDN's convolution history.
const GDN_HISTORY: i64 = 3;
/// Rows of the n-gram block's convolution history.
const PLE_HISTORY: i64 = 9;
/// Query heads of QSA per KV head.
const HEADS_PER_KV: usize = QSA_QUERY_HEADS / QSA_KV_HEADS;

/// A failure of the MLX model.
#[derive(Debug, thiserror::Error)]
pub enum AppleError {
    /// MLX failed.
    #[error(transparent)]
    Mlx(#[from] MlxError),
    /// The pack could not be read.
    #[error(transparent)]
    Pack(#[from] gravel_model::safetensors::Error),
    /// The pack is not of the recipe that MLX runs.
    #[error("{0}")]
    Recipe(String),
    /// A tensor is missing from the pack.
    #[error("the pack has no tensor {0}")]
    Missing(String),
    /// The sequence is longer than [`SHORT_CONTEXT`].
    #[error("this engine runs sequences of up to {SHORT_CONTEXT} tokens for now")]
    TooLong,
}

/// What this module returns.
type Result<T> = std::result::Result<T, AppleError>;

/// A dimension as MLX's `i64`.
fn dim(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

/// A count as `f32`.
#[expect(clippy::cast_precision_loss, reason = "sizes below 2^24")]
fn float(value: usize) -> f32 {
    value as f32
}

/// A BF16 value from its two bytes.
fn bf16(bytes: [u8; 2]) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes(bytes)) << 16)
}

/// Reads a named tensor of the dense section.
fn read(
    (pack, name): (&Pack, &str),
) -> Result<(Vec<u8>, Vec<usize>, gravel_model::safetensors::Dtype)> {
    let location = pack
        .tensor((SectionKind::Dense, name))
        .ok_or_else(|| AppleError::Missing(name.to_owned()))?;
    let mut bytes = vec![0u8; usize::try_from(location.range.length).unwrap_or(0)];
    pack.read((location.range.offset, &mut bytes))?;
    Ok((bytes, location.shape.clone(), location.dtype))
}

/// A BF16 tensor as a `float32` array.
fn floats((pack, name, stream): (&Pack, &str, &Stream)) -> Result<Array> {
    let (bytes, shape, _) = read((pack, name))?;
    Ok(Array::from_bytes((&bytes, &shape, Dtype::Bf16))?.astype((Dtype::F32, stream))?)
}

/// A matrix in MLX's affine 4-bit, groups of 64.
struct Matrix {
    /// `U32` codes.
    codes: Array,
    /// BF16 scales.
    scales: Array,
    /// BF16 biases.
    biases: Array,
}

impl Matrix {
    /// Loads `NAME.{weight,scales,biases}`.
    fn load((pack, name): (&Pack, &str)) -> Result<Self> {
        let part = |suffix: &str, dtype: Dtype| -> Result<Array> {
            let (bytes, shape, _) = read((pack, &format!("{name}.{suffix}")))?;
            Ok(Array::from_bytes((&bytes, &shape, dtype))?)
        };
        Ok(Self {
            codes: part("weight", Dtype::U32)?,
            scales: part("scales", Dtype::Bf16)?,
            biases: part("biases", Dtype::Bf16)?,
        })
    }

    /// `x Wᵀ` for `x` of shape `[..., cols]`.
    fn apply(&self, (x, stream): (&Array, &Stream)) -> Result<Array> {
        Ok(quantized((&self.codes, &self.scales, &self.biases)).matmul((x, stream))?)
    }
}

/// The view of three arrays as an affine 4-bit matrix.
fn quantized<'a>((codes, scales, biases): (&'a Array, &'a Array, &'a Array)) -> Quantized<'a> {
    Quantized {
        codes,
        scales,
        biases: Some(biases),
        group: 64,
        bits: 4,
        mode: "affine",
    }
}

/// `x * rsqrt(mean(x²) + ε)` over the last axis.
fn normalize((x, stream): (&Array, &Stream)) -> Result<Array> {
    let mean = x.square(stream)?.mean(((-1, true), stream))?;
    let scale = mean
        .add((&Array::scalar(EPSILON)?, stream))?
        .rsqrt(stream)?;
    Ok(x.multiply((&scale, stream))?)
}

/// `x * sigmoid(x)`.
fn silu((x, stream): (&Array, &Stream)) -> Result<Array> {
    Ok(x.multiply((&x.sigmoid(stream)?, stream))?)
}

/// `x * c` for a constant.
fn times((x, value, stream): (&Array, f32, &Stream)) -> Result<Array> {
    Ok(x.multiply((&Array::scalar(value)?, stream))?)
}

/// A hyper-connection's weights.
struct Hyper {
    /// The norm's weights, `1 + w`, `[4, 2048]`.
    norm: Array,
    /// The gates' down projection, with the injection's 4 rows after its 256 when there is one.
    down: Matrix,
    /// The gates' up projection.
    up: Matrix,
    /// Whether `down` holds the injection.
    inject: bool,
}

impl Hyper {
    /// Loads one.
    fn load((pack, prefix, stream): (&Pack, &str, &Stream)) -> Result<Self> {
        let norm = floats((pack, &format!("{prefix}.hc_norm.weight"), stream))?
            .reshape((&[dim(HC_STREAMS), dim(HIDDEN)], stream))?;
        let down = Matrix::load((pack, &format!("{prefix}.input_mix_weight_down")))?;
        let inject = down.codes.shape().first().copied() == Some(HC_RANK + HC_STREAMS);
        Ok(Self {
            norm,
            down,
            up: Matrix::load((pack, &format!("{prefix}.input_mix_weight_up")))?,
            inject,
        })
    }

    /// The block's input from the streams `[4, 2048]`, and the injection weights `[4, 1]` if any.
    fn apply(&self, (streams, stream): (&Array, &Stream)) -> Result<(Array, Option<Array>)> {
        let normed = normalize((streams, stream))?.multiply((&self.norm, stream))?;
        let flat = normed.reshape((&[1, dim(STREAM_WIDTH)], stream))?;
        let low = self.down.apply((&flat, stream))?;
        let rank = low.take_range(((1, 0, dim(HC_RANK)), stream))?;
        let quarter = 1.0 / float(HC_STREAMS);
        let activated = silu((&times((&rank, quarter, stream))?, stream))?;
        let gates = self
            .up
            .apply((&activated, stream))?
            .sigmoid(stream)?
            .reshape((&[dim(HC_STREAMS), dim(HIDDEN)], stream))?;
        let mixed = gates
            .multiply((&normed, stream))?
            .mean(((0, false), stream))?;
        if !self.inject {
            return Ok((mixed, None));
        }

        let injected = low.take_range(((1, dim(HC_RANK), dim(HC_RANK + HC_STREAMS)), stream))?;
        let weights = times((
            &times((&injected, quarter, stream))?.sigmoid(stream)?,
            2.0,
            stream,
        ))?
        .reshape((&[dim(HC_STREAMS), 1], stream))?;
        Ok((mixed, Some(weights)))
    }
}

/// A GDN layer's weights.
struct Gdn {
    /// `in_proj_qkv`.
    qkv: Matrix,
    /// `in_proj_z`.
    z: Matrix,
    /// `in_proj_a`.
    a: Matrix,
    /// `in_proj_b`.
    b: Matrix,
    /// `out_proj`.
    out: Matrix,
    /// The convolution `[8192, 4]`, the last tap on the current row.
    conv: Array,
    /// `-exp(A_log)`, `[32]`.
    decay_rate: Array,
    /// `dt_bias`, `[32]`.
    dt_bias: Array,
    /// The gated norm's weights `[128]`.
    norm: Array,
}

impl Gdn {
    /// Loads one.
    fn load((pack, prefix, stream): (&Pack, &str, &Stream)) -> Result<Self> {
        let matrix = |name: &str| Matrix::load((pack, &format!("{prefix}.{name}")));
        let channels = dim(2 * GDN_KEY_HEADS * GDN_HEAD_DIM + GDN_VALUE_HEADS * GDN_HEAD_DIM);
        Ok(Self {
            qkv: matrix("in_proj_qkv")?,
            z: matrix("in_proj_z")?,
            a: matrix("in_proj_a")?,
            b: matrix("in_proj_b")?,
            out: matrix("out_proj")?,
            conv: floats((pack, &format!("{prefix}.conv1d.weight"), stream))?
                .reshape((&[channels, 4], stream))?,
            decay_rate: floats((pack, &format!("{prefix}.A_log"), stream))?
                .exp(stream)?
                .negative(stream)?,
            dt_bias: floats((pack, &format!("{prefix}.dt_bias"), stream))?,
            norm: floats((pack, &format!("{prefix}.norm.weight"), stream))?,
        })
    }
}

/// A QSA layer's weights (without the indexer, which short contexts do not need).
struct Qsa {
    /// `q_proj`: per head 256 query values and then 256 gate values.
    q: Matrix,
    /// `k_proj`.
    k: Matrix,
    /// `v_proj`.
    v: Matrix,
    /// `o_proj`.
    o: Matrix,
    /// `q_norm`, `1 + w`.
    q_norm: Array,
    /// `k_norm`, `1 + w`.
    k_norm: Array,
}

/// A `MoE` block's dense weights.
struct Moe {
    /// The router, `[2048, 256]` (transposed), `float32`.
    router: Array,
    /// The shared expert's gate.
    gate: Matrix,
    /// Its up projection.
    up: Matrix,
    /// Its down projection.
    down: Matrix,
    /// Its switch, one row.
    switch: Matrix,
}

/// The n-gram block's weights.
struct Ple {
    /// `key_proj`.
    key: Matrix,
    /// `value_proj`.
    value: Matrix,
    /// `norm_key`, `[4, 2048]`.
    norm_key: Array,
    /// `norm_query`, `[4, 2048]`.
    norm_query: Array,
    /// `norm_conv`, `[4, 2048]`.
    norm_conv: Array,
    /// The convolution `[8192, 4]`.
    conv: Array,
}

/// The attention part of a layer.
enum Mixer {
    /// Gated `DeltaNet`.
    Gdn(Gdn),
    /// QSA.
    Qsa(Qsa),
}

/// One decoder layer.
struct Layer {
    /// The hyper-connection before attention.
    attention_mix: Hyper,
    /// GDN or QSA.
    attention: Mixer,
    /// The hyper-connection before the experts.
    moe_mix: Hyper,
    /// The router and the shared expert.
    moe: Moe,
}

/// The per-sequence state.
struct State {
    /// The four streams, `[4, 2048]`.
    streams: Option<Array>,
    /// GDN's recurrent state of each GDN layer, `[32, 128, 128]`.
    gdn: Vec<Array>,
    /// GDN's convolution history of each GDN layer, `[3, 8192]`.
    gdn_history: Vec<Array>,
    /// The n-gram block's convolution history, `[9, 8192]`.
    ple_history: Array,
    /// Keys and values of each QSA layer, `[T, 2, 256]`.
    cells: Vec<Option<(Array, Array)>>,
    /// The tokens so far.
    tokens: Vec<u32>,
}

/// The model on MLX.
pub struct MlxModel {
    /// The pack, for the embedding, the n-gram rows and the experts.
    pack: Pack,
    /// The GPU.
    stream: Stream,
    /// The layers.
    layers: Vec<Layer>,
    /// The n-gram block.
    ple: Ple,
    /// The final mixer.
    mixer: Hyper,
    /// The head.
    head: Matrix,
    /// The rotary frequencies.
    frequencies: [f32; FREQUENCIES],
    /// The state.
    state: State,
}

impl MlxModel {
    /// Opens a pack of `mlx-affine4` and loads its dense weights onto the GPU (about 3 GB of unified memory). The
    /// experts stay in the pack and are read when the router chooses them.
    ///
    /// # Errors
    ///
    /// A pack of another recipe, a missing tensor, or MLX's error.
    pub fn open(path: &Path) -> Result<Self> {
        let pack = Pack::open(path)?;
        if pack.recipe() != Recipe::MlxAffine4 {
            return Err(AppleError::Recipe(format!(
                "MLX runs packs of mlx-affine4, and this one is {}",
                pack.recipe().name()
            )));
        }

        let stream = Stream::gpu();
        let layers = (0..LAYERS)
            .map(|layer| load_layer((&pack, layer, &stream)))
            .collect::<Result<Vec<_>>>()?;
        let ple_prefix = format!("model.layers.{PLE_LAYER}.ple");
        let streams_shape = [dim(HC_STREAMS), dim(HIDDEN)];
        let ple = Ple {
            key: Matrix::load((&pack, &format!("{ple_prefix}.key_proj")))?,
            value: Matrix::load((&pack, &format!("{ple_prefix}.value_proj")))?,
            norm_key: floats((&pack, &format!("{ple_prefix}.norm_key.weight"), &stream))?
                .reshape((&streams_shape, &stream))?,
            norm_query: floats((&pack, &format!("{ple_prefix}.norm_query.weight"), &stream))?
                .reshape((&streams_shape, &stream))?,
            norm_conv: floats((&pack, &format!("{ple_prefix}.norm_conv.weight"), &stream))?
                .reshape((&streams_shape, &stream))?,
            conv: floats((&pack, &format!("{ple_prefix}.conv1d.weight"), &stream))?
                .reshape((&[dim(STREAM_WIDTH), 4], &stream))?,
        };
        let mixer = Hyper::load((&pack, "model.hyper_connection_mixer", &stream))?;
        let head = Matrix::load((&pack, "lm_head"))?;
        let frequencies = std::array::from_fn(|index| 1.0 / 1e7f32.powf(float(2 * index) / 64.0));
        let state = State::new(&stream)?;
        let model = Self {
            pack,
            stream,
            layers,
            ple,
            mixer,
            head,
            frequencies,
            state,
        };
        model.materialize()?;
        Ok(model)
    }

    /// Computes every weight now, so that the first token does not pay for it.
    fn materialize(&self) -> Result<()> {
        let mut all: Vec<&Array> = vec![
            &self.head.codes,
            &self.ple.norm_key,
            &self.ple.norm_query,
            &self.ple.norm_conv,
            &self.ple.conv,
            &self.mixer.norm,
        ];
        for layer in &self.layers {
            all.extend([
                &layer.attention_mix.norm,
                &layer.moe_mix.norm,
                &layer.moe.router,
            ]);
            if let Mixer::Gdn(gdn) = &layer.attention {
                all.extend([&gdn.conv, &gdn.decay_rate, &gdn.dt_bias, &gdn.norm]);
            }

            if let Mixer::Qsa(qsa) = &layer.attention {
                all.extend([&qsa.q_norm, &qsa.k_norm]);
            }
        }

        Ok(eval(&all)?)
    }

    /// Starts a new sequence.
    ///
    /// # Errors
    ///
    /// MLX's error.
    pub fn reset(&mut self) -> Result<()> {
        self.state = State::new(&self.stream)?;
        Ok(())
    }

    /// Feeds one token and returns the logits that follow it, `float32 [248320]`.
    ///
    /// # Errors
    ///
    /// [`AppleError::TooLong`] past [`SHORT_CONTEXT`] tokens, a read of the pack, or MLX's error.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        if self.state.tokens.len() >= SHORT_CONTEXT {
            return Err(AppleError::TooLong);
        }

        // A handle of its own, so that the layers can borrow the model.
        let stream = &Stream::gpu();
        let embedding = self.embedding(token)?;
        let row = Array::from_f32((&embedding, &[1, HIDDEN]))?;
        let mut streams = concatenate((&[&row, &row, &row, &row], 0, stream))?;
        let position = self.state.tokens.len();
        for layer in 0..LAYERS {
            if layer == PLE_LAYER {
                let added = self.ple_block((&streams, token))?;
                streams = streams.add((&added, stream))?;
            }

            streams = self.layer(((layer, position), streams))?;
        }

        let (mixed, _) = self.mixer.apply((&streams, stream))?;
        let logits = self
            .head
            .apply((&mixed.reshape((&[1, dim(HIDDEN)], stream))?, stream))?;
        let values = logits.to_f32(stream)?;
        self.state.streams = Some(streams);
        self.state.tokens.push(token);
        let mut state: Vec<&Array> = self
            .state
            .gdn
            .iter()
            .chain(&self.state.gdn_history)
            .collect();
        state.push(&self.state.ple_history);
        state.extend(
            self.state
                .cells
                .iter()
                .flatten()
                .flat_map(|(keys, values)| [keys, values]),
        );
        eval(&state)?;
        debug_assert_eq!(values.len(), VOCAB);
        Ok(values)
    }

    /// The token's embedding, dequantized from the pack.
    fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        let index = token as usize;
        let location = |suffix: &str| {
            self.pack
                .tensor((SectionKind::Dense, &format!("model.embed_tokens.{suffix}")))
                .map(|location| location.range.offset)
                .ok_or_else(|| AppleError::Missing(format!("model.embed_tokens.{suffix}")))
        };
        let groups = HIDDEN / GROUP;
        let mut codes = vec![0u8; HIDDEN / 2];
        let mut scales = vec![0u8; 2 * groups];
        let mut biases = vec![0u8; 2 * groups];
        self.pack.read((
            location("weight")? + (index * HIDDEN / 2) as u64,
            &mut codes,
        ))?;
        self.pack.read((
            location("scales")? + (index * 2 * groups) as u64,
            &mut scales,
        ))?;
        self.pack.read((
            location("biases")? + (index * 2 * groups) as u64,
            &mut biases,
        ))?;
        Ok(dequantize_row((&codes, &scales, &biases)))
    }

    /// One layer on the streams.
    fn layer(&mut self, ((layer, position), streams): ((usize, usize), Array)) -> Result<Array> {
        let stream = &self.stream;
        let weights = &self.layers[layer];
        let (input, inject) = weights.attention_mix.apply((&streams, stream))?;
        let output = match &weights.attention {
            Mixer::Gdn(gdn) => {
                let index = layer - (layer + 1) / QSA_INTERVAL;
                gdn_block((gdn, &mut self.state, index, stream), &input)?
            }
            Mixer::Qsa(qsa) => {
                let rotation = rotation((&self.frequencies, position));
                let index = layer / QSA_INTERVAL;
                qsa_block((qsa, &mut self.state, index, stream), (&input, &rotation))?
            }
        };
        let streams = add_injected((&streams, &output, inject.as_ref(), stream))?;
        let (input, inject) = weights.moe_mix.apply((&streams, stream))?;
        let output = self.moe_block((layer, &input))?;
        add_injected((&streams, &output, inject.as_ref(), stream))
    }

    /// The `MoE` block: the router read back, the best 8 chosen on the CPU as the reference chooses them, their experts
    /// read from the pack and run on the GPU, and the shared expert.
    fn moe_block(&self, (layer, input): (usize, &Array)) -> Result<Array> {
        let stream = &self.stream;
        let moe = &self.layers[layer].moe;
        let row = input.reshape((&[1, dim(HIDDEN)], stream))?;
        let logits = row.matmul((&moe.router, stream))?.to_f32(stream)?;
        let (ids, weights) = route(&logits);
        let mut total: Option<Array> = None;
        for (expert, weight) in ids.iter().zip(weights) {
            let out = self.expert(((layer, *expert), &row))?;
            let scaled = times((&out, weight, stream))?;
            total = Some(match total {
                None => scaled,
                Some(sum) => sum.add((&scaled, stream))?,
            });
        }

        let gate = silu((&moe.gate.apply((&row, stream))?, stream))?;
        let hidden = gate.multiply((&moe.up.apply((&row, stream))?, stream))?;
        let shared = moe.down.apply((&hidden, stream))?;
        let switch = moe.switch.apply((&row, stream))?.sigmoid(stream)?;
        let shared = shared.multiply((&switch, stream))?;
        let routed = total.ok_or_else(|| AppleError::Missing("routed experts".to_owned()))?;
        Ok(routed
            .add((&shared, stream))?
            .reshape((&[dim(HIDDEN)], stream))?)
    }

    /// One routed expert on a row `[1, 2048]`, read from the pack.
    fn expert(&self, ((layer, expert), row): ((usize, usize), &Array)) -> Result<Array> {
        let stream = &self.stream;
        let location = self
            .pack
            .expert((layer, expert))
            .ok_or_else(|| AppleError::Missing(format!("expert {expert} of layer {layer}")))?;
        let mut blob = vec![0u8; MlxExpert::BYTES];
        self.pack.read((location.offset, &mut blob))?;
        let parts = MlxExpert::parts();
        let array = |index: usize, (shape, dtype): (&[usize], Dtype)| -> Result<Array> {
            let (_, _, offset, bytes) = parts[index];
            Ok(Array::from_bytes((
                &blob[offset..offset + bytes],
                shape,
                dtype,
            ))?)
        };
        let (rows, cols) = (gravel_model::geometry::EXPERT_INTERMEDIATE, HIDDEN);
        let matrix = |index: usize, (rows, cols): (usize, usize)| -> Result<Matrix> {
            Ok(Matrix {
                codes: array(index, (&[rows, cols / 8], Dtype::U32))?,
                scales: array(index + 3, (&[rows, cols / GROUP], Dtype::Bf16))?,
                biases: array(index + 6, (&[rows, cols / GROUP], Dtype::Bf16))?,
            })
        };
        let gate = matrix(0, (rows, cols))?.apply((row, stream))?;
        let up = matrix(1, (rows, cols))?.apply((row, stream))?;
        let hidden = silu((&gate, stream))?.multiply((&up, stream))?;
        matrix(2, (cols, rows))?.apply((&hidden, stream))
    }

    /// The n-gram block's addition to the streams.
    fn ple_block(&mut self, (streams, token): (&Array, u32)) -> Result<Array> {
        let stream = &self.stream;
        let ple = &self.ple;
        let context = NgramContext::after(&self.state.tokens);
        let table = self.pack.ngram();
        let mut values = Vec::with_capacity(HIDDEN);
        for gram in context.grams(token) {
            for row in gram.rows() {
                let offset = table
                    .row_offset(row)
                    .ok_or_else(|| AppleError::Missing(format!("n-gram row {row}")))?;
                let mut bytes = [0u8; MLX_NGRAM_ROW_BYTES];
                self.pack.read((offset, &mut bytes))?;
                let codes = NGRAM_ROW_VALUES / 2;
                let groups = NGRAM_ROW_VALUES / GROUP * 2;
                values.extend(dequantize_row((
                    &bytes[..codes],
                    &bytes[codes..codes + groups],
                    &bytes[codes + groups..],
                )));
            }
        }

        let embedding = Array::from_f32((&values, &[1, HIDDEN]))?;
        let shape = [dim(HC_STREAMS), dim(HIDDEN)];
        let keys = ple
            .key
            .apply((&embedding, stream))?
            .reshape((&shape, stream))?;
        let keys = normalize((&keys, stream))?.multiply((&ple.norm_key, stream))?;
        let queries = normalize((streams, stream))?.multiply((&ple.norm_query, stream))?;
        let inner = times((
            &keys
                .multiply((&queries, stream))?
                .sum(((-1, true), stream))?,
            1.0 / float(HIDDEN).sqrt(),
            stream,
        ))?;
        let magnitude = inner
            .abs(stream)?
            .maximum((&Array::scalar(EPSILON)?, stream))?
            .sqrt(stream)?;
        let signed = magnitude.multiply((&inner.sign(stream)?, stream))?;
        let value = ple.value.apply((&embedding, stream))?;
        let gated = signed.sigmoid(stream)?.multiply((&value, stream))?;
        let normed = normalize((&gated, stream))?
            .multiply((&ple.norm_conv, stream))?
            .reshape((&[1, dim(STREAM_WIDTH)], stream))?;
        let window = concatenate((&[&self.state.ple_history, &normed], 0, stream))?;
        // Taps 3 rows apart, the last on the current row.
        let taps: Vec<Array> = [0, 3, 6, 9]
            .into_iter()
            .map(|row| window.take_range(((0, row, row + 1), stream)))
            .collect::<std::result::Result<_, _>>()?;
        let taps = concatenate((&taps.iter().collect::<Vec<_>>(), 0, stream))?;
        let convolved = taps
            .transpose((&[1, 0], stream))?
            .multiply((&ple.conv, stream))?
            .sum(((-1, false), stream))?;
        self.state.ple_history = window.take_range(((0, 1, PLE_HISTORY + 1), stream))?;
        let flat = gated.reshape((&[dim(STREAM_WIDTH)], stream))?;
        let out = flat.add((&silu((&convolved, stream))?, stream))?;
        Ok(out.reshape((&shape, stream))?)
    }
}

impl State {
    /// The state of a new sequence.
    fn new(stream: &Stream) -> Result<Self> {
        let zeros = |shape: &[usize]| -> Result<Array> {
            let count: usize = shape.iter().product();
            Ok(Array::from_f32((&vec![0.0; count], shape))?)
        };
        let gdn_layers = LAYERS - LAYERS / QSA_INTERVAL;
        let channels = 2 * GDN_KEY_HEADS * GDN_HEAD_DIM + GDN_VALUE_HEADS * GDN_HEAD_DIM;
        let _ = stream;
        Ok(Self {
            streams: None,
            gdn: (0..gdn_layers)
                .map(|_| zeros(&[GDN_VALUE_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM]))
                .collect::<Result<_>>()?,
            gdn_history: (0..gdn_layers)
                .map(|_| zeros(&[3, channels]))
                .collect::<Result<_>>()?,
            ple_history: zeros(&[9, STREAM_WIDTH])?,
            cells: (0..LAYERS / QSA_INTERVAL).map(|_| None).collect(),
            tokens: Vec::new(),
        })
    }
}

/// Loads one layer.
fn load_layer((pack, layer, stream): (&Pack, usize, &Stream)) -> Result<Layer> {
    let prefix = format!("model.layers.{layer}");
    let attention = if (layer + 1).is_multiple_of(QSA_INTERVAL) {
        let at = |name: &str| format!("{prefix}.self_attn.{name}");
        Mixer::Qsa(Qsa {
            q: Matrix::load((pack, &at("q_proj")))?,
            k: Matrix::load((pack, &at("k_proj")))?,
            v: Matrix::load((pack, &at("v_proj")))?,
            o: Matrix::load((pack, &at("o_proj")))?,
            q_norm: floats((pack, &at("q_norm.weight"), stream))?,
            k_norm: floats((pack, &at("k_norm.weight"), stream))?,
        })
    } else {
        Mixer::Gdn(Gdn::load((pack, &format!("{prefix}.linear_attn"), stream))?)
    };
    let at = |name: &str| format!("{prefix}.mlp.{name}");
    let moe = Moe {
        router: floats((pack, &at("gate.weight"), stream))?.transpose((&[1, 0], stream))?,
        gate: Matrix::load((pack, &at("shared_expert.gate_proj")))?,
        up: Matrix::load((pack, &at("shared_expert.up_proj")))?,
        down: Matrix::load((pack, &at("shared_expert.down_proj")))?,
        switch: Matrix::load((pack, &at("shared_expert_gate")))?,
    };
    Ok(Layer {
        attention_mix: Hyper::load((pack, &format!("{prefix}.attn_hyper_connection"), stream))?,
        attention,
        moe_mix: Hyper::load((pack, &format!("{prefix}.mlp_hyper_connection"), stream))?,
        moe,
    })
}

/// `streams + inject * output` for each stream.
fn add_injected(
    (streams, output, inject, stream): (&Array, &Array, Option<&Array>, &Stream),
) -> Result<Array> {
    let row = output.reshape((&[1, dim(HIDDEN)], stream))?;
    let added = match inject {
        Some(weights) => row.multiply((weights, stream))?,
        None => row,
    };
    Ok(streams.add((&added, stream))?)
}

/// MLX's affine 4-bit values of one row: `code * scale + bias`, groups of 64, the low nibble first.
fn dequantize_row((codes, scales, biases): (&[u8], &[u8], &[u8])) -> Vec<f32> {
    codes
        .iter()
        .flat_map(|byte| [byte & 15, byte >> 4])
        .enumerate()
        .map(|(index, code)| {
            let group = index / GROUP;
            let scale = bf16([scales[2 * group], scales[2 * group + 1]]);
            let bias = bf16([biases[2 * group], biases[2 * group + 1]]);
            f32::from(code).mul_add(scale, bias)
        })
        .collect()
}

/// The router's choice, as the reference makes it: logits rounded to BF16, the softmax exact, the best 8 with the lowest
/// index first among equal ones, in ascending order, their weights renormalized.
fn route(logits: &[f32]) -> (Vec<usize>, Vec<f32>) {
    let rounded: Vec<f64> = logits
        .iter()
        .map(|logit| f64::from(bf16_round(*logit)))
        .collect();
    let largest = rounded.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exponentials: Vec<f64> = rounded
        .iter()
        .map(|logit| (logit - largest).exp())
        .collect();
    let mut ranked: Vec<usize> = (0..EXPERTS_PER_LAYER).collect();
    ranked.sort_by(|left, right| exponentials[*right].total_cmp(&exponentials[*left]));
    ranked.truncate(EXPERTS_PER_TOKEN);
    ranked.sort_unstable();
    let total: f64 = ranked.iter().map(|expert| exponentials[*expert]).sum();
    #[expect(clippy::cast_possible_truncation, reason = "weights in [0, 1]")]
    let weights = ranked
        .iter()
        .map(|expert| (exponentials[*expert] / total) as f32)
        .collect();
    (ranked, weights)
}

/// The cosines and sines of a position, `[32]` each.
fn rotation((frequencies, position): (&[f32; FREQUENCIES], usize)) -> [Vec<f32>; 2] {
    let angles: Vec<f64> = frequencies
        .iter()
        .map(|frequency| f64::from(float(position) * frequency))
        .collect();
    #[expect(clippy::cast_possible_truncation, reason = "to f32, as the cards do")]
    let part = |sine: bool| -> Vec<f32> {
        angles
            .iter()
            .map(|angle| {
                if sine {
                    angle.sin() as f32
                } else {
                    angle.cos() as f32
                }
            })
            .collect()
    };
    [part(false), part(true)]
}

/// Rotates the first 64 values of each head `[heads, 256]`: `(a, b) → (a cos - b sin, b cos + a sin)` with `a` and `b`
/// the two halves of 32.
fn rotate((heads, rotation, stream): (&Array, &[Vec<f32>; 2], &Stream)) -> Result<Array> {
    let cosine = Array::from_f32((&rotation[0], &[1, FREQUENCIES]))?;
    let sine = Array::from_f32((&rotation[1], &[1, FREQUENCIES]))?;
    let width = dim(FREQUENCIES);
    let a = heads.take_range(((1, 0, width), stream))?;
    let b = heads.take_range(((1, width, 2 * width), stream))?;
    let rest = heads.take_range(((1, 2 * width, dim(QSA_HEAD_DIM)), stream))?;
    let new_a = a
        .multiply((&cosine, stream))?
        .subtract((&b.multiply((&sine, stream))?, stream))?;
    let new_b = b
        .multiply((&cosine, stream))?
        .add((&a.multiply((&sine, stream))?, stream))?;
    Ok(concatenate((&[&new_a, &new_b, &rest], 1, stream))?)
}

/// A GDN block on the block's input `[2048]`.
fn gdn_block(
    (gdn, state, index, stream): (&Gdn, &mut State, usize, &Stream),
    input: &Array,
) -> Result<Array> {
    let row = input.reshape((&[1, dim(HIDDEN)], stream))?;
    let projected = gdn.qkv.apply((&row, stream))?;
    let window = concatenate((&[&state.gdn_history[index], &projected], 0, stream))?;
    state.gdn_history[index] = window.take_range(((0, 1, GDN_HISTORY + 1), stream))?;
    let convolved = window
        .transpose((&[1, 0], stream))?
        .multiply((&gdn.conv, stream))?
        .sum(((-1, false), stream))?;
    let activated = silu((&convolved, stream))?;
    let key_width = dim(GDN_KEY_HEADS * GDN_HEAD_DIM);
    let head_shape = [dim(GDN_KEY_HEADS), dim(GDN_HEAD_DIM)];
    let l2 = |x: Array| -> Result<Array> {
        let total = x.square(stream)?.sum(((-1, true), stream))?;
        Ok(x.multiply((
            &total
                .add((&Array::scalar(EPSILON)?, stream))?
                .rsqrt(stream)?,
            stream,
        ))?)
    };
    let queries = l2(activated
        .take_range(((0, 0, key_width), stream))?
        .reshape((&head_shape, stream))?)?;
    let queries = times((&queries, 1.0 / float(GDN_HEAD_DIM).sqrt(), stream))?;
    let keys = l2(activated
        .take_range(((0, key_width, 2 * key_width), stream))?
        .reshape((&head_shape, stream))?)?;
    let values = activated
        .take_range(((0, 2 * key_width, dim(projected.shape()[1])), stream))?
        .reshape((&[dim(GDN_VALUE_HEADS), 1, dim(GDN_HEAD_DIM)], stream))?;
    // Each key head serves two value heads: repeat each head twice, in place.
    let repeat = |x: &Array| -> Result<Array> {
        let one = x.reshape((&[dim(GDN_KEY_HEADS), 1, dim(GDN_HEAD_DIM)], stream))?;
        Ok(concatenate((&[&one, &one], 1, stream))?
            .reshape((&[dim(GDN_VALUE_HEADS), 1, dim(GDN_HEAD_DIM)], stream))?)
    };
    let (queries, keys) = (repeat(&queries)?, repeat(&keys)?);
    let beta = gdn
        .b
        .apply((&row, stream))?
        .sigmoid(stream)?
        .reshape((&[dim(GDN_VALUE_HEADS), 1, 1], stream))?;
    let shifted = gdn.a.apply((&row, stream))?.add((&gdn.dt_bias, stream))?;
    let softplus = shifted.logaddexp((&Array::scalar(0.0)?, stream))?;
    let decay = softplus
        .multiply((&gdn.decay_rate, stream))?
        .exp(stream)?
        .reshape((&[dim(GDN_VALUE_HEADS), 1, 1], stream))?;
    let decayed = state.gdn[index].multiply((&decay, stream))?;
    let memory = keys.matmul((&decayed, stream))?;
    let delta = values
        .subtract((&memory, stream))?
        .multiply((&beta, stream))?;
    let updated = decayed.add((
        &keys
            .transpose((&[0, 2, 1], stream))?
            .matmul((&delta, stream))?,
        stream,
    ))?;
    let read = queries
        .matmul((&updated, stream))?
        .reshape((&[dim(GDN_VALUE_HEADS), dim(GDN_HEAD_DIM)], stream))?;
    state.gdn[index] = updated;
    let gate = gdn
        .z
        .apply((&row, stream))?
        .reshape((&[dim(GDN_VALUE_HEADS), dim(GDN_HEAD_DIM)], stream))?
        .sigmoid(stream)?;
    let normed = normalize((&read, stream))?
        .multiply((&gdn.norm, stream))?
        .multiply((&gate, stream))?
        .reshape((&[1, dim(GDN_VALUE_HEADS * GDN_HEAD_DIM)], stream))?;
    Ok(gdn
        .out
        .apply((&normed, stream))?
        .reshape((&[dim(HIDDEN)], stream))?)
}

/// A QSA block over every cell, on the block's input `[2048]`.
fn qsa_block(
    (qsa, state, index, stream): (&Qsa, &mut State, usize, &Stream),
    (input, rotation): (&Array, &[Vec<f32>; 2]),
) -> Result<Array> {
    let row = input.reshape((&[1, dim(HIDDEN)], stream))?;
    let head = dim(QSA_HEAD_DIM);
    let projected = qsa
        .q
        .apply((&row, stream))?
        .reshape((&[dim(QSA_QUERY_HEADS), 2, head], stream))?;
    let queries = projected
        .take_range(((1, 0, 1), stream))?
        .reshape((&[dim(QSA_QUERY_HEADS), head], stream))?;
    let gates = projected
        .take_range(((1, 1, 2), stream))?
        .reshape((&[dim(QSA_QUERY_HEADS), head], stream))?;
    let queries = normalize((&queries, stream))?.multiply((&qsa.q_norm, stream))?;
    let queries = rotate((&queries, rotation, stream))?;
    let keys = qsa
        .k
        .apply((&row, stream))?
        .reshape((&[dim(QSA_KV_HEADS), head], stream))?;
    let keys = normalize((&keys, stream))?.multiply((&qsa.k_norm, stream))?;
    let keys =
        rotate((&keys, rotation, stream))?.reshape((&[1, dim(QSA_KV_HEADS), head], stream))?;
    let values = qsa
        .v
        .apply((&row, stream))?
        .reshape((&[1, dim(QSA_KV_HEADS), head], stream))?;
    let (all_keys, all_values) = match state.cells[index].take() {
        None => (keys, values),
        Some((old_keys, old_values)) => (
            concatenate((&[&old_keys, &keys], 0, stream))?,
            concatenate((&[&old_values, &values], 0, stream))?,
        ),
    };
    let grouped = queries.reshape((&[dim(QSA_KV_HEADS), dim(HEADS_PER_KV), head], stream))?;
    let scores = grouped.matmul((&all_keys.transpose((&[1, 2, 0], stream))?, stream))?;
    let weights =
        times((&scores, 1.0 / float(QSA_HEAD_DIM).sqrt(), stream))?.softmax((-1, stream))?;
    let attended = weights
        .matmul((&all_values.transpose((&[1, 0, 2], stream))?, stream))?
        .reshape((&[dim(QSA_QUERY_HEADS), head], stream))?;
    state.cells[index] = Some((all_keys, all_values));
    let output = attended
        .multiply((&gates.sigmoid(stream)?, stream))?
        .reshape((&[1, dim(QSA_QUERY_HEADS) * head], stream))?;
    Ok(qsa
        .o
        .apply((&output, stream))?
        .reshape((&[dim(HIDDEN)], stream))?)
}

#[cfg(test)]
mod tests {
    use super::{dequantize_row, route};

    mod routing {
        use super::route;

        #[test]
        fn keeps_the_best_eight_in_ascending_order_with_the_lowest_index_on_ties() {
            let mut logits = vec![0.0f32; 256];
            for (expert, value) in [(5, 3.0), (200, 3.0), (7, 2.0), (9, 2.0), (1, 1.0), (2, 1.0)] {
                logits[expert] = value;
            }

            let (ids, weights) = route(&logits);
            assert_eq!(ids, [0, 1, 2, 3, 5, 7, 9, 200]);
            assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
    }

    mod affine_rows {
        use super::dequantize_row;

        #[test]
        fn are_code_times_scale_plus_bias_with_the_low_nibble_first() {
            // Scale 2.0 (0x4000) and bias -1.0 (0xbf80) for both groups of 64.
            let codes = vec![0x21u8; 64];
            let scales = [0x00, 0x40, 0x00, 0x40];
            let biases = [0x80, 0xbf, 0x80, 0xbf];
            let values = dequantize_row((&codes, &scales, &biases));
            assert_eq!(values.len(), 128);
            assert_eq!(&values[..2], &[1.0, 3.0]);
        }
    }
}
