//! Real weights and the activations that really reach them, for the dense, hyper-connection and head
//! tests.
//!
//! The stream vectors between layers come from one run of the reference model over [`TOKENS`] tokens
//! of prose. That run needs about 10 GB of RAM and a few minutes, so its result is kept in cargo's
//! temporary directory for tests and reused. The inputs of each linear layer are then derived from
//! them with the reference blocks.

#![allow(dead_code, reason = "each test binary uses a part of this")]

use gravel_kernels::fixture::{bf16_bits_to_f32, f32_to_bf16_bits};
use gravel_model::reference::{
    Error, ExpertWeights, GatedResidual, Gdn, Matrix, NgramHash, Nvfp4Weights, Ple, Precision, Qsa,
    QsaState, ReferenceModel, RmsNorm, Rope, Shape, Tensor, Weights,
};
use gravel_model::safetensors::SafetensorsIndex;
use gravel_sys::cuda::{Context, Device, DeviceBuffer, Pod, Stream};
use gravel_tokenizer::{Tokenizer, TokenizerAssets};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Tokens of the reference run.
pub const TOKENS: usize = 16;
/// Values of a stream vector.
pub const WIDTH: usize = 8192;
/// Values of a hidden vector.
pub const HIDDEN: usize = 2048;
/// Decoder layers.
const LAYERS: usize = 40;
/// The text.
const TEXT: &str = "The river had been rising for three days before anyone in the village thought to \
move the grain. By the time the old miller walked up";
/// The prefix of the text decoder's tensors.
pub const PREFIX: &str = "model.language_model.";

/// The checkpoint's directory.
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-NVFP4")
}

/// The checkpoint and the stream vectors.
pub struct Real {
    /// Raw tensors.
    pub index: SafetensorsIndex,
    /// The same tensors, decoded.
    pub weights: Nvfp4Weights,
    /// The model's dimensions.
    pub shape: Shape,
    /// The token ids.
    pub ids: Vec<u32>,
    /// BF16 streams, `[TOKENS, LAYERS + 1, WIDTH]`: the embedding, then every layer's output.
    streams: Vec<u16>,
}

/// The shared instance.
pub fn real() -> &'static Real {
    /// Loaded by the first test that needs it.
    static REAL: OnceLock<Real> = OnceLock::new();
    REAL.get_or_init(Real::open)
}

impl Real {
    /// Opens the checkpoint and runs or reloads the reference.
    fn open() -> Self {
        let root = root();
        let read = |name: &str| fs::read(root.join(name)).unwrap();
        let tokenizer = Tokenizer::load(TokenizerAssets {
            tiktoken_model: &read("tiktoken.model"),
            tokenizer_config: &read("tokenizer_config.json"),
        })
        .unwrap();
        let ids = tokenizer.encode_text(TEXT)[..TOKENS].to_vec();
        let shape = Shape::from_dir(&root).unwrap();
        let cache = Path::new(env!("CARGO_TARGET_TMPDIR")).join("reference_streams.bf16");
        let bytes = fs::read(&cache).unwrap_or_else(|_| {
            let bytes = run_reference((&root, &shape, &ids));
            fs::write(&cache, &bytes).unwrap();
            bytes
        });
        assert_eq!(
            bytes.len(),
            TOKENS * (LAYERS + 1) * WIDTH * 2,
            "stale {}",
            cache.display()
        );
        Self {
            index: SafetensorsIndex::open(&root).unwrap(),
            weights: Nvfp4Weights::open((&root, &shape)).unwrap(),
            streams: bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u16::from_le_bytes(*pair))
                .collect(),
            shape,
            ids,
        }
    }

    /// The streams entering `layer`, or leaving the last one for `layer == 40`: `[TOKENS, WIDTH]`.
    pub fn streams(&self, layer: usize) -> Vec<f32> {
        (0..TOKENS)
            .flat_map(|token| {
                let start = (token * (LAYERS + 1) + layer) * WIDTH;
                self.streams[start..start + WIDTH]
                    .iter()
                    .map(|bits| bf16_bits_to_f32(*bits))
            })
            .collect()
    }

    /// The checkpoint's bytes of one tensor.
    pub fn bytes(&self, name: &str) -> Vec<u8> {
        let mut bytes = vec![0; self.index.tensor(name).unwrap().byte_len];
        self.index.read((name, &mut bytes)).unwrap();
        bytes
    }
}

/// Runs the whole reference model and returns its streams as BF16 bytes.
fn run_reference((root, shape, ids): (&Path, &Shape, &[u32])) -> Vec<u8> {
    let weights = Nvfp4Weights::open((root, shape)).unwrap();
    let model = ReferenceModel::load((Box::new(weights), shape.clone())).unwrap();
    let embedding = Nvfp4Weights::open((root, shape)).unwrap();
    let mut state = model.new_state();
    state.enable_trace();
    let mut values = Vec::new();
    for id in ids {
        let mut row = vec![0.0; HIDDEN];
        let name = format!("{PREFIX}embed_tokens.weight");
        embedding.row((&name, *id as usize, &mut row)).unwrap();
        values.extend(row.repeat(4));
        model.step((&mut state, *id)).unwrap();
        let outputs = &state.trace().unwrap().layer_outputs;
        values.extend(outputs.iter().flatten());
    }

    values
        .iter()
        .flat_map(|value| f32_to_bf16_bits(*value).to_le_bytes())
        .collect()
}

/// A linear layer with the inputs that reach it.
pub struct Case {
    /// The tensor's name, without the prefix.
    pub name: String,
    /// The weight.
    pub matrix: Matrix,
    /// The weight's checkpoint bytes.
    pub bytes: Vec<u8>,
    /// BF16-valued inputs, `[TOKENS, cols]`.
    pub inputs: Vec<f32>,
}

/// Weights with one matrix replaced by the identity on 2048 of its 4096 inputs, so that the block's
/// output is those inputs: this reads what reaches a block's last projection.
struct Probe<'a> {
    /// The real weights.
    inner: &'a dyn Weights,
    /// The replaced tensor.
    name: String,
    /// The first input passed through.
    first: usize,
}

impl Weights for Probe<'_> {
    fn tensor(&self, name: &str) -> Result<Tensor, Error> {
        let mut tensor = self.inner.tensor(name)?;
        if name == self.name {
            let cols = tensor.shape[1];
            tensor.data.fill(0.0);
            (0..tensor.shape[0]).for_each(|row| tensor.data[row * cols + self.first + row] = 1.0);
        }

        Ok(tensor)
    }

    fn integers(&self, name: &str) -> Result<Vec<i64>, Error> {
        self.inner.integers(name)
    }

    fn row(&self, target: (&str, usize, &mut [f32])) -> Result<(), Error> {
        self.inner.row(target)
    }

    fn ngram_row(&self, target: (usize, &mut [f32])) -> Result<(), Error> {
        self.inner.ngram_row(target)
    }

    fn expert(&self, id: (usize, usize)) -> Result<ExpertWeights, Error> {
        self.inner.expert(id)
    }
}

/// Runs a layer's attention block over its inputs `[TOKENS, HIDDEN]`.
fn attention((weights, layer, inputs): (&dyn Weights, usize, &[f32])) -> Vec<f32> {
    let shape = &real().shape;
    let tokens = vectors((inputs, HIDDEN));
    if shape.is_gdn[layer] {
        let name = format!("{PREFIX}layers.{layer}.linear_attn");
        let block = Gdn::load((weights, &name, shape)).unwrap();
        let mut state = block.new_state();
        return tokens
            .flat_map(|input| block.forward((&mut state, input)))
            .collect();
    }

    let name = format!("{PREFIX}layers.{layer}.self_attn");
    let block = Qsa::load((weights, &name, shape)).unwrap();
    let rope = Rope::new((shape.rope_theta, shape.rope_dim, shape.precision));
    let mut state = QsaState::default();
    tokens
        .enumerate()
        .flat_map(|(position, input)| block.forward((&mut state, input, &rope.at(position))).0)
        .collect()
}

/// Splits a batch into its vectors.
pub fn vectors<T>((values, width): (&[T], usize)) -> std::slice::ChunksExact<'_, T> {
    values.chunks_exact(width)
}

/// `x * sigmoid(x)`.
fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// Everything the tests need of one layer.
#[derive(Default)]
pub struct Collected {
    /// Its linear layers.
    pub cases: Vec<Case>,
    /// Each hyper-connection's name and the streams it reads, `[TOKENS, WIDTH]`.
    pub hyper: Vec<(String, Vec<f32>)>,
    /// The attention block's residual, if this is a layer.
    pub residual: Option<BlockResidual>,
}

/// A block's output on its way back into the streams.
pub struct BlockResidual {
    /// The streams before it, `[TOKENS, WIDTH]`.
    pub streams: Vec<f32>,
    /// The block's output, `[TOKENS, HIDDEN]`.
    pub output: Vec<f32>,
    /// The injection weights, `[TOKENS, 4]`.
    pub injection: Vec<f32>,
    /// What the reference makes of them, `[TOKENS, WIDTH]`.
    pub updated: Vec<f32>,
}

impl Collected {
    /// Adds a linear layer.
    fn add(&mut self, (name, inputs): (String, Vec<f32>)) {
        let full = match name.as_str() {
            "lm_head" => format!("{name}.weight"),
            _ => format!("{PREFIX}{name}.weight"),
        };
        let tensor = real().weights.tensor(&full).unwrap();
        let (rows, cols) = (tensor.shape[0], tensor.shape[1]);
        assert_eq!(inputs.len(), TOKENS * cols, "{name}");
        self.cases.push(Case {
            name,
            matrix: Matrix {
                rows,
                cols,
                data: tensor.data,
            },
            bytes: real().bytes(&full),
            inputs,
        });
    }

    /// Adds a hyper-connection and its linear layers, and returns what the reference makes of every
    /// token: the block inputs and the injection weights.
    fn add_hyper(
        &mut self,
        (name, streams, with_injection): (String, Vec<f32>, bool),
    ) -> (GatedResidual, Vec<f32>, Vec<Vec<f32>>) {
        let real = real();
        let full = format!("{PREFIX}{name}");
        let norm = RmsNorm {
            weight: real
                .weights
                .tensor(&format!("{full}.hc_norm.weight"))
                .unwrap()
                .data,
            group: HIDDEN,
            epsilon: real.shape.epsilon,
            precision: Precision::Bf16,
        };
        let normed: Vec<f32> = vectors((&streams, WIDTH))
            .flat_map(|token| norm.apply(token))
            .collect();
        self.add((format!("{name}.input_mix_weight_down"), normed.clone()));
        let down = &self.cases[self.cases.len() - 1].matrix;
        let low = vectors((&normed, WIDTH))
            .flat_map(|token| {
                let raw = Precision::Bf16.linear((down, token));
                let scaled = Precision::Bf16.map((&raw, |value| value / 4.0));
                Precision::Bf16.map((&scaled, silu))
            })
            .collect();
        self.add((format!("{name}.input_mix_weight_up"), low));
        if with_injection {
            self.add((format!("{name}.block_inject_weight"), normed));
        }

        let block =
            GatedResidual::load((&real.weights, &full, &real.shape, with_injection)).unwrap();
        let (mixed, injection): (Vec<Vec<f32>>, Vec<Vec<f32>>) = vectors((&streams, WIDTH))
            .map(|token| {
                let out = block.forward(token);
                (out.mixed, out.injection)
            })
            .unzip();
        self.hyper.push((name, streams));
        (block, mixed.concat(), injection)
    }

    /// Adds the PLE projections and returns the streams after the block.
    fn add_ple(&mut self, streams: &[f32]) -> Vec<f32> {
        let real = real();
        let hash = NgramHash::new(&real.shape);
        let mut context = vec![real.shape.eos; 2];
        let mut embedded = Vec::new();
        for id in &real.ids {
            for row in hash.rows((&context, *id)) {
                let mut values = vec![0.0; 128];
                real.weights.ngram_row((row, &mut values)).unwrap();
                embedded.extend(values.iter().map(|value| Precision::Bf16.round(*value)));
            }

            context.remove(0);
            context.push(*id);
        }

        self.add(("layers.1.ple.key_proj".to_owned(), embedded.clone()));
        self.add(("layers.1.ple.value_proj".to_owned(), embedded));
        let name = format!("{PREFIX}layers.1.ple");
        let block = Ple::load((&real.weights, &name, &real.shape)).unwrap();
        let mut state = block.new_state();
        vectors((streams, WIDTH))
            .zip(&real.ids)
            .flat_map(|(token, id)| {
                let addition = block
                    .forward((&real.weights, &mut state, token, *id))
                    .unwrap();
                block.sum((token, &addition))
            })
            .collect()
    }

    /// Adds the attention block's projections and returns its outputs.
    fn add_attention(&mut self, (layer, inputs): (usize, &[f32])) -> Vec<f32> {
        let real = real();
        let is_gdn = real.shape.is_gdn[layer];
        let module = format!(
            "layers.{layer}.{}",
            if is_gdn { "linear_attn" } else { "self_attn" }
        );
        let (names, last): (&[&str], &str) = if is_gdn {
            (
                &["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"],
                "out_proj",
            )
        } else {
            (
                &["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"],
                "o_proj",
            )
        };
        for name in names {
            self.add((format!("{module}.{name}"), inputs.to_vec()));
        }

        let halves = [0, HIDDEN].map(|first| {
            let probe = Probe {
                inner: &real.weights,
                name: format!("{PREFIX}{module}.{last}.weight"),
                first,
            };
            attention((&probe, layer, inputs))
        });
        let joined = vectors((&halves[0], HIDDEN))
            .zip(vectors((&halves[1], HIDDEN)))
            .flat_map(|(low, high)| [low, high].concat())
            .collect();
        self.add((format!("{module}.{last}"), joined));
        attention((&real.weights, layer, inputs))
    }

    /// Adds the router and the shared expert, for block inputs `[TOKENS, HIDDEN]`.
    fn add_moe(&mut self, (layer, inputs): (usize, &[f32])) {
        let module = format!("layers.{layer}.mlp");
        for name in ["gate", "shared_expert_gate"] {
            self.add((format!("{module}.{name}"), inputs.to_vec()));
        }

        let mut parts = Vec::new();
        for name in ["gate_proj", "up_proj"] {
            self.add((format!("{module}.shared_expert.{name}"), inputs.to_vec()));
            let matrix = &self.cases[self.cases.len() - 1].matrix;
            let products: Vec<f32> = vectors((inputs, HIDDEN))
                .flat_map(|token| Precision::Bf16.linear((matrix, token)))
                .collect();
            parts.push(products);
        }

        let gate = Precision::Bf16.map((&parts[0], silu));
        let hidden = Precision::Bf16.multiply((&gate, &parts[1]));
        self.add((format!("{module}.shared_expert.down_proj"), hidden));
    }
}

/// Collects one decoder layer.
pub fn collect_layer(layer: usize) -> Collected {
    let mut found = Collected::default();
    let mut streams = real().streams(layer);
    if layer == real().shape.ple_layer {
        streams = found.add_ple(&streams);
    }

    let name = format!("layers.{layer}.attn_hyper_connection");
    let (block, mixed, injection) = found.add_hyper((name, streams.clone(), true));
    let output = found.add_attention((layer, &mixed));
    let updated: Vec<f32> = vectors((&streams, WIDTH))
        .zip(vectors((&output, HIDDEN)).zip(&injection))
        .flat_map(|(token, (output, weights))| block.inject((token, output, weights)))
        .collect();
    found.residual = Some(BlockResidual {
        streams,
        output,
        injection: injection.concat(),
        updated: updated.clone(),
    });
    let name = format!("layers.{layer}.mlp_hyper_connection");
    let (_, mixed, _) = found.add_hyper((name, updated, true));
    found.add_moe((layer, &mixed));
    found
}

/// Collects the final mixer and the output head.
pub fn collect_final() -> Collected {
    let mut found = Collected::default();
    let name = "hyper_connection_mixer".to_owned();
    let (_, mixed, _) = found.add_hyper((name, real().streams(LAYERS), false));
    found.add(("lm_head".to_owned(), mixed));
    found
}

/// One card, ready to launch.
pub struct Card {
    /// The context.
    pub context: Context,
    /// A stream.
    pub stream: Stream,
    /// The card's name.
    pub name: String,
}

/// Opens both cards.
pub fn cards() -> Vec<Card> {
    (0..2)
        .map(|ordinal| {
            let device = Device::get(ordinal).unwrap();
            let context = Context::new(&device).unwrap();
            Card {
                stream: context.stream().unwrap(),
                name: device.name().unwrap(),
                context,
            }
        })
        .collect()
}

impl Card {
    /// Allocates a buffer holding `data`.
    pub fn store<T: Pod>(&self, data: &[T]) -> DeviceBuffer {
        let buffer = self.context.alloc(size_of_val(data)).unwrap();
        buffer.write((0, data)).unwrap();
        buffer
    }
}

/// Reads the start of a buffer.
pub fn fetch<T: Pod + Default>((buffer, count): (&DeviceBuffer, usize)) -> Vec<T> {
    let mut out = vec![T::default(); count];
    buffer.read((0, out.as_mut_slice())).unwrap();
    out
}

/// Rounds values to BF16 bits.
pub fn to_bf16(values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .map(|value| f32_to_bf16_bits(*value))
        .collect()
}

/// The distance in BF16 steps, counting through zero.
pub fn ulps((left, right): (u16, u16)) -> u32 {
    let ordered = |bits: u16| {
        let magnitude = i32::from(bits & 0x7fff);
        if bits & 0x8000 == 0 {
            magnitude
        } else {
            -magnitude
        }
    };
    (ordered(left) - ordered(right)).unsigned_abs()
}
