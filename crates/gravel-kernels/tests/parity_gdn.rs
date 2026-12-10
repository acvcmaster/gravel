//! Gated `DeltaNet` against the CPU reference, with the checkpoint's weights and inputs, on both cards.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(clippy::print_stdout, reason = "tests report their measured errors")]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "counts are small, and narrowing f64 sums is the rounding under test"
)]

use std::fs;
use std::path::{Path, PathBuf};

use gravel_kernels::dense::{DenseKernels, Uploader, WeightFormat};
use gravel_kernels::fixture::{bf16_bits_to_f32, f32_to_bf16_bits};
use gravel_kernels::gdn::{
    CHANNELS, GATED, GdnCommitTable, GdnForward, GdnKernels, GdnLayer, GdnScratch, GdnState,
    GdnTensors, GdnUpload, GdnWindow, HEAD_DIM, HEADS, HIDDEN, HISTORY_ROWS, PROJECTED,
};
use gravel_model::geometry;
use gravel_model::reference::{
    Error, ExpertWeights, GatedResidual, Gdn, Nvfp4Weights, Ple, Precision, ReferenceModel, Shape,
    Tensor, Weights, bf16_round,
};
use gravel_model::safetensors::SafetensorsIndex;
use gravel_sys::cuda::{Context, Device, DeviceBuffer, Pod, Stream};
use gravel_tokenizer::{Tokenizer, TokenizerAssets};

/// The text decoder's tensor prefix.
const PREFIX: &str = "model.language_model";
/// Layers checked with inputs from the whole model.
const LAYERS: [usize; 4] = [0, 1, 20, 38];
/// Tokens run through the whole model for those inputs.
const CAPTURED: usize = 48;
/// The text fed to the model.
const TEXT: &str = concat!(
    include_str!("../../../docs/spec/basalt-notes.md"),
    include_str!("../../../docs/spec/kernel-measurements.md")
);

/// The checkpoint.
fn checkpoint() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-NVFP4")
}

/// The first tokens of [`TEXT`].
fn tokens(count: usize) -> Vec<u32> {
    let dir = checkpoint();
    let vocabulary = fs::read(dir.join("tiktoken.model")).unwrap();
    let config = fs::read(dir.join("tokenizer_config.json")).unwrap();
    let tokenizer = Tokenizer::load(TokenizerAssets {
        tiktoken_model: &vocabulary,
        tokenizer_config: &config,
    })
    .unwrap();
    let ids = tokenizer.encode_text(TEXT);
    assert!(ids.len() >= count, "the text has only {} tokens", ids.len());
    ids[..count].to_vec()
}

/// The real layer 0 inputs of `count` tokens: the embedding through the first hyper-connection.
fn first_layer_inputs(count: usize) -> Vec<Vec<u16>> {
    let shape = Shape::from_dir(&checkpoint()).unwrap();
    let weights = Nvfp4Weights::open((&checkpoint(), &shape)).unwrap();
    let mix = mixer((&weights, &shape, 0));
    tokens(count)
        .into_iter()
        .map(|token| {
            let mut row = vec![0.0; HIDDEN];
            let name = format!("{PREFIX}.embed_tokens.weight");
            weights.row((&name, token as usize, &mut row)).unwrap();
            to_bits(&mix.forward(&row.repeat(shape.streams)).mixed)
        })
        .collect()
}

/// Loads the hyper-connection in front of a layer's attention.
fn mixer((weights, shape, layer): (&Nvfp4Weights, &Shape, usize)) -> GatedResidual {
    let name = format!("{PREFIX}.layers.{layer}.attn_hyper_connection");
    GatedResidual::load((weights, &name, shape, true)).unwrap()
}

/// Rounds to BF16 bits; the reference's values already are BF16, so this is exact.
fn to_bits(values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .map(|value| f32_to_bf16_bits(*value))
        .collect()
}

/// Runs the whole reference model over [`CAPTURED`] tokens and returns the inputs of [`LAYERS`], as
/// `[layer][token][2048]` in one vector.
fn capture() -> Vec<u16> {
    let dir = checkpoint();
    let shape = Shape::from_dir(&dir).unwrap();
    let weights = Nvfp4Weights::open((&dir, &shape)).unwrap();
    let ids = tokens(CAPTURED);
    let mixers: Vec<GatedResidual> = LAYERS
        .iter()
        .map(|layer| mixer((&weights, &shape, *layer)))
        .collect();
    let name = format!("{PREFIX}.layers.{}.ple", shape.ple_layer);
    let ple = Ple::load((&weights, &name, &shape)).unwrap();
    let mut ple_state = ple.new_state();
    let boxed = Nvfp4Weights::open((&dir, &shape)).unwrap();
    let streams = shape.streams;
    let model = ReferenceModel::load((Box::new(boxed), shape)).unwrap();
    let mut state = model.new_state();
    state.enable_trace();
    let mut captured = vec![Vec::new(); LAYERS.len()];
    for token in ids {
        let _ = model.step((&mut state, token)).unwrap();
        let outputs = &state.trace().unwrap().layer_outputs;
        let mut row = vec![0.0; HIDDEN];
        let name = format!("{PREFIX}.embed_tokens.weight");
        weights.row((&name, token as usize, &mut row)).unwrap();
        for ((layer, mix), inputs) in LAYERS.iter().zip(&mixers).zip(&mut captured) {
            let streams = match layer {
                0 => row.repeat(streams),
                1 => {
                    let added = ple
                        .forward((&weights, &mut ple_state, &outputs[0], token))
                        .unwrap();
                    ple.sum((&outputs[0], &added))
                }
                _ => outputs[layer - 1].clone(),
            };
            inputs.extend(to_bits(&mix.forward(&streams).mixed));
        }
    }

    captured.concat()
}

/// The captured inputs of every layer of [`LAYERS`]. The first call takes minutes and about 10 GB of
/// RAM; it keeps its result in cargo's directory for test files.
fn captured_inputs() -> Vec<Vec<Vec<u16>>> {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("gdn-inputs.bf16");
    let size = LAYERS.len() * CAPTURED * HIDDEN * 2;
    let bytes = match fs::read(&path) {
        Ok(bytes) if bytes.len() == size => bytes,
        _ => {
            let bytes: Vec<u8> = capture().iter().flat_map(|v| v.to_le_bytes()).collect();
            fs::write(&path, &bytes).unwrap();
            bytes
        }
    };
    let values: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect();
    values
        .as_chunks::<{ CAPTURED * HIDDEN }>()
        .0
        .iter()
        .map(|layer| {
            layer
                .as_chunks::<HIDDEN>()
                .0
                .iter()
                .map(|row| row.to_vec())
                .collect()
        })
        .collect()
}

/// Loads the reference's block.
fn reference(layer: usize) -> Gdn {
    let shape = Shape::from_dir(&checkpoint()).unwrap();
    let weights = Nvfp4Weights::open((&checkpoint(), &shape)).unwrap();
    let name = format!("{PREFIX}.layers.{layer}.linear_attn");
    Gdn::load((&weights, &name, &shape)).unwrap()
}

/// The checkpoint with a GDN block's projections replaced by copies, so that the reference starts from
/// given projections, `[12352]`, and its output starts with the gated values, `[4096]`.
struct Bypass(Nvfp4Weights);

/// A `[rows, cols]` matrix that copies input `i + offset` to output `i`, for `copied` outputs.
fn copy_matrix((rows, cols, offset, copied): (usize, usize, usize, usize)) -> Tensor {
    let mut data = vec![0.0; rows * cols];
    (0..copied).for_each(|row| data[row * cols + row + offset] = 1.0);
    Tensor {
        shape: vec![rows, cols],
        data,
    }
}

impl Weights for Bypass {
    fn tensor(&self, name: &str) -> Result<Tensor, Error> {
        let copied = |(rows, offset)| Ok(copy_matrix((rows, PROJECTED, offset, rows)));
        match name.rsplit_once("linear_attn.").map(|(_, tail)| tail) {
            Some("in_proj_qkv.weight") => copied((CHANNELS, 0)),
            Some("in_proj_z.weight") => copied((GATED, CHANNELS)),
            Some("in_proj_b.weight") => copied((HEADS, CHANNELS + GATED)),
            Some("in_proj_a.weight") => copied((HEADS, CHANNELS + GATED + HEADS)),
            Some("out_proj.weight") => Ok(copy_matrix((PROJECTED, GATED, 0, GATED))),
            _ => self.0.tensor(name),
        }
    }

    fn integers(&self, name: &str) -> Result<Vec<i64>, Error> {
        self.0.integers(name)
    }

    fn row(&self, target: (&str, usize, &mut [f32])) -> Result<(), Error> {
        self.0.row(target)
    }

    fn ngram_row(&self, target: (usize, &mut [f32])) -> Result<(), Error> {
        self.0.ngram_row(target)
    }

    fn expert(&self, id: (usize, usize)) -> Result<ExpertWeights, Error> {
        self.0.expert(id)
    }
}

/// Loads the reference's block without its projections; see [`Bypass`].
fn reference_rule(layer: usize) -> Gdn {
    let mut shape = Shape::from_dir(&checkpoint()).unwrap();
    let weights = Bypass(Nvfp4Weights::open((&checkpoint(), &shape)).unwrap());
    shape.hidden = PROJECTED;
    let name = format!("{PREFIX}.layers.{layer}.linear_attn");
    Gdn::load((&weights, &name, &shape)).unwrap()
}

/// Uploads a layer's weights.
fn upload((to, layer): (GdnUpload<'_>, usize)) -> GdnLayer {
    let index = SafetensorsIndex::open(&checkpoint()).unwrap();
    let bytes = |name: &str| {
        let name = format!("{PREFIX}.layers.{layer}.linear_attn.{name}");
        let mut bytes = vec![0; index.tensor(&name).unwrap().byte_len];
        index.read((&name, &mut bytes)).unwrap();
        bytes
    };
    let tensors = GdnTensors {
        in_qkv: &bytes("in_proj_qkv.weight"),
        in_z: &bytes("in_proj_z.weight"),
        in_b: &bytes("in_proj_b.weight"),
        in_a: &bytes("in_proj_a.weight"),
        conv: &bytes("conv1d.weight"),
        a_log: &bytes("A_log"),
        dt_bias: &bytes("dt_bias"),
        norm: &bytes("norm.weight"),
        out: &bytes("out_proj.weight"),
    };
    GdnLayer::upload((to, &tensors)).unwrap()
}

/// Reads a whole buffer.
fn read_all<T: Pod + Default>(buffer: &DeviceBuffer) -> Vec<T> {
    let mut out = vec![T::default(); buffer.len() / size_of::<T>()];
    buffer.read((0, out.as_mut_slice())).unwrap();
    out
}

/// One layer on one card with its own sequence.
struct Runner {
    /// The card's name.
    name: String,
    /// The kernels.
    kernels: GdnKernels,
    /// A stream.
    stream: Stream,
    /// The weights.
    layer: GdnLayer,
    /// The committed state.
    state: GdnState,
    /// The window buffers.
    window: GdnWindow,
    /// Scratch.
    scratch: GdnScratch,
    /// The commit table of this one layer.
    table: GdnCommitTable,
    /// `x`.
    input: DeviceBuffer,
    /// `y`.
    output: DeviceBuffer,
}

impl Runner {
    /// Opens a card for windows of up to `capacity` rows.
    fn new((ordinal, layer, capacity): (u32, usize, usize)) -> Self {
        Self::with_format((ordinal, layer, capacity, WeightFormat::Bf16))
    }

    /// Opens a card with the projections in a given format.
    fn with_format((ordinal, layer, capacity, format): (u32, usize, usize, WeightFormat)) -> Self {
        let device = Device::get(ordinal).unwrap();
        let context = Context::new(&device).unwrap();
        let stream = context.stream().unwrap();
        let dense = DenseKernels::load(&context).unwrap();
        let uploader = Uploader::new((&context, &dense, 16 << 20)).unwrap();
        let to = GdnUpload {
            context: &context,
            stream: &stream,
            uploader: &uploader,
            format,
        };
        let state = GdnState::new(&context).unwrap();
        let window = GdnWindow::new((&context, capacity)).unwrap();
        Self {
            name: device.name().unwrap(),
            kernels: GdnKernels::load(&context).unwrap(),
            layer: upload((to, layer)),
            scratch: GdnScratch::new((&context, capacity)).unwrap(),
            table: GdnCommitTable::new((&context, &[(&state, &window)])).unwrap(),
            input: context.alloc(capacity * HIDDEN * 2).unwrap(),
            output: context.alloc(capacity * HIDDEN * 2).unwrap(),
            state,
            window,
            stream,
        }
    }

    /// Runs a window without committing and returns `y`.
    fn window(&self, rows: &[Vec<u16>]) -> Vec<u16> {
        self.input.write((0, &rows.concat())).unwrap();
        let forward = GdnForward {
            layer: &self.layer,
            state: &self.state,
            window: &self.window,
            scratch: &self.scratch,
            input: self.input.ptr(),
            output: self.output.ptr(),
            tokens: u32::try_from(rows.len()).unwrap(),
        };
        self.kernels.forward((&self.stream, &forward)).unwrap();
        self.stream.sync().unwrap();
        let mut out = vec![0; rows.len() * HIDDEN];
        self.output.read((0, &mut out)).unwrap();
        out
    }

    /// Commits the first `rows` rows of the last window.
    fn commit(&self, rows: usize) {
        let rows = u32::try_from(rows).unwrap();
        self.kernels
            .commit((&self.stream, &self.table, rows))
            .unwrap();
        self.stream.sync().unwrap();
    }

    /// The committed state's bits: `S` and the history.
    fn bits(&self) -> (Vec<u32>, Vec<u16>) {
        (
            read_all(&self.state.recurrent),
            read_all(&self.state.history),
        )
    }
}

/// Places BF16 bits on a line where neighbours differ by 1; both zeros are 0.
fn ordered(bits: u16) -> i32 {
    let magnitude = i32::from(bits & 0x7fff);
    if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// Differences between two sets of BF16 values.
#[derive(Debug, Default)]
struct Difference {
    /// Values compared.
    count: usize,
    /// Values that differ.
    differ: usize,
    /// Values more than one ulp apart.
    beyond_one: usize,
    /// The sum of squared errors.
    squared_error: f64,
    /// The sum of squared reference values.
    squared_norm: f64,
}

impl Difference {
    /// Adds one row.
    fn add(&mut self, (actual, expected): (&[u16], &[u16])) {
        for (a, e) in actual.iter().zip(expected) {
            let ulps = (ordered(*a) - ordered(*e)).abs();
            self.count += 1;
            self.differ += usize::from(ulps > 0);
            self.beyond_one += usize::from(ulps > 1);
            let (a, e) = (
                f64::from(bf16_bits_to_f32(*a)),
                f64::from(bf16_bits_to_f32(*e)),
            );
            self.squared_error += (a - e) * (a - e);
            self.squared_norm += e * e;
        }
    }

    /// The error's norm over the reference's norm.
    fn relative(&self) -> f64 {
        (self.squared_error / self.squared_norm).sqrt()
    }
}

impl std::fmt::Display for Difference {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "relative {:.2e}, {} of {} differ, {} by more than 1 ulp",
            self.relative(),
            self.differ,
            self.count,
            self.beyond_one
        )
    }
}

/// The norm of the difference over the norm of the reference, and the largest difference.
fn state_difference((actual, expected): (&[f32], &[f32])) -> (f64, f64) {
    let (error, norm, worst) =
        actual
            .iter()
            .zip(expected)
            .fold((0.0, 0.0, 0.0f64), |(error, norm, worst), (a, e)| {
                let delta = f64::from(*a) - f64::from(*e);
                (
                    error + delta * delta,
                    norm + f64::from(*e) * f64::from(*e),
                    worst.max(delta.abs()),
                )
            });
    ((error / norm).sqrt(), worst)
}

/// Widens BF16 bits.
fn widen(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|bits| bf16_bits_to_f32(*bits)).collect()
}

/// Reads the first rows of a window buffer.
fn read_rows((buffer, rows, cols): (&DeviceBuffer, usize, usize)) -> Vec<Vec<u16>> {
    let mut out = vec![0u16; rows * cols];
    buffer.read((0, &mut out)).unwrap();
    out.chunks_exact(cols).map(<[u16]>::to_vec).collect()
}

/// Checks products against their exact sums. A tensor core sum is within `(steps + 18) * 2^-24` of the
/// sum of magnitudes, as in `parity.rs`, so its BF16 value lies between the roundings of the two ends of
/// that range. Returns how many values are not the rounding of the exact sum, all next to a midpoint.
fn check_product((matrix, inputs, actual): (&Tensor, &[Vec<u16>], &[Vec<u16>])) -> (usize, usize) {
    let cols = matrix.shape[1];
    let bound = (cols as f64 / 16.0 + 18.0) / 16_777_216.0;
    let mut flipped = 0;
    let mut count = 0;
    for (input, row) in inputs.iter().zip(actual) {
        let input = widen(input);
        for (weights, value) in matrix.data.chunks_exact(cols).zip(row) {
            let (sum, mass) = weights
                .iter()
                .zip(&input)
                .map(|(w, x)| f64::from(*w) * f64::from(*x))
                .fold((0.0, 0.0), |(sum, mass), term| {
                    (sum + term, mass + f64::abs(term))
                });
            let rounded = |value: f64| ordered(f32_to_bf16_bits(value as f32));
            let (low, high) = (rounded(sum - bound * mass), rounded(sum + bound * mass));
            let actual = ordered(*value);
            assert!(
                (low..=high).contains(&actual),
                "{value:#x} is not the rounding of a sum near {sum:e}"
            );
            flipped += usize::from(actual != rounded(sum));
            count += 1;
        }
    }

    (flipped, count)
}

/// The unit roundoff of FP32.
const ROUNDOFF: f64 = 1.0 / 16_777_216.0;

/// Rounds to the nearest BF16 value without passing through FP32.
fn to_bf16(value: f64) -> f64 {
    f64::from(Precision::Bf16.round_exact(value))
}

/// The values a BF16 rounding can give when its input is off by FP32 error.
#[derive(Clone, Copy, Debug)]
struct Range {
    /// The smallest.
    low: f64,
    /// The largest.
    high: f64,
}

impl Range {
    /// Rounds a product with a factor in `[factor.low, factor.high]`, both positive or both the same
    /// value, whose own rounding error is `error` of the result.
    fn times(self, (factor, error): (Self, f64)) -> Self {
        let corners = [
            self.low * factor.low,
            self.low * factor.high,
            self.high * factor.low,
            self.high * factor.high,
        ];
        let low = corners.iter().copied().fold(f64::INFINITY, f64::min);
        let high = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Self {
            low: to_bf16(low - low.abs() * error),
            high: to_bf16(high + high.abs() * error),
        }
    }

    /// A factor without error.
    fn exactly(value: f64) -> Self {
        Self {
            low: value,
            high: value,
        }
    }
}

/// The block between the projections in `f64`, from the card's projections. FP32 error is charged per
/// operation on `S` and on the read, at the magnitude of the terms, and followed through the roundings.
/// The activations go through FP32 to BF16, which is what the model defines: rounding their exact values
/// once gives another BF16 value next to a midpoint.
struct Replay {
    /// The convolution, `[8192, 4]`.
    conv: Vec<f32>,
    /// `exp(A_log)`.
    rates: Vec<f64>,
    /// `dt_bias`.
    dt_bias: Vec<f32>,
    /// The weight of the gated norm.
    norm: Vec<f32>,
    /// `S`.
    state: Vec<f64>,
    /// The last 4 projected rows, oldest first.
    past: Vec<Vec<u16>>,
    /// Rows so far.
    rows: u32,
}

impl Replay {
    /// Loads the small tensors of a layer.
    fn new((weights, layer): (&Nvfp4Weights, usize)) -> Self {
        let tensor = |name: &str| {
            let name = format!("{PREFIX}.layers.{layer}.linear_attn.{name}");
            weights.tensor(&name).unwrap().data
        };
        Self {
            conv: tensor("conv1d.weight"),
            rates: tensor("A_log")
                .iter()
                .map(|a| f64::from(*a).exp())
                .collect(),
            dt_bias: tensor("dt_bias"),
            norm: tensor("norm.weight"),
            state: vec![0.0; HEADS * HEAD_DIM * HEAD_DIM],
            past: vec![vec![0; PROJECTED]; HISTORY_ROWS + 1],
            rows: 0,
        }
    }

    /// One convolved and activated head, starting at a channel.
    fn head(&self, first: usize) -> Vec<f64> {
        (first..first + HEAD_DIM)
            .map(|channel| {
                let sum: f64 = self
                    .past
                    .iter()
                    .zip(&self.conv[channel * 4..channel * 4 + 4])
                    .map(|(row, weight)| {
                        f64::from(bf16_bits_to_f32(row[channel])) * f64::from(*weight)
                    })
                    .sum();
                let x = bf16_round(sum as f32);
                f64::from(bf16_round(x / (1.0 + (-x).exp())))
            })
            .collect()
    }

    /// Runs one row and returns the range of every gated value.
    fn step(&mut self, row: &[u16]) -> Vec<Range> {
        self.past.remove(0);
        self.past.push(row.to_vec());
        self.rows += 1;
        (0..HEADS).flat_map(|head| self.step_head(head)).collect()
    }

    /// Runs one row of one value head.
    fn step_head(&mut self, head: usize) -> Vec<Range> {
        let row = &self.past[HISTORY_ROWS];
        let projected = |at: usize| f64::from(bf16_bits_to_f32(row[at]));
        let z: Vec<f64> = (0..HEAD_DIM)
            .map(|c| 1.0 / (1.0 + (-projected(CHANNELS + head * HEAD_DIM + c)).exp()))
            .collect();
        let b = bf16_bits_to_f32(row[CHANNELS + GATED + head]);
        let beta = f64::from(bf16_round(1.0 / (1.0 + (-b).exp())));
        let shifted = projected(CHANNELS + GATED + HEADS + head) + f64::from(self.dt_bias[head]);
        let decay = f64::from((-self.rates[head] * shifted.exp().ln_1p()).exp() as f32);
        let normalize = |values: Vec<f64>| {
            let scale = 1.0 / (values.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
            values.into_iter().map(|v| v * scale).collect::<Vec<f64>>()
        };
        let source = head / 2 * HEAD_DIM;
        let root = (HEAD_DIM as f64).sqrt();
        let query = normalize(self.head(source));
        let key = normalize(self.head(CHANNELS / 4 + source));
        let value = self.head(CHANNELS / 2 + head * HEAD_DIM);

        let state = &mut self.state[head * HEAD_DIM * HEAD_DIM..][..HEAD_DIM * HEAD_DIM];
        let operations = 24.0 + 3.0 * f64::from(self.rows);
        let reads: Vec<Range> = (0..HEAD_DIM)
            .map(|c| {
                let cells = || (0..HEAD_DIM).map(move |i| i * HEAD_DIM + c);
                cells().for_each(|at| state[at] *= decay);
                let recalled: f64 = cells().zip(&key).map(|(at, k)| state[at] * k).sum();
                let change = (value[c] - recalled) * beta;
                cells()
                    .zip(&key)
                    .for_each(|(at, k)| state[at] += k * change);
                let (sum, mass) = cells()
                    .zip(&query)
                    .map(|(at, q)| state[at] * q / root)
                    .fold((0.0, 0.0), |(sum, mass), term| {
                        (sum + term, mass + f64::abs(term))
                    });
                let error = operations * ROUNDOFF * mass;
                Range {
                    low: to_bf16(sum - error),
                    high: to_bf16(sum + error),
                }
            })
            .collect();

        // The norm's scale depends on every read of the head, so it gets a range too.
        let smallest = |read: &Range| {
            if read.low <= 0.0 && read.high >= 0.0 {
                return 0.0;
            }

            read.low.abs().min(read.high.abs()).powi(2)
        };
        let largest = |read: &Range| read.low.abs().max(read.high.abs()).powi(2);
        let scale = |squares: f64| 1.0 / (squares / HEAD_DIM as f64 + 1e-6).sqrt();
        let error = 24.0 * ROUNDOFF;
        let scales = Range {
            low: scale(reads.iter().map(largest).sum()) * (1.0 - error),
            high: scale(reads.iter().map(smallest).sum()) * (1.0 + error),
        };
        reads
            .into_iter()
            .enumerate()
            .map(|(c, read)| {
                read.times((scales, 2.0 * ROUNDOFF))
                    .times((Range::exactly(f64::from(self.norm[c])), 0.0))
                    .times((Range::exactly(z[c]), 8.0 * ROUNDOFF))
            })
            .collect()
    }
}

/// Each stage alone on identical inputs: both products against exact sums, and the convolution, the
/// recurrence and the gated norm against the reference started from the card's own projections.
///
/// The gated values are also checked one by one against [`Replay`], which knows how far FP32 can move each
/// BF16 rounding.
#[test]
#[ignore = "needs both GPUs and the checkpoint; the first run takes minutes and 10 GB of RAM"]
fn stages_match_on_identical_inputs() {
    let shape = Shape::from_dir(&checkpoint()).unwrap();
    let weights = Nvfp4Weights::open((&checkpoint(), &shape)).unwrap();
    for (layer, inputs) in LAYERS.into_iter().zip(captured_inputs()) {
        let tensor = |name: &str| {
            let name = format!("{PREFIX}.layers.{layer}.linear_attn.{name}.weight");
            weights.tensor(&name).unwrap()
        };
        let parts = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"].map(tensor);
        let stacked = Tensor {
            shape: vec![PROJECTED, HIDDEN],
            data: parts.iter().flat_map(|part| part.data.clone()).collect(),
        };
        let out = tensor("out_proj");
        let rule = reference_rule(layer);
        for ordinal in 0..2 {
            let runner = Runner::new((ordinal, layer, 8));
            let mut state = rule.new_state();
            let mut replay = Replay::new((&weights, layer));
            let (mut gated, mut outside, mut open) = (Difference::default(), 0, 0);
            let (mut flipped_in, mut flipped_out, mut count_in, mut count_out) = (0, 0, 0, 0);
            for rows in inputs.as_chunks::<8>().0 {
                let output = runner.window(rows);
                let output: Vec<Vec<u16>> = output
                    .as_chunks::<HIDDEN>()
                    .0
                    .iter()
                    .map(|row| row.to_vec())
                    .collect();
                let projected = read_rows((&runner.window.projected, 8, PROJECTED));
                let actual = read_rows((&runner.scratch.gated, 8, GATED));
                runner.commit(8);
                let (flips, count) = check_product((&stacked, rows, &projected));
                (flipped_in, count_in) = (flipped_in + flips, count_in + count);
                let (flips, count) = check_product((&out, &actual, &output));
                (flipped_out, count_out) = (flipped_out + flips, count_out + count);
                for (row, actual) in projected.iter().zip(&actual) {
                    let expected = rule.forward((&mut state, &widen(row)));
                    gated.add((actual, &to_bits(&expected[..GATED])));
                    for (value, range) in actual.iter().zip(replay.step(row)) {
                        let value = f64::from(bf16_bits_to_f32(*value));
                        open += usize::from(range.low < range.high);
                        outside += usize::from(!(range.low..=range.high).contains(&value));
                    }
                }
            }

            let recurrent: Vec<f32> = runner.bits().0.into_iter().map(f32::from_bits).collect();
            let (relative, worst) = state_difference((&recurrent, &state.recurrent));
            println!(
                "{} layer {layer}: in_proj {flipped_in} of {count_in} and out_proj {flipped_out} of \
                 {count_out} on the other side of a midpoint; gated {gated}; against the f64 \
                 replay {outside} outside the range FP32 error allows, {open} ranges wider than one value; \
                 S relative {relative:.2e}, worst {worst:.2e}",
                runner.name,
            );
            assert_eq!(outside, 0, "gated values the replay cannot explain");
            // A check on the check: at least 95% of the ranges must hold a single value.
            assert!(open * 20 < gated.count, "{open} ranges are too wide");
            assert!(gated.differ * 1_000 < gated.count, "gated: {gated}");
            assert!(relative < 2e-6, "S: {relative:e}");
        }
    }
}

#[test]
#[ignore = "needs both GPUs"]
fn compiled_kernels_take_the_rust_parameter_sizes() {
    for ordinal in 0..2 {
        let context = Context::new(&Device::get(ordinal).unwrap()).unwrap();
        for (function, size) in GdnKernels::load(&context).unwrap().param_sizes() {
            assert_eq!(function.param_bytes(), size, "{}", function.name());
        }
    }
}

#[test]
fn constants_match_the_model_geometry() {
    assert_eq!(HIDDEN, geometry::HIDDEN);
    assert_eq!(HEADS, geometry::GDN_VALUE_HEADS);
    assert_eq!(HEAD_DIM, geometry::GDN_HEAD_DIM);
    assert_eq!(HISTORY_ROWS, geometry::CONV_KERNEL - 1);
    assert_eq!(
        CHANNELS,
        (2 * geometry::GDN_KEY_HEADS + geometry::GDN_VALUE_HEADS) * geometry::GDN_HEAD_DIM
    );
}

/// The decays the kernel stores against `exp(g)` computed in `f64` from the card's own projections and
/// rounded once. They multiply `S` at every step, so an error of one ulp that repeats for a head whose
/// decay is near 1 grows with the length of the sequence.
#[test]
#[ignore = "needs both GPUs and the checkpoint; the first run takes minutes and 10 GB of RAM"]
fn decays_are_correctly_rounded_where_memory_is_long() {
    let shape = Shape::from_dir(&checkpoint()).unwrap();
    let weights = Nvfp4Weights::open((&checkpoint(), &shape)).unwrap();
    for (layer, inputs) in LAYERS.into_iter().zip(captured_inputs()) {
        let tensor = |name: &str| {
            let name = format!("{PREFIX}.layers.{layer}.linear_attn.{name}");
            weights.tensor(&name).unwrap().data
        };
        let (a_log, dt_bias) = (tensor("A_log"), tensor("dt_bias"));
        for ordinal in 0..2 {
            let runner = Runner::new((ordinal, layer, 8));
            let (mut wrong, mut wrong_long, mut count_long, mut bias) = (0, 0, 0, 0.0);
            for rows in inputs.as_chunks::<8>().0 {
                let _ = runner.window(rows);
                let projected = read_rows((&runner.window.projected, 8, PROJECTED));
                let decays: Vec<f32> = read_all(&runner.window.decays);
                for (row, actual) in projected.iter().zip(decays.as_chunks::<HEADS>().0) {
                    for head in 0..HEADS {
                        let raw = bf16_bits_to_f32(row[CHANNELS + GATED + HEADS + head]);
                        let shifted = f64::from(raw) + f64::from(dt_bias[head]);
                        let exact = (-f64::from(a_log[head]).exp() * shifted.exp().ln_1p()).exp();
                        let differs = actual[head].to_bits() != (exact as f32).to_bits();
                        wrong += usize::from(differs);
                        if exact > 0.9 {
                            count_long += 1;
                            wrong_long += usize::from(differs);
                            bias += f64::from(actual[head]) - exact;
                        }
                    }
                }
            }

            let mean = bias / f64::from(u32::try_from(count_long).unwrap().max(1));
            println!(
                "{} layer {layer}: {wrong} of {} decays are not the rounding of the exact value; above \
                 0.9, {wrong_long} of {count_long}, mean error {mean:.2e}",
                runner.name,
                CAPTURED * HEADS
            );
            assert!(wrong_long * 20 < count_long, "{wrong_long} of {count_long}");
        }
    }
}

/// A window far longer than decoding uses gives the bits of windows of 8, and so does its commit.
#[test]
#[ignore = "needs both GPUs and the checkpoint"]
fn a_window_of_1024_rows_equals_windows_of_8() {
    const ROWS: usize = 1_024;
    let inputs = first_layer_inputs(ROWS);
    for ordinal in 0..2 {
        let long = Runner::new((ordinal, 0, ROWS));
        let short = Runner::new((ordinal, 0, 8));
        let actual = long.window(&inputs);
        long.commit(ROWS);
        let expected: Vec<u16> = inputs
            .as_chunks::<8>()
            .0
            .iter()
            .flat_map(|rows| {
                let output = short.window(rows);
                short.commit(8);
                output
            })
            .collect();
        assert!(actual == expected, "{}: y differs", long.name);
        assert!(long.bits() == short.bits(), "{}: state differs", long.name);
    }
}

/// Runs the whole model once for the other tests, without a GPU, and checks what it captured.
#[test]
#[ignore = "needs the checkpoint; the first run takes minutes and 10 GB of RAM"]
fn captured_inputs_are_finite_and_not_flat() {
    for (layer, inputs) in LAYERS.into_iter().zip(captured_inputs()) {
        let squares: f64 = inputs
            .iter()
            .flatten()
            .map(|bits| f64::from(bf16_bits_to_f32(*bits)).powi(2))
            .sum();
        let rms = (squares / (CAPTURED * HIDDEN) as f64).sqrt();
        println!("layer {layer}: input rms {rms:.3}");
        assert!(rms.is_finite() && rms > 1e-3);
        assert!(inputs.windows(2).all(|pair| pair[0] != pair[1]));
    }
}

/// Windows of every size from 1 to 8 and one of 12, each committed whole, against the reference.
#[test]
#[ignore = "needs both GPUs and the checkpoint; the first run takes minutes and 10 GB of RAM"]
fn windows_match_the_reference() {
    for (layer, inputs) in LAYERS.into_iter().zip(captured_inputs()) {
        let block = reference(layer);
        let mut expected_state = block.new_state();
        let expected: Vec<Vec<u16>> = inputs
            .iter()
            .map(|input| {
                let input: Vec<f32> = input.iter().map(|bits| bf16_bits_to_f32(*bits)).collect();
                to_bits(&block.forward((&mut expected_state, &input)))
            })
            .collect();
        for ordinal in 0..2 {
            let runner = Runner::new((ordinal, layer, 12));
            let mut difference = Difference::default();
            let mut start = 0;
            for size in [1, 2, 3, 4, 5, 6, 7, 8, 12] {
                let end = start + size;
                let actual = runner.window(&inputs[start..end]);
                actual
                    .as_chunks::<HIDDEN>()
                    .0
                    .iter()
                    .zip(&expected[start..end])
                    .for_each(|(actual, expected)| difference.add((actual, expected)));
                runner.commit(size);
                start = end;
            }

            assert_eq!(start, CAPTURED);
            let (state, history) = runner.bits();
            let state: Vec<f32> = state.into_iter().map(f32::from_bits).collect();
            let (relative, worst) = state_difference((&state, &expected_state.recurrent));
            let expected_history: Vec<u16> = expected_state
                .history
                .iter()
                .flat_map(|row| to_bits(row))
                .collect();
            let mut past = Difference::default();
            past.add((&history, &expected_history));
            println!(
                "{} layer {layer}: y {difference}; S relative {relative:.2e}, worst {worst:.2e}; history \
                 {} of {} differ",
                runner.name, past.differ, past.count,
            );
            assert!(difference.relative() < 2e-3, "y: {difference}");
            assert!(relative < 2e-4, "S: {relative:e}");
            assert_eq!(past.beyond_one, 0, "history");
        }
    }
}

/// `commit(n)` after a window gives the bits that `n` single steps give, for every size and `n`, with
/// different rejected rows each time, and a window leaves the committed state alone.
#[test]
#[ignore = "needs both GPUs and the checkpoint; the first run takes minutes and 10 GB of RAM"]
fn commits_equal_single_steps_bit_for_bit() {
    let captured = captured_inputs();
    for (layer, inputs) in LAYERS.into_iter().zip(&captured) {
        for ordinal in 0..2 {
            let windowed = Runner::new((ordinal, layer, 20));
            let single = Runner::new((ordinal, layer, 1));
            let mut next = 0;
            let mut windows = 0;
            for size in [1, 2, 3, 4, 5, 6, 7, 8, 20] {
                for kept in 0..=size {
                    // Accepted rows continue the sequence, and the rest are other rows of the text.
                    let rows: Vec<Vec<u16>> = (0..size)
                        .map(|row| {
                            if row < kept {
                                inputs[(next + row) % CAPTURED].clone()
                            } else {
                                inputs[(next + 7 * row + 11) % CAPTURED].clone()
                            }
                        })
                        .collect();
                    let before = windowed.bits();
                    let actual = windowed.window(&rows);
                    assert!(
                        before == windowed.bits(),
                        "a window changed committed state"
                    );
                    windowed.commit(kept);
                    for row in 0..kept {
                        let expected = single.window(&rows[row..=row]);
                        single.commit(1);
                        assert!(
                            actual[row * HIDDEN..(row + 1) * HIDDEN] == expected[..],
                            "{} layer {layer} window of {size}: row {row} differs",
                            windowed.name
                        );
                    }

                    assert!(
                        windowed.bits() == single.bits(),
                        "{} layer {layer}: commit({kept}) of {size} differs from single steps",
                        windowed.name
                    );
                    next += kept;
                    windows += 1;
                }
            }

            println!(
                "{} layer {layer}: {windows} windows, {next} rows committed, all bits equal",
                windowed.name
            );
        }
    }
}

/// Rows of the long run.
const LONG: usize = 2_560;
/// Where the long run reports.
const MARKS: [usize; 8] = [8, 64, 256, 512, 1_024, 1_536, 2_048, LONG];

/// A card's long run over the same rows in windows of 8 and of 1.
struct LongRun {
    /// The projections of every row.
    projected: Vec<Vec<u16>>,
    /// `y` of every row.
    outputs: Vec<Vec<u16>>,
    /// `S` at every mark.
    states: Vec<Vec<f32>>,
}

/// Runs the long sequence, checking that windows of 8 give the bits of windows of 1.
fn long_run((ordinal, format, inputs): (u32, WeightFormat, &[Vec<u16>])) -> LongRun {
    let wide = Runner::with_format((ordinal, 0, 8, format));
    let narrow = Runner::with_format((ordinal, 0, 1, format));
    let mut run = LongRun {
        projected: Vec::new(),
        outputs: Vec::new(),
        states: Vec::new(),
    };
    for rows in inputs.as_chunks::<8>().0 {
        let actual = wide.window(rows);
        run.projected
            .extend(read_rows((&wide.window.projected, 8, PROJECTED)));
        wide.commit(8);
        for (input, expected) in rows.iter().zip(actual.as_chunks::<HIDDEN>().0.iter()) {
            let one = narrow.window(std::slice::from_ref(input));
            narrow.commit(1);
            assert!(one[..] == *expected, "windows of 8 and 1 differ");
        }

        run.outputs.extend(
            actual
                .as_chunks::<HIDDEN>()
                .0
                .iter()
                .map(|row| row.to_vec()),
        );
        if MARKS.contains(&run.outputs.len()) {
            assert!(wide.bits() == narrow.bits(), "states of 8 and 1 differ");
            run.states.push(read_all(&wide.state.recurrent));
        }
    }

    run
}

/// Reports how far a run is from the reference at every mark, and returns the worst of `S` and of `y`.
fn report_growth(
    (label, run, outputs, states): (&str, &LongRun, &[Vec<u16>], &[Vec<f32>]),
) -> (f64, f64) {
    let mut start = 0;
    let mut largest = (0.0f64, 0.0f64);
    for (index, mark) in MARKS.into_iter().enumerate() {
        let mut difference = Difference::default();
        run.outputs[start..mark]
            .iter()
            .zip(&outputs[start..mark])
            .for_each(|(actual, expected)| difference.add((actual, expected)));
        let (relative, worst) = state_difference((&run.states[index], &states[index]));
        println!(
            "{label} rows {start} to {mark}: y {difference}; S relative {relative:.2e}, worst {worst:.2e}"
        );
        largest = (
            largest.0.max(relative),
            largest.1.max(difference.relative()),
        );
        start = mark;
    }

    largest
}

/// A long sequence of real layer 0 inputs, in both formats: how far `S` and `y` drift from the reference,
/// and how far `S` drifts when the reference starts from the card's own projections, which leaves only
/// the recurrence. Windows of 8 and of 1 must give equal bits.
#[test]
#[ignore = "needs both GPUs and the checkpoint; takes about 10 minutes"]
fn long_sequences_stay_close_to_the_reference() {
    let inputs = first_layer_inputs(LONG);
    let block = reference(0);
    let mut state = block.new_state();
    let mut outputs = Vec::new();
    let mut states = Vec::new();
    for input in &inputs {
        outputs.push(to_bits(&block.forward((&mut state, &widen(input)))));
        if MARKS.contains(&outputs.len()) {
            states.push(state.recurrent.clone());
        }
    }

    let first = long_run((0, WeightFormat::Bf16, &inputs));
    let second = long_run((1, WeightFormat::Bf16, &inputs));
    println!(
        "both cards give the same bits: {}",
        first.outputs == second.outputs && first.states == second.states
    );
    for (label, run) in [("5070 bf16", &first), ("5060 Ti bf16", &second)] {
        let (state, output) = report_growth((label, run, &outputs, &states));
        assert!(
            state < 1e-3 && output < 2e-3,
            "{label}: {state:e} {output:e}"
        );
    }

    let int8 = long_run((0, WeightFormat::Int8Rows, &inputs));
    let _ = report_growth(("5070 int8", &int8, &outputs, &states));

    let rule = reference_rule(0);
    let mut state = rule.new_state();
    let mut marks = MARKS.iter().zip(&first.states).peekable();
    for (row, projected) in first.projected.iter().enumerate() {
        let _ = rule.forward((&mut state, &widen(projected)));
        if let Some((mark, actual)) = marks.next_if(|(mark, _)| **mark == row + 1) {
            let (relative, worst) = state_difference((actual, &state.recurrent));
            println!(
                "recurrence alone after {mark} rows: S relative {relative:.2e}, worst {worst:.2e}"
            );
            assert!(
                relative < 1e-5,
                "S drifts on identical inputs: {relative:e}"
            );
        }
    }
}

/// What int8 projections cost a layer, and how much of it comes from `a` and `b`, which set the decay and
/// the write strength of `S`. The reference runs from int8 projections, with and without the BF16 `a` and
/// `b`, against a run from the BF16 projections.
#[test]
#[ignore = "needs both GPUs and the checkpoint; the first run takes minutes and 10 GB of RAM"]
fn int8_projections_report_their_effect() {
    for (layer, inputs) in LAYERS.into_iter().zip(captured_inputs()) {
        let projected = |format| {
            let runner = Runner::with_format((0, layer, 8, format));
            inputs
                .as_chunks::<8>()
                .0
                .iter()
                .flat_map(|rows| {
                    let _ = runner.window(rows);
                    runner.commit(8);
                    read_rows((&runner.window.projected, 8, PROJECTED))
                })
                .collect::<Vec<Vec<u16>>>()
        };
        let exact = projected(WeightFormat::Bf16);
        let int8 = projected(WeightFormat::Int8Rows);
        let mixed: Vec<Vec<u16>> = int8
            .iter()
            .zip(&exact)
            .map(|(int8, exact)| [&int8[..CHANNELS + GATED], &exact[CHANNELS + GATED..]].concat())
            .collect();
        let rule = reference_rule(layer);
        let run = |rows: &[Vec<u16>]| {
            let mut state = rule.new_state();
            let gated: Vec<Vec<u16>> = rows
                .iter()
                .map(|row| to_bits(&rule.forward((&mut state, &widen(row)))[..GATED]))
                .collect();
            (gated, state.recurrent)
        };
        let (expected, expected_state) = run(&exact);
        for (label, rows) in [("all int8", &int8), ("int8 with bf16 a and b", &mixed)] {
            let (gated, state) = run(rows);
            let mut difference = Difference::default();
            gated
                .iter()
                .zip(&expected)
                .for_each(|(actual, expected)| difference.add((actual, expected)));
            let (relative, _) = state_difference((&state, &expected_state));
            println!(
                "layer {layer} {label}: gated relative {:.2e}, S relative {relative:.2e}",
                difference.relative()
            );
            assert!(difference.relative() < 0.5, "int8 is broken: {difference}");
        }
    }
}
