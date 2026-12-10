//! Parity of the n-gram embedding with `gravel_model::reference`, on real weights and both cards.
//!
//! The streams are the real ones: the test runs the embedding and layer 0 of the reference on real text.
//! The rows come from the pack, through the same mailbox the engine uses.
//!
//! # What is compared
//!
//! All of this in both weight formats, except that the end-to-end comparison of int8 is a figure to
//! report: int8 projections are another model.
//!
//! - The two projections against exact sums over the weights of the format, within the FP32 accumulation bound of `parity.rs`.
//! - Everything after them, bit for bit, against the reference's arithmetic on the projections the card
//!   computed.
//! - The block's output and the normalized values it keeps, end to end against the reference. Here an
//!   FP32 projection can fall on the other side of a BF16 midpoint, so a few values differ.
//! - A window of any length against the same tokens one at a time, bit for bit, and the state after
//!   every `commit(n)` likewise. Here nothing may differ.
//!
//! A projection whose terms cancel is small next to their sum, and its FP32 error can then be several
//! BF16 steps of the result. That is where the end-to-end differences of 2 steps and more come from:
//! the second comparison shows nothing after the projections adds any.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(clippy::print_stdout, reason = "tests report their measured errors")]

use gravel_kernels::dense::{DenseKernels, Uploader, WeightFormat};
use gravel_kernels::fixture::{bf16_bits_to_f32, f32_to_bf16_bits};
use gravel_kernels::ple::{
    HISTORY_ROWS, PROJECTED, PleCommit, PleForward, PleKernels, PleState, PleTensors, PleUpload,
    PleWeights, PleWindow, RowMailbox,
};
use gravel_model::nvfp4::decode_e4m3;
use gravel_model::pack::{Pack, SectionKind};
use gravel_model::reference::{
    GatedResidual, Gdn, Moe, NgramHash, Nvfp4Weights, Ple, Precision, RmsNorm, Shape, Weights,
};
use gravel_sys::cuda::{Context, Device, DeviceBuffer, Stream};
use gravel_tokenizer::{Tokenizer, TokenizerAssets};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Values of one token's streams.
const WIDTH: usize = 8192;
/// Bytes of one token's rows.
const ROW_BYTES: usize = 2048;
/// The end-of-sequence token.
const EOS: u32 = 248_044;
/// Every card with every format.
const RIGS: [(u32, WeightFormat); 4] = [
    (0, WeightFormat::Bf16),
    (0, WeightFormat::Int8Rows),
    (1, WeightFormat::Bf16),
    (1, WeightFormat::Int8Rows),
];
/// The text of the test: prose, then code after an end of sequence.
const TEXTS: [&str; 2] = [
    "The old miller walked up from the lower fields, and the water was already across the road.",
    "pub fn word_counts(text: &str) -> HashMap<String, usize> {\n    let mut counts = HashMap::new();",
];

/// The models directory.
fn models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// Real tokens, with an EOS between the texts.
fn tokens(dir: &Path) -> Vec<u32> {
    let model = std::fs::read(dir.join("tiktoken.model")).unwrap();
    let config = std::fs::read(dir.join("tokenizer_config.json")).unwrap();
    let tokenizer = Tokenizer::load(TokenizerAssets {
        tiktoken_model: &model,
        tokenizer_config: &config,
    })
    .unwrap();
    let mut tokens = tokenizer.encode_text(TEXTS[0]);
    tokens.push(EOS);
    tokens.extend(tokenizer.encode_text(TEXTS[1]));
    tokens
}

/// What the reference makes of one token.
struct Expected {
    /// The streams before the block.
    streams: Vec<u16>,
    /// What it adds to them.
    addition: Vec<u16>,
    /// The streams after it.
    output: Vec<u16>,
    /// The normalized gated values the block keeps.
    normed: Vec<u16>,
    /// The FP8 rows the token needs.
    rows: Vec<u8>,
}

/// Converts exact BF16 values to their bits.
fn to_bits(values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .map(|value| f32_to_bf16_bits(*value))
        .collect()
}

/// The tests' inputs and the reference's outputs, and the weights to upload.
struct Fixture {
    /// One entry per token.
    tokens: Vec<Expected>,
    /// `key_proj`, `value_proj`, `norm_key`, `norm_query`, `norm_conv` and `conv1d`.
    tensors: [Vec<u16>; 6],
    /// The table's scale.
    scale: f32,
}

/// The reference's embedding, layer 0 and n-gram block.
fn reference_run(dir: &Path, (pack, tokens): (&Pack, &[u32])) -> Vec<Expected> {
    let shape = Shape::from_dir(dir).unwrap();
    let weights = Nvfp4Weights::open((dir, &shape)).unwrap();
    let source: &dyn Weights = &weights;
    let layer = "model.language_model.layers.0";
    let attention_mix = GatedResidual::load((
        source,
        &format!("{layer}.attn_hyper_connection"),
        &shape,
        true,
    ))
    .unwrap();
    let gdn = Gdn::load((source, &format!("{layer}.linear_attn"), &shape)).unwrap();
    let moe_mix = GatedResidual::load((
        source,
        &format!("{layer}.mlp_hyper_connection"),
        &shape,
        true,
    ))
    .unwrap();
    let moe = Moe::load((source, &format!("{layer}.mlp"), 0, &shape)).unwrap();
    let ple = Ple::load((source, "model.language_model.layers.1.ple", &shape)).unwrap();
    let hash = NgramHash::new(&shape);
    let mut gdn_state = gdn.new_state();
    let mut ple_state = ple.new_state();
    tokens
        .iter()
        .map(|token| {
            let mut embedded = vec![0.0; shape.hidden];
            let index = usize::try_from(*token).unwrap();
            let name = "model.language_model.embed_tokens.weight";
            source.row((name, index, &mut embedded)).unwrap();
            let streams = embedded.repeat(shape.streams);
            let mixed = attention_mix.forward(&streams);
            let output = gdn.forward((&mut gdn_state, &mixed.mixed));
            let streams = attention_mix.inject((&streams, &output, &mixed.injection));
            let mixed = moe_mix.forward(&streams);
            let routing = moe.route(&mixed.mixed);
            let output = moe.forward((source, &routing, &mixed.mixed)).unwrap();
            let streams = moe_mix.inject((&streams, &output, &mixed.injection));

            let mut rows = vec![0u8; ROW_BYTES];
            for (out, row) in rows
                .as_chunks_mut::<128>()
                .0
                .iter_mut()
                .zip(hash.rows((&ple_state.context, *token)))
            {
                let offset = pack.ngram().row_offset(row as u64).unwrap();
                pack.read((offset, out)).unwrap();
            }

            let addition = ple
                .forward((source, &mut ple_state, &streams, *token))
                .unwrap();
            Expected {
                output: to_bits(&ple.sum((&streams, &addition))),
                addition: to_bits(&addition),
                streams: to_bits(&streams),
                normed: to_bits(ple_state.history.back().unwrap()),
                rows,
            }
        })
        .collect()
}

/// Reads one of the block's BF16 tensors from the pack.
fn tensor((pack, name): (&Pack, &str)) -> Vec<u16> {
    let name = format!("model.language_model.layers.1.ple.{name}.weight");
    let location = pack.tensor((SectionKind::Dense, &name)).unwrap();
    let mut bytes = vec![0u8; usize::try_from(location.range.length).unwrap()];
    pack.read((location.range.offset, &mut bytes)).unwrap();
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect()
}

impl Fixture {
    /// Loads the weights and runs the reference.
    fn load() -> Self {
        let dir = models().join("Qwen4-35B-A3B-NVFP4");
        let pack = Pack::open(&models().join("qwen4-35b-a3b.gravel")).unwrap();
        let names = [
            "key_proj",
            "value_proj",
            "norm_key",
            "norm_query",
            "norm_conv",
            "conv1d",
        ];
        Self {
            tokens: reference_run(&dir, (&pack, &tokens(&dir))),
            tensors: names.map(|name| tensor((&pack, name))),
            scale: pack.ngram().scale,
        }
    }
}

/// One card with the block loaded.
struct Rig {
    /// How the projections are stored.
    format: WeightFormat,
    /// The card's name.
    name: String,
    /// The context.
    context: Context,
    /// The stream.
    stream: Stream,
    /// The kernels.
    kernels: PleKernels,
    /// The weights.
    weights: PleWeights,
    /// The mailbox.
    mailbox: RowMailbox,
    /// The window's buffers.
    window: PleWindow,
    /// The streams, updated in place.
    streams: DeviceBuffer,
}

/// Reads the first `count` values of a buffer.
fn read((buffer, count): (&DeviceBuffer, usize)) -> Vec<u16> {
    let mut out = vec![0u16; count];
    buffer.read((0, out.as_mut_slice())).unwrap();
    out
}

impl Rig {
    /// Loads a card for windows of at most `capacity` tokens.
    fn open(
        ((ordinal, format), fixture, capacity): ((u32, WeightFormat), &Fixture, usize),
    ) -> Self {
        let device = Device::get(ordinal).unwrap();
        let context = Context::new(&device).unwrap();
        let stream = context.stream().unwrap();
        let dense = DenseKernels::load(&context).unwrap();
        // The staging buffer is small, so that the upload takes many parts.
        let uploader = Uploader::new((&context, &dense, 3 << 20)).unwrap();
        let bytes = fixture.tensors.each_ref().map(|tensor| {
            let bytes = tensor.iter().flat_map(|bits| bits.to_le_bytes());
            bytes.collect::<Vec<u8>>()
        });
        let [key_proj, value_proj, norm_key, norm_query, norm_conv, conv] = &bytes;
        let to = PleUpload {
            context: &context,
            stream: &stream,
            uploader: &uploader,
            format,
        };
        let tensors = PleTensors {
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv,
            scale: fixture.scale,
        };
        Self {
            format,
            name: format!("{} {format:?}", device.name().unwrap()),
            kernels: PleKernels::load(&context).unwrap(),
            weights: PleWeights::upload((to, &tensors)).unwrap(),
            mailbox: RowMailbox::new((&context, capacity)).unwrap(),
            window: PleWindow::new((&context, capacity)).unwrap(),
            streams: context.alloc(capacity * WIDTH * 2).unwrap(),
            stream,
            context,
        }
    }

    /// Runs a window of these tokens, launching before the rows are delivered, as the engine does.
    /// Returns the outputs and the normalized values.
    fn forward(&self, (state, window): (&PleState, &[&Expected])) -> (Vec<u16>, Vec<u16>) {
        let streams: Vec<u16> = window
            .iter()
            .flat_map(|token| token.streams.clone())
            .collect();
        self.streams.write((0, streams.as_slice())).unwrap();
        self.mailbox.begin();
        let run = PleForward {
            weights: &self.weights,
            state,
            window: &self.window,
            mailbox: &self.mailbox,
            limit: Duration::from_secs(5),
            streams: self.streams.ptr(),
            output: self.streams.ptr(),
            tokens: window.len(),
        };
        self.kernels.forward((&self.stream, &run)).unwrap();
        for (place, token) in window.iter().enumerate() {
            self.mailbox
                .write((place * ROW_BYTES, &token.rows))
                .unwrap();
        }

        self.mailbox.publish();
        self.stream.sync().unwrap();
        assert!(!self.mailbox.faulted());
        let count = window.len() * WIDTH;
        (
            read((&self.streams, count)),
            read((self.window.normed(), count)),
        )
    }

    /// Commits rows of the last window and returns the history.
    fn commit(&self, (state, rows): (&PleState, usize)) -> Vec<u16> {
        let commit = PleCommit {
            state,
            window: &self.window,
            rows,
        };
        self.kernels.commit((&self.stream, &commit)).unwrap();
        self.stream.sync().unwrap();
        read((state.history(), HISTORY_ROWS * WIDTH))
    }
}

/// The distance of two BF16 values in representable steps.
fn steps((left, right): (u16, u16)) -> u32 {
    let order = |bits: u16| {
        let magnitude = i32::from(bits & 0x7fff);
        if bits & 0x8000 == 0 {
            magnitude
        } else {
            -magnitude
        }
    };
    order(left).abs_diff(order(right))
}

/// How far a set of values is from what was expected.
#[derive(Default)]
struct Difference {
    /// Values 0, 1, 2 and more steps away.
    counts: [usize; 4],
    /// The largest difference relative to the largest expected magnitude of its token.
    relative: f32,
}

impl Difference {
    /// Compares one token's values.
    fn add(&mut self, (actual, expected): (&[u16], &[u16])) {
        let largest = expected
            .iter()
            .map(|bits| bf16_bits_to_f32(*bits).abs())
            .fold(0.0, f32::max);
        for (a, e) in actual.iter().zip(expected) {
            let away = usize::try_from(steps((*a, *e))).unwrap();
            self.counts[away.min(3)] += 1;
            let error = (bf16_bits_to_f32(*a) - bf16_bits_to_f32(*e)).abs() / largest;
            self.relative = self.relative.max(error);
        }
    }
}

/// The norms and the convolution, as the reference computes them.
struct Stages {
    /// `norm_key`.
    norm_key: RmsNorm,
    /// `norm_query`.
    norm_query: RmsNorm,
    /// `norm_conv`.
    norm_conv: RmsNorm,
    /// `conv1d`, `[8192, 4]`.
    conv: Vec<f32>,
    /// The table's scale.
    scale: f32,
}

/// Widens BF16 bits.
fn to_floats(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|bits| bf16_bits_to_f32(*bits)).collect()
}

/// Narrows a sum, as the reference does.
#[expect(
    clippy::cast_possible_truncation,
    reason = "narrowing is the function's purpose"
)]
fn narrow(value: f64) -> f32 {
    value as f32
}

impl Stages {
    /// Takes the weights.
    fn new(fixture: &Fixture) -> Self {
        let [_, _, norm_key, norm_query, norm_conv, conv] = &fixture.tensors;
        let norm = |weight: &[u16]| RmsNorm {
            weight: to_floats(weight),
            group: 2048,
            epsilon: 1e-6,
            precision: Precision::Bf16,
        };
        Self {
            norm_key: norm(norm_key),
            norm_query: norm(norm_query),
            norm_conv: norm(norm_conv),
            conv: to_floats(conv),
            scale: fixture.scale,
        }
    }

    /// The output and the normalized values of one token, from the card's projections of it and from
    /// the normalized values before it, oldest first.
    fn expected(
        &self,
        (streams, projected, history): (&[u16], &[f32], &[Vec<f32>]),
    ) -> (Vec<u16>, Vec<u16>) {
        let (keys, values) = projected.split_at(WIDTH);
        let precision = Precision::Bf16;
        let scale = self.scale;
        let streams = to_floats(streams);
        let keys = self
            .norm_key
            .apply(&precision.map((keys, |value| value * scale)));
        let values = precision.map((values, |value| value * scale));
        let queries = self.norm_query.apply(&streams);
        let gated: Vec<f32> = keys
            .as_chunks::<2048>()
            .0
            .iter()
            .zip(queries.as_chunks::<2048>().0)
            .flat_map(|(key, query)| {
                let products = precision.multiply((key, query));
                let sum: f64 = products.iter().map(|value| f64::from(*value)).sum();
                let inner = precision.round(precision.round(narrow(sum)) / 2048f32.sqrt());
                let magnitude = precision.round(inner.abs().max(precision.round(1e-6)).sqrt());
                let signed = if inner == 0.0 {
                    0.0
                } else {
                    magnitude.copysign(inner)
                };
                let gate = precision.round(1.0 / (1.0 + (-signed).exp()));
                precision.map((&values, move |value| gate * value))
            })
            .collect();
        let normed = self.norm_conv.apply(&gated);
        let convolved: Vec<f32> = (0..WIDTH)
            .map(|channel| {
                let total: f64 = (0..4)
                    .map(|tap| {
                        let back = (3 - tap) * 3;
                        let input = match back {
                            0 => normed[channel],
                            _ => history
                                .len()
                                .checked_sub(back)
                                .map_or(0.0, |row| history[row][channel]),
                        };
                        f64::from(self.conv[channel * 4 + tap]) * f64::from(input)
                    })
                    .sum();
                precision.round(narrow(total))
            })
            .collect();
        let activated = precision.map((&convolved, |value| value / (1.0 + (-value).exp())));
        let addition = precision.plus((&gated, &activated));
        (
            to_bits(&precision.plus((&streams, &addition))),
            to_bits(&normed),
        )
    }
}

/// The matrix a format multiplies by: values, and one factor per row.
struct Multiplied {
    /// The weights, or their int8 codes, `[10240, 2048]`.
    values: Vec<f32>,
    /// 1, or the scale of each row's codes.
    factors: Vec<f32>,
}

impl Multiplied {
    /// Stacks the key and value projections and rounds them as the format says.
    fn new((fixture, format): (&Fixture, WeightFormat)) -> Self {
        let mut values = to_floats(&fixture.tensors[0]);
        values.extend(to_floats(&fixture.tensors[1]));
        let mut factors = vec![1.0; PROJECTED];
        if format == WeightFormat::Int8Rows {
            let (rows, _) = values.as_chunks_mut::<2048>();
            for (row, factor) in rows.iter_mut().zip(&mut factors) {
                *factor = row.iter().fold(0f32, |most, value| most.max(value.abs())) / 127.0;
                for value in row {
                    *value = (*value / *factor).round_ties_even().clamp(-127.0, 127.0);
                }
            }
        }

        Self { values, factors }
    }

    /// The exact projections of one token's FP8 rows, and the summed magnitudes of their terms.
    fn exact(&self, rows: &[u8]) -> Vec<(f64, f64)> {
        let input: Vec<f64> = rows
            .iter()
            .map(|byte| f64::from(decode_e4m3(*byte)))
            .collect();
        let (matrix, _) = self.values.as_chunks::<2048>();
        matrix
            .iter()
            .zip(&self.factors)
            .map(|(row, factor)| {
                let (sum, mass) = row
                    .iter()
                    .zip(&input)
                    .fold((0.0, 0.0), |(sum, mass), (w, x)| {
                        let product = f64::from(*w) * x;
                        (sum + product, mass + product.abs())
                    });
                (sum * f64::from(*factor), mass * f64::from(*factor))
            })
            .collect()
    }
}

/// The worst error of the projections, as a fraction of the bound for FP32 accumulation over 128 steps.
fn projection_error((exact, actual): (&[(f64, f64)], &[f32])) -> f64 {
    assert_eq!(exact.len(), actual.len());
    actual
        .iter()
        .zip(exact)
        .map(|(value, (sum, mass))| {
            let bound = (128.0 + 18.0) * mass / 16_777_216.0;
            (f64::from(*value) - sum).abs() / bound
        })
        .fold(0.0, f64::max)
}

/// Relative errors, as the root of the summed squares of the differences over that of the values.
#[derive(Default)]
struct Relative {
    /// Summed squares of the differences.
    error: f64,
    /// Summed squares of what they are measured against.
    size: f64,
}

impl Relative {
    /// Adds one difference and the value it is measured against.
    fn add(&mut self, (difference, against): (f64, f64)) {
        self.error += difference * difference;
        self.size += against * against;
    }

    /// The error in percent.
    fn percent(&self) -> f64 {
        100.0 * (self.error / self.size).sqrt()
    }
}

#[test]
#[ignore = "needs both GPUs, the checkpoint and the pack"]
fn each_stage_matches_the_reference_arithmetic_on_the_same_inputs() {
    let fixture = Fixture::load();
    let stages = Stages::new(&fixture);
    let small = near_zero_queries(&fixture);
    for rig in RIGS {
        let multiplied = Multiplied::new((&fixture, rig.1));
        let rig = Rig::open((rig, &fixture, 1));
        let state = PleState::new(&rig.context).unwrap();
        let mut history: Vec<Vec<f32>> = Vec::new();
        let mut worst = 0f64;
        let mut different = [0usize; 2];
        for token in fixture.tokens.iter().chain(&small) {
            let (output, normed) = rig.forward((&state, &[token]));
            let mut projected = vec![0f32; PROJECTED];
            let buffer = rig.window.projected();
            buffer.read((0, projected.as_mut_slice())).unwrap();
            worst = worst.max(projection_error((
                &multiplied.exact(&token.rows),
                &projected,
            )));
            let expected = stages.expected((&token.streams, &projected, &history));
            let count = |left: &[u16], right: &[u16]| {
                left.iter().zip(right).filter(|(a, b)| a != b).count()
            };
            different[0] += count(&output, &expected.0);
            different[1] += count(&normed, &expected.1);
            history.push(to_floats(&normed));
            rig.commit((&state, 1));
        }

        println!(
            "{}: projections within {worst:.3} of the FP32 bound; after them, {different:?} of {} outputs \
             and normalized values differ",
            rig.name,
            (fixture.tokens.len() + small.len()) * WIDTH
        );
        assert!(worst <= 1.0);
        assert_eq!(different, [0, 0]);
    }
}

/// Tokens whose queries are so small that the gate's input is below its floor, or exactly zero: real
/// tokens with their streams scaled down. Text does not get there, so the floor needs these.
///
/// The floor itself is too small to see in BF16: it makes the gate's argument 0.001, and the sigmoid of
/// anything below 0.0039 rounds to 0.5, as that of 0 does. So these tokens catch a floor that is much too
/// large, but a floor of 1e-5 or a missing `sign(0)` gives the same bits as the right kernel.
fn near_zero_queries(fixture: &Fixture) -> Vec<Expected> {
    [0.0, 1e-8, -1e-8, 1e-9, -1e-9, 1e-10, -1e-10, 1e-12]
        .iter()
        .zip(&fixture.tokens)
        .map(|(factor, token)| Expected {
            streams: to_bits(
                &to_floats(&token.streams)
                    .iter()
                    .map(|value| value * factor)
                    .collect::<Vec<f32>>(),
            ),
            addition: Vec::new(),
            output: Vec::new(),
            normed: Vec::new(),
            rows: token.rows.clone(),
        })
        .collect()
}

/// One step's output, normalized values and the history after it.
type Step = (Vec<u16>, Vec<u16>, Vec<u16>);

/// Compares single steps in BF16 with the reference.
fn check_end_to_end((rig, fixture, singles): (&Rig, &Fixture, &[Step])) {
    let (mut output, mut normed) = (Difference::default(), Difference::default());
    for (single, expected) in singles.iter().zip(&fixture.tokens) {
        output.add((&single.0, &expected.output));
        normed.add((&single.1, &expected.normed));
    }

    for (what, found) in [("output", &output), ("normalized", &normed)] {
        println!(
            "{}: {what}, {} tokens: steps 0/1/2/3+ {:?}, worst {:.2e} of the token's largest",
            rig.name,
            singles.len(),
            found.counts,
            found.relative
        );
        let moved: usize = found.counts[1..].iter().sum();
        assert!(
            moved * 1000 < singles.len() * WIDTH,
            "{moved} values differ"
        );
        assert!(found.relative < 5e-3);
    }
}

/// Runs the tokens one at a time, committing each.
fn single_steps((rig, fixture): (&Rig, &Fixture)) -> Vec<Step> {
    let state = PleState::new(&rig.context).unwrap();
    fixture
        .tokens
        .iter()
        .map(|token| {
            let (output, normed) = rig.forward((&state, &[token]));
            let history = rig.commit((&state, 1));
            (output, normed, history)
        })
        .collect()
}

#[test]
#[ignore = "needs both GPUs, the checkpoint and the pack"]
fn matches_the_reference_and_windows_match_single_steps() {
    let fixture = Fixture::load();
    let count = fixture.tokens.len();
    for rig in RIGS {
        let rig = Rig::open((rig, &fixture, count));
        let singles = single_steps((&rig, &fixture));
        if rig.format == WeightFormat::Bf16 {
            check_end_to_end((&rig, &fixture, &singles));
        }

        // Windows of every length from 1 to 8, then everything at once, from an empty state.
        for length in (1..=8).chain([count]) {
            let state = PleState::new(&rig.context).unwrap();
            for (start, window) in fixture.tokens.chunks(length).enumerate() {
                let start = start * length;
                let window: Vec<&Expected> = window.iter().collect();
                let (output, normed) = rig.forward((&state, &window));
                for (row, single) in singles[start..start + window.len()].iter().enumerate() {
                    let range = row * WIDTH..(row + 1) * WIDTH;
                    assert!(output[range.clone()] == single.0, "T={length} row {row}");
                    assert!(normed[range] == single.1, "T={length} row {row}");
                }

                let history = rig.commit((&state, window.len()));
                assert!(history == singles[start + window.len() - 1].2, "T={length}");
            }
        }
    }
}

/// What int8 projections cost the block, next to what BF16 arithmetic costs, both against the reference
/// in BF16. The output's error is also given against the size of what the block adds, because the
/// streams it is added to are not affected.
#[test]
#[ignore = "needs both GPUs, the checkpoint and the pack"]
fn int8_projections_report_their_effect() {
    let fixture = Fixture::load();
    let exact = Multiplied::new((&fixture, WeightFormat::Bf16));
    let exact: Vec<Vec<(f64, f64)>> = fixture
        .tokens
        .iter()
        .map(|token| exact.exact(&token.rows))
        .collect();
    for rig in RIGS {
        let rig = Rig::open((rig, &fixture, 1));
        let state = PleState::new(&rig.context).unwrap();
        let mut keys = Relative::default();
        let mut values = Relative::default();
        let mut normed = Relative::default();
        let mut added = Relative::default();
        let mut output = Relative::default();
        for (token, exact) in fixture.tokens.iter().zip(&exact) {
            let (actual, kept) = rig.forward((&state, &[token]));
            let mut projected = vec![0f32; PROJECTED];
            let buffer = rig.window.projected();
            buffer.read((0, projected.as_mut_slice())).unwrap();
            for (index, (value, (sum, _))) in projected.iter().zip(exact).enumerate() {
                let part = if index < WIDTH {
                    &mut keys
                } else {
                    &mut values
                };
                part.add((f64::from(*value) - sum, *sum));
            }

            for channel in 0..WIDTH {
                let wide = |bits: &[u16]| f64::from(bf16_bits_to_f32(bits[channel]));
                let error = wide(&actual) - wide(&token.output);
                added.add((error, wide(&token.addition)));
                output.add((error, wide(&token.output)));
                normed.add((wide(&kept) - wide(&token.normed), wide(&token.normed)));
            }

            rig.commit((&state, 1));
        }

        println!(
            "{}: relative error in percent: keys {:.3}, values {:.3}, normalized {:.3}, \
             output over the addition {:.3}, output over itself {:.3}",
            rig.name,
            keys.percent(),
            values.percent(),
            normed.percent(),
            added.percent(),
            output.percent()
        );
        assert!(added.percent() < 10.0, "int8 is broken");
    }
}

#[test]
#[ignore = "needs both GPUs, the checkpoint and the pack"]
fn the_longest_window_matches_windows_of_eight() {
    let fixture = Fixture::load();
    let long: Vec<&Expected> = fixture.tokens.iter().cycle().take(1024).collect();
    for rig in RIGS {
        let rig = Rig::open((rig, &fixture, 1024));
        let whole = PleState::new(&rig.context).unwrap();
        let (output, _) = rig.forward((&whole, &long));
        let history = rig.commit((&whole, 1024));
        let state = PleState::new(&rig.context).unwrap();
        for (window, expected) in long.chunks(8).zip(output.chunks(8 * WIDTH)) {
            let output = rig.forward((&state, window)).0;
            assert!(output == expected, "a window of 8 differs");
            rig.commit((&state, 8));
        }

        let stepped = read((state.history(), HISTORY_ROWS * WIDTH));
        assert!(history == stepped, "the histories differ");
    }
}

#[test]
#[ignore = "needs both GPUs, the checkpoint and the pack"]
fn commits_any_number_of_rows_and_ignores_the_rejected_ones() {
    let fixture = Fixture::load();
    let count = fixture.tokens.len();
    for rig in RIGS {
        let rig = Rig::open((rig, &fixture, 12));
        let singles = single_steps((&rig, &fixture));
        for length in [1, 2, 3, 5, 8, 12] {
            for accepted in 0..=length {
                let state = PleState::new(&rig.context).unwrap();
                let mut position = 0;
                let mut before = read((state.history(), HISTORY_ROWS * WIDTH));
                // A few windows in a row, each with wrong tokens after the accepted ones.
                for _ in 0..3 {
                    let window: Vec<&Expected> = (0..length)
                        .map(|row| {
                            let step = if row < accepted { row } else { row * 7 + 11 };
                            &fixture.tokens[(position + step) % count]
                        })
                        .collect();
                    if position + accepted > count {
                        break;
                    }

                    let (output, _) = rig.forward((&state, &window));
                    for row in 0..accepted {
                        let range = row * WIDTH..(row + 1) * WIDTH;
                        let single = &singles[position + row].0;
                        assert!(output[range] == *single, "T={length} row {row}");
                    }

                    let untouched = read((state.history(), HISTORY_ROWS * WIDTH));
                    assert!(untouched == before, "a window changed committed state");
                    before = rig.commit((&state, accepted));
                    position += accepted;
                    if position > 0 {
                        assert!(
                            before == singles[position - 1].2,
                            "T={length}, commit({accepted})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "needs both GPUs, the checkpoint and the pack"]
fn gives_up_with_nan_when_rows_fail_or_never_come() {
    let fixture = Fixture::load();
    let expected: Vec<&Expected> = fixture.tokens[..4].iter().collect();
    for rig in RIGS {
        let rig = Rig::open((rig, &fixture, 4));
        let state = PleState::new(&rig.context).unwrap();
        for failed in [true, false] {
            let streams: Vec<u16> = expected.iter().flat_map(|t| t.streams.clone()).collect();
            rig.streams.write((0, streams.as_slice())).unwrap();
            rig.mailbox.begin();
            let run = PleForward {
                weights: &rig.weights,
                state: &state,
                window: &rig.window,
                mailbox: &rig.mailbox,
                limit: Duration::from_millis(100),
                streams: rig.streams.ptr(),
                output: rig.streams.ptr(),
                tokens: 4,
            };
            rig.kernels.forward((&rig.stream, &run)).unwrap();
            if failed {
                rig.mailbox.fail();
            }

            rig.stream.sync().unwrap();
            assert!(rig.mailbox.faulted());
            let output = read((&rig.streams, 4 * WIDTH));
            assert!(output.iter().all(|bits| bf16_bits_to_f32(*bits).is_nan()));
        }

        // The next window is unaffected.
        let (output, _) = rig.forward((&state, &expected));
        assert!(output.iter().all(|bits| !bf16_bits_to_f32(*bits).is_nan()));
    }
}

#[test]
#[ignore = "needs both GPUs"]
fn compiled_kernels_take_the_rust_parameter_sizes() {
    for ordinal in 0..2 {
        let context = Context::new(&Device::get(ordinal).unwrap()).unwrap();
        for (function, bytes) in PleKernels::load(&context).unwrap().param_sizes() {
            assert_eq!(function.param_bytes(), bytes, "{}", function.name());
        }
    }
}
