//! The forward pass of the CPU mode over a chunk of consecutive tokens of the sequence.
//!
//! It follows `gravel_model::reference` operation by operation, with its BF16 roundings, so that the CPU mode is the
//! reference's model run fast rather than a model of its own. What differs: sums are `f32` in 8 lanes instead of `f64`;
//! the dense layers read int8 rows with `--dense int8`; the routed experts run on the CPU tier's kernels, which round
//! their inputs to 24-bit fixed point and add the experts' outputs in `f32` before one rounding, as the cards do; the
//! n-gram projections are scaled after the product, as the cards do; and the cells that QSA attends are taken in the
//! order of their groups. The rows of a chunk run together through every dense layer; GDN's recurrence and attention
//! run token by token, heads and tokens in parallel.

use std::iter::zip;
use std::time::{Duration, Instant};

use gravel_cpu::{DeltaStep, DenseMatrix, ExpertRows, PartialExecutor, PartialJob, Product, Simd};
use gravel_cpu::{TokenInputs, WorkerPool};
use gravel_model::geometry::{
    EXPERTS_PER_LAYER, EXPERTS_PER_TOKEN, GDN_HEAD_DIM, GDN_KEY_HEADS, GDN_VALUE_HEADS, HC_RANK,
    HC_STREAMS, HIDDEN, INDEXER_HEAD_DIM, INDEXER_QUERY_HEADS, NGRAM_ROW_VALUES, PLE_LAYER,
    QSA_HEAD_DIM, QSA_KV_HEADS, QSA_QUERY_HEADS, STREAM_WIDTH, VOCAB,
};
use gravel_model::nvfp4::decode_e4m3;
use gravel_model::reference::{Precision, bf16_round};

use super::routed::RoutedExperts;
use super::state::{GDN_HISTORY, GROUP, PLE_HISTORY, Sequence};
use super::weights::{
    Attention, CpuWeights, GDN_QKV, GDN_VALUES, Gdn, Hyper, INDEX_OUT, Moe, QSA_KV, QSA_OUT, QSA_Q,
    Qsa, SHARED,
};
use crate::decode::DecodeError;
use crate::ngram::{NgramContext, NgramStore, NgramWindow, TOKEN_BYTES};

/// The norms' epsilon.
const EPSILON: f32 = 1e-6;
/// Groups that the indexer selects at most.
const SELECTED_GROUPS: usize = 2048 / GROUP;
/// Cells that one token attends at most: the selected groups and the incomplete one.
const MAX_CELLS: usize = SELECTED_GROUPS * GROUP + GROUP - 1;
/// Frequencies of the rotary embedding.
const FREQUENCIES: usize = 32;
/// Query heads of QSA that share a KV head.
const HEADS_PER_KV: usize = QSA_QUERY_HEADS / QSA_KV_HEADS;
/// Tokens of a chunk from which the query heads of a KV head attend together.
const GROUPED_TOKENS: usize = 4;
/// Value heads of GDN that share a key head.
const HEADS_PER_KEY: usize = GDN_VALUE_HEADS / GDN_KEY_HEADS;

/// Rounds to BF16.
fn round(value: f32) -> f32 {
    bf16_round(value)
}

/// Rounds every value to BF16.
fn round_all(values: &mut [f32]) {
    for value in values {
        *value = round(*value);
    }
}

/// The logistic function.
fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

/// `x * sigmoid(x)`.
fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// `ln(1 + e^x)`.
fn softplus(value: f32) -> f32 {
    if value > 20.0 {
        return value;
    }

    value.exp().ln_1p()
}

/// The BF16 bit pattern of a value that is already BF16.
fn bits(value: f32) -> u16 {
    // The low half of a BF16 value is zero.
    u16::try_from(value.to_bits() >> 16).unwrap_or(0)
}

/// A count as `f32`, exact for counts below 2^24.
#[expect(clippy::cast_precision_loss, reason = "positions and sizes below 2^24")]
fn float(count: usize) -> f32 {
    count as f32
}

/// `1 / sqrt(mean(x²) + ε)`.
fn inverse_rms((simd, values): (Simd, &[f32])) -> f32 {
    let mean = simd.squares(values) / float(values.len());
    1.0 / (mean + EPSILON).sqrt()
}

/// `round((x * rms) * (1 + w))` per group of `w`'s length.
fn rms_norm((simd, values, plus_one): (Simd, &mut [f32], &[f32])) {
    for group in values.chunks_exact_mut(plus_one.len()) {
        let scale = inverse_rms((simd, group));
        for (value, weight) in zip(group, plus_one) {
            *value = round((*value * scale) * weight);
        }
    }
}

/// [`rms_norm`] of each of the four streams, with the weights of each.
fn rms_norm_streams((simd, values, plus_one): (Simd, &mut [f32], &[f32])) {
    for (group, weights) in zip(
        values.as_chunks_mut::<HIDDEN>().0.iter_mut(),
        plus_one.as_chunks::<HIDDEN>().0.iter(),
    ) {
        rms_norm((simd, group, weights));
    }
}

/// The cosines and sines of a position, rounded to BF16.
fn rotation((frequencies, position): (&[f32; FREQUENCIES], usize)) -> [[f32; FREQUENCIES]; 2] {
    let mut out = [[0.0; FREQUENCIES]; 2];
    for (index, frequency) in frequencies.iter().enumerate() {
        let angle = f64::from(float(position) * frequency);
        // Rounded to `f32` first, then to BF16, as the cards do.
        #[expect(clippy::cast_possible_truncation, reason = "see above")]
        let (cosine, sine) = (angle.cos() as f32, angle.sin() as f32);
        out[0][index] = round(cosine);
        out[1][index] = round(sine);
    }

    out
}

/// Rotates the first 64 values of a head.
fn rotate((head, rotation): (&mut [f32], &[[f32; FREQUENCIES]; 2])) {
    let (first, rest) = head.split_at_mut(FREQUENCIES);
    for ((a, b), (cosine, sine)) in zip(zip(first, rest), zip(&rotation[0], &rotation[1])) {
        let (old_a, old_b) = (*a, *b);
        *a = round(round(old_a * cosine) + round(-old_b * sine));
        *b = round(round(old_b * cosine) + round(old_a * sine));
    }
}

/// `x / sqrt(Σx² + ε)`.
fn l2_normalize((simd, head): (Simd, &mut [f32])) {
    let scale = 1.0 / (simd.squares(head) + EPSILON).sqrt();
    for value in head {
        *value *= scale;
    }
}

/// A buffer of `f32`.
fn buffer(length: usize) -> Vec<f32> {
    vec![0.0; length]
}

/// Where the time of the forward passes went, summed since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuTimes {
    /// Reading the n-gram rows and the embedding.
    pub input: Duration,
    /// The n-gram block of layer 1.
    pub ple: Duration,
    /// The hyper-connections, their injections included.
    pub hyper: Duration,
    /// The GDN blocks, their projections included.
    pub gdn: Duration,
    /// Of those, the recurrence of the heads.
    pub recurrence: Duration,
    /// The QSA blocks, their projections included.
    pub qsa: Duration,
    /// The routers and the shared experts.
    pub shared: Duration,
    /// The routed experts.
    pub experts: Duration,
    /// The final mixer and the output head.
    pub head: Duration,
}

/// Adds the time since `start` to a sum, and restarts it.
fn lap((sum, start): (&mut Duration, &mut Instant)) {
    let now = Instant::now();
    *sum += now - *start;
    *start = now;
}

/// Working memory for chunks of up to some tokens.
struct Scratch {
    /// The streams, `[T, 8192]`.
    streams: Vec<f32>,
    /// Normalized streams, `[T, 8192]`.
    normed: Vec<f32>,
    /// The hyper-connection's low rank, `[T, 256]`.
    low: Vec<f32>,
    /// The hyper-connection's gates, `[T, 8192]`.
    gates: Vec<f32>,
    /// Injection weights, `[T, 4]`.
    injection: Vec<f32>,
    /// A block's input, `[T, 2048]`.
    mixed: Vec<f32>,
    /// A block's output, `[T, 2048]`.
    output: Vec<f32>,
    /// Wide projections, `[T, 8192]`.
    wide: Vec<f32>,
    /// More wide values, `[T, 8192]`.
    wider: Vec<f32>,
    /// Values of 4096 per token.
    half: Vec<f32>,
    /// More values of 4096 per token.
    other_half: Vec<f32>,
    /// Values of 2048 per token.
    narrow: Vec<f32>,
    /// Small projections, `[T, 640]`.
    small: Vec<f32>,
    /// Keys of QSA, `[T, 512]`.
    keys: Vec<f32>,
    /// Values of QSA, `[T, 512]`.
    values: Vec<f32>,
    /// Per-head values of GDN, `[T, 32]` each.
    heads: [Vec<f32>; 4],
    /// GDN's output by head, `[32, T, 128]`.
    by_head: Vec<f32>,
    /// The cells that each token attends, `[T, MAX_CELLS]`.
    cells: Vec<u32>,
    /// How many each attends.
    cell_counts: Vec<u32>,
    /// Router logits, `[T, 256]`.
    router: Vec<f32>,
    /// The experts of each token, `[T, 8]`.
    routes: Vec<u32>,
    /// Their weights, `[T, 8]`.
    route_weights: Vec<f32>,
    /// The shared experts' switches, `[T]`.
    switch: Vec<f32>,
    /// The n-gram rows, `[T, 16, 128]` bytes.
    rows: Vec<u8>,
    /// The final mixer's output, `[2048]`.
    last: Vec<f32>,
}

impl Scratch {
    /// Takes the memory for chunks of `tokens`.
    fn new(tokens: usize) -> Self {
        Self {
            streams: buffer(tokens * STREAM_WIDTH),
            normed: buffer(tokens * STREAM_WIDTH),
            low: buffer(tokens * HC_RANK),
            gates: buffer(tokens * STREAM_WIDTH),
            injection: buffer(tokens * HC_STREAMS),
            mixed: buffer(tokens * HIDDEN),
            output: buffer(tokens * HIDDEN),
            wide: buffer(tokens * STREAM_WIDTH),
            wider: buffer(tokens * STREAM_WIDTH),
            half: buffer(tokens * GDN_VALUES),
            other_half: buffer(tokens * GDN_VALUES),
            narrow: buffer(tokens * HIDDEN),
            small: buffer(tokens * INDEX_OUT),
            keys: buffer(tokens * QSA_KV),
            values: buffer(tokens * QSA_KV),
            heads: std::array::from_fn(|_| buffer(tokens * GDN_VALUE_HEADS)),
            by_head: buffer(tokens * GDN_VALUES),
            cells: vec![0; tokens * MAX_CELLS],
            cell_counts: vec![0; tokens],
            router: buffer(tokens * EXPERTS_PER_LAYER),
            routes: vec![0; tokens * EXPERTS_PER_TOKEN],
            route_weights: buffer(tokens * EXPERTS_PER_TOKEN),
            switch: buffer(tokens),
            rows: vec![0; tokens * TOKEN_BYTES],
            last: buffer(HIDDEN),
        }
    }

    /// Bytes for chunks of `tokens`.
    pub const fn bytes(tokens: usize) -> u64 {
        let floats = tokens
            * (5 * STREAM_WIDTH
                + HC_RANK
                + HC_STREAMS
                + 3 * HIDDEN
                + 3 * GDN_VALUES
                + INDEX_OUT
                + 2 * QSA_KV
                + 4 * GDN_VALUE_HEADS
                + EXPERTS_PER_LAYER
                + 2 * EXPERTS_PER_TOKEN
                + 1
                + MAX_CELLS);
        (floats * 4 + tokens * TOKEN_BYTES) as u64
    }
}

/// The model on the CPU.
pub(super) struct CpuModel {
    /// The dense weights.
    weights: CpuWeights,
    /// The routed experts.
    experts: RoutedExperts,
    /// Runs experts, and its pool everything else.
    executor: PartialExecutor,
    /// The n-gram table.
    ngram: NgramStore,
    /// Proof of the CPU's features.
    simd: Simd,
    /// Working memory.
    scratch: Scratch,
    /// The most tokens of a chunk.
    chunk: usize,
    /// The rotary embedding's frequencies.
    frequencies: [f32; FREQUENCIES],
    /// FP8 E4M3 values of every byte.
    fp8: [f32; 256],
    /// The table's scale.
    ngram_scale: f32,
    /// Routed expert evaluations so far.
    pub evaluations: u64,
    /// Where the time went.
    pub times: CpuTimes,
}

/// The parts that a model is made of.
pub(super) struct Parts {
    /// The dense weights.
    pub weights: CpuWeights,
    /// The routed experts.
    pub experts: RoutedExperts,
    /// The executor, with a pool on the engine's CPUs.
    pub executor: PartialExecutor,
    /// The n-gram table.
    pub ngram: NgramStore,
    /// The table's scale.
    pub ngram_scale: f32,
    /// The most tokens of a chunk.
    pub chunk: usize,
}

/// The rotary frequencies `1 / theta^(2i / 64)`, as the reference and the cards compute them.
fn frequencies() -> [f32; FREQUENCIES] {
    std::array::from_fn(|index| 1.0 / 1e7f32.powf(float(2 * index) / 64.0))
}

impl CpuModel {
    /// Bytes of working memory for chunks of `tokens`.
    #[must_use]
    pub const fn scratch_bytes(tokens: usize) -> u64 {
        Scratch::bytes(tokens)
    }

    /// Puts a model together.
    ///
    /// # Errors
    ///
    /// Fails without AVX2, FMA and F16C.
    pub fn new(parts: Parts) -> Result<Self, DecodeError> {
        let Parts {
            weights,
            experts,
            executor,
            ngram,
            ngram_scale,
            chunk,
        } = parts;
        Ok(Self {
            weights,
            experts,
            executor,
            ngram,
            simd: Simd::require()?,
            scratch: Scratch::new(chunk),
            chunk,
            frequencies: frequencies(),
            fp8: std::array::from_fn(|byte| decode_e4m3(u8::try_from(byte).unwrap_or(0))),
            ngram_scale,
            evaluations: 0,
            times: CpuTimes::default(),
        })
    }

    /// The most tokens of a chunk.
    pub fn chunk(&self) -> usize {
        self.chunk
    }

    /// The n-gram table, for its counters.
    pub fn ngram(&self) -> &NgramStore {
        &self.ngram
    }

    /// The routed experts, for their counters.
    pub fn experts(&self) -> &RoutedExperts {
        &self.experts
    }

    /// Runs a chunk of tokens after those of the sequence, and writes the logits of the last one if asked for. The
    /// sequence is unusable after a failure.
    ///
    /// # Errors
    ///
    /// Fails if the chunk is empty, too long or does not fit the context, if the n-gram rows cannot be read, or if a
    /// value is not finite.
    pub fn forward(
        &mut self,
        (sequence, tokens, logits): (&mut Sequence, &[u32], Option<&mut [f32]>),
    ) -> Result<(), DecodeError> {
        let count = tokens.len();
        if count == 0 || count > self.chunk {
            return Err(DecodeError::Misuse("a chunk of the wrong size"));
        }

        if sequence.position() + count > sequence.context() {
            return Err(DecodeError::ContextFull {
                needed: sequence.position() + count,
                context: sequence.context(),
            });
        }

        if !sequence.live {
            return Err(DecodeError::Misuse("the sequence was lost"));
        }

        if tokens.iter().any(|token| *token as usize >= VOCAB) {
            return Err(DecodeError::Misuse("a token outside the vocabulary"));
        }

        let mut start = Instant::now();
        let window = NgramWindow {
            context: NgramContext::after(&sequence.tokens),
            tokens,
        };
        self.ngram
            .collect_bytes((window, &mut self.scratch.rows[..count * TOKEN_BYTES]))?;
        sequence.live = false;
        self.embed(tokens);
        lap((&mut self.times.input, &mut start));
        for layer in 0..self.weights.layers.len() {
            if layer == PLE_LAYER {
                self.ple((&mut *sequence, count))?;
                lap((&mut self.times.ple, &mut start));
            }

            self.layer((&mut *sequence, (layer, count)))?;
        }

        sequence.tokens.extend_from_slice(tokens);
        sequence.live = true;
        let mut start = Instant::now();
        if let Some(logits) = logits {
            self.head((count, logits))?;
        }

        lap((&mut self.times.head, &mut start));

        Ok(())
    }

    /// Puts each token's embedding into its four streams.
    fn embed(&mut self, tokens: &[u32]) {
        let embedding = &self.weights.embedding;
        let streams = self
            .scratch
            .streams
            .as_chunks_mut::<STREAM_WIDTH>()
            .0
            .iter_mut();
        for (row, token) in zip(streams, tokens) {
            let values = &embedding[*token as usize * HIDDEN..][..HIDDEN];
            for stream in row.as_chunks_mut::<HIDDEN>().0.iter_mut() {
                for (value, bits) in zip(stream, values) {
                    *value = f32::from_bits(u32::from(*bits) << 16);
                }
            }
        }
    }

    /// One layer.
    fn layer(
        &mut self,
        (sequence, (layer, count)): (&mut Sequence, (usize, usize)),
    ) -> Result<(), DecodeError> {
        let weights = &self.weights.layers[layer];
        let (pool, scratch, simd) = (self.executor.pool_mut(), &mut self.scratch, self.simd);
        let times = &mut self.times;
        let mut start = Instant::now();
        hyper((pool, simd), (&weights.attention_mix, scratch, count))?;
        lap((&mut times.hyper, &mut start));
        match &weights.attention {
            Attention::Gdn(block) => {
                // The GDN layers before this one: all but every fourth.
                let gdn = layer - (layer + 1) / 4;
                times.recurrence +=
                    gdn_block((pool, simd), (block, sequence, gdn, scratch, count))?;
                lap((&mut times.gdn, &mut start));
            }
            Attention::Qsa(block) => {
                let rotations = Rotations {
                    frequencies: &self.frequencies,
                    first: sequence.position(),
                };
                qsa_block(
                    (pool, simd),
                    (block, sequence, layer / 4, scratch, (count, rotations)),
                )?;
                lap((&mut times.qsa, &mut start));
            }
        }

        inject((pool, scratch, count));
        hyper((pool, simd), (&weights.moe_mix, scratch, count))?;
        lap((&mut times.hyper, &mut start));
        let job = MoeJob {
            moe: &weights.moe,
            experts: &self.experts,
            layer,
            count,
        };
        self.evaluations += (count * EXPERTS_PER_TOKEN) as u64;
        let experts = moe_block((&mut self.executor, job), scratch)?;
        times.experts += experts;
        lap((&mut times.shared, &mut start));
        times.shared = times.shared.saturating_sub(experts);
        inject((self.executor.pool_mut(), scratch, count));
        lap((&mut times.hyper, &mut start));
        Ok(())
    }

    /// The n-gram block, before layer 1's attention.
    fn ple(&mut self, (sequence, count): (&mut Sequence, usize)) -> Result<(), DecodeError> {
        let (fp8, scale, simd) = (self.fp8, self.ngram_scale, self.simd);
        let ple = &self.weights.ple;
        let pool = self.executor.pool_mut();
        let scratch = &mut self.scratch;
        // The unscaled rows, in head order: the embedding of each token.
        for (value, byte) in zip(
            &mut scratch.narrow[..count * HIDDEN],
            &scratch.rows[..count * TOKEN_BYTES],
        ) {
            *value = fp8[usize::from(*byte)];
        }

        debug_assert_eq!(TOKEN_BYTES, HIDDEN);
        debug_assert_eq!(NGRAM_ROW_VALUES * 16, HIDDEN);
        let emb = &scratch.narrow[..count * HIDDEN];
        linear(
            pool,
            (&ple.key, emb, &mut scratch.wide[..count * STREAM_WIDTH]),
        )?;
        linear(
            pool,
            (&ple.value, emb, &mut scratch.output[..count * HIDDEN]),
        )?;
        let (keys, values, streams) = (&scratch.wide, &scratch.output, &scratch.streams);
        let floor = round(1e-6);
        let root = float(HIDDEN).sqrt();
        pool.each_chunk((
            &mut scratch.gates[..count * STREAM_WIDTH],
            STREAM_WIDTH,
            &|token, gated: &mut [f32]| {
                let mut key: Vec<f32> = keys[token * STREAM_WIDTH..][..STREAM_WIDTH]
                    .iter()
                    .map(|value| round(value * scale))
                    .collect();
                rms_norm_streams((simd, &mut key, &ple.norm_key));
                let mut query = streams[token * STREAM_WIDTH..][..STREAM_WIDTH].to_vec();
                rms_norm_streams((simd, &mut query, &ple.norm_query));
                let value = &values[token * HIDDEN..][..HIDDEN];
                for (stream, out) in gated.as_chunks_mut::<HIDDEN>().0.iter_mut().enumerate() {
                    let key = &key[stream * HIDDEN..][..HIDDEN];
                    let query = &query[stream * HIDDEN..][..HIDDEN];
                    let products: f32 = zip(key, query).map(|(k, q)| round(k * q)).sum();
                    let inner = round(round(products) / root);
                    let magnitude = round(inner.abs().max(floor).sqrt());
                    let signed = if inner == 0.0 {
                        0.0
                    } else {
                        round(magnitude.copysign(inner))
                    };
                    let gate = round(sigmoid(signed));
                    for (out, value) in zip(out, value) {
                        *out = round(gate * round(value * scale));
                    }
                }
            },
        ));
        // The norm of each stream before the convolution.
        let gated = &scratch.gates[..count * STREAM_WIDTH];
        let normed = &mut scratch.normed[..count * STREAM_WIDTH];
        normed.copy_from_slice(gated);
        pool.each_chunk((normed, STREAM_WIDTH, &|_, row: &mut [f32]| {
            rms_norm_streams((simd, row, &ple.norm_conv));
        }));
        let normed = &scratch.normed[..count * STREAM_WIDTH];
        let history = &sequence.recurrent.ple_history;
        let conv = Convolution {
            weights: &ple.conv,
            history,
            inputs: normed,
            dilation: 3,
        };
        let streams = &mut scratch.streams[..count * STREAM_WIDTH];
        pool.each_chunk((streams, STREAM_WIDTH, &|token, row: &mut [f32]| {
            let gated = &gated[token * STREAM_WIDTH..][..STREAM_WIDTH];
            for (channel, (value, gate)) in zip(row.iter_mut(), gated).enumerate() {
                let convolved = round(conv.at((token, channel)));
                let addition = round(gate + round(silu(convolved)));
                *value = round(*value + addition);
            }
        }));
        shift_history((&mut sequence.recurrent.ple_history, normed, PLE_HISTORY));
        Ok(())
    }

    /// The final mixer and the head, for the last token of the chunk.
    fn head(&mut self, (count, logits): (usize, &mut [f32])) -> Result<(), DecodeError> {
        let simd = self.simd;
        let scratch = &mut self.scratch;
        let last = (count - 1) * STREAM_WIDTH;
        scratch.streams.copy_within(last..last + STREAM_WIDTH, 0);
        let pool = self.executor.pool_mut();
        hyper((pool, simd), (&self.weights.mixer, scratch, 1))?;
        scratch.last.copy_from_slice(&scratch.mixed[..HIDDEN]);
        linear(pool, (&self.weights.head, &scratch.last, logits))?;
        round_all(logits);
        Ok(())
    }
}

/// `output = W input` for the tokens of the input.
fn linear(
    pool: &mut WorkerPool,
    (matrix, input, output): (&DenseMatrix, &[f32], &mut [f32]),
) -> Result<(), DecodeError> {
    Ok(matrix.product((pool, Product { input, output }))?)
}

/// As [`linear`], with every output rounded to BF16.
fn rounded_linear(
    pool: &mut WorkerPool,
    (matrix, input, output): (&DenseMatrix, &[f32], &mut [f32]),
) -> Result<(), DecodeError> {
    linear(pool, (matrix, input, output))?;
    round_all(output);
    Ok(())
}

/// A depthwise causal convolution over the rows of a chunk and the rows before it.
struct Convolution<'a> {
    /// `[channels, 4]`, the last tap on the current row.
    weights: &'a [f32],
    /// The rows before the chunk, oldest first.
    history: &'a [f32],
    /// The chunk's rows.
    inputs: &'a [f32],
    /// Rows between taps.
    dilation: usize,
}

impl Convolution<'_> {
    /// The sum for one token and channel.
    fn at(&self, (token, channel): (usize, usize)) -> f32 {
        let width = self.weights.len() / 4;
        let rows = self.history.len() / width;
        let taps = &self.weights[channel * 4..][..4];
        let mut total = 0.0f32;
        for (tap, weight) in taps.iter().enumerate() {
            let back = (3 - tap) * self.dilation;
            let value = if token >= back {
                self.inputs[(token - back) * width + channel]
            } else {
                self.history[(rows + token - back) * width + channel]
            };
            total = weight.mul_add(value, total);
        }

        total
    }
}

/// Makes the history the last of its rows and of the chunk's.
fn shift_history((history, inputs, rows): (&mut Vec<f32>, &[f32], usize)) {
    let width = history.len() / rows;
    let mut joined = std::mem::take(history);
    joined.extend_from_slice(inputs);
    let start = joined.len() - rows * width;
    joined.drain(..start);
    *history = joined;
}

/// A hyper-connection on the streams of the scratch: the block's input in `mixed` and its injection weights in
/// `injection`.
fn hyper(
    (pool, simd): (&mut WorkerPool, Simd),
    (weights, scratch, count): (&Hyper, &mut Scratch, usize),
) -> Result<(), DecodeError> {
    let width = count * STREAM_WIDTH;
    let normed = &mut scratch.normed[..width];
    normed.copy_from_slice(&scratch.streams[..width]);
    pool.each_chunk((normed, STREAM_WIDTH, &|_, row: &mut [f32]| {
        rms_norm_streams((simd, row, &weights.norm));
    }));
    let normed = &scratch.normed[..width];
    let streams = float(HC_STREAMS);
    let low = &mut scratch.low[..count * HC_RANK];
    rounded_linear(pool, (&weights.down, normed, low))?;
    for value in low.iter_mut() {
        *value = round(silu(round(*value / streams)));
    }

    let gates = &mut scratch.gates[..width];
    rounded_linear(pool, (&weights.up, low, gates))?;
    pool.each_chunk((gates, STREAM_WIDTH, &|token, row: &mut [f32]| {
        let normed = &normed[token * STREAM_WIDTH..][..STREAM_WIDTH];
        for (gate, normed) in zip(row, normed) {
            *gate = round(round(sigmoid(*gate)) * normed);
        }
    }));
    let gates = &scratch.gates[..width];
    for (mixed, row) in zip(
        scratch.mixed[..count * HIDDEN]
            .as_chunks_mut::<HIDDEN>()
            .0
            .iter_mut(),
        gates.as_chunks::<STREAM_WIDTH>().0.iter(),
    ) {
        for (index, mixed) in mixed.iter_mut().enumerate() {
            let total: f32 = (0..HC_STREAMS)
                .map(|stream| row[stream * HIDDEN + index])
                .sum();
            *mixed = round(total / streams);
        }
    }

    if let Some(inject) = &weights.inject {
        let injection = &mut scratch.injection[..count * HC_STREAMS];
        rounded_linear(pool, (inject, normed, injection))?;
        for value in injection {
            *value = round(2.0 * round(sigmoid(round(*value / streams))));
        }
    }

    Ok(())
}

/// Adds the block's output to the streams with the injection weights.
fn inject((pool, scratch, count): (&mut WorkerPool, &mut Scratch, usize)) {
    let (output, injection) = (&scratch.output, &scratch.injection);
    pool.each_chunk((
        &mut scratch.streams[..count * STREAM_WIDTH],
        STREAM_WIDTH,
        &|token, row: &mut [f32]| {
            let output = &output[token * HIDDEN..][..HIDDEN];
            for (stream, row) in row.as_chunks_mut::<HIDDEN>().0.iter_mut().enumerate() {
                let weight = injection[token * HC_STREAMS + stream];
                for (value, out) in zip(row, output) {
                    *value = round(*value + round(out * weight));
                }
            }
        },
    ));
}

/// A GDN block on `mixed`, into `output`. Returns the time of its recurrence.
fn gdn_block(
    (pool, simd): (&mut WorkerPool, Simd),
    (gdn, sequence, index, scratch, count): (&Gdn, &mut Sequence, usize, &mut Scratch, usize),
) -> Result<Duration, DecodeError> {
    let input = &scratch.mixed[..count * HIDDEN];
    let projected = &mut scratch.wide[..count * GDN_QKV];
    rounded_linear(pool, (&gdn.qkv, input, projected))?;
    rounded_linear(
        pool,
        (&gdn.z, input, &mut scratch.half[..count * GDN_VALUES]),
    )?;
    let [betas, decays, raw_b, raw_a] = &mut scratch.heads;
    rounded_linear(pool, (&gdn.b, input, &mut raw_b[..count * GDN_VALUE_HEADS]))?;
    rounded_linear(pool, (&gdn.a, input, &mut raw_a[..count * GDN_VALUE_HEADS]))?;
    let projected = &scratch.wide[..count * GDN_QKV];
    let history = &mut sequence.recurrent.gdn_history[index];
    let conv = Convolution {
        weights: &gdn.conv,
        history: &history[..],
        inputs: projected,
        dilation: 1,
    };
    pool.each_chunk((
        &mut scratch.wider[..count * GDN_QKV],
        GDN_QKV,
        &|token, row: &mut [f32]| {
            for (channel, value) in row.iter_mut().enumerate() {
                *value = round(silu(round(conv.at((token, channel)))));
            }

            // Queries and keys, normalized, and the queries scaled.
            let root = float(GDN_HEAD_DIM).sqrt();
            let (queries, rest) = row.split_at_mut(GDN_KEY_HEADS * GDN_HEAD_DIM);
            let keys = &mut rest[..GDN_KEY_HEADS * GDN_HEAD_DIM];
            for (query, key) in zip(
                queries.as_chunks_mut::<GDN_HEAD_DIM>().0.iter_mut(),
                keys.as_chunks_mut::<GDN_HEAD_DIM>().0.iter_mut(),
            ) {
                l2_normalize((simd, query));
                l2_normalize((simd, key));
                for value in query {
                    *value /= root;
                }
            }
        },
    ));
    shift_history((history, projected, GDN_HISTORY));
    gates_of_heads((gdn, [betas, decays, raw_b, raw_a], count));

    let start = Instant::now();
    recurrence((pool, simd), (sequence, index, scratch, count))?;
    let recurrent = start.elapsed();

    // The gated norm of each head, by token.
    let (by_head, gates) = (&scratch.by_head, &scratch.half);
    pool.each_chunk((
        &mut scratch.other_half[..count * GDN_VALUES],
        GDN_VALUES,
        &|token, row: &mut [f32]| {
            for (head, out) in row.as_chunks_mut::<GDN_HEAD_DIM>().0.iter_mut().enumerate() {
                let read = &by_head[(head * count + token) * GDN_HEAD_DIM..][..GDN_HEAD_DIM];
                let gate = &gates[token * GDN_VALUES + head * GDN_HEAD_DIM..][..GDN_HEAD_DIM];
                let scale = inverse_rms((simd, read));
                for (((out, value), gate), weight) in zip(zip(zip(out, read), gate), &gdn.norm) {
                    let normed = round(value * scale);
                    let weighted = round(weight * normed);
                    *out = round(weighted * sigmoid(*gate));
                }
            }
        },
    ));
    rounded_linear(
        pool,
        (
            &gdn.out,
            &scratch.other_half[..count * GDN_VALUES],
            &mut scratch.output[..count * HIDDEN],
        ),
    )?;
    Ok(recurrent)
}

/// `β = sigmoid(b)` and `exp(g) = exp(-exp(A_log) softplus(a + dt_bias))` of every head and token.
fn gates_of_heads((gdn, [betas, decays, raw_b, raw_a], count): (&Gdn, [&mut Vec<f32>; 4], usize)) {
    for (head, ((beta, decay), (b, a))) in zip(
        zip(betas.iter_mut(), decays.iter_mut()),
        zip(raw_b.iter(), raw_a.iter()),
    )
    .take(count * GDN_VALUE_HEADS)
    .enumerate()
    {
        let head = head % GDN_VALUE_HEADS;
        *beta = round(sigmoid(*b));
        *decay = (gdn.decay_rate[head] * softplus(a + gdn.dt_bias[head])).exp();
    }
}

/// GDN's recurrence of every head over the chunk's tokens, from the activations in `wider` into `by_head` as
/// `[32, T, 128]`.
fn recurrence(
    (pool, simd): (&mut WorkerPool, Simd),
    (sequence, index, scratch, count): (&mut Sequence, usize, &mut Scratch, usize),
) -> Result<(), DecodeError> {
    let [betas, decays, ..] = &scratch.heads;
    let activated = &scratch.wider;
    let failed = std::sync::atomic::AtomicBool::new(false);
    pool.each_chunk_pair((
        (
            &mut sequence.recurrent.gdn[index],
            GDN_HEAD_DIM * GDN_HEAD_DIM,
        ),
        (
            &mut scratch.by_head[..count * GDN_VALUES],
            count * GDN_HEAD_DIM,
        ),
        &|head, (state, out): (&mut [f32], &mut [f32])| {
            let key_head = head / HEADS_PER_KEY;
            for (token, out) in out.as_chunks_mut::<GDN_HEAD_DIM>().0.iter_mut().enumerate() {
                let row = &activated[token * GDN_QKV..][..GDN_QKV];
                let query = &row[key_head * GDN_HEAD_DIM..][..GDN_HEAD_DIM];
                let key =
                    &row[GDN_KEY_HEADS * GDN_HEAD_DIM + key_head * GDN_HEAD_DIM..][..GDN_HEAD_DIM];
                let value =
                    &row[2 * GDN_KEY_HEADS * GDN_HEAD_DIM + head * GDN_HEAD_DIM..][..GDN_HEAD_DIM];
                let at = token * GDN_VALUE_HEADS + head;
                let step = DeltaStep {
                    state: &mut *state,
                    query,
                    key,
                    value,
                    beta: betas[at],
                    decay: decays[at],
                    out: &mut *out,
                };
                if simd.delta_step(step).is_err() {
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                }

                round_all(out);
            }
        },
    ));
    if failed.into_inner() {
        return Err(DecodeError::Misuse("a GDN head has the wrong size"));
    }

    Ok(())
}

/// The positions of a chunk, for the rotary embedding.
#[derive(Clone, Copy)]
struct Rotations<'a> {
    /// The frequencies.
    frequencies: &'a [f32; FREQUENCIES],
    /// The position of the chunk's first token.
    first: usize,
}

/// A QSA block on `mixed`, into `output`.
fn qsa_block(
    (pool, simd): (&mut WorkerPool, Simd),
    (qsa, sequence, index, scratch, (count, rotations)): (
        &Qsa,
        &mut Sequence,
        usize,
        &mut Scratch,
        (usize, Rotations<'_>),
    ),
) -> Result<(), DecodeError> {
    let input = &scratch.mixed[..count * HIDDEN];
    rounded_linear(pool, (&qsa.q, input, &mut scratch.wide[..count * QSA_Q]))?;
    rounded_linear(pool, (&qsa.k, input, &mut scratch.keys[..count * QSA_KV]))?;
    rounded_linear(pool, (&qsa.v, input, &mut scratch.values[..count * QSA_KV]))?;
    rounded_linear(
        pool,
        (&qsa.index, input, &mut scratch.small[..count * INDEX_OUT]),
    )?;
    let first = rotations.first;
    let turn = |token: usize| rotation((rotations.frequencies, first + token));
    // Queries: normed and rotated, into `wider` as `[T, 16, 256]`. Their gates stay in `wide`.
    let projected = &scratch.wide;
    pool.each_chunk((
        &mut scratch.wider[..count * QSA_OUT],
        QSA_OUT,
        &|token, row: &mut [f32]| {
            let rotation = turn(token);
            for (head, query) in row.as_chunks_mut::<QSA_HEAD_DIM>().0.iter_mut().enumerate() {
                query.copy_from_slice(
                    &projected[token * QSA_Q + head * 2 * QSA_HEAD_DIM..][..QSA_HEAD_DIM],
                );
                rms_norm((simd, query, &qsa.q_norm));
                rotate((query, &rotation));
            }
        },
    ));
    // Keys and values into the cells.
    let cells = &mut sequence.cells[index];
    for token in 0..count {
        let rotation = turn(token);
        let keys = &mut scratch.keys[token * QSA_KV..][..QSA_KV];
        for key in keys.as_chunks_mut::<QSA_HEAD_DIM>().0.iter_mut() {
            rms_norm((simd, key, &qsa.k_norm));
            rotate((key, &rotation));
        }

        let cell = (first + token) * QSA_KV;
        for (target, value) in zip(&mut cells.keys[cell..cell + QSA_KV], keys.iter()) {
            *target = bits(*value);
        }

        let values = &scratch.values[token * QSA_KV..][..QSA_KV];
        for (target, value) in zip(&mut cells.values[cell..cell + QSA_KV], values) {
            *target = bits(*value);
        }
    }

    index_keys((simd, rotations), (qsa, sequence, index, scratch, count));
    select((pool, simd), (sequence, index, scratch, (count, first)));
    attend((pool, simd), (&sequence.cells[index], scratch, count));
    // The gates, and the output.
    let (projected, attended) = (&scratch.wide, &scratch.wider);
    pool.each_chunk((
        &mut scratch.half[..count * QSA_OUT],
        QSA_OUT,
        &|token, row: &mut [f32]| {
            for (head, out) in row.as_chunks_mut::<QSA_HEAD_DIM>().0.iter_mut().enumerate() {
                let gate = &projected[token * QSA_Q + head * 2 * QSA_HEAD_DIM + QSA_HEAD_DIM..]
                    [..QSA_HEAD_DIM];
                let read =
                    &attended[(token * QSA_QUERY_HEADS + head) * QSA_HEAD_DIM..][..QSA_HEAD_DIM];
                for ((out, value), gate) in zip(zip(out, read), gate) {
                    *out = round(value * round(sigmoid(*gate)));
                }
            }
        },
    ));
    rounded_linear(
        pool,
        (
            &qsa.o,
            &scratch.half[..count * QSA_OUT],
            &mut scratch.output[..count * HIDDEN],
        ),
    )
}

/// The indexer: queries normed and rotated into `small`, and the raw keys grouped and compressed into the cells.
fn index_keys(
    (simd, rotations): (Simd, Rotations<'_>),
    (qsa, sequence, index, scratch, count): (&Qsa, &mut Sequence, usize, &mut Scratch, usize),
) {
    let first = rotations.first;
    let pending = &mut sequence.recurrent.pending[index];
    let compressed = &mut sequence.cells[index].compressed;
    for (token, row) in scratch.small[..count * INDEX_OUT]
        .as_chunks_mut::<INDEX_OUT>()
        .0
        .iter_mut()
        .enumerate()
    {
        let turned = rotation((rotations.frequencies, first + token));
        let (queries, key) = row.split_at_mut(INDEXER_QUERY_HEADS * INDEXER_HEAD_DIM);
        for query in queries.as_chunks_mut::<INDEXER_HEAD_DIM>().0.iter_mut() {
            rms_norm((simd, query, &qsa.index_q_norm));
            rotate((query, &turned));
        }

        pending.extend_from_slice(key);
        if pending.len() < GROUP * INDEXER_HEAD_DIM {
            continue;
        }

        let mut mean: Vec<f32> = (0..INDEXER_HEAD_DIM)
            .map(|column| {
                let total: f32 = pending
                    .as_chunks::<INDEXER_HEAD_DIM>()
                    .0
                    .iter()
                    .map(|key| key[column])
                    .sum();
                round(total / float(GROUP))
            })
            .collect();
        rms_norm((simd, &mut mean, &qsa.index_k_norm));
        // The group's rotation is that of its first token.
        let position = first + token + 1 - GROUP;
        rotate((&mut mean, &rotation((rotations.frequencies, position))));
        compressed.extend_from_slice(&mean);
        pending.clear();
    }
}

/// Chooses the cells that each token attends: the best groups by the indexer, and the incomplete group.
fn select(
    (pool, simd): (&mut WorkerPool, Simd),
    (sequence, index, scratch, (count, first)): (&Sequence, usize, &mut Scratch, (usize, usize)),
) {
    let compressed = &sequence.cells[index].compressed;
    let queries = &scratch.small;
    let root = float(INDEXER_HEAD_DIM).sqrt();
    pool.each_chunk_pair((
        (&mut scratch.cells[..count * MAX_CELLS], MAX_CELLS),
        (&mut scratch.cell_counts[..count], 1),
        &|token, (cells, length): (&mut [u32], &mut [u32])| {
            let seen = first + token + 1;
            let complete = seen / GROUP;
            let mut groups: Vec<u32> = (0..u32::try_from(complete).unwrap_or(u32::MAX)).collect();
            if complete > SELECTED_GROUPS {
                let queries =
                    &queries[token * INDEX_OUT..][..INDEXER_QUERY_HEADS * INDEXER_HEAD_DIM];
                let scores: Vec<f32> = compressed
                    .as_chunks::<INDEXER_HEAD_DIM>()
                    .0
                    .iter()
                    .take(complete)
                    .map(|key| {
                        let total: f32 = queries
                            .as_chunks::<INDEXER_HEAD_DIM>()
                            .0
                            .iter()
                            .map(|query| simd.dot((query, key)).max(0.0))
                            .sum();
                        total / root
                    })
                    .collect();
                // The best scores, the lowest group first among equal ones.
                groups.select_nth_unstable_by(SELECTED_GROUPS - 1, |left, right| {
                    let (left, right) = (*left as usize, *right as usize);
                    scores[right]
                        .total_cmp(&scores[left])
                        .then(left.cmp(&right))
                });
                groups.truncate(SELECTED_GROUPS);
                groups.sort_unstable();
            }

            let mut taken = 0;
            let tail = (complete * GROUP..seen).filter_map(|cell| u32::try_from(cell).ok());
            let all = groups
                .iter()
                .flat_map(|group| (0..4).map(move |offset| group * 4 + offset))
                .chain(tail);
            for (cell, slot) in zip(all, cells.iter_mut()) {
                *slot = cell;
                taken += 1;
            }

            length[0] = taken;
        },
    ));
}

/// Some query heads that share a KV head, attending over the same cells.
struct HeadGroup<'a> {
    /// The cells of the layer.
    cells: &'a super::state::Cells,
    /// The cells to attend.
    chosen: &'a [u32],
    /// The KV head.
    kv: usize,
    /// The queries, `[heads, 256]`.
    queries: &'a [f32],
}

/// Attention of a group of heads: scores rounded as the reference rounds them, the softmax in `f32`, its weights rounded
/// to BF16, and the values added in the order of the cells. Each head gets the same bits in a group of any size.
fn attend_heads((simd, group): (Simd, HeadGroup<'_>), out: &mut [f32]) {
    let HeadGroup {
        cells,
        chosen,
        kv,
        queries,
    } = group;
    let heads = queries.len() / QSA_HEAD_DIM;
    let length = chosen.len();
    let scale = 1.0 / float(QSA_HEAD_DIM).sqrt();
    let at = |cell: u32| cell as usize * QSA_KV + kv * QSA_HEAD_DIM;
    let mut weights = vec![0.0f32; heads * length];
    let keys = cells.keys.as_chunks::<QSA_HEAD_DIM>().0;
    for (index, cell) in chosen.iter().enumerate() {
        let key = &keys[at(*cell) / QSA_HEAD_DIM];
        for (head, query) in queries.as_chunks::<QSA_HEAD_DIM>().0.iter().enumerate() {
            weights[head * length + index] = round(round(simd.dot_bf16((query, key))) * scale);
        }
    }

    for scores in weights.chunks_exact_mut(length.max(1)) {
        let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for score in scores.iter_mut() {
            *score = (*score - largest).exp();
        }

        let total: f32 = scores.iter().sum();
        for score in scores.iter_mut() {
            *score = round(*score / total);
        }
    }

    out.fill(0.0);
    let values = cells.values.as_chunks::<QSA_HEAD_DIM>().0;
    for (index, cell) in chosen.iter().enumerate() {
        let value = &values[at(*cell) / QSA_HEAD_DIM];
        for (head, out) in out.as_chunks_mut::<QSA_HEAD_DIM>().0.iter_mut().enumerate() {
            simd.add_scaled_bf16((out, weights[head * length + index], value));
        }
    }

    round_all(out);
}

/// Attention of every query head of every token over its cells, into `wider` as `[T, 16, 256]`. With a few tokens each
/// head is a pool item of its own; with more, the 8 heads of a KV head are one, so each key and value is read once for
/// them. The bits are the same.
fn attend(
    (pool, simd): (&mut WorkerPool, Simd),
    (cells, scratch, count): (&super::state::Cells, &mut Scratch, usize),
) {
    let (selected, lengths) = (&scratch.cells, &scratch.cell_counts);
    let queries = std::mem::take(&mut scratch.wider);
    let heads = if count < GROUPED_TOKENS {
        1
    } else {
        HEADS_PER_KV
    };
    let width = heads * QSA_HEAD_DIM;
    pool.each_chunk((
        &mut scratch.half[..count * QSA_OUT],
        width,
        &|item, out: &mut [f32]| {
            let first = item * heads;
            let token = first / QSA_QUERY_HEADS;
            let length = lengths[token] as usize;
            let group = HeadGroup {
                cells,
                chosen: &selected[token * MAX_CELLS..][..length],
                kv: first % QSA_QUERY_HEADS / HEADS_PER_KV,
                queries: &queries[first * QSA_HEAD_DIM..][..width],
            };
            attend_heads((simd, group), out);
        },
    ));
    scratch.wider = queries;
    // The results go where the queries were.
    let (wider, half) = (&mut scratch.wider, &scratch.half);
    wider[..count * QSA_OUT].copy_from_slice(&half[..count * QSA_OUT]);
}

/// What an experts block needs besides the scratch.
struct MoeJob<'a> {
    /// The router and the shared expert.
    moe: &'a Moe,
    /// The routed experts.
    experts: &'a RoutedExperts,
    /// The layer.
    layer: usize,
    /// Tokens.
    count: usize,
}

/// The experts of one token and their weights, as the reference routes: the router's logits rounded to BF16, the
/// softmax exact, the best 8 with the lowest index first among equal ones, their weights renormalized and rounded once.
fn route((logits, ids, weights): (&[f32], &mut [u32], &mut [f32])) {
    let largest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exponentials: Vec<f64> = logits
        .iter()
        .map(|logit| (f64::from(*logit) - f64::from(largest)).exp())
        .collect();
    let mut ranked: Vec<usize> = (0..logits.len()).collect();
    ranked.sort_by(|left, right| exponentials[*right].total_cmp(&exponentials[*left]));
    ranked.truncate(EXPERTS_PER_TOKEN);
    ranked.sort_unstable();
    let total: f64 = ranked.iter().map(|expert| exponentials[*expert]).sum();
    for ((id, weight), expert) in zip(zip(ids, weights), ranked) {
        *id = u32::try_from(expert).unwrap_or(u32::MAX);
        *weight = Precision::Bf16.round_exact(exponentials[expert] / total);
    }
}

/// The shared expert into `narrow`, and its switch into `switch`.
fn shared_expert(
    pool: &mut WorkerPool,
    (moe, scratch, count): (&Moe, &mut Scratch, usize),
) -> Result<(), DecodeError> {
    let input = &scratch.mixed[..count * HIDDEN];
    let gate = &mut scratch.half[..count * SHARED];
    rounded_linear(pool, (&moe.gate, input, gate))?;
    let up = &mut scratch.other_half[..count * SHARED];
    rounded_linear(pool, (&moe.up, input, up))?;
    for (gate, up) in zip(scratch.half[..count * SHARED].iter_mut(), up.iter()) {
        *gate = round(round(silu(*gate)) * up);
    }

    rounded_linear(
        pool,
        (
            &moe.down,
            &scratch.half[..count * SHARED],
            &mut scratch.narrow[..count * HIDDEN],
        ),
    )?;
    let switch = &mut scratch.switch[..count];
    rounded_linear(pool, (&moe.switch, input, switch))?;
    for value in switch.iter_mut() {
        *value = round(sigmoid(*value));
    }

    Ok(())
}

/// The experts block on `mixed`, into `output`. Returns the time of the routed experts.
fn moe_block(
    (executor, job): (&mut PartialExecutor, MoeJob<'_>),
    scratch: &mut Scratch,
) -> Result<Duration, DecodeError> {
    let MoeJob {
        moe,
        experts,
        layer,
        count,
    } = job;
    let input = &scratch.mixed[..count * HIDDEN];
    let pool = executor.pool_mut();
    rounded_linear(
        pool,
        (
            &moe.router,
            input,
            &mut scratch.router[..count * EXPERTS_PER_LAYER],
        ),
    )?;
    let router = &scratch.router;
    pool.each_chunk_pair((
        (
            &mut scratch.routes[..count * EXPERTS_PER_TOKEN],
            EXPERTS_PER_TOKEN,
        ),
        (
            &mut scratch.route_weights[..count * EXPERTS_PER_TOKEN],
            EXPERTS_PER_TOKEN,
        ),
        &|token, (ids, weights): (&mut [u32], &mut [f32])| {
            route((
                &router[token * EXPERTS_PER_LAYER..][..EXPERTS_PER_LAYER],
                ids,
                weights,
            ));
        },
    ));
    shared_expert(pool, (moe, scratch, count))?;
    // The routed experts, in ascending order, each with its rows.
    let mut rows: Vec<Vec<u32>> = vec![Vec::new(); EXPERTS_PER_LAYER];
    let mut weights: Vec<Vec<f32>> = vec![Vec::new(); EXPERTS_PER_LAYER];
    for (token, (ids, chosen)) in zip(
        scratch.routes[..count * EXPERTS_PER_TOKEN]
            .as_chunks::<EXPERTS_PER_TOKEN>()
            .0
            .iter(),
        scratch.route_weights[..count * EXPERTS_PER_TOKEN]
            .as_chunks::<EXPERTS_PER_TOKEN>()
            .0
            .iter(),
    )
    .enumerate()
    {
        for (id, weight) in zip(ids, chosen) {
            rows[*id as usize].push(u32::try_from(token).unwrap_or(u32::MAX));
            weights[*id as usize].push(*weight);
        }
    }

    let used: Vec<usize> = (0..EXPERTS_PER_LAYER)
        .filter(|expert| !rows[*expert].is_empty())
        .collect();
    // With some experts on the SSD, those of the layer that are not in RAM are read here, and none leaves it before the
    // kernels are done.
    let held = experts.hold((layer, &used))?;
    let groups = used
        .iter()
        .map(|&expert| {
            Ok(ExpertRows {
                expert: held.expert((layer, expert))?,
                rows: &rows[expert],
                weights: &weights[expert],
            })
        })
        .collect::<Result<Vec<ExpertRows<'_>>, DecodeError>>()?;
    let start = Instant::now();
    executor.run(PartialJob {
        experts: &groups,
        inputs: TokenInputs::F32(&scratch.mixed[..count * HIDDEN]),
        partial: &mut scratch.output[..count * HIDDEN],
    })?;
    let experts = start.elapsed();
    let (shared, switch) = (&scratch.narrow, &scratch.switch);
    for (token, row) in scratch.output[..count * HIDDEN]
        .as_chunks_mut::<HIDDEN>()
        .0
        .iter_mut()
        .enumerate()
    {
        let shared = &shared[token * HIDDEN..][..HIDDEN];
        for (value, shared) in zip(row, shared) {
            *value = round(switch[token].mul_add(*shared, *value));
        }
    }

    Ok(experts)
}

#[cfg(test)]
mod tests {
    use super::*;

    mod route {
        use super::*;

        #[test]
        fn keeps_the_best_eight_in_ascending_order_with_the_lowest_index_on_ties() {
            let mut logits = vec![0.0f32; EXPERTS_PER_LAYER];
            for (expert, value) in [(5, 3.0), (200, 3.0), (7, 2.0), (9, 2.0), (1, 1.0), (2, 1.0)] {
                logits[expert] = value;
            }

            // Experts 0 and 3 tie with every other zero, and win on their index.
            let (mut ids, mut weights) = ([0u32; 8], [0.0f32; 8]);
            route((&logits, &mut ids, &mut weights));
            assert_eq!(ids, [0, 1, 2, 3, 5, 7, 9, 200]);
            let total: f32 = weights.iter().sum();
            assert!((total - 1.0).abs() < 0.02, "{total}");
            assert!(
                weights
                    .iter()
                    .all(|weight| weight.to_bits() == round(*weight).to_bits())
            );
        }
    }

    /// Awkward values of either sign, rounded to BF16 as block inputs are.
    fn values((count, seed): (usize, u32)) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                round(f32::from(u16::try_from(state >> 16).unwrap()) / 8192.0 - 4.0)
            })
            .collect()
    }

    mod rms_norm_streams {
        use super::*;
        use gravel_model::reference::RmsNorm;

        #[test]
        fn matches_the_reference_within_one_bf16_step() {
            let simd = Simd::detect().unwrap();
            let weight: Vec<f32> = values((STREAM_WIDTH, 3))
                .iter()
                .map(|value| round(value / 16.0))
                .collect();
            let norm = RmsNorm {
                weight: weight.clone(),
                group: HIDDEN,
                epsilon: EPSILON,
                precision: Precision::Bf16,
            };
            let input = values((STREAM_WIDTH, 5));
            let expected = norm.apply(&input);
            let mut found = input.clone();
            let plus_one: Vec<f32> = weight.iter().map(|value| 1.0 + value).collect();
            rms_norm_streams((simd, &mut found, &plus_one));
            let mut differing = 0;
            for (found, expected) in found.iter().zip(&expected) {
                // The sum of squares is `f32` here and `f64` there, so a value next to a midpoint may round the other way.
                let step = expected.abs() / 128.0;
                assert!((found - expected).abs() <= step, "{found} {expected}");
                differing += usize::from(found.to_bits() != expected.to_bits());
            }

            assert!(differing * 100 < STREAM_WIDTH, "{differing} differ");
        }
    }

    mod rotate {
        use super::*;
        use gravel_model::reference::Rope;

        #[test]
        fn gives_the_bits_of_the_reference() {
            let rope = Rope::new((1e7, 64, Precision::Bf16));
            for position in [0, 1, 7, 4096, 262_143] {
                let head = values((QSA_HEAD_DIM, 9));
                let mut expected = head.clone();
                rope.at(position).rotate(&mut expected);
                let mut found = head;
                rotate((&mut found, &rotation((&frequencies(), position))));
                let bits = |values: &[f32]| {
                    values
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>()
                };
                assert_eq!(bits(&found), bits(&expected), "position {position}");
            }
        }
    }

    mod attend_heads {
        use super::*;
        use crate::cpu::state::Cells;

        #[test]
        fn gives_each_head_in_a_group_the_bits_it_gets_alone() {
            let simd = Simd::detect().unwrap();
            let count = 40;
            let bits = |values: Vec<f32>| -> Vec<u16> { values.into_iter().map(bits).collect() };
            let cells = Cells {
                keys: bits(values((count * QSA_KV, 1))),
                values: bits(values((count * QSA_KV, 2))),
                compressed: Vec::new(),
            };
            let chosen: Vec<u32> = (0..40).filter(|cell| cell % 3 != 1).collect();
            let queries = values((HEADS_PER_KV * QSA_HEAD_DIM, 3));
            let group = |queries| HeadGroup {
                cells: &cells,
                chosen: &chosen,
                kv: 1,
                queries,
            };
            let mut together = vec![0.0; HEADS_PER_KV * QSA_HEAD_DIM];
            attend_heads((simd, group(&queries)), &mut together);
            for head in 0..HEADS_PER_KV {
                let mut alone = vec![0.0; QSA_HEAD_DIM];
                let query = &queries[head * QSA_HEAD_DIM..][..QSA_HEAD_DIM];
                attend_heads((simd, group(query)), &mut alone);
                let expected = &together[head * QSA_HEAD_DIM..][..QSA_HEAD_DIM];
                assert!(
                    alone
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "head {head}"
                );
                assert!(alone.iter().any(|value| *value != 0.0));
            }
        }
    }
}
