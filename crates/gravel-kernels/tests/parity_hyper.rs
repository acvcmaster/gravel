//! Parity of the hyper-connections with the reference's `GatedResidual`, on the real weights and the
//! streams that really reach them.
//!
//! # Tolerances
//!
//! The kernels round to BF16 in the same places as the reference, but their FP32 sums and `expf` can
//! differ from its in the last bits, so a value next to a rounding midpoint can move by one step.
//! The residual has no sums and must be equal bit for bit. A block input `x` is the mean of four gated
//! streams that can cancel, so a one-step change of one of them can be many steps of `x`. It is
//! therefore checked against the size of its terms: at most one BF16 step (2^-7) of their
//! summed magnitudes. An injection weight must be within one step.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(clippy::print_stdout, reason = "tests report their measured errors")]

mod dense_support;

use dense_support::{
    Card, HIDDEN, PREFIX, TOKENS, WIDTH, cards, collect_final, collect_layer, fetch, real, to_bf16,
    ulps, vectors,
};
use gravel_kernels::dense::{DenseKernels, Linear, LinearShape, RowRange, Uploader, WeightFormat};
use gravel_kernels::fixture::bf16_bits_to_f32;
use gravel_kernels::hyper::{HyperKernels, HyperWeights, Read, Residual, scratch_bytes};
use gravel_model::reference::{GatedResidual, Matrix, Precision, RmsNorm, Weights as _};
use gravel_sys::cuda::DeviceBuffer;

/// Layers with a GDN, the PLE, a QSA, and the last one.
const LAYERS: [usize; 4] = [0, 1, 3, 39];

/// A card with the kernels.
struct Hyper {
    /// The card.
    card: Card,
    /// The kernels.
    kernels: HyperKernels,
    /// Uploads weights.
    uploader: Uploader,
}

/// Opens both cards.
fn hyper() -> Vec<Hyper> {
    cards()
        .into_iter()
        .map(|card| {
            let dense = DenseKernels::load(&card.context).unwrap();
            Hyper {
                kernels: HyperKernels::load(&card.context).unwrap(),
                uploader: Uploader::new((&card.context, &dense, 8 << 20)).unwrap(),
                card,
            }
        })
        .collect()
}

/// One hyper-connection in device memory.
struct OnDevice {
    /// The weights.
    weights: HyperWeights,
    /// What keeps them allocated.
    _buffers: [DeviceBuffer; 3],
}

impl Hyper {
    /// Uploads a linear layer from tensors stacked by rows.
    fn linear(
        &self,
        (shape, format, parts): (LinearShape, WeightFormat, &[(u32, String)]),
    ) -> (DeviceBuffer, Linear) {
        let buffer = self.card.context.alloc(shape.device_bytes(format)).unwrap();
        let weight = Linear::at((buffer.ptr(), shape, format)).unwrap();
        for (first_row, name) in parts {
            let range = RowRange {
                weight,
                first_row: *first_row,
                bytes: &real().bytes(name),
            };
            self.uploader.upload((&self.card.stream, &range)).unwrap();
        }

        (buffer, weight)
    }

    /// Uploads a hyper-connection.
    fn upload(&self, (name, format): (&str, WeightFormat)) -> OnDevice {
        let full = format!("{PREFIX}{name}");
        let mixer = name == "hyper_connection_mixer";
        let mut parts = vec![(0, format!("{full}.input_mix_weight_down.weight"))];
        let shape = if mixer {
            HyperWeights::DOWN_OF_MIXER
        } else {
            parts.push((256, format!("{full}.block_inject_weight.weight")));
            HyperWeights::DOWN_AND_INJECT
        };
        let (down_buffer, down) = self.linear((shape, format, &parts));
        let up_parts = [(0, format!("{full}.input_mix_weight_up.weight"))];
        let (up_buffer, up) = self.linear((HyperWeights::UP, format, &up_parts));
        let norm = self
            .card
            .store(&real().bytes(&format!("{full}.hc_norm.weight")));
        OnDevice {
            weights: HyperWeights::new((down, up, norm.ptr())).unwrap(),
            _buffers: [down_buffer, up_buffer, norm],
        }
    }

    /// Reads `tokens` tokens and returns the block inputs, the injection weights and, with a pending
    /// residual, the updated streams. The scratch comes last: the normalized streams, then `a`.
    fn read(
        &self,
        (weights, streams, pending, tokens): (HyperWeights, &[u16], Option<[&[u16]; 2]>, usize),
    ) -> [Vec<u16>; 4] {
        let store = |values: &[u16]| self.card.store(values);
        let alloc = |values: usize| store(&vec![0x7fc0u16; values + 32]);
        let mut padded = streams[..tokens * WIDTH].to_vec();
        padded.extend([0x7fc0u16; 32]);
        let streams = store(&padded);
        let block = pending.map(|[output, injection]| {
            (
                store(&output[..tokens * HIDDEN]),
                store(&injection[..tokens * 4]),
            )
        });
        let (mixed, injection) = (alloc(tokens * HIDDEN), alloc(tokens * 4));
        let count = u32::try_from(tokens).unwrap();
        let scratch = alloc(scratch_bytes(count) / 2);
        let read = Read {
            weights,
            streams: streams.ptr(),
            pending: block.as_ref().map(|(output, injection)| Residual {
                output: output.ptr(),
                injection: injection.ptr(),
            }),
            mixed: mixed.ptr(),
            injection: injection.ptr(),
            scratch: scratch.ptr(),
            tokens: count,
        };
        self.kernels.read((&self.card.stream, &read)).unwrap();
        self.card.stream.sync().unwrap();
        [
            (streams, tokens * WIDTH),
            (mixed, tokens * HIDDEN),
            (injection, tokens * 4),
            (scratch, tokens * (WIDTH + 256)),
        ]
        .map(|(buffer, values)| {
            let mut all: Vec<u16> = fetch((&buffer, values + 32));
            assert!(
                all[values..].iter().all(|bits| *bits == 0x7fc0),
                "wrote past the end"
            );
            all.truncate(values);
            all
        })
    }
}

/// What the reference makes of some streams.
struct Expected {
    /// Block inputs, `[TOKENS, HIDDEN]`.
    mixed: Vec<f32>,
    /// Injection weights, `[TOKENS, 4]`, or nothing in the mixer.
    injection: Vec<f32>,
    /// Per block input, the summed magnitudes of its four gated streams over 4.
    mass: Vec<f32>,
}

/// Runs the reference.
fn expected((name, streams): (&str, &[f32])) -> Expected {
    let real = real();
    let full = format!("{PREFIX}{name}");
    let with_injection = name != "hyper_connection_mixer";
    let block = GatedResidual::load((&real.weights, &full, &real.shape, with_injection)).unwrap();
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
    let mut found = Expected {
        mixed: Vec::new(),
        injection: Vec::new(),
        mass: Vec::new(),
    };
    for token in vectors((streams, WIDTH)) {
        let out = block.forward(token);
        found.mixed.extend(out.mixed);
        found.injection.extend(out.injection);
        // Gates are at most 1, so the normalized magnitudes bound the gated ones.
        let normed = norm.apply(token);
        found.mass.extend((0..HIDDEN).map(|index| {
            let sum: f32 = vectors((&normed, HIDDEN))
                .map(|stream| stream[index].abs())
                .sum();
            sum / 4.0
        }));
    }

    found
}

/// How far values are from the reference.
#[derive(Default)]
struct Spread {
    /// Values compared.
    count: usize,
    /// Values one BF16 step away.
    one: usize,
    /// Values further away.
    more: usize,
    /// The largest error over the summed magnitudes of the terms.
    worst: f32,
}

impl Spread {
    /// Compares block inputs.
    fn mixed(&mut self, (label, actual, expected): (&str, &[u16], &Expected)) {
        let wanted = to_bf16(&expected.mixed);
        for (index, (bits, want)) in actual.iter().zip(&wanted).enumerate() {
            let error = (bf16_bits_to_f32(*bits) - bf16_bits_to_f32(*want)).abs();
            let mass = expected.mass[index];
            assert!(
                error <= mass / 128.0,
                "{label}: value {index} is {}, not {}",
                bf16_bits_to_f32(*bits),
                bf16_bits_to_f32(*want)
            );
            self.count += 1;
            self.worst = self.worst.max(error / mass.max(f32::MIN_POSITIVE));
            match ulps((*bits, *want)) {
                0 => {}
                1 => self.one += 1,
                _ => self.more += 1,
            }
        }
    }
}

#[test]
#[ignore = "needs both GPUs and the checkpoint"]
fn reads_match_the_reference_for_every_window_size() {
    let cards = hyper();
    let layers = LAYERS.iter().map(|layer| collect_layer(*layer));
    let reads = layers
        .chain([collect_final()])
        .flat_map(|found| found.hyper);
    for (name, streams) in reads {
        let want = expected((&name, &streams));
        let bits = to_bf16(&streams);
        let mut spread = Spread::default();
        let (mut weights_off, mut weights_seen) = (0, 0);
        for card in &cards {
            let on_device = card.upload((&name, WeightFormat::Bf16));
            for tokens in (1..=8).chain([TOKENS]) {
                let label = format!("{} {name} T={tokens}", card.card.name);
                let [_, mixed, injection, _] = card.read((on_device.weights, &bits, None, tokens));
                spread.mixed((&label, &mixed, &want));
                for (actual, value) in injection.iter().zip(to_bf16(&want.injection)) {
                    assert!(
                        ulps((*actual, value)) <= 1,
                        "{label}: {actual:#x} {value:#x}"
                    );
                    weights_off += usize::from(*actual != value);
                    weights_seen += 1;
                }
            }
        }

        println!(
            "{name}: {} block inputs, {} one step off, {} more, worst {:.5} of the terms; {weights_off} of {weights_seen} injection weights one step off",
            spread.count, spread.one, spread.more, spread.worst
        );
    }
}

/// `x * sigmoid(x)`.
fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// `1 / (1 + exp(-x))`.
fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

/// The matrix a format multiplies by: the weight, or its int8 codes times their row scales.
fn as_stored((matrix, format): (&Matrix, WeightFormat)) -> Matrix {
    let data = match format {
        WeightFormat::Bf16 => matrix.data.clone(),
        WeightFormat::Int8Rows => matrix
            .rows_iter()
            .flat_map(|row| {
                let scale = row.iter().fold(0f32, |most, value| most.max(value.abs())) / 127.0;
                row.iter()
                    .map(move |value| (value / scale).round_ties_even() * scale)
            })
            .collect(),
    };
    Matrix {
        rows: matrix.rows,
        cols: matrix.cols,
        data,
    }
}

/// Runs `check` for both formats.
fn for_each_format(check: &dyn Fn(WeightFormat)) {
    [WeightFormat::Bf16, WeightFormat::Int8Rows]
        .into_iter()
        .for_each(check);
}

/// Checks each launch against the reference arithmetic on the values the launch really read, so that
/// differences do not compound. This is what explains block inputs more than one step off.
#[test]
#[ignore = "needs both GPUs and the checkpoint"]
fn each_stage_matches_on_identical_inputs() {
    for_each_format(&check_stages);
}

/// Checks one token's injection weights, given what the reference makes of `inject(N)`: each must come
/// from that BF16 value or one next to it.
fn check_injection((name, raw, injection): (&str, &[f32], &[u16])) {
    let precision = Precision::Bf16;
    for (bits, actual) in to_bf16(raw).into_iter().zip(injection) {
        let near = [bits, bits.wrapping_sub(1), bits.wrapping_add(1)];
        let explained = near.iter().any(|bits| {
            let scaled = precision.round(bf16_bits_to_f32(*bits) / 4.0);
            let gate = precision.round(sigmoid(scaled));
            ulps((to_bf16(&[2.0 * gate])[0], *actual)) <= 1
        });
        assert!(explained, "{name}: injection weight {actual:#x}");
    }
}

/// Checks one token's `a`, given what the reference makes of `down(N)`: each value must come from that
/// BF16 value or one next to it. Returns how many do not equal the reference's.
fn check_low((name, raw, low): (&str, &[f32], &[f32])) -> usize {
    let precision = Precision::Bf16;
    let mut off = 0;
    for (bits, actual) in to_bf16(raw).into_iter().zip(to_bf16(low)) {
        let near = [bits, bits.wrapping_sub(1), bits.wrapping_add(1)].map(|bits| {
            let scaled = precision.round(bf16_bits_to_f32(bits) / 4.0);
            to_bf16(&[silu(scaled)])[0]
        });
        let explained = near.iter().any(|near| ulps((*near, actual)) <= 1);
        assert!(explained, "{name}: a is {actual:#x}, not {:#x}", near[0]);
        off += usize::from(near[0] != actual);
    }

    off
}

/// Checks every stage of every read in one format.
fn check_stages(format: WeightFormat) {
    let cards = hyper();
    let precision = Precision::Bf16;
    let layers = LAYERS.iter().map(|layer| collect_layer(*layer));
    for found in layers.chain([collect_final()]) {
        for (name, streams) in &found.hyper {
            let matrix = |part: &str| {
                let wanted = format!("{name}.{part}");
                let case = found.cases.iter().find(|case| case.name == wanted);
                case.map(|case| as_stored((&case.matrix, format)))
            };
            let (down, up) = (
                matrix("input_mix_weight_down").unwrap(),
                matrix("input_mix_weight_up").unwrap(),
            );
            let inject = matrix("block_inject_weight");
            let down_case = format!("{name}.input_mix_weight_down");
            let normed = &found
                .cases
                .iter()
                .find(|case| case.name == down_case)
                .unwrap()
                .inputs;
            for card in &cards {
                let on_device = card.upload((name, format));
                let [_, mixed, injection, scratch] =
                    card.read((on_device.weights, &to_bf16(streams), None, TOKENS));
                let (actual_normed, actual_low) = scratch.split_at(TOKENS * WIDTH);
                let widen = |bits: &[u16]| -> Vec<f32> {
                    bits.iter().map(|bits| bf16_bits_to_f32(*bits)).collect()
                };
                let (mut normed_off, mut raw_off, mut mixed_off, mut mixed_far) = (0, 0, 0, 0);
                for (actual, wanted) in actual_normed.iter().zip(to_bf16(normed)) {
                    assert!(
                        ulps((*actual, wanted)) <= 1,
                        "{name}: N {actual:#x} {wanted:#x}"
                    );
                    normed_off += usize::from(*actual != wanted);
                }

                let inputs = widen(actual_normed);
                let lows = widen(actual_low);
                for token in 0..TOKENS {
                    let input = &inputs[token * WIDTH..][..WIDTH];
                    let low = &lows[token * 256..][..256];
                    raw_off += check_low((name, &precision.linear((&down, input)), low));
                    if let Some(inject) = &inject {
                        let raw = precision.linear((inject, input));
                        check_injection((name, &raw, &injection[token * 4..][..4]));
                    }

                    // What one stream adds to `x` if `up(a)` is `bits`.
                    let term = |bits: u16, place: usize| {
                        let gate = precision.round(sigmoid(bf16_bits_to_f32(bits)));
                        precision.round(gate * input[place])
                    };
                    let raw = to_bf16(&precision.linear((&up, low)));
                    for index in 0..HIDDEN {
                        let places = [0, 1, 2, 3].map(|stream| stream * HIDDEN + index);
                        let sum: f32 = places.iter().map(|place| term(raw[*place], *place)).sum();
                        let wanted = to_bf16(&[sum / 4.0])[0];
                        let actual = mixed[token * HIDDEN + index];
                        let distance = ulps((actual, wanted));
                        mixed_off += usize::from(distance > 0);
                        mixed_far += usize::from(distance > 1);
                        // One step of `up(a)` moves a small gate by up to its own step, which is many
                        // steps of the gate: the sigmoid is an exponential there. Every stream may
                        // move by that, and a value next to a midpoint by one step more.
                        let moved: f32 = places
                            .iter()
                            .map(|place| {
                                let bits = raw[*place];
                                let base = term(bits, *place);
                                [bits.wrapping_sub(1), bits.wrapping_add(1)]
                                    .iter()
                                    .map(|near| (term(*near, *place) - base).abs())
                                    .fold(base.abs() / 128.0, f32::max)
                            })
                            .sum();
                        let [actual, wanted] = [actual, wanted].map(bf16_bits_to_f32);
                        let allowed = moved / 4.0 + wanted.abs() / 128.0;
                        assert!(
                            (actual - wanted).abs() <= allowed,
                            "{name}: x is {actual}, not {wanted}, allowed {allowed}"
                        );
                    }
                }

                println!(
                    "{} {name} {format:?}: N {normed_off} of {} off by one, a {raw_off} of {} off, x {mixed_off} of {} off, {mixed_far} by more than one",
                    card.card.name,
                    TOKENS * WIDTH,
                    TOKENS * 256,
                    TOKENS * HIDDEN
                );
            }
        }
    }
}

#[test]
#[ignore = "needs both GPUs and the checkpoint"]
fn a_pending_residual_equals_the_reference_and_a_separate_launch() {
    for layer in LAYERS {
        let found = collect_layer(layer);
        let residual = found.residual.unwrap();
        let name = format!("layers.{layer}.mlp_hyper_connection");
        let (streams, output) = (to_bf16(&residual.streams), to_bf16(&residual.output));
        let (injection, updated) = (to_bf16(&residual.injection), to_bf16(&residual.updated));
        for card in hyper() {
            let on_device = card.upload((&name, WeightFormat::Bf16));
            for tokens in (1..=8).chain([TOKENS]) {
                let label = format!("{} layer {layer} T={tokens}", card.card.name);
                let pending = Some([output.as_slice(), injection.as_slice()]);
                let fused = card.read((on_device.weights, &streams, pending, tokens));
                assert!(
                    fused[0] == updated[..tokens * WIDTH],
                    "{label}: residual differs"
                );
                let separate = card.read((on_device.weights, &updated, None, tokens));
                assert!(fused[1] == separate[1], "{label}: block input differs");
                assert!(fused[2] == separate[2], "{label}: injection weights differ");

                // The residual alone, in place.
                let buffer = card.card.store(&streams[..tokens * WIDTH]);
                let (output, injection) = (card.card.store(&output), card.card.store(&injection));
                let alone = Residual {
                    output: output.ptr(),
                    injection: injection.ptr(),
                };
                let count = u32::try_from(tokens).unwrap();
                card.kernels
                    .inject((&card.card.stream, buffer.ptr(), &alone, count))
                    .unwrap();
                card.card.stream.sync().unwrap();
                let alone: Vec<u16> = fetch((&buffer, tokens * WIDTH));
                assert!(
                    alone == updated[..tokens * WIDTH],
                    "{label}: residual alone differs"
                );
            }
        }
    }
}

#[test]
#[ignore = "needs both GPUs and the checkpoint"]
fn large_batches_equal_windows() {
    let streams = to_bf16(&real().streams(1)).repeat(8);
    let name = "layers.1.attn_hyper_connection";
    for card in hyper() {
        for format in [WeightFormat::Bf16, WeightFormat::Int8Rows] {
            let on_device = card.upload((name, format));
            let large = card.read((on_device.weights, &streams, None, 8 * TOKENS));
            let window = card.read((on_device.weights, &streams, None, 8));
            for token in 0..8 * TOKENS {
                // Tokens repeat every 16; the first 8 are the window.
                let place = token % TOKENS;
                if place < 8 {
                    assert_eq!(
                        large[1][token * HIDDEN..][..HIDDEN],
                        window[1][place * HIDDEN..][..HIDDEN]
                    );
                    assert_eq!(large[2][token * 4..][..4], window[2][place * 4..][..4]);
                }
            }
        }
    }
}

#[test]
#[ignore = "needs both GPUs"]
fn parameter_structs_have_the_compiled_sizes() {
    for card in hyper() {
        for (function, size) in card.kernels.param_sizes() {
            assert_eq!(function.param_bytes(), size, "{}", function.name());
        }
    }
}
