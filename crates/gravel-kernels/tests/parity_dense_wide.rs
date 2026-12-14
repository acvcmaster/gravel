//! Parity of the wide-tile products of prompt passes with the CPU reference and with the narrow kernels.
//!
//! `cargo test --release -p gravel-kernels --test parity_dense_wide -- --ignored --test-threads 1 --nocapture`
//!
//! The wide kernels sum the same chains of columns in the same order as the narrow ones, so every output has to have
//! the narrow kernel's bits, for every block shape. The CPU reference checks what both compute: plain products
//! against exact sums with the bound of `parity_dense.rs`, `(steps + 18) * 2^-24 * sum_k |w_k * x_k|`, and the finishes
//! (hyper-connection, gated unit) against their arithmetic applied to every BF16 value that such a sum may round to,
//! within one BF16 step for the device's `expf`.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(clippy::print_stdout, reason = "tests report what they compared")]

use gravel_kernels::dense::{
    Activations, DenseKernels, Linear, LinearShape, Output, Product, RowRange, Uploader,
    WeightFormat,
};
use gravel_kernels::dense_wide::{Finish, Tiles, WideKernels, WideLaunch};
use gravel_kernels::fixture::{Rng, bf16_bits_to_f32, f32_to_bf16_bits};
use gravel_kernels::hyper::{HyperKernels, HyperWeights, Read, scratch_bytes};
use gravel_kernels::moe::mailbox::MailboxLayout;
use gravel_kernels::moe::{
    MoeKernels, MoeLayer, MoeScratch, MoeTier, MoeUpload, MoeWeights, NOT_RESIDENT, SLOT_STRIDE,
};
use gravel_kernels::params::dense::DenseWideParams;
use gravel_kernels::params::moe::MoeParams;
use gravel_model::pack::{Pack, SectionKind};
use gravel_sys::cuda::{Context, Device, DeviceBuffer, DevicePtr, MappedHost, Stream};
use std::path::Path;

/// The unit roundoff of FP32.
const FP32_ROUNDOFF: f64 = 1.0 / 16_777_216.0;
/// Both formats.
const FORMATS: [WeightFormat; 2] = [WeightFormat::Bf16, WeightFormat::Int8Rows];
/// Token counts: one, an odd count inside a block, a chunk of the prompt path, and the most a launch takes.
const TOKEN_COUNTS: [u32; 4] = [1, 37, 512, 1024];
/// The plain products of a prompt pass, `[rows, cols]`: GDN input and output, QSA input, QSA output, the
/// hyper-connection's stacked `down`, its `up` as one matrix, and the shared expert's gate (and up) and down.
const PLAIN: [(u32, u32); 7] = [
    (12352, 2048),
    (2048, 4096),
    (9856, 2048),
    (260, 8192),
    (8192, 256),
    (512, 2048),
    (2048, 512),
];
/// Every 17th token and the last are checked against exact sums; all of them against the narrow kernels.
const SAMPLE: usize = 17;
/// Values of one token's streams.
const WIDTH: usize = 8192;
/// Values of one stream.
const HIDDEN: usize = 2048;

/// One card with every kernel the tests use.
struct Rig {
    /// The card's name.
    name: String,
    /// The context.
    context: Context,
    /// A stream.
    stream: Stream,
    /// Narrow products.
    dense: DenseKernels,
    /// Wide products, with the measured shapes.
    wide: WideKernels,
    /// Narrow reads.
    hyper: HyperKernels,
    /// The expert block.
    moe: MoeKernels,
    /// Stores weights.
    uploader: Uploader,
}

/// Opens every card the process sees.
fn rigs() -> Vec<Rig> {
    (0..gravel_sys::cuda::device_count().unwrap())
        .map(|ordinal| {
            let device = Device::get(ordinal).unwrap();
            let context = Context::new(&device).unwrap();
            let dense = DenseKernels::load(&context).unwrap();
            Rig {
                name: device.name().unwrap(),
                stream: context.stream().unwrap(),
                wide: WideKernels::load(&context).unwrap(),
                hyper: HyperKernels::load(&context).unwrap(),
                moe: MoeKernels::load(&context).unwrap(),
                uploader: Uploader::new((&context, &dense, 8 << 20)).unwrap(),
                dense,
                context,
            }
        })
        .collect()
}

/// Random BF16 values with a standard deviation of `scale`, as bits.
fn random((count, scale, seed): (usize, f32, u64)) -> Vec<u16> {
    let mut rng = Rng::new(seed);
    (0..count)
        .map(|_| f32_to_bf16_bits(rng.normal() * scale))
        .collect()
}

/// Little-endian bytes of BF16 bits.
fn bytes(bits: &[u16]) -> Vec<u8> {
    bits.iter().flat_map(|bits| bits.to_le_bytes()).collect()
}

/// Values of BF16 bits.
fn widen(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|bits| bf16_bits_to_f32(*bits)).collect()
}

/// The matrix a format really multiplies by, `[rows, cols]` in `f64`: the values, or their int8 codes times the
/// row scales.
#[expect(clippy::cast_possible_truncation, reason = "codes are clamped to i8")]
fn effective((bits, cols, format): (&[u16], usize, WeightFormat)) -> Vec<f64> {
    let values = widen(bits);
    match format {
        WeightFormat::Bf16 => values.iter().map(|value| f64::from(*value)).collect(),
        WeightFormat::Int8Rows => values
            .chunks_exact(cols)
            .flat_map(|row| {
                let scale = row.iter().fold(0f32, |most, value| most.max(value.abs())) / 127.0;
                row.iter().map(move |value| {
                    let code = match scale {
                        0.0 => 0,
                        _ => (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8,
                    };
                    f64::from(code) * f64::from(scale)
                })
            })
            .collect(),
    }
}

/// The exact sum of one row and one token, and the FP32 bound of a kernel's sum of it.
fn exact((row, token): (&[f64], &[f32])) -> (f64, f64) {
    let (sum, mass) = row
        .iter()
        .zip(token)
        .fold((0.0, 0.0), |(sum, mass), (w, x)| {
            let product = w * f64::from(*x);
            (sum + product, mass + product.abs())
        });
    #[expect(clippy::cast_precision_loss, reason = "column counts are small")]
    let steps = (row.len() / 16 + 18) as f64;
    (sum, steps * FP32_ROUNDOFF * mass)
}

/// Every BF16 value from the rounding of `low` to that of `high`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "rounding to BF16 is the point"
)]
fn bf16_between((low, high): (f64, f64)) -> Vec<f32> {
    let ordinal = |bits: u16| -> i32 {
        let magnitude = i32::from(bits & 0x7fff);
        if bits & 0x8000 == 0 {
            magnitude
        } else {
            -magnitude
        }
    };
    let bits = |ordinal: i32| -> u16 {
        let magnitude = u16::try_from(ordinal.unsigned_abs()).unwrap();
        if ordinal < 0 {
            magnitude | 0x8000
        } else {
            magnitude
        }
    };
    let (first, last) = (
        ordinal(f32_to_bf16_bits(low as f32)),
        ordinal(f32_to_bf16_bits(high as f32)),
    );
    (first..=last)
        .map(|at| bf16_bits_to_f32(bits(at)))
        .collect()
}

/// Rounds to BF16 and widens again.
fn round(value: f32) -> f32 {
    bf16_bits_to_f32(f32_to_bf16_bits(value))
}

/// `x * sigmoid(x)`.
fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// `1 / (1 + exp(-x))`.
fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

/// Whether BF16 `actual` lies within one step of the range of `candidates`.
fn within(candidates: &[f32], actual: u16) -> bool {
    let (low, high) = candidates
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), value| {
            (low.min(*value), high.max(*value))
        });
    let below = bf16_bits_to_f32(f32_to_bf16_bits(low)) - low.abs() / 128.0;
    let above = bf16_bits_to_f32(f32_to_bf16_bits(high)) + high.abs() / 128.0;
    let value = bf16_bits_to_f32(actual);
    below <= value && value <= above
}

/// How two outputs compare bit for bit: values that differ, and the largest difference.
#[derive(Default)]
struct Difference {
    /// Values compared.
    count: usize,
    /// Values whose bits differ.
    differing: usize,
    /// The largest absolute difference.
    largest: f64,
}

impl Difference {
    /// Adds a comparison of BF16 bits.
    fn bf16(&mut self, (actual, wanted): (&[u16], &[u16])) {
        assert_eq!(actual.len(), wanted.len());
        for (a, b) in actual.iter().zip(wanted) {
            self.count += 1;
            self.differing += usize::from(a != b);
            let gap = f64::from(bf16_bits_to_f32(*a)) - f64::from(bf16_bits_to_f32(*b));
            self.largest = self.largest.max(gap.abs());
        }
    }

    /// Adds a comparison of FP32 values.
    fn f32(&mut self, (actual, wanted): (&[f32], &[f32])) {
        assert_eq!(actual.len(), wanted.len());
        for (a, b) in actual.iter().zip(wanted) {
            self.count += 1;
            self.differing += usize::from(a.to_bits() != b.to_bits());
            self.largest = self.largest.max((f64::from(*a) - f64::from(*b)).abs());
        }
    }

    /// Prints and asserts bit equality.
    fn finish(&self, label: &str) {
        println!(
            "{label}: {} values, {} differ from the narrow kernel, largest difference {:e}",
            self.count, self.differing, self.largest
        );
        assert_eq!(self.differing, 0, "{label}");
    }
}

impl Rig {
    /// Allocates a buffer holding `data`.
    fn store<T: gravel_sys::cuda::Pod>(&self, data: &[T]) -> DeviceBuffer {
        let buffer = self.context.alloc(size_of_val(data).max(16)).unwrap();
        buffer.write((0, data)).unwrap();
        buffer
    }

    /// Reads `count` values from the start of a buffer.
    fn fetch<T: gravel_sys::cuda::Pod + Default>(
        &self,
        (buffer, count): (&DeviceBuffer, usize),
    ) -> Vec<T> {
        self.stream.sync().unwrap();
        let mut out = vec![T::default(); count];
        buffer.read((0, out.as_mut_slice())).unwrap();
        out
    }

    /// Uploads row-major BF16 parts stacked into one weight. The buffer keeps it alive.
    fn upload(
        &self,
        (cols, parts, format): (u32, &[&[u8]], WeightFormat),
    ) -> (DeviceBuffer, Linear) {
        let rows: usize = parts
            .iter()
            .map(|part| part.len() / (cols as usize * 2))
            .sum();
        let shape = LinearShape {
            rows: u32::try_from(rows).unwrap(),
            cols,
        };
        let buffer = self.context.alloc(shape.device_bytes(format)).unwrap();
        let weight = Linear::at((buffer.ptr(), shape, format)).unwrap();
        let mut first_row = 0;
        for part in parts {
            let range = RowRange {
                weight,
                first_row,
                bytes: part,
            };
            self.uploader.upload((&self.stream, &range)).unwrap();
            first_row += u32::try_from(part.len() / (cols as usize * 2)).unwrap();
        }

        (buffer, weight)
    }

    /// Runs a product narrow, then wide with the measured shape and with every shape, into FP32 and into BF16.
    /// Returns the narrow outputs, after checking that every wide one has their bits.
    fn compare_product(
        &self,
        (label, weight, inputs, tokens): (&str, Linear, &DeviceBuffer, u32),
    ) -> (Vec<f32>, Vec<u16>) {
        let count = tokens as usize * weight.shape().rows as usize;
        let f32_out = self.store(&vec![f32::NAN; count + 64]);
        let bf16_out = self.store(&vec![0x7fc0u16; count + 64]);
        let run = |tiles: Option<Option<Tiles>>| -> (Vec<f32>, Vec<u16>) {
            for output in [Output::F32(f32_out.ptr()), Output::Bf16(bf16_out.ptr())] {
                let product = Product {
                    weight,
                    inputs: Activations::Bf16(inputs.ptr()),
                    output,
                    tokens,
                };
                match tiles {
                    None => self.dense.product((&self.stream, &product)).unwrap(),
                    Some(tiles) => self
                        .wide
                        .product_with((&self.stream, &product, tiles))
                        .unwrap(),
                }
            }

            let wide: Vec<f32> = self.fetch((&f32_out, count + 64));
            let narrow: Vec<u16> = self.fetch((&bf16_out, count + 64));
            assert!(
                wide[count..].iter().all(|value| value.is_nan()),
                "{label}: past the end"
            );
            assert!(
                narrow[count..].iter().all(|bits| *bits == 0x7fc0),
                "{label}: past the end"
            );
            f32_out
                .write((0, vec![f32::NAN; count].as_slice()))
                .unwrap();
            bf16_out
                .write((0, vec![0x7fc0u16; count].as_slice()))
                .unwrap();
            (wide[..count].to_vec(), narrow[..count].to_vec())
        };
        let want = run(None);
        let shapes = std::iter::once(None).chain(Tiles::ALL.map(Some));
        let mut difference = Difference::default();
        for tiles in shapes {
            let got = run(Some(tiles));
            difference.f32((&got.0, &want.0));
            difference.bf16((&got.1, &want.1));
        }

        difference.finish(&format!("{} {label} T={tokens}", self.name));
        want
    }
}

/// A product's outputs, FP32 and BF16.
type Outputs<'a> = (&'a [f32], &'a [u16]);

/// Checks sampled outputs of a product against exact sums: FP32 within the bound, BF16 the rounding of a value
/// within it.
#[expect(
    clippy::cast_possible_truncation,
    reason = "comparing after rounding is the point"
)]
fn check_exact(
    (label, weights, cols, inputs, outputs): (&str, &[f64], usize, &[f32], Outputs<'_>),
) {
    let rows = weights.len() / cols;
    let tokens = inputs.len() / cols;
    let sampled = (0..tokens).filter(|token| token % SAMPLE == 0 || *token + 1 == tokens);
    for token in sampled {
        let input = &inputs[token * cols..][..cols];
        for (row, line) in weights.chunks_exact(cols).enumerate() {
            let (sum, bound) = exact((line, input));
            let at = token * rows + row;
            let value = f64::from(outputs.0[at]);
            assert!(
                (value - sum).abs() <= bound,
                "{label}: [{token}, {row}] is {value}, not {sum}"
            );
            let rounded = bf16_bits_to_f32(outputs.1[at]);
            let (low, high) = (round((sum - bound) as f32), round((sum + bound) as f32));
            assert!(
                low <= rounded && rounded <= high,
                "{label}: [{token}, {row}] is {rounded}, not {sum}"
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn products_match_the_exact_sums_and_the_narrow_kernels_on_every_prompt_shape() {
    for rig in rigs() {
        for (index, (rows, cols)) in PLAIN.iter().enumerate() {
            let seed = u64::try_from(index).unwrap();
            let weights = random((*rows as usize * *cols as usize, 0.03, seed));
            for format in FORMATS {
                let (_buffer, weight) = rig.upload((*cols, &[&bytes(&weights)], format));
                let matrix = effective((&weights, *cols as usize, format));
                for tokens in TOKEN_COUNTS {
                    let inputs = random((tokens as usize * *cols as usize, 1.0, seed + 100));
                    let on_card = rig.store(&inputs);
                    let label = format!("[{rows}, {cols}] {format:?}");
                    let (wide, narrow) = rig.compare_product((&label, weight, &on_card, tokens));
                    let values = widen(&inputs);
                    check_exact((&label, &matrix, *cols as usize, &values, (&wide, &narrow)));
                }
            }
        }
    }
}

/// One hyper-connection on a card, from random weights or the pack's.
struct OnCard {
    /// The weights.
    weights: HyperWeights,
    /// Their memory.
    _memory: Vec<DeviceBuffer>,
    /// `down` and `inject` as stored, `f64 [rows, 8192]`.
    down: Vec<f64>,
    /// `up` as stored, `f64 [8192, 256]`.
    up: Vec<f64>,
}

impl Rig {
    /// Uploads a hyper-connection from row-major BF16 bits: `down` (with `inject` stacked) and `up` and the norm.
    fn hyper_weights(
        &self,
        (down, up, norm, format): (&[u16], &[u16], &[u16], WeightFormat),
    ) -> OnCard {
        let (down_memory, down_weight) = self.upload((8192, &[&bytes(down)], format));
        let (up_memory, up_weight) = self.upload((256, &[&bytes(up)], format));
        let norm_memory = self.store(norm);
        OnCard {
            weights: HyperWeights::new((down_weight, up_weight, norm_memory.ptr())).unwrap(),
            _memory: vec![down_memory, up_memory, norm_memory],
            down: effective((down, 8192, format)),
            up: effective((up, 256, format)),
        }
    }

    /// Runs a read narrow, then wide with the measured shape and with every shape, and checks that every wide one
    /// gives the narrow one's block input, injection weights, normalized streams and `a`. Returns the narrow ones.
    fn compare_read(
        &self,
        (label, hyper, streams, tokens): (&str, &OnCard, &[u16], u32),
    ) -> [Vec<u16>; 3] {
        let streams_on_card = self.store(streams);
        let t = tokens as usize;
        let mixed = self.store(&vec![0x7fc0u16; t * HIDDEN]);
        let injection = self.store(&vec![0x7fc0u16; t * 4]);
        let scratch = self.context.alloc(scratch_bytes(tokens)).unwrap();
        let read = Read {
            weights: hyper.weights,
            streams: streams_on_card.ptr(),
            pending: None,
            mixed: mixed.ptr(),
            injection: injection.ptr(),
            scratch: scratch.ptr(),
            tokens,
        };
        let is_mixer = hyper.down.len() == 256 * WIDTH;
        let run = |wide: Option<&WideKernels>| -> [Vec<u16>; 3] {
            match wide {
                None => self.hyper.read((&self.stream, &read)).unwrap(),
                Some(wide) => self.hyper.read_wide((&self.stream, &read, wide)).unwrap(),
            }

            let out = [
                self.fetch((&mixed, t * HIDDEN)),
                if is_mixer {
                    Vec::new()
                } else {
                    self.fetch((&injection, t * 4))
                },
                self.fetch((&scratch, t * (WIDTH + 256))),
            ];
            mixed
                .write((0, vec![0x7fc0u16; t * HIDDEN].as_slice()))
                .unwrap();
            injection
                .write((0, vec![0x7fc0u16; t * 4].as_slice()))
                .unwrap();
            out
        };
        let want = run(None);
        let forced: Vec<WideKernels> = Tiles::ALL
            .iter()
            .map(|tiles| self.wide.forcing(*tiles))
            .collect();
        let mut difference = Difference::default();
        for wide in std::iter::once(&self.wide).chain(&forced) {
            let got = run(Some(wide));
            for (got, want) in got.iter().zip(&want) {
                difference.bf16((got, want));
            }
        }

        difference.finish(&format!("{} {label} T={tokens}", self.name));
        want
    }
}

/// Checks a read's `a`, injection weights and block input against the reference arithmetic on the exact sums of
/// the normalized streams and `a` that the card computed.
fn check_read((label, hyper, outputs): (&str, &OnCard, &[Vec<u16>; 3])) {
    let [mixed, injection, scratch] = outputs;
    let tokens = mixed.len() / HIDDEN;
    let (normed, low) = scratch.split_at(tokens * WIDTH);
    let (normed, low) = (widen(normed), widen(low));
    for token in (0..tokens).filter(|token| token % SAMPLE == 0 || *token + 1 == tokens) {
        let input = &normed[token * WIDTH..][..WIDTH];
        for (row, line) in hyper.down.as_chunks::<WIDTH>().0.iter().enumerate() {
            let (sum, bound) = exact((line, input));
            let raws: Vec<f32> = bf16_between((sum - bound, sum + bound))
                .iter()
                .map(|value| round(value * 0.25))
                .collect();
            let (candidates, actual): (Vec<f32>, u16) = if row < 256 {
                let candidates = raws.iter().map(|raw| round(silu(*raw))).collect();
                (candidates, f32_to_bf16_bits(low[token * 256 + row]))
            } else {
                let candidates = raws.iter().map(|raw| 2.0 * round(sigmoid(*raw))).collect();
                (candidates, injection[token * 4 + row - 256])
            };
            assert!(
                within(&candidates, actual),
                "{label}: down [{token}, {row}]"
            );
        }

        let a = &low[token * 256..][..256];
        for index in 0..HIDDEN {
            // The range of each stream's term over the values its sum may round to.
            let (low_sum, high_sum) =
                (0..4).fold((0.0f32, 0.0f32), |(low_sum, high_sum), stream| {
                    let row = stream * HIDDEN + index;
                    let (sum, bound) = exact((&hyper.up[row * 256..][..256], a));
                    let terms: Vec<f32> = bf16_between((sum - bound, sum + bound))
                        .iter()
                        .map(|raw| round(round(sigmoid(*raw)) * input[row]))
                        .collect();
                    let least = terms.iter().copied().fold(f32::INFINITY, f32::min);
                    let most = terms.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    (low_sum + least, high_sum + most)
                });
            let candidates = [low_sum * 0.25, high_sum * 0.25];
            assert!(
                within(&candidates, mixed[token * HIDDEN + index]),
                "{label}: x [{token}, {index}]"
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn hyper_reads_match_the_reference_and_the_narrow_kernels() {
    for rig in rigs() {
        for (rows, name) in [(260usize, "read"), (256, "final mixer")] {
            let down = random((rows * WIDTH, 0.01, 1));
            let up = random((WIDTH * 256, 0.05, 2));
            let norm = random((WIDTH, 0.1, 3));
            for format in FORMATS {
                let hyper = rig.hyper_weights((&down, &up, &norm, format));
                for tokens in TOKEN_COUNTS {
                    let streams = random((tokens as usize * WIDTH, 1.0, 4));
                    let label = format!("{name} {format:?}");
                    let outputs = rig.compare_read((&label, &hyper, &streams, tokens));
                    check_read((&label, &hyper, &outputs));
                }
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_gated_unit_matches_the_reference_on_every_shape() {
    for rig in rigs() {
        let (gate, up) = (random((512 * 2048, 0.03, 5)), random((512 * 2048, 0.03, 6)));
        for format in FORMATS {
            let (_memory, stacked) = rig.upload((2048, &[&bytes(&gate), &bytes(&up)], format));
            let part = LinearShape {
                rows: 512,
                cols: 2048,
            };
            // The stacked weight is one weight of 1,024 rows, so its scales follow all of its tiles.
            let part_bytes = part.device_bytes(format)
                - match format {
                    WeightFormat::Bf16 => 0,
                    WeightFormat::Int8Rows => 512 * 4,
                };
            let (gate_matrix, up_matrix) = (
                effective((&gate, 2048, format)),
                effective((&up, 2048, format)),
            );
            for tokens in TOKEN_COUNTS {
                let t = tokens as usize;
                let inputs = random((t * 2048, 1.0, 7));
                let on_card = rig.store(&inputs);
                let hidden = rig.store(&vec![0x7fc0u16; t * 512]);
                let params = DenseWideParams {
                    weights: stacked.tiles().0,
                    scales: stacked.scales().0,
                    inputs: on_card.ptr().0,
                    output_bf16: hidden.ptr().0,
                    part_bytes: part_bytes as u64,
                    rows: 512,
                    cols: 2048,
                    tokens,
                    share: 512,
                    part_scales: 512,
                    ..DenseWideParams::default()
                };
                let values = widen(&inputs);
                for tiles in std::iter::once(None).chain(Tiles::ALL.map(Some)) {
                    let launch = WideLaunch {
                        finish: Finish::Gated,
                        format,
                        tiles,
                        params,
                    };
                    rig.wide.launch((&rig.stream, &launch)).unwrap();
                    let got: Vec<u16> = rig.fetch((&hidden, t * 512));
                    for token in (0..t).filter(|token| token % SAMPLE == 0 || token + 1 == t) {
                        let input = &values[token * 2048..][..2048];
                        for row in 0..512 {
                            let (g, g_bound) = exact((&gate_matrix[row * 2048..][..2048], input));
                            let (u, u_bound) = exact((&up_matrix[row * 2048..][..2048], input));
                            let candidates: Vec<f32> = bf16_between((g - g_bound, g + g_bound))
                                .iter()
                                .flat_map(|g| {
                                    bf16_between((u - u_bound, u + u_bound))
                                        .into_iter()
                                        .map(move |u| round(silu(*g)) * u)
                                })
                                .collect();
                            assert!(
                                within(&candidates, got[token * 512 + row]),
                                "{} {format:?} {tiles:?} T={tokens}: [{token}, {row}]",
                                rig.name
                            );
                        }
                    }
                }
            }

            println!(
                "{} gated {format:?}: every shape within the reference",
                rig.name
            );
        }
    }
}

/// The expert block of one layer on a card, with every routed expert missing, so that its output is the shared
/// expert's alone and the host never answers.
struct Block {
    /// The layer's dense weights.
    layer: MoeLayer,
    /// One slot, never used.
    slots: DeviceBuffer,
    /// The residency row: nothing resident.
    residency: DeviceBuffer,
    /// The window number.
    window: DeviceBuffer,
    /// The mailbox.
    host: MappedHost,
    /// Scratch.
    scratch: MoeScratch,
    /// Input.
    x: DeviceBuffer,
    /// Output.
    y: DeviceBuffer,
}

/// The block's rows.
const BLOCK_ROWS: usize = 512;

impl Rig {
    /// Loads a block.
    fn block(&self, (weights, format, inputs): (&MoeWeights<'_>, WeightFormat, &[u16])) -> Block {
        let upload = MoeUpload {
            context: &self.context,
            stream: &self.stream,
            uploader: &self.uploader,
            format,
        };
        let layout = MailboxLayout::new(BLOCK_ROWS);
        let host = self.context.alloc_mapped_host(layout.stride()).unwrap();
        host.view()
            .write((0, vec![0u8; layout.stride()].as_slice()))
            .unwrap();
        Block {
            layer: MoeLayer::upload_as(&upload, (0, weights)).unwrap(),
            slots: self.context.alloc(SLOT_STRIDE).unwrap(),
            residency: self.store(&[NOT_RESIDENT; 256]),
            window: self.store(&[1u32]),
            host,
            scratch: MoeScratch::new(&self.context, BLOCK_ROWS).unwrap(),
            x: self.store(inputs),
            y: self.store(&vec![0x7fc0u16; BLOCK_ROWS * HIDDEN]),
        }
    }

    /// Runs the block, with the shared expert on the wide tiles or not, and returns its output and the shared
    /// expert's hidden values.
    fn run_block(&self, (block, wide): (&Block, Option<&WideKernels>)) -> [Vec<u16>; 2] {
        let mailboxes = self.context.device_pointer(block.host.view()).unwrap();
        let tier = MoeTier {
            slots: &block.slots,
            residency: &block.residency,
            window: &block.window,
            mailboxes,
            layout: MailboxLayout::new(BLOCK_ROWS),
            timeout_ns: 1000,
        };
        let window = gravel_kernels::moe::MoeWindow {
            x: block.x.ptr(),
            y: block.y.ptr(),
            report: DevicePtr::NULL,
            partial: DevicePtr::NULL,
            rows: u32::try_from(BLOCK_ROWS).unwrap(),
        };
        let mut params: MoeParams =
            MoeKernels::params((&block.layer, &block.scratch, &tier, &window)).unwrap();
        if let Some(wide) = wide {
            wide.shared_expert((&self.stream, &params)).unwrap();
            params.shared_gate_weights = 0;
            params.shared_up_weights = 0;
            params.shared_down_weights = 0;
        }

        self.moe.forward((&self.stream, &params)).unwrap();
        let y = self.fetch((&block.y, BLOCK_ROWS * HIDDEN));
        block
            .y
            .write((0, vec![0x7fc0u16; BLOCK_ROWS * HIDDEN].as_slice()))
            .unwrap();
        let trace = block.scratch.read_trace().unwrap();
        [y, trace.shared_hidden]
    }

    /// Runs a block narrow and wide with every shape, and checks that the output and hidden values have the same
    /// bits.
    fn compare_block(&self, (label, block): (&str, &Block)) {
        let want = self.run_block((block, None));
        let forced: Vec<WideKernels> = Tiles::ALL
            .iter()
            .map(|tiles| self.wide.forcing(*tiles))
            .collect();
        let mut difference = Difference::default();
        for wide in std::iter::once(&self.wide).chain(&forced) {
            let got = self.run_block((block, Some(wide)));
            difference.bf16((&got[0], &want[0]));
            difference.bf16((&got[1], &want[1]));
        }

        difference.finish(&format!("{} {label}", self.name));
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_shared_expert_gives_the_bits_of_the_expert_kernels() {
    let tensors = [
        random((256 * 2048, 0.03, 8)),
        random((512 * 2048, 0.03, 9)),
        random((512 * 2048, 0.03, 10)),
        random((2048 * 512, 0.03, 11)),
        random((2048, 0.03, 12)),
    ];
    let [router, gate, up, down, switch] = tensors.each_ref().map(|bits| bytes(bits));
    let weights = MoeWeights {
        router: &router,
        shared_gate: &gate,
        shared_up: &up,
        shared_down: &down,
        shared_switch: &switch,
    };
    let inputs = random((BLOCK_ROWS * HIDDEN, 1.0, 13));
    for rig in rigs() {
        for format in FORMATS {
            let block = rig.block((&weights, format, &inputs));
            rig.compare_block((&format!("random block {format:?}"), &block));
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn parameter_structs_have_the_compiled_sizes() {
    for rig in rigs() {
        for (function, size) in rig.wide.param_sizes() {
            assert_eq!(function.param_bytes(), size, "{}", function.name());
        }
    }
}

/// The pack: `GRAVEL_TEST_PACK` in `models/`, or the default name.
fn open_pack() -> Pack {
    let name =
        std::env::var("GRAVEL_TEST_PACK").unwrap_or_else(|_| "qwen4-35b-a3b.gravel".to_owned());
    Pack::open(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models")
            .join(name),
    )
    .unwrap()
}

/// Reads a BF16 tensor of the text decoder as bits.
fn tensor((pack, name): (&Pack, &str)) -> Vec<u16> {
    let name = format!("model.language_model.{name}");
    let location = pack.tensor((SectionKind::Dense, &name)).unwrap();
    let mut raw = vec![0u8; usize::try_from(location.range.length).unwrap()];
    pack.read((location.range.offset, &mut raw)).unwrap();
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect()
}

#[test]
#[ignore = "needs a GPU and the pack (GRAVEL_TEST_PACK=qwen4-35b-a3b.v2.gravel)"]
fn real_weights_give_the_bits_of_the_narrow_kernels() {
    let pack = open_pack();
    for rig in rigs() {
        for format in FORMATS {
            // A GDN layer, the PLE layer, a QSA layer and the last one, which is QSA too.
            for layer in [0usize, 1, 3, 39] {
                let prefix = format!("layers.{layer}");
                let read = |suffix: &str| bytes(&tensor((&pack, &format!("{prefix}.{suffix}"))));
                let products: Vec<(&str, Vec<Vec<u8>>, u32)> = if (layer + 1) % 4 == 0 {
                    let input = ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"]
                        .map(|name| read(&format!("self_attn.{name}.weight")));
                    vec![
                        ("qsa input", input.to_vec(), 2048),
                        ("qsa output", vec![read("self_attn.o_proj.weight")], 4096),
                    ]
                } else {
                    let input = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"]
                        .map(|name| read(&format!("linear_attn.{name}.weight")));
                    vec![
                        ("gdn input", input.to_vec(), 2048),
                        (
                            "gdn output",
                            vec![read("linear_attn.out_proj.weight")],
                            4096,
                        ),
                    ]
                };
                for (name, parts, cols) in &products {
                    let parts: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
                    let (_memory, weight) = rig.upload((*cols, &parts, format));
                    for tokens in [37, 512] {
                        let inputs =
                            rig.store(&random((tokens as usize * *cols as usize, 1.0, 20)));
                        let label = format!("layer {layer} {name} {format:?}");
                        rig.compare_product((&label, weight, &inputs, tokens));
                    }
                }

                for mix in ["attn_hyper_connection", "mlp_hyper_connection"] {
                    let part = |name: &str| tensor((&pack, &format!("{prefix}.{mix}.{name}")));
                    let mut down = part("input_mix_weight_down.weight");
                    down.extend(part("block_inject_weight.weight"));
                    let (up, norm) = (part("input_mix_weight_up.weight"), part("hc_norm.weight"));
                    let hyper = rig.hyper_weights((&down, &up, &norm, format));
                    for tokens in [37, 512] {
                        let streams = random((tokens as usize * WIDTH, 1.0, 21));
                        rig.compare_read((
                            &format!("layer {layer} {mix} {format:?}"),
                            &hyper,
                            &streams,
                            tokens,
                        ));
                    }
                }

                let mlp = |name: &str| read(&format!("mlp.{name}.weight"));
                let (router, gate, up, down, switch) = (
                    mlp("gate"),
                    mlp("shared_expert.gate_proj"),
                    mlp("shared_expert.up_proj"),
                    mlp("shared_expert.down_proj"),
                    mlp("shared_expert_gate"),
                );
                let weights = MoeWeights {
                    router: &router,
                    shared_gate: &gate,
                    shared_up: &up,
                    shared_down: &down,
                    shared_switch: &switch,
                };
                let block = rig.block((&weights, format, &random((BLOCK_ROWS * HIDDEN, 1.0, 22))));
                rig.compare_block((&format!("layer {layer} shared expert {format:?}"), &block));
            }

            let part = |name: &str| tensor((&pack, &format!("hyper_connection_mixer.{name}")));
            let hyper = rig.hyper_weights((
                &part("input_mix_weight_down.weight"),
                &part("input_mix_weight_up.weight"),
                &part("hc_norm.weight"),
                format,
            ));
            let streams = random((512 * WIDTH, 1.0, 23));
            rig.compare_read((&format!("final mixer {format:?}"), &hyper, &streams, 512));
        }
    }
}
