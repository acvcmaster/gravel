//! Times the dense products of a prompt chunk with the narrow kernels and with every block shape of the wide ones.
//!
//! `cargo run --release -p gravel-kernels --example bench_dense_wide -- [TOKENS]`, 512 tokens by default, on device 0.
//! Each case cycles through enough copies of its weights to exceed 192 MiB, so that weights come from device memory
//! as in a prompt pass, where every layer has its own. Each figure is the median of 9 passes timed by events, in
//! microseconds per launch. The hyper-connection's figures are whole reads, norm included, as the narrow read cannot
//! be timed without it. The shared expert has no narrow figure: it runs inside the expert kernels.

#![allow(clippy::unwrap_used, reason = "a measurement tool fails by panicking")]

use gravel_kernels::dense::{
    Activations, DenseKernels, Linear, LinearShape, Output, Product, WeightFormat,
};
use gravel_kernels::dense_wide::{Finish, Tiles, WideKernels, WideLaunch};
use gravel_kernels::fixture::Rng;
use gravel_kernels::hyper::{HyperKernels, HyperWeights, Read, scratch_bytes};
use gravel_kernels::params::dense::DenseWideParams;
use gravel_sys::cuda::{Context, Device, DeviceBuffer, Stream};
use std::io::Write as _;

/// Bytes of weights cycled through at least.
const WORKING_SET: usize = 192 << 20;
/// Timed passes per figure.
const PASSES: usize = 9;
/// The plain products of a prompt chunk: GDN input, GDN and QSA output, QSA input, shared expert down.
const PLAIN: [(u32, u32); 4] = [(12352, 2048), (2048, 4096), (9856, 2048), (2048, 512)];

/// Writes one line to stdout.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*).unwrap()
    };
}

/// One card and its buffers.
struct Bench {
    /// Context, for events.
    context: Context,
    /// A stream.
    stream: Stream,
    /// Narrow products.
    dense: DenseKernels,
    /// Narrow reads.
    hyper: HyperKernels,
    /// Wide products.
    wide: WideKernels,
    /// The same, forced to each shape of [`Tiles::ALL`].
    each: Vec<WideKernels>,
    /// Weight bytes, random and finite.
    weights: DeviceBuffer,
    /// Activations and scratch, random and finite.
    inputs: DeviceBuffer,
    /// Outputs.
    output: DeviceBuffer,
}

/// What a launch is.
#[derive(Clone, Copy, Debug)]
enum Case {
    /// A plain product.
    Plain(LinearShape),
    /// A hyper-connection read.
    Read,
    /// A hyper-connection's `down` and `inject` alone, wide only.
    Down,
    /// A hyper-connection's `up` and mean alone, wide only.
    Up,
    /// The shared expert's gate, up and gated unit.
    Gated,
}

/// Fills a buffer with BF16 values of moderate size, which are also any int8 codes.
fn fill((buffer, seed): (&DeviceBuffer, u64)) {
    let mut rng = Rng::new(seed);
    let values: Vec<u16> = (0..buffer.len() / 2)
        .map(|_| gravel_kernels::fixture::f32_to_bf16_bits(rng.normal() * 0.05))
        .collect();
    buffer.write((0, values.as_slice())).unwrap();
}

impl Bench {
    /// Opens device 0.
    fn open() -> Self {
        let device = Device::get(0).unwrap();
        let context = Context::new(&device).unwrap();
        let weights = context.alloc(WORKING_SET + (64 << 20)).unwrap();
        let inputs = context.alloc(64 << 20).unwrap();
        let output = context.alloc(64 << 20).unwrap();
        fill((&weights, 1));
        fill((&inputs, 2));
        say!("{}", device.name().unwrap());
        let wide = WideKernels::load(&context).unwrap();
        Self {
            stream: context.stream().unwrap(),
            dense: DenseKernels::load(&context).unwrap(),
            hyper: HyperKernels::load(&context).unwrap(),
            each: Tiles::ALL
                .iter()
                .map(|tiles| wide.forcing(*tiles))
                .collect(),
            wide,
            weights,
            inputs,
            output,
            context,
        }
    }

    /// The kernels forced to `tiles`, or with their own choice for [`AUTO`].
    fn forced(&self, tiles: Tiles) -> &WideKernels {
        match Tiles::ALL.iter().position(|each| *each == tiles) {
            Some(index) => &self.each[index],
            None => &self.wide,
        }
    }

    /// Queues one launch of `case` on copy `copy` of its weights, narrow with `None`, the measured best with
    /// [`AUTO`].
    fn launch(
        &self,
        (case, format, copy, tiles, tokens): (Case, WeightFormat, usize, Option<Tiles>, u32),
    ) {
        let stride = case_bytes((case, format)).next_multiple_of(256);
        let base = self.weights.ptr().offset(copy * stride);
        let stream = &self.stream;
        match case {
            Case::Plain(shape) => {
                let product = Product {
                    weight: Linear::at((base, shape, format)).unwrap(),
                    inputs: Activations::Bf16(self.inputs.ptr()),
                    output: Output::Bf16(self.output.ptr()),
                    tokens,
                };
                match tiles {
                    None => self.dense.product((stream, &product)).unwrap(),
                    Some(tiles) => self
                        .wide
                        .product_with((stream, &product, chosen(tiles)))
                        .unwrap(),
                }
            }
            Case::Read => {
                let down = Linear::at((base, HyperWeights::DOWN_AND_INJECT, format)).unwrap();
                let up_at = base.offset(HyperWeights::DOWN_AND_INJECT.device_bytes(format));
                let up = Linear::at((up_at, HyperWeights::UP, format)).unwrap();
                let norm = up_at.offset(HyperWeights::UP.device_bytes(format));
                let read = Read {
                    weights: HyperWeights::new((down, up, norm)).unwrap(),
                    streams: self.inputs.ptr(),
                    pending: None,
                    mixed: self.output.ptr(),
                    injection: self.output.ptr().offset(8 << 20),
                    scratch: self.output.ptr().offset(16 << 20),
                    tokens,
                };
                match tiles {
                    None => self.hyper.read((stream, &read)).unwrap(),
                    Some(tiles) => self
                        .hyper
                        .read_wide((stream, &read, self.forced(tiles)))
                        .unwrap(),
                }
            }
            Case::Down | Case::Up | Case::Gated => {
                let launch = WideLaunch {
                    finish: match case {
                        Case::Down => Finish::HyperDown,
                        Case::Up => Finish::HyperUp,
                        Case::Plain(_) | Case::Read | Case::Gated => Finish::Gated,
                    },
                    format,
                    tiles: tiles.and_then(chosen),
                    params: self.alone((case, base, format, tokens)),
                };
                self.wide.launch((stream, &launch)).unwrap();
            }
        }
    }

    /// The parameters of a launch of `down`, `up` or the gated unit alone, on weights at `base`.
    fn alone(
        &self,
        (case, base, format, tokens): (Case, gravel_sys::cuda::DevicePtr, WeightFormat, u32),
    ) -> DenseWideParams {
        let (rows, cols, chain, parts) = match case {
            Case::Down => (260, 8192, 256, 1),
            Case::Up => (2048, 256, 256, 4),
            Case::Plain(_) | Case::Read | Case::Gated => (512, 2048, 512, 2),
        };
        let matrix = LinearShape { rows, cols };
        let weight = Linear::at((base, matrix, format)).unwrap();
        let part_bytes = matrix.device_bytes(format) as u64;
        DenseWideParams {
            weights: weight.tiles().0,
            scales: weight.scales().0,
            inputs: self.inputs.ptr().0,
            output_bf16: self.output.ptr().0,
            extra: self.inputs.ptr().offset(32 << 20).0,
            part_bytes: if parts == 1 { 0 } else { part_bytes },
            rows,
            cols,
            tokens,
            share: chain,
            part_scales: u32::try_from(part_bytes / 4).unwrap(),
            ..DenseWideParams::default()
        }
    }

    /// The median time of one launch in microseconds.
    fn time(&self, (case, format, tiles, tokens): (Case, WeightFormat, Option<Tiles>, u32)) -> f64 {
        let stride = case_bytes((case, format)).next_multiple_of(256);
        let copies = (WORKING_SET / stride).max(1);
        let launches = copies.max(8);
        let run = || {
            (0..launches)
                .for_each(|index| self.launch((case, format, index % copies, tiles, tokens)));
        };
        run();
        let mut samples: Vec<f64> = (0..PASSES)
            .map(|_| {
                let (start, end) = (self.context.event().unwrap(), self.context.event().unwrap());
                start.record(&self.stream).unwrap();
                run();
                end.record(&self.stream).unwrap();
                end.wait().unwrap();
                f64::from(end.elapsed_ms_since(&start).unwrap()) * 1000.0
                    / f64::from(u32::try_from(launches).unwrap())
            })
            .collect();
        samples.sort_by(f64::total_cmp);
        samples[PASSES / 2]
    }
}

/// Stands for the kernels' own choice of shape.
const AUTO: Tiles = Tiles::new((0, 0));

/// The shape to ask for: none for [`AUTO`].
fn chosen(tiles: Tiles) -> Option<Tiles> {
    (tiles != AUTO).then_some(tiles)
}

/// Device bytes of one copy of a case's weights.
fn case_bytes((case, format): (Case, WeightFormat)) -> usize {
    match case {
        Case::Plain(shape) => shape.device_bytes(format),
        Case::Read => {
            HyperWeights::DOWN_AND_INJECT.device_bytes(format)
                + HyperWeights::UP.device_bytes(format)
                + 8192 * 2
        }
        Case::Down => HyperWeights::DOWN_AND_INJECT.device_bytes(format),
        Case::Up => {
            4 * LinearShape {
                rows: 2048,
                cols: 256,
            }
            .device_bytes(format)
        }
        Case::Gated => {
            2 * LinearShape {
                rows: 512,
                cols: 2048,
            }
            .device_bytes(format)
        }
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let tokens: u32 = arguments.get(1).map_or(512, |text| text.parse().unwrap());
    assert!(
        scratch_bytes(tokens) <= 48 << 20,
        "too many tokens for the scratch"
    );
    let bench = Bench::open();
    let cases = PLAIN
        .iter()
        .map(|(rows, cols)| {
            Case::Plain(LinearShape {
                rows: *rows,
                cols: *cols,
            })
        })
        .chain([Case::Read, Case::Down, Case::Up, Case::Gated]);
    let header: Vec<String> = Tiles::ALL
        .iter()
        .map(|tiles| format!("{}x{}", tiles.rows, tiles.tokens))
        .collect();
    say!("{tokens} tokens, microseconds per launch");
    say!("case | format | narrow | auto | {}", header.join(" | "));
    for case in cases {
        for format in [WeightFormat::Int8Rows, WeightFormat::Bf16] {
            let narrow = match case {
                Case::Plain(_) | Case::Read => {
                    format!("{:.1}", bench.time((case, format, None, tokens)))
                }
                Case::Down | Case::Up | Case::Gated => "-".to_owned(),
            };
            let wide: Vec<String> = std::iter::once(&AUTO)
                .chain(&Tiles::ALL)
                .map(|tiles| format!("{:.1}", bench.time((case, format, Some(*tiles), tokens))))
                .collect();
            say!("{case:?} | {format:?} | {narrow} | {}", wide.join(" | "));
        }
    }
}
