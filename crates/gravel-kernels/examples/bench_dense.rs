//! Reads cold weights through the linear layer kernels and reports the bandwidth they reach.
//!
//! `cargo run --release -p gravel-kernels --example bench_dense -- [sweep]`. A pass launches as
//! many copies of a matrix as fit 768 MiB once each, at most 4,096 and at least one. That is at least
//! 128 MiB actually read, far above the L2, so each launch reads its weights from device memory. Each figure is the median of passes timed by GPU events. `sweep`
//! tries every number of warps per tile; without it, the default is run twice in A-B-B-A order
//! of the two formats.

#![allow(clippy::unwrap_used, reason = "a measurement tool fails by panicking")]

use gravel_kernels::dense::{
    Activations, DenseKernels, Linear, LinearShape, Output, Product, WeightFormat,
};
use gravel_kernels::fixture::Rng;
use gravel_sys::cuda::{Context, Device, DeviceBuffer, DevicePtr, Stream};
use std::io::Write as _;

/// Measured peak read bandwidth of each card, GB/s (`docs/spec/kernel-measurements.md`).
const PEAKS: [f64; 2] = [783.0, 522.0];
/// Bytes of weights cycled through, unless one matrix is larger or 4,096 are smaller.
const WORKING_SET: usize = 768 << 20;
/// Timed passes per figure.
const PASSES: usize = 9;
/// The model's shapes, `[rows, cols]`, then the stacked GDN input projection and the output head.
const SHAPES: [(u32, u32); 11] = [
    (8192, 2048),
    (4096, 2048),
    (2048, 4096),
    (256, 8192),
    (8192, 256),
    (512, 2048),
    (2048, 512),
    (4, 8192),
    (640, 2048),
    (12352, 2048),
    (248_320, 2048),
];

/// One card and its buffers.
struct Bench {
    /// The kernels.
    kernels: DenseKernels,
    /// A stream.
    stream: Stream,
    /// Context, for events.
    context: Context,
    /// Weight bytes.
    weights: DeviceBuffer,
    /// Activations.
    inputs: DeviceBuffer,
    /// Outputs.
    output: DeviceBuffer,
    /// Peak bandwidth.
    peak: f64,
    /// Name.
    name: String,
}

/// What one figure measures.
#[derive(Clone, Copy)]
struct Case {
    /// Shape.
    shape: LinearShape,
    /// Format.
    format: WeightFormat,
    /// Tokens.
    tokens: u32,
    /// Warps per tile, or the default.
    warps: Option<u32>,
}

impl Bench {
    /// Opens a card and fills its weights with finite random bits.
    fn open(ordinal: u32) -> Self {
        let device = Device::get(ordinal).unwrap();
        let context = Context::new(&device).unwrap();
        let weights = context.alloc(1100 << 20).unwrap();
        let mut rng = Rng::new(7);
        // Clearing one exponent bit of every BF16 keeps it finite; int8 codes may be anything.
        let words: Vec<u64> = (0..weights.len() / 8)
            .map(|_| rng.next_u64() & 0xbfff_bfff_bfff_bfff)
            .collect();
        weights.write((0, &words)).unwrap();
        let inputs = context.alloc(8 * 8192 * 2).unwrap();
        inputs.write((0, &vec![0x3f80u16; 8 * 8192])).unwrap();
        Self {
            kernels: DenseKernels::load(&context).unwrap(),
            stream: context.stream().unwrap(),
            output: context.alloc(8 * 248_320 * 4).unwrap(),
            weights,
            inputs,
            peak: PEAKS[ordinal as usize],
            name: device.name().unwrap(),
            context,
        }
    }

    /// Times one case: median, minimum and maximum microseconds per launch.
    fn time(&self, case: Case) -> (f64, f64, f64) {
        let bytes = case.shape.device_bytes(case.format).next_multiple_of(512);
        let count = (WORKING_SET / bytes).clamp(1, 4096);
        let launch = |index: usize| {
            let base: DevicePtr = self.weights.ptr().offset(index * bytes);
            let product = Product {
                weight: Linear::at((base, case.shape, case.format)).unwrap(),
                inputs: Activations::Bf16(self.inputs.ptr()),
                output: Output::Bf16(self.output.ptr()),
                tokens: case.tokens,
            };
            match case.warps {
                Some(warps) => self.kernels.product_with((&self.stream, &product, warps)),
                None => self.kernels.product((&self.stream, &product)),
            }
            .unwrap();
        };
        let (start, end) = (self.context.event().unwrap(), self.context.event().unwrap());
        let mut samples: Vec<f64> = (0..=PASSES)
            .map(|_| {
                start.record(&self.stream).unwrap();
                (0..count).for_each(launch);
                end.record(&self.stream).unwrap();
                end.wait().unwrap();
                let launches = f64::from(u32::try_from(count).unwrap());
                f64::from(end.elapsed_ms_since(&start).unwrap()) * 1000.0 / launches
            })
            .skip(1)
            .collect();
        samples.sort_by(f64::total_cmp);
        (samples[PASSES / 2], samples[0], samples[PASSES - 1])
    }

    /// Times and prints one case.
    fn report(&self, case: Case) {
        let (median, low, high) = self.time(case);
        // Bytes the kernel reads: rows that only pad a tile are skipped in pairs.
        let values = f64::from(case.shape.rows) * f64::from(case.shape.cols);
        let read = match case.format {
            WeightFormat::Bf16 => values * 2.0,
            WeightFormat::Int8Rows => values,
        };
        let bandwidth = read / median / 1000.0;
        writeln!(
            std::io::stdout().lock(),
            "{} [{}, {}] {:?} T={} warps={}: {median:.2} us ({low:.2} to {high:.2}), {bandwidth:.0} GB/s, {:.0}% of peak",
            self.name,
            case.shape.rows,
            case.shape.cols,
            case.format,
            case.tokens,
            case.warps.map_or_else(|| "default".to_owned(), |warps| warps.to_string()),
            bandwidth / self.peak * 100.0
        )
        .unwrap();
    }
}

fn main() {
    let sweep = std::env::args().nth(1).as_deref() == Some("sweep");
    for ordinal in 0..2 {
        let bench = Bench::open(ordinal);
        for (rows, cols) in SHAPES {
            let shape = LinearShape { rows, cols };
            let case = |(format, tokens, warps)| Case {
                shape,
                format,
                tokens,
                warps,
            };
            if sweep {
                for format in [WeightFormat::Bf16, WeightFormat::Int8Rows] {
                    (0..6)
                        .map(|power| 1u32 << power)
                        .filter(|warps| (cols / 32).is_multiple_of(*warps))
                        .for_each(|warps| bench.report(case((format, 8, Some(warps)))));
                }

                continue;
            }

            for tokens in [1, 8] {
                let order = [
                    WeightFormat::Bf16,
                    WeightFormat::Int8Rows,
                    WeightFormat::Int8Rows,
                    WeightFormat::Bf16,
                ];
                for format in order {
                    bench.report(case((format, tokens, None)));
                }
            }
        }
    }
}
