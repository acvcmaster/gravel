//! Times the hyper-connections of a whole window: 80 reads with their residuals, then the mixer.
//!
//! `cargo run --release -p gravel-kernels --example bench_hyper`. Every read has its own weights
//! (656 MB in BF16), so they come from device memory, as in the engine. "Fused" applies each residual
//! inside the next read, three launches a read; "separate" gives it a launch of its own, four a
//! read. The two run in A-B-B-A order, and each figure is the median of passes timed by GPU
//! events. Block outputs are not computed: nothing runs between the reads.

#![allow(clippy::unwrap_used, reason = "a measurement tool fails by panicking")]

use gravel_kernels::dense::{Linear, WeightFormat};
use gravel_kernels::fixture::Rng;
use gravel_kernels::hyper::{HyperKernels, HyperWeights, Read, Residual, scratch_bytes};
use gravel_sys::cuda::{Context, Device, DeviceBuffer, Stream};
use std::io::Write as _;

/// Reads of a window.
const READS: usize = 80;
/// Timed passes per figure.
const PASSES: usize = 15;
/// The most tokens.
const TOKENS: usize = 8;

/// One card and its buffers.
struct Bench {
    /// The kernels.
    kernels: HyperKernels,
    /// A stream.
    stream: Stream,
    /// The context, for events.
    context: Context,
    /// All weights.
    weights: DeviceBuffer,
    /// Streams, block output, injection weights, block input and scratch.
    data: DeviceBuffer,
}

impl Bench {
    /// Opens a card. Weights are small random BF16 values, whose bytes also serve as int8 codes.
    fn open(ordinal: u32) -> Self {
        let context = Context::new(&Device::get(ordinal).unwrap()).unwrap();
        let weights = context.alloc(700 << 20).unwrap();
        let mut rng = Rng::new(3);
        let words: Vec<u64> = (0..weights.len() / 8)
            .map(|_| rng.next_u64() & 0x807f_807f_807f_807f | 0x3c00_3c00_3c00_3c00)
            .collect();
        weights.write((0, &words)).unwrap();
        let data = context.alloc(2 << 20).unwrap();
        data.write((0, &vec![0x3f80u16; data.len() / 2])).unwrap();
        Self {
            kernels: HyperKernels::load(&context).unwrap(),
            stream: context.stream().unwrap(),
            context,
            weights,
            data,
        }
    }

    /// The weights of hyper-connection `index`, and the mixer's at [`READS`].
    fn weights(&self, (index, format): (usize, WeightFormat)) -> HyperWeights {
        let down_shape = HyperWeights::DOWN_AND_INJECT;
        let down_bytes = down_shape.device_bytes(format);
        let up_bytes = HyperWeights::UP.device_bytes(format);
        let base = self
            .weights
            .ptr()
            .offset(index * (down_bytes + up_bytes + 16_384));
        let shape = if index == READS {
            HyperWeights::DOWN_OF_MIXER
        } else {
            down_shape
        };
        let down = Linear::at((base, shape, format)).unwrap();
        let up = Linear::at((base.offset(down_bytes), HyperWeights::UP, format)).unwrap();
        HyperWeights::new((down, up, base.offset(down_bytes + up_bytes))).unwrap()
    }

    /// Queues a whole window.
    fn window(&self, (format, tokens, fused): (WeightFormat, u32, bool)) {
        let at = |slot: usize| self.data.ptr().offset(slot * TOKENS * 16_384);
        let (mixed, scratch) = (at(3), at(4));
        assert!(scratch_bytes(tokens) <= 2 * TOKENS * 16_384);
        let injections = [at(6), at(7)];
        for index in 0..=READS {
            let streams = at(0);
            let residual = Residual {
                output: at(2),
                injection: injections[index % 2],
            };
            if !fused && index > 0 {
                self.kernels
                    .inject((&self.stream, streams, &residual, tokens))
                    .unwrap();
            }

            let read = Read {
                weights: self.weights((index, format)),
                streams,
                pending: (fused && index > 0).then_some(residual),
                mixed,
                injection: injections[(index + 1) % 2],
                scratch,
                tokens,
            };
            self.kernels.read((&self.stream, &read)).unwrap();
        }
    }

    /// Times a window: median, minimum and maximum microseconds.
    fn time(&self, case: (WeightFormat, u32, bool)) -> (f32, f32, f32) {
        let (start, end) = (self.context.event().unwrap(), self.context.event().unwrap());
        let mut samples: Vec<f32> = (0..=PASSES)
            .map(|_| {
                start.record(&self.stream).unwrap();
                self.window(case);
                end.record(&self.stream).unwrap();
                end.wait().unwrap();
                end.elapsed_ms_since(&start).unwrap() * 1000.0
            })
            .skip(1)
            .collect();
        samples.sort_by(f32::total_cmp);
        (samples[PASSES / 2], samples[0], samples[PASSES - 1])
    }
}

fn main() {
    for ordinal in 0..2 {
        let bench = Bench::open(ordinal);
        let name = Device::get(ordinal).unwrap().name().unwrap();
        for format in [WeightFormat::Bf16, WeightFormat::Int8Rows] {
            for tokens in [1, 8] {
                for fused in [true, false, false, true] {
                    let (median, low, high) = bench.time((format, tokens, fused));
                    writeln!(
                        std::io::stdout().lock(),
                        "{name} {format:?} T={tokens} {}: {median:.0} us ({low:.0} to {high:.0}) a window, {:.2} us a read",
                        if fused { "fused" } else { "separate" },
                        median / 81.0
                    )
                    .unwrap();
                }
            }
        }
    }
}
