//! Times the two ends of a window: the embedding lookup, the output head and token selection.
//!
//! `cargo run --release -p gravel-kernels --example bench_head`. The output head is 1 GB in BF16 and half
//! in int8, so every launch reads it from device memory. The two formats run in A-B-B-A order. Each
//! figure is the median of launches timed by GPU events. The logits are those of random weights, which
//! costs the selection the same as real ones: its work does not depend on the values.

#![allow(clippy::unwrap_used, reason = "a measurement tool fails by panicking")]

use gravel_kernels::dense::{DenseKernels, Linear, WeightFormat};
use gravel_kernels::fixture::Rng;
use gravel_kernels::head::{
    Candidates, HEAD_SHAPE, HeadKernels, Logits, Lookup, Sampling, Selection, logits_bytes,
    scratch_bytes,
};
use gravel_sys::cuda::{Context, Device, Stream};
use std::io::Write as _;

/// Launches per figure.
const SAMPLES: usize = 41;
/// The most tokens.
const TOKENS: u32 = 8;

/// Runs `launch` repeatedly and prints its median, minimum and maximum time.
fn report((context, stream, label): (&Context, &Stream, &str), launch: &dyn Fn()) {
    let (start, end) = (context.event().unwrap(), context.event().unwrap());
    let mut samples: Vec<f32> = (0..=SAMPLES)
        .map(|_| {
            start.record(stream).unwrap();
            launch();
            end.record(stream).unwrap();
            end.wait().unwrap();
            end.elapsed_ms_since(&start).unwrap() * 1000.0
        })
        .skip(1)
        .collect();
    samples.sort_by(f32::total_cmp);
    writeln!(
        std::io::stdout().lock(),
        "{label}: {:.1} us ({:.1} to {:.1})",
        samples[SAMPLES / 2],
        samples[0],
        samples[SAMPLES - 1]
    )
    .unwrap();
}

/// Times one card.
fn run(ordinal: u32) {
    let device = Device::get(ordinal).unwrap();
    let name = device.name().unwrap();
    let context = Context::new(&device).unwrap();
    let stream = context.stream().unwrap();
    let dense = DenseKernels::load(&context).unwrap();
    let kernels = HeadKernels::load((&context, &dense)).unwrap();
    let mut rng = Rng::new(5);
    // Small finite BF16 values, whose bytes also serve as int8 codes and scales.
    let words: Vec<u64> = (0..HEAD_SHAPE.device_bytes(WeightFormat::Bf16) / 8)
        .map(|_| rng.next_u64() & 0x807f_807f_807f_807f | 0x3c00_3c00_3c00_3c00)
        .collect();
    let weights = context.alloc(words.len() * 8).unwrap();
    weights.write((0, &words)).unwrap();
    drop(words);
    let hidden = context.alloc(TOKENS as usize * 2048 * 2).unwrap();
    let values: Vec<u16> = (0..hidden.len() / 2)
        .map(|_| 0x3f80 | u16::from(rng.byte() & 0x7f))
        .collect();
    hidden.write((0, &values)).unwrap();
    let logits = context.alloc(logits_bytes(TOKENS)).unwrap();
    let scratch = context.alloc(scratch_bytes(TOKENS)).unwrap();
    let small = context.alloc(1 << 20).unwrap();
    small.write((0, &vec![0u8; small.len()])).unwrap();
    let at = |slot: usize| small.ptr().offset(slot * 65_536);
    for tokens in [1, TOKENS] {
        for format in [
            WeightFormat::Bf16,
            WeightFormat::Int8Rows,
            WeightFormat::Int8Rows,
            WeightFormat::Bf16,
        ] {
            let request = Logits {
                head: Linear::at((weights.ptr(), HEAD_SHAPE, format)).unwrap(),
                hidden: hidden.ptr(),
                logits: logits.ptr(),
                rows: tokens,
            };
            let label = format!("{name} T={tokens} head {format:?}");
            report((&context, &stream, &label), &|| {
                kernels.logits((&stream, &request)).unwrap();
            });
        }

        let sampled = Sampling {
            temperature: 0.7,
            top_k: 64,
            top_p: 0.95,
        };
        let candidates = Candidates {
            ids: at(1),
            probabilities: at(2),
            per_row: 8,
        };
        for (case, sampling, candidates) in [
            ("greedy", Sampling::GREEDY, None),
            ("sampled", sampled, None),
            ("sampled, 8 candidates", sampled, Some(candidates)),
        ] {
            let selection = Selection {
                logits: logits.ptr(),
                sampling,
                uniforms: at(0),
                tokens: at(3),
                candidates,
                scratch: scratch.ptr(),
                rows: tokens,
            };
            let label = format!("{name} T={tokens} selection, {case}");
            report((&context, &stream, &label), &|| {
                kernels.select((&stream, &selection)).unwrap();
            });
        }

        let lookup = Lookup {
            table: weights.ptr(),
            ids: at(0),
            streams: at(8),
            tokens,
        };
        let label = format!("{name} T={tokens} embedding");
        report((&context, &stream, &label), &|| {
            kernels.embed((&stream, &lookup)).unwrap();
        });
    }
}

fn main() {
    (0..2).for_each(run);
}
