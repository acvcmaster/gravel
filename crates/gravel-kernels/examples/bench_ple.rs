//! Times the n-gram embedding's kernels on both cards, with real weights in both formats, and the rows
//! already in mapped memory.
//!
//! `cargo run --release -p gravel-kernels --example bench_ple`. The windows cycle over copies of the
//! weights that together are far larger than any L2, because in the engine the other layers evict them.
//! Queued windows are timed by the card's own events, so the host's launch cost is hidden unless it is
//! the slower side.

#![allow(clippy::unwrap_used, reason = "a benchmark fails by panicking")]
#![allow(
    clippy::cast_precision_loss,
    reason = "a small count in a printed average"
)]

use gravel_kernels::dense::{DenseKernels, Uploader, WeightFormat};
use gravel_kernels::fixture::{Rng, f32_to_bf16_bits};
use gravel_kernels::ple::{
    PleCommit, PleForward, PleKernels, PleState, PleTensors, PleUpload, PleWeights, PleWindow,
    RowMailbox,
};
use gravel_model::pack::{Pack, SectionKind};
use gravel_sys::cuda::{Context, Device, Event, Stream};
use std::io::Write as _;
use std::path::Path;
use std::time::Duration;

/// Copies of the weights, 42 MB each in BF16 and 21 MB in int8.
const COPIES: usize = 8;
/// Windows per sample.
const WINDOWS: usize = 256;
/// Samples per figure.
const SAMPLES: usize = 11;
/// The window lengths measured.
const LENGTHS: [usize; 5] = [1, 2, 4, 8, 64];

/// Writes one line to stdout.
macro_rules! say {
    ($($argument:tt)*) => {
        writeln!(std::io::stdout().lock(), $($argument)*).unwrap()
    };
}

/// Reads one of the block's BF16 tensors.
fn tensor((pack, name): (&Pack, &str)) -> Vec<u8> {
    let name = format!("model.language_model.layers.1.ple.{name}.weight");
    let location = pack.tensor((SectionKind::Dense, &name)).unwrap();
    let mut bytes = vec![0u8; usize::try_from(location.range.length).unwrap()];
    pack.read((location.range.offset, &mut bytes)).unwrap();
    bytes
}

/// Queues work between two events several times, and returns the sorted microseconds per window.
fn time((stream, context): (&Stream, &Context), queue: &dyn Fn(usize)) -> Vec<f64> {
    let events: (Event, Event) = (context.event().unwrap(), context.event().unwrap());
    let mut samples: Vec<f64> = (0..=SAMPLES)
        .map(|_| {
            events.0.record(stream).unwrap();
            for window in 0..WINDOWS {
                queue(window);
            }

            events.1.record(stream).unwrap();
            stream.sync().unwrap();
            f64::from(events.1.elapsed_ms_since(&events.0).unwrap()) * 1e3 / WINDOWS as f64
        })
        // The first sample warms the clocks up.
        .skip(1)
        .collect();
    samples.sort_by(f64::total_cmp);
    samples
}

/// Formats a median and its spread.
fn summary(samples: &[f64]) -> String {
    let median = samples[samples.len() / 2];
    let spread = 100.0 * (samples[samples.len() - 1] - samples[0]) / median;
    format!("{median:>8.1} {spread:>6.1}%")
}

fn main() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/qwen4-35b-a3b.gravel");
    let pack = Pack::open(&path).unwrap();
    let [key_proj, value_proj, norm_key, norm_query, norm_conv, conv] = [
        "key_proj",
        "value_proj",
        "norm_key",
        "norm_query",
        "norm_conv",
        "conv1d",
    ]
    .map(|name| tensor((&pack, name)));
    let tensors = PleTensors {
        key_proj: &key_proj,
        value_proj: &value_proj,
        norm_key: &norm_key,
        norm_query: &norm_query,
        norm_conv: &norm_conv,
        conv: &conv,
        scale: pack.ngram().scale,
    };
    say!(
        "microseconds per window, median of {SAMPLES} samples of {WINDOWS} windows and their spread"
    );
    say!(
        "{:<24} {:<8} {:>4} {:>16} {:>16}",
        "card",
        "format",
        "T",
        "forward",
        "commit(T)"
    );
    let formats = [
        WeightFormat::Bf16,
        WeightFormat::Int8Rows,
        WeightFormat::Int8Rows,
        WeightFormat::Bf16,
    ];
    for (ordinal, format) in (0..2).flat_map(|card| formats.map(|format| (card, format))) {
        let device = Device::get(ordinal).unwrap();
        let context = Context::new(&device).unwrap();
        let stream = context.stream().unwrap();
        let kernels = PleKernels::load(&context).unwrap();
        let capacity = LENGTHS[LENGTHS.len() - 1];
        let mut rng = Rng::new(7);
        let values: Vec<u16> = (0..capacity * 8192)
            .map(|_| f32_to_bf16_bits(rng.normal()))
            .collect();
        let streams = context.alloc(capacity * 8192 * 2).unwrap();
        streams.write((0, values.as_slice())).unwrap();
        let output = context.alloc(capacity * 8192 * 2).unwrap();
        let dense = DenseKernels::load(&context).unwrap();
        let uploader = Uploader::new((&context, &dense, 16 << 20)).unwrap();
        let to = PleUpload {
            context: &context,
            stream: &stream,
            uploader: &uploader,
            format,
        };
        let weights: Vec<PleWeights> = (0..COPIES)
            .map(|_| PleWeights::upload((to, &tensors)).unwrap())
            .collect();
        let state = PleState::new(&context).unwrap();
        let window = PleWindow::new((&context, capacity)).unwrap();
        let mailbox = RowMailbox::new((&context, capacity)).unwrap();
        let mut rows = vec![0u8; capacity * 2048];
        pack.read((pack.ngram().row_offset(12_345_600).unwrap(), &mut rows))
            .unwrap();
        mailbox.write((0, &rows)).unwrap();
        mailbox.publish();
        for tokens in LENGTHS {
            let forward = time((&stream, &context), &|index| {
                let run = PleForward {
                    weights: &weights[index % COPIES],
                    state: &state,
                    window: &window,
                    mailbox: &mailbox,
                    limit: Duration::from_secs(1),
                    streams: streams.ptr(),
                    output: output.ptr(),
                    tokens,
                };
                kernels.forward((&stream, &run)).unwrap();
            });
            let commit = time((&stream, &context), &|_| {
                let commit = PleCommit {
                    state: &state,
                    window: &window,
                    rows: tokens,
                };
                kernels.commit((&stream, &commit)).unwrap();
            });
            say!(
                "{:<24} {:<8} {tokens:>4} {:>16} {:>16}",
                device.name().unwrap(),
                format!("{format:?}"),
                summary(&forward),
                summary(&commit)
            );
        }
    }
}
