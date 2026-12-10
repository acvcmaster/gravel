//! Times the sparse attention block of one real layer, stage by stage, on both cards.
//!
//! `cargo run --release -p gravel-kernels --example bench_qsa -- MODE FORMAT [CONTEXT...]`, where MODE is
//! `attention` (the two versions, A-B-B-A) or `stages`, and FORMAT is `bf16` or `int8`. The sequence is
//! filled by running the block over real text inputs, repeated with noise, so the indexer selects as it
//! would on such a text. Two copies of the weights are used in turn: in BF16 they are 114 MB, so neither
//! weights nor cells stay in the L2 from one window to the next.

#![allow(clippy::unwrap_used, reason = "a benchmark fails by panicking")]
#![allow(
    clippy::cast_precision_loss,
    reason = "timing arithmetic tolerates rounding"
)]

#[path = "../tests/qsa_support/mod.rs"]
mod qsa_support;

use std::io::Write as _;
use std::time::Instant;

use gravel_kernels::dense::WeightFormat;
use gravel_kernels::fixture::{Rng, bf16_bits_to_f32, f32_to_bf16_bits};
use gravel_kernels::qsa::{Attention, Layer, Limits, Stage};
use gravel_sys::cuda::Event;
use gravel_sys::nvml::Nvml;
use qsa_support::{Card, Fixture, HIDDEN, Sequence, cards};

/// Distinct real inputs; longer sequences repeat them with noise.
const INPUTS: usize = 4096;
/// Rows per window while filling.
const FILL: usize = 1024;
/// Windows per sample.
const REPEATS: usize = 40;
/// Rows per window.
const WINDOWS: [usize; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 256, 1024];
/// Samples per configuration.
const SAMPLES: usize = 8;

/// Writes one line to stdout.
macro_rules! say {
    ($($argument:tt)*) => {
        writeln!(std::io::stdout().lock(), $($argument)*).unwrap()
    };
}

/// The median and the spread `(max - min) / median` in percent.
fn summary(samples: &[f64]) -> (f64, f64) {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    (
        median,
        100.0 * (sorted[sorted.len() - 1] - sorted[0]) / median,
    )
}

/// The real inputs as BF16.
fn inputs(fixture: &Fixture) -> Vec<u16> {
    fixture
        .inputs
        .iter()
        .flat_map(|row| row.iter().map(|value| f32_to_bf16_bits(*value)))
        .collect()
}

/// Fills a sequence up to `count` tokens.
fn fill((sequence, rows, count): (&mut Sequence<'_>, &[u16], usize)) {
    let mut rng = Rng::new(7);
    while sequence.count < count {
        let chunk = FILL.min(count - sequence.count);
        let first = sequence.count % INPUTS;
        let noisy: Vec<u16> = rows[first * HIDDEN..]
            .iter()
            .chain(rows)
            .take(chunk * HIDDEN)
            .map(|value| {
                let noise = 1.0 + 0.1 * (rng.uniform() - 0.5);
                f32_to_bf16_bits(bf16_bits_to_f32(*value) * noise)
            })
            .collect();
        sequence.submit((&noisy, chunk));
        sequence.card.stream.sync().unwrap();
        sequence.count += chunk;
    }
}

/// Times each stage of `REPEATS` windows with device timestamps, whose resolution is about 1 us, so a
/// sample is a mean. Returns microseconds per window for
/// scoring, then top-k, then the other stages in order, then the whole block.
fn sample((sequence, layers, rows): (&Sequence<'_>, &[Layer; 2], usize)) -> [f64; 7] {
    let (card, stream) = (sequence.card, &sequence.card.stream);
    let events: Vec<Vec<Event>> = (0..REPEATS)
        .map(|_| (0..7).map(|_| card.context.event().unwrap()).collect())
        .collect();
    for (index, marks) in events.iter().enumerate() {
        let mut window = sequence.window(rows);
        window.layer = &layers[index % 2];
        let kernels = &card.kernels;
        marks[0].record(stream).unwrap();
        kernels.stage((stream, &window, Stage::Project)).unwrap();
        marks[1].record(stream).unwrap();
        kernels.stage((stream, &window, Stage::Prepare)).unwrap();
        marks[2].record(stream).unwrap();
        // One batch covers decode windows. In longer ones both parts alternate, and count as top-k.
        if rows <= 64 {
            kernels.score((stream, &window, (0, rows))).unwrap();
            marks[3].record(stream).unwrap();
            kernels.choose((stream, &window, (0, rows))).unwrap();
        } else {
            marks[3].record(stream).unwrap();
            kernels.stage((stream, &window, Stage::Select)).unwrap();
        }

        marks[4].record(stream).unwrap();
        kernels.stage((stream, &window, Stage::Attend)).unwrap();
        marks[5].record(stream).unwrap();
        kernels.stage((stream, &window, Stage::Output)).unwrap();
        marks[6].record(stream).unwrap();
    }

    stream.sync().unwrap();
    let between = |from: usize, to: usize| {
        let times: Vec<f64> = events[2..]
            .iter()
            .map(|marks| f64::from(marks[to].elapsed_ms_since(&marks[from]).unwrap()) * 1e3)
            .collect();
        times.iter().sum::<f64>() / times.len() as f64
    };
    [
        between(2, 3),
        between(3, 4),
        between(0, 1),
        between(1, 2),
        between(4, 5),
        between(5, 6),
        between(0, 6),
    ]
}

/// Prints the card's clocks and limits under load.
fn conditions((card, nvml): (&Card, &Nvml)) {
    let gpu = nvml
        .gpu(&card.context.device().pci_bus_id().unwrap())
        .unwrap();
    say!("{}: {:?}", card.name, gpu.sample().unwrap());
}

/// Compares the attention versions.
fn attention((sequence, layers, rows): (&mut Sequence<'_>, &[Layer; 2], usize)) {
    let mut times = [Vec::new(), Vec::new()];
    for _ in 0..SAMPLES / 2 {
        for version in [0, 1, 1, 0] {
            sequence.attention = [Attention::Plain, Attention::Flash][version];
            times[version].push(sample((sequence, layers, rows))[4]);
        }
    }

    let (plain, flash) = (summary(&times[0]), summary(&times[1]));
    say!(
        "T={rows:4}: plain {:8.1} us (spread {:4.1}%), flash {:8.1} us (spread {:4.1}%), {:.2}x",
        plain.0,
        plain.1,
        flash.0,
        flash.1,
        plain.0 / flash.0
    );
}

/// Prints every stage.
fn stages((sequence, layers, rows): (&mut Sequence<'_>, &[Layer; 2], usize)) {
    sequence.attention = Attention::Flash;
    let samples: Vec<[f64; 7]> = (0..SAMPLES)
        .map(|_| sample((sequence, layers, rows)))
        .collect();
    let parts: Vec<String> = [
        "score", "top-k", "project", "prepare", "attend", "output", "block",
    ]
    .iter()
    .enumerate()
    .map(|(index, name)| {
        let column: Vec<f64> = samples.iter().map(|sample| sample[index]).collect();
        let (median, spread) = summary(&column);
        format!("{name} {median:.1} ({spread:.0}%)")
    })
    .collect();
    say!("T={rows:4}: {}", parts.join(", "));
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    let mode = arguments.next().unwrap();
    let format = match arguments.next().as_deref() {
        Some("bf16") => WeightFormat::Bf16,
        Some("int8") => WeightFormat::Int8Rows,
        other => panic!("{other:?} is not a weight format"),
    };
    let mut contexts: Vec<usize> = arguments.map(|text| text.parse().unwrap()).collect();
    if contexts.is_empty() {
        contexts = vec![8 << 10, 64 << 10, 256 << 10];
    }

    let fixture = Fixture::load((3, INPUTS));
    let rows = inputs(&fixture);
    let nvml = Nvml::init().unwrap();
    for card in cards() {
        let layers = [(); 2].map(|()| fixture.upload((&card, format)));
        for context in &contexts {
            let limits = Limits {
                rows: 1024,
                context: *context + 1024,
            };
            let start = Instant::now();
            let mut sequence = Sequence::new((&card, &layers[0], limits));
            fill((&mut sequence, &rows, *context));
            say!(
                "{}, {format:?}, context {context}, filled in {:.1?}",
                card.name,
                start.elapsed()
            );
            for window in WINDOWS {
                match mode.as_str() {
                    "attention" => attention((&mut sequence, &layers, window)),
                    _ => stages((&mut sequence, &layers, window)),
                }
            }
        }

        conditions((&card, &nvml));
    }
}
