//! Measures the cost of one metric update. Run with `cargo run --release --example observe_cost`.
//!
//! Each operation runs five times, alone and with eight threads updating the same series, which
//! is much worse than the engine's real traffic. The result prints as the median and the spread.

use std::hint::black_box;
use std::io::Write as _;
use std::time::Instant;

use gravel_metrics::{Api, DraftPosition, Drafter, Outcome, Registry, Stage, Tier};

/// Updates per thread per run.
const ITERATIONS: u32 = 20_000_000;

/// Times `threads` threads running `operation`; returns nanoseconds per update on one thread.
fn run<F: Fn(u64) + Sync>((threads, operation): (u32, &F)) -> f64 {
    let start = Instant::now();
    std::thread::scope(|scope| {
        (0..threads).for_each(|_| {
            scope.spawn(|| {
                (0..u64::from(ITERATIONS)).for_each(|i| operation(black_box(i)));
            });
        });
    });
    start.elapsed().as_secs_f64() * 1e9 / f64::from(ITERATIONS)
}

/// Runs an operation five times and prints the median, min and max.
fn report<F: Fn(u64) + Sync>((name, threads, operation): (&str, u32, &F)) {
    let mut runs: Vec<f64> = (0..5).map(|_| run((threads, operation))).collect();
    runs.sort_by(f64::total_cmp);
    let line = format!(
        "{name:<34} threads={threads} median={:>7.2} ns min={:>7.2} max={:>7.2}",
        runs[2], runs[0], runs[4]
    );
    let _ = writeln!(std::io::stdout().lock(), "{line}");
}

/// Reports one operation alone and under contention.
fn both<F: Fn(u64) + Sync>((name, operation): (&str, &F)) {
    report((name, 1, operation));
    report((name, 8, operation));
}

fn main() {
    let registry = Registry::new();
    both(("baseline (black_box only)", &|_| {}));
    both(("counter inc", &|_| {
        registry.pipeline.decode_tokens.inc();
    }));
    both(("labelled counter inc (2 labels)", &|_| {
        registry.count_request((Api::OpenAiChat, Outcome::Ok));
    }));
    both(("drafting accepted (2 labels)", &|i| {
        let position = DraftPosition::new(usize::try_from(i % 8).unwrap_or(0));
        registry
            .drafting
            .accepted
            .get((Drafter::Dflash2, position))
            .inc();
    }));
    both(("gauge set", &|i| {
        registry
            .ngram
            .queue_depth
            .set(i64::try_from(i).unwrap_or(0));
    }));
    both(("expert hit (1 label)", &|_| {
        registry.experts.hits.get(Tier::Main).inc();
    }));
    both(("histogram observe", &|i| {
        registry.requests.inter_token.observe(i % 20_000_000);
    }));
    both(("labelled histogram observe", &|i| {
        registry
            .pipeline
            .stage_duration
            .get(Stage::Attention)
            .observe(i % 2_000_000);
    }));

    let start = Instant::now();
    let text = registry.render_prometheus();
    let line = format!(
        "render_prometheus: {} us, {} bytes, {} samples",
        start.elapsed().as_micros(),
        text.len(),
        text.lines().filter(|line| !line.starts_with('#')).count()
    );
    let _ = writeln!(std::io::stdout().lock(), "{line}");
}
