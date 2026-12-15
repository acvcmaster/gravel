//! Times the CPU mode: prompts of some lengths and the answers after them, with each dense format in a given order.
//!
//! ```text
//! cargo run --release -p gravel-core --example cpu_speed -- [--pack PATH] [--order bf16,int8,int8,bf16]
//!     [--prompts 1000,4096] [--decode 64] [--context 8192] [--table ssd|ram]
//! ```
//!
//! Each entry of `--order` loads the model again with that format and runs every prompt once: a new sequence, so nothing
//! is reused, then `--decode` greedy tokens after it. The prompts are the first tokens of the texts of
//! `tests/golden/kld-baseline/tokens.json`, one after the other. A prompt's time ends with its first token; the answer's
//! time is that of the tokens after it. Where the time went is printed for both, from the engine's own clocks.

#![allow(
    clippy::cast_precision_loss,
    clippy::unwrap_used,
    reason = "an example, which may stop on a bad argument"
)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gravel_core::backend::{CardOptions, RequestSettings, Runner};
use gravel_core::cpu::{CpuRunner, CpuTimes};
use gravel_core::decode::{EngineConfig, GenerationOptions};
use gravel_core::ngram::TablePlace;
use gravel_core::vision::PromptImages;
use gravel_cpu::CpuChoice;
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::head::Sampling;
use gravel_model::pack::Pack;

/// Writes one line to stdout.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*).unwrap()
    };
}

/// The value after an option.
fn option<'a>((arguments, name): (&'a [String], &str)) -> Option<&'a str> {
    let at = arguments.iter().position(|argument| argument == name)?;
    arguments.get(at + 1).map(String::as_str)
}

/// The repository's root.
fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The texts of the KLD baseline, one after the other.
fn tokens() -> Vec<u32> {
    let file = repository().join("tests/golden/kld-baseline/tokens.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    ["code", "prose", "technical", "chat", "story", "table"]
        .iter()
        .flat_map(|text| json[*text].as_array().unwrap().clone())
        .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
        .collect()
}

/// One run: the format, the prompt's length, and the times of the prompt and of the answer.
type Run = (String, usize, Duration, Duration);

/// The difference of two sums of times, in milliseconds per part.
fn parts((after, before): (CpuTimes, CpuTimes)) -> String {
    let ms =
        |after: Duration, before: Duration| after.saturating_sub(before).as_secs_f64() * 1000.0;
    format!(
        "input {:.0}, n-gram block {:.0}, hyper-connections {:.0}, GDN {:.0} (recurrence {:.0}), QSA {:.0}, routers \
         and shared experts {:.0}, routed experts {:.0}, head {:.0} ms",
        ms(after.input, before.input),
        ms(after.ple, before.ple),
        ms(after.hyper, before.hyper),
        ms(after.gdn, before.gdn),
        ms(after.recurrence, before.recurrence),
        ms(after.qsa, before.qsa),
        ms(after.shared, before.shared),
        ms(after.experts, before.experts),
        ms(after.head, before.head)
    )
}

/// Runs one prompt and the answer after it.
fn run((runner, prompt, decode): (&mut CpuRunner, &[u32], usize)) -> (Duration, Duration) {
    let options = GenerationOptions {
        sampling: Sampling::GREEDY,
        seed: 0,
        max_tokens: decode,
        stop: Vec::new(),
        images: Arc::new(PromptImages::default()),
    };
    assert_eq!(
        runner.begin((0, prompt, options)).unwrap(),
        0,
        "a cold prompt"
    );
    let before = runner.times();
    let start = Instant::now();
    while runner.step(&[0]).remove(0).unwrap().token.is_none() {}
    let prompt_time = start.elapsed();
    let middle = runner.times();
    let start = Instant::now();
    let mut generated = 1;
    while runner.finish(0).is_none() {
        runner.step(&[0]).remove(0).unwrap();
        generated += 1;
    }

    let decode_time = start.elapsed();
    assert_eq!(generated, decode);
    runner.end(0);
    let after = runner.times();
    say!(
        "  prompt of {}: {:.0} ms, {:.1} tok/s; {}",
        prompt.len(),
        prompt_time.as_secs_f64() * 1000.0,
        prompt.len() as f64 / prompt_time.as_secs_f64(),
        parts((middle, before))
    );
    say!(
        "  {} tokens after it: {:.0} ms, {:.2} tok/s; {}",
        decode - 1,
        decode_time.as_secs_f64() * 1000.0,
        (decode - 1) as f64 / decode_time.as_secs_f64(),
        parts((after, middle))
    );
    (prompt_time, decode_time)
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let pack = option((&arguments, "--pack")).map_or_else(
        || repository().join("models/qwen4-35b-a3b.v2.gravel"),
        PathBuf::from,
    );
    let order: Vec<String> = option((&arguments, "--order"))
        .unwrap_or("bf16,int8,int8,bf16")
        .split(',')
        .map(str::to_owned)
        .collect();
    let lengths: Vec<usize> = option((&arguments, "--prompts"))
        .unwrap_or("1000,4096")
        .split(',')
        .map(|length| length.parse().unwrap())
        .collect();
    let decode = option((&arguments, "--decode")).map_or(64, |count| count.parse().unwrap());
    let context = option((&arguments, "--context")).map_or(8192, |count| count.parse().unwrap());
    let table = match option((&arguments, "--table")) {
        Some("ram") => TablePlace::Ram,
        _ => TablePlace::Ssd,
    };
    let all = tokens();
    let cpus = CpuChoice::default().resolve().unwrap();
    say!(
        "pack {}, context {context}, n-gram table {table}, {} threads on CPUs {:?}",
        pack.display(),
        cpus.pool.len(),
        cpus.pool
    );
    let opened = Pack::open(&pack).unwrap();
    let mut results: Vec<Run> = Vec::new();
    for format_name in &order {
        let format = match format_name.as_str() {
            "int8" => WeightFormat::Int8Rows,
            _ => WeightFormat::Bf16,
        };
        let mut engine = EngineConfig {
            format,
            snapshots: 0,
            ..EngineConfig::new(context)
        };
        engine.ngram.table = table;
        let options = CardOptions {
            pack: pack.clone(),
            card: None,
            peer: None,
            engine,
            keep_free: 1 << 30,
            expert_ram: gravel_core::ram::ExpertRam::Auto,
            readers: 6,
            requests: RequestSettings::default(),
        };
        let start = Instant::now();
        let mut runner = CpuRunner::load((&options, &opened)).unwrap();
        say!(
            "{format_name}: loaded in {:.1} s",
            start.elapsed().as_secs_f64()
        );
        for length in &lengths {
            let (prompt, answer) = run((&mut runner, &all[..*length], decode));
            results.push((format_name.clone(), *length, prompt, answer));
        }
    }

    say!("summary: median and range of each format and length");
    let mut keys: Vec<(String, usize)> = results
        .iter()
        .map(|(format, length, ..)| (format.clone(), *length))
        .collect();
    keys.sort();
    keys.dedup();
    for (format, length) in keys {
        let mine: Vec<&Run> = results
            .iter()
            .filter(|(f, l, ..)| *f == format && *l == length)
            .collect();
        let rates = |pick: &dyn Fn(&Run) -> f64| {
            let mut values: Vec<f64> = mine.iter().map(|result| pick(result)).collect();
            values.sort_by(f64::total_cmp);
            let middle = values.len() / 2;
            let median = if values.len().is_multiple_of(2) {
                f64::midpoint(values[middle - 1], values[middle])
            } else {
                values[middle]
            };
            (median, values[0], values[values.len() - 1])
        };
        let prompt = rates(&|result| result.1 as f64 / result.2.as_secs_f64());
        let answer = rates(&|result| (decode - 1) as f64 / result.3.as_secs_f64());
        say!(
            "{format} prompt {length}: {:.1} tok/s ({:.1} to {:.1}); answer: {:.2} tok/s ({:.2} to {:.2}), {} runs",
            prompt.0,
            prompt.1,
            prompt.2,
            answer.0,
            answer.1,
            answer.2,
            mine.len()
        );
    }
}
