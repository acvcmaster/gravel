//! Benchmarks of the n-gram SSD path on real checkpoint shards, read with `O_DIRECT`.
//!
//! `cargo run --release -p gravel-cpu --example direct_io_bench -- [closed|paced|idle] [dir]`.
//!
//! This example compiles `gravel-sys/src/direct_io.rs` directly, so that it does not need the rest
//! of `gravel-sys`.

#![allow(
    unsafe_code,
    reason = "this crate may hold unsafe code, and the module included below needs it"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::too_many_lines,
    reason = "a benchmark tool, not engine code"
)]

#[allow(dead_code, reason = "the benchmark does not use the whole API")]
#[path = "../../gravel-sys/src/direct_io.rs"]
mod direct_io;

use direct_io::{Backend, Completion, DirectFile, PageRead, PageReader, UringMode, WaitFor};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Pages per token.
const PAGES_PER_TOKEN: usize = 16;
/// The logical CPU of the collecting thread, a P-core.
const COLLECTOR_CPU: usize = 6;
/// The E-cores, on which `pread` threads run so that they stay off the P-cores of the experts.
const E_CORES: [usize; 8] = [16, 17, 18, 19, 20, 21, 22, 23];

/// Writes one line to stdout.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*).unwrap()
    };
}

/// A small seeded generator (xorshift64*).
struct Rng(u64);

impl Rng {
    /// The next value.
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

/// Uniform random pages across all files.
struct Pages {
    /// Pages of each file, summed so far.
    cumulative: Vec<u64>,
}

impl Pages {
    /// One random read with this tag.
    fn pick(&self, (rng, tag): (&mut Rng, u64)) -> PageRead {
        let total = *self.cumulative.last().unwrap();
        let at = rng.next() % total;
        let file = self.cumulative.partition_point(|end| *end <= at);
        let start = if file == 0 {
            0
        } else {
            self.cumulative[file - 1]
        };
        PageRead {
            file: file as u32,
            page: at - start,
            tag,
        }
    }
}

/// The complete shards, by name.
fn shards(dir: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            name.starts_with("model-") && name.ends_with(".safetensors")
        })
        .collect();
    paths.sort();
    paths
}

/// Opens a reader on all shards.
fn open_reader((paths, depth, backend): (&[PathBuf], usize, Backend)) -> PageReader {
    let files = paths
        .iter()
        .map(|path| DirectFile::open(path).unwrap())
        .collect();
    PageReader::new((files, depth, backend)).unwrap()
}

/// The page lookup of a reader.
fn pages_of(reader: &PageReader, count: u32) -> Pages {
    let mut total = 0;
    let cumulative = (0..count)
        .map(|file| {
            total += reader.file_pages(file).unwrap();
            total
        })
        .collect();
    Pages { cumulative }
}

/// The CPUs of `pread` threads: the E-cores, or all CPUs with `GRAVEL_BENCH_UNPINNED` set.
fn pread_cpus() -> Vec<usize> {
    if std::env::var_os("GRAVEL_BENCH_UNPINNED").is_some() {
        return Vec::new();
    }

    E_CORES.to_vec()
}

/// The backends compared, by name, for a queue depth.
fn backends(depth: usize) -> Vec<(String, Backend)> {
    vec![
        (
            format!("pread/{depth}thr"),
            Backend::Pread {
                threads: depth,
                cpus: pread_cpus(),
                spin: Duration::ZERO,
            },
        ),
        (
            format!("pread/{depth}thr+spin"),
            Backend::Pread {
                threads: depth,
                cpus: pread_cpus(),
                spin: Duration::from_micros(100),
            },
        ),
        ("uring".to_owned(), Backend::Uring(UringMode::Interrupt)),
        (
            "uring+defer".to_owned(),
            Backend::Uring(UringMode::DeferTaskrun),
        ),
    ]
}

/// CPU seconds used by the process so far, user and system.
fn cpu_seconds() -> (f64, f64) {
    // SAFETY: an all-zero `rusage` is a valid output buffer.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: the pointer is to the local buffer, which the kernel fills.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut usage) };
    let seconds = |time: libc::timeval| time.tv_sec as f64 + time.tv_usec as f64 / 1e6;
    (seconds(usage.ru_utime), seconds(usage.ru_stime))
}

/// A percentile of sorted samples.
fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }

    sorted[((sorted.len() - 1) as f64 * fraction) as usize]
}

/// A batch of 16 reads with one tag base per batch.
fn make_batch(pages: &Pages, (rng, batch): (&mut Rng, u64)) -> Vec<PageRead> {
    (0..PAGES_PER_TOKEN as u64)
        .map(|index| pages.pick((rng, batch << 8 | index)))
        .collect()
}

/// What one measurement found.
struct Outcome {
    /// Sorted batch latency in microseconds.
    batch_us: Vec<f64>,
    /// Sorted time spent inside `submit` per batch, in microseconds.
    submit_us: Vec<f64>,
    /// Batches completed per second.
    batches_per_second: f64,
    /// Process CPU microseconds per batch, user then system.
    cpu_us: (f64, f64),
}

/// Keeps as many batches in flight as the depth allows, for a duration.
fn closed_loop(
    (reader, pages): (&mut PageReader, &Pages),
    (depth, duration): (usize, Duration),
) -> Outcome {
    let mut rng = Rng(0x0123_4567_89ab_cdef ^ depth as u64);
    let max_batches = depth / PAGES_PER_TOKEN;
    let mut pending: Vec<(u64, Instant, usize)> = Vec::with_capacity(max_batches);
    let mut batch_us = Vec::new();
    let mut submit_us = Vec::new();
    let mut out: Vec<Completion> = Vec::with_capacity(depth);
    let mut next_batch = 0u64;
    let (user_before, system_before) = cpu_seconds();
    let begin = Instant::now();
    while begin.elapsed() < duration || !pending.is_empty() {
        while pending.len() < max_batches && begin.elapsed() < duration {
            let batch = make_batch(pages, (&mut rng, next_batch));
            let start = Instant::now();
            let accepted = reader.submit(&batch).unwrap();
            submit_us.push(start.elapsed().as_secs_f64() * 1e6);
            assert_eq!(accepted, PAGES_PER_TOKEN);
            pending.push((next_batch, start, PAGES_PER_TOKEN));
            next_batch += 1;
        }

        reader.poll(&mut out).unwrap();
        let now = Instant::now();
        for completion in out.drain(..) {
            let batch = completion.tag >> 8;
            let at = pending.iter().position(|entry| entry.0 == batch).unwrap();
            pending[at].2 -= 1;
            if pending[at].2 == 0 {
                batch_us.push(now.duration_since(pending[at].1).as_secs_f64() * 1e6);
                pending.swap_remove(at);
            }

            assert!(matches!(completion.status, direct_io::ReadStatus::Complete));
            reader.release(completion.slot);
        }

        std::hint::spin_loop();
    }

    let elapsed = begin.elapsed().as_secs_f64();
    let (user_after, system_after) = cpu_seconds();
    let batches = batch_us.len() as f64;
    batch_us.sort_by(f64::total_cmp);
    submit_us.sort_by(f64::total_cmp);
    Outcome {
        batches_per_second: batches / elapsed,
        cpu_us: (
            (user_after - user_before) * 1e6 / batches,
            (system_after - system_before) * 1e6 / batches,
        ),
        batch_us,
        submit_us,
    }
}

/// One batch at a time, at a fixed rate, with the collector waiting as decoding would.
fn paced_loop(
    (reader, pages): (&mut PageReader, &Pages),
    (rate, duration): (f64, Duration),
) -> Outcome {
    let mut rng = Rng(0xfedc_ba98_7654_3210 ^ rate as u64);
    let period = Duration::from_secs_f64(1.0 / rate);
    let mut batch_us = Vec::new();
    let mut submit_us = Vec::new();
    let mut out: Vec<Completion> = Vec::with_capacity(PAGES_PER_TOKEN);
    let (user_before, system_before) = cpu_seconds();
    let begin = Instant::now();
    let mut next_at = begin;
    let mut batch = 0u64;
    while begin.elapsed() < duration {
        let wait = next_at.saturating_duration_since(Instant::now());
        if wait > Duration::from_micros(100) {
            std::thread::sleep(wait.saturating_sub(Duration::from_micros(80)));
        }

        while Instant::now() < next_at {
            std::hint::spin_loop();
        }

        next_at += period;
        let reads = make_batch(pages, (&mut rng, batch));
        batch += 1;
        let start = Instant::now();
        reader.submit(&reads).unwrap();
        submit_us.push(start.elapsed().as_secs_f64() * 1e6);
        reader
            .wait(WaitFor {
                out: &mut out,
                min: PAGES_PER_TOKEN,
                spin: Duration::from_millis(2),
            })
            .unwrap();
        batch_us.push(start.elapsed().as_secs_f64() * 1e6);
        for completion in out.drain(..) {
            reader.release(completion.slot);
        }
    }

    let elapsed = begin.elapsed().as_secs_f64();
    let (user_after, system_after) = cpu_seconds();
    let batches = batch_us.len() as f64;
    batch_us.sort_by(f64::total_cmp);
    submit_us.sort_by(f64::total_cmp);
    Outcome {
        batches_per_second: batches / elapsed,
        cpu_us: (
            (user_after - user_before) * 1e6 / batches,
            (system_after - system_before) * 1e6 / batches,
        ),
        batch_us,
        submit_us,
    }
}

/// Prints a table row.
fn say_row((name, depth): (&str, &str), outcome: &Outcome) {
    say!(
        "{:<20} {:>6} {:>8.0} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>7.2} {:>7.2} {:>7.1} {:>7.1}",
        name,
        depth,
        outcome.batches_per_second,
        percentile(&outcome.batch_us, 0.5),
        percentile(&outcome.batch_us, 0.99),
        percentile(&outcome.batch_us, 0.999),
        outcome.batch_us.last().copied().unwrap_or(f64::NAN),
        percentile(&outcome.submit_us, 0.5),
        percentile(&outcome.submit_us, 0.99),
        outcome.cpu_us.0,
        outcome.cpu_us.1,
    );
}

/// Prints a table header.
fn say_header() {
    say!(
        "{:<20} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8} {:>7} {:>7} {:>7} {:>7}",
        "backend",
        "depth",
        "batch/s",
        "p50us",
        "p99us",
        "p99.9us",
        "maxus",
        "subp50",
        "subp99",
        "usr/bat",
        "sys/bat"
    );
}

/// Saturating closed-loop runs in the A-B-B-A order of backends.
fn run_closed(paths: &[PathBuf]) {
    say!("\n## closed loop: 16 random pages per batch, spinning collector, per-run 5 s");
    for depth in [16, 64, 256] {
        say_header();
        let list = backends(depth);
        let forward: Vec<usize> = (0..list.len()).collect();
        let backward: Vec<usize> = (0..list.len()).rev().collect();
        for order in [&forward, &backward] {
            for which in order {
                let (name, backend) = &list[*which];
                let mut reader = open_reader((paths, depth, backend.clone()));
                let pages = pages_of(&reader, paths.len() as u32);
                let outcome = closed_loop((&mut reader, &pages), (depth, Duration::from_secs(5)));
                say_row((name, &depth.to_string()), &outcome);
            }
        }
    }
}

/// Paced runs, closer to what decoding sees.
fn run_paced(paths: &[PathBuf]) {
    say!(
        "\n## paced: one batch at a fixed token rate, per-run 6 s, collector spins 2 ms then blocks"
    );
    for rate in [268.0, 630.0, 1000.0] {
        say!("-- {rate} tokens/s");
        say_header();
        let list = backends(16);
        let forward: Vec<usize> = (0..list.len()).collect();
        let backward: Vec<usize> = (0..list.len()).rev().collect();
        for order in [&forward, &backward] {
            for which in order {
                let (name, backend) = &list[*which];
                let mut reader = open_reader((paths, 16, backend.clone()));
                let pages = pages_of(&reader, paths.len() as u32);
                let outcome = paced_loop((&mut reader, &pages), (rate, Duration::from_secs(6)));
                say_row((name, "16"), &outcome);
            }
        }
    }
}

/// How long a collector idles between batches.
#[derive(Clone, Copy, PartialEq)]
enum Pause {
    /// The thread sleeps, so the CPU idles too.
    Sleep,
    /// The thread spins, so only the SSD idles. The queue's interrupt still wakes the core.
    Spin,
}

/// Idle-wake latency: pause, then one batch, cycling through backends so they share conditions.
fn run_idle(paths: &[PathBuf], pauses: &[(Duration, usize)]) {
    say!("\n## idle wake: first 16-page batch after a pause; backends take turns");
    say!(
        "{:<12} {:<6} {:<20} {:>6} {:>8} {:>8} {:>8} {:>8}",
        "pause",
        "kind",
        "backend",
        "n",
        "p50us",
        "p90us",
        "maxus",
        "minus"
    );
    let list = [
        (
            "pread/16thr".to_owned(),
            Backend::Pread {
                threads: 16,
                cpus: pread_cpus(),
                spin: Duration::ZERO,
            },
        ),
        ("uring".to_owned(), Backend::Uring(UringMode::Interrupt)),
    ];
    let mut readers: Vec<PageReader> = list
        .iter()
        .map(|(_, backend)| open_reader((paths, 16, backend.clone())))
        .collect();
    let pages = pages_of(&readers[0], paths.len() as u32);
    let mut rng = Rng(0x7777_1111_3333_5555);
    let mut out = Vec::with_capacity(PAGES_PER_TOKEN);
    for (pause, count) in pauses.iter().filter(|(_, count)| *count > 0) {
        for kind in [Pause::Sleep, Pause::Spin] {
            let mut samples = vec![Vec::new(); readers.len()];
            for round in 0..*count {
                for slot in 0..readers.len() {
                    let which = if round % 2 == 0 {
                        slot
                    } else {
                        readers.len() - 1 - slot
                    };
                    match kind {
                        Pause::Sleep => std::thread::sleep(*pause),
                        Pause::Spin => {
                            let start = Instant::now();
                            while start.elapsed() < *pause {
                                std::hint::spin_loop();
                            }
                        }
                    }

                    let reader = &mut readers[which];
                    let batch = make_batch(&pages, (&mut rng, round as u64));
                    let start = Instant::now();
                    reader.submit(&batch).unwrap();
                    reader
                        .wait(WaitFor {
                            out: &mut out,
                            min: PAGES_PER_TOKEN,
                            spin: Duration::from_millis(50),
                        })
                        .unwrap();
                    samples[which].push(start.elapsed().as_secs_f64() * 1e6);
                    for completion in out.drain(..) {
                        reader.release(completion.slot);
                    }
                }
            }

            for (which, sorted) in samples.iter_mut().enumerate() {
                sorted.sort_by(f64::total_cmp);
                say!(
                    "{:<12} {:<6} {:<20} {:>6} {:>8.1} {:>8.1} {:>8.1} {:>8.1}",
                    format!("{pause:?}"),
                    if kind == Pause::Sleep {
                        "sleep"
                    } else {
                        "spin"
                    },
                    list[which].0,
                    sorted.len(),
                    percentile(sorted, 0.5),
                    percentile(sorted, 0.9),
                    sorted[sorted.len() - 1],
                    sorted[0]
                );
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args
        .iter()
        .find(|arg| arg.contains('/'))
        .map_or("models/Qwen4-35B-A3B-NVFP4", String::as_str);
    let paths = shards(Path::new(dir));
    assert!(!paths.is_empty(), "no shards in {dir}");
    let wants = |name: &str| args.iter().any(|arg| arg == name);
    let pin = [COLLECTOR_CPU];
    // SAFETY: an all-zero `cpu_set_t` is a valid empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: `CPU_SET` checks the index and writes inside the set.
    unsafe { libc::CPU_SET(pin[0], &mut set) };
    // SAFETY: the pointer and size describe the local set, and pid 0 is this thread.
    let pinned =
        unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &raw const set) };
    assert_eq!(pinned, 0);
    let bytes: u64 = paths
        .iter()
        .map(|path| path.metadata().unwrap().len())
        .sum();
    say!(
        "{} shards, {:.1} GiB; loadavg {}",
        paths.len(),
        bytes as f64 / (1u64 << 30) as f64,
        std::fs::read_to_string("/proc/loadavg")
            .unwrap_or_default()
            .trim()
    );
    if wants("closed") {
        run_closed(&paths);
    }

    if wants("paced") {
        run_paced(&paths);
    }

    if wants("idle") {
        let long_count = if wants("short") { 0 } else { 8 };
        let pauses = [
            (Duration::from_millis(100), 60),
            (Duration::from_secs(1), 30),
            (Duration::from_secs(10), long_count),
        ];
        run_idle(&paths, &pauses);
    }
}
