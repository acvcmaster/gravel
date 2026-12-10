//! Benchmarks of the CPU expert tier on real experts from the pack.
//!
//! `cargo run --release -p gravel-cpu --example expert_bench -- [noise memory pool layer]`, by default all four.
//!
//! `layer` draws each expert at random from a set far larger than the 30 MiB L3, so its weights come from
//! RAM, and leaves a gap between layers in which the workers spin as they do while a card runs.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::too_many_lines,
    reason = "a benchmark tool, not engine code"
)]

use gravel_cpu::partial::TILED_MATRIX_BYTES;
use gravel_cpu::{
    ExpertRows, Item, PartialExecutor, PartialJob, PoolConfig, TiledExpert, TokenInputs, Topology,
    WorkerPool, tile_payload,
};
use gravel_model::pack::Pack;
use std::hint::black_box;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The pack, relative to the workspace root.
const PACK: &str = "models/qwen4-35b-a3b.gravel";
/// Experts drawn from: two layers, 0.9 GiB.
const EXPERTS: usize = 512;
/// Repeats of each bandwidth measurement.
const REPEATS: usize = 5;
/// The alignment of the weights, for transparent huge pages.
const HUGE: usize = 2 << 20;
/// Bytes of one expert's weights.
const EXPERT_BYTES: usize = 3 * TILED_MATRIX_BYTES;
/// The per-layer budget: 3 ms per token over 40 layers.
const LAYER_BUDGET_US: f64 = 75.0;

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

    /// A value in `0..1`.
    fn float(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// The median, smallest and largest of some samples.
fn spread(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_by(f64::total_cmp);
    (
        samples[samples.len() / 2],
        samples[0],
        samples[samples.len() - 1],
    )
}

/// A percentile of sorted samples.
fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * fraction) as usize]
}

/// Prints the machine's load, since other work disturbs the timings.
fn say_load(section: &str) {
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    say!("\n## {section} (loadavg {})", load.trim());
}

/// The logical CPUs of a named thread placement, with the caller's first. `P` counts cores that the engine may
/// use, and `+core0` adds the one it leaves to the system.
fn placement(topology: &Topology, name: &str) -> Vec<usize> {
    let cores = topology.performance.clone();
    let efficiency = topology.efficiency.clone();
    let reserved = topology.reserved[..1].to_vec();
    match name {
        "P1" => cores[..1].to_vec(),
        "P4" => cores[..4].to_vec(),
        "P6" => cores[..6].to_vec(),
        "P7" => cores,
        "P7+core0" => [reserved, cores].concat(),
        "P7+SMT=14" => [cores, topology.siblings.clone()].concat(),
        "P7+E8=15" => [cores, efficiency].concat(),
        "E1" => efficiency[..1].to_vec(),
        "E4" => efficiency[..4].to_vec(),
        "E8" => efficiency,
        _ => panic!("unknown placement {name}"),
    }
}

/// Read bandwidth of plain 256-bit loads over per-thread buffers larger than the L3.
fn bench_memory(topology: &Topology) {
    say_load("memory read bandwidth, each thread over its own 512 MiB");
    say!("placement  GB/s total (min..max)   GB/s per thread");
    for name in [
        "P1",
        "P4",
        "P7",
        "P7+core0",
        "P7+E8=15",
        "P7+SMT=14",
        "E1",
        "E4",
        "E8",
    ] {
        let cpus = placement(topology, name);
        let threads = cpus.len();
        let mut pool = WorkerPool::new(&PoolConfig {
            threads,
            cpus,
            pin_caller: true,
            spin: Duration::from_micros(100),
        })
        .unwrap();
        let buffers: Vec<Vec<u64>> = (0..threads).map(|_| vec![1u64; 64 << 20]).collect();
        let bytes_read = AtomicU64::new(0);
        let mut samples = Vec::new();
        for _ in 0..REPEATS {
            bytes_read.store(0, Ordering::Relaxed);
            let start = Instant::now();
            pool.run((threads, &|item: Item| {
                let buffer = &buffers[item.worker];
                let begin = Instant::now();
                while begin.elapsed() < Duration::from_millis(250) {
                    let mut sum = 0u64;
                    for line in buffer.as_chunks::<8>().0 {
                        sum = sum.wrapping_add(line[0]);
                    }

                    black_box(sum);
                    bytes_read.fetch_add(buffer.len() as u64 * 8, Ordering::Relaxed);
                }
            }));
            let seconds = start.elapsed().as_secs_f64();
            samples.push(bytes_read.load(Ordering::Relaxed) as f64 / seconds / 1e9);
        }

        let (median, low, high) = spread(&mut samples);
        say!(
            "{:<10} {:>6.1} ({:>5.1}..{:>5.1})  {:>10.1}",
            name,
            median,
            low,
            high,
            median / threads as f64
        );
    }
}

/// How long one noise measurement lasts.
const NOISE_TIME: Duration = Duration::from_secs(10);
/// The shortest gap in a spinning thread's clock that counts as time taken from it.
const NOISE_GAP: Duration = Duration::from_micros(2);

/// The gaps in a spinning thread's clock, in microseconds. Each is an interrupt, a kernel task or another
/// process.
fn probe_noise(cpu: usize) -> Vec<f64> {
    gravel_cpu::topology::pin_current_thread(cpu).unwrap();
    let mut gaps = Vec::with_capacity(1 << 20);
    let begin = Instant::now();
    let mut last = begin;
    while last.duration_since(begin) < NOISE_TIME {
        let now = Instant::now();
        let gap = now.duration_since(last);
        if gap >= NOISE_GAP {
            gaps.push(gap.as_secs_f64() * 1e6);
        }

        last = now;
    }

    gaps.sort_by(f64::total_cmp);
    gaps
}

/// Time taken from a thread that only spins, on every P-core at once, as the engine's threads do.
fn bench_noise() {
    say_load("noise: gaps of 2 us and more in a spinning thread, one on each P-core, 10 s each");
    say!("cpu  gaps/s  stolen us/s  p99 gap us  longest us  gaps over 50 us");
    for _ in 0..3 {
        let found: Vec<(usize, Vec<f64>)> = std::thread::scope(|scope| {
            let probes: Vec<_> = (0..16usize)
                .step_by(2)
                .map(|cpu| (cpu, scope.spawn(move || probe_noise(cpu))))
                .collect();
            probes
                .into_iter()
                .map(|(cpu, probe)| (cpu, probe.join().unwrap()))
                .collect()
        });
        for (cpu, gaps) in found {
            let seconds = NOISE_TIME.as_secs_f64();
            say!(
                "{cpu:>3} {:>7.0} {:>12.1} {:>11.1} {:>11.1} {:>8}",
                gaps.len() as f64 / seconds,
                gaps.iter().sum::<f64>() / seconds,
                percentile(&gaps, 0.99),
                gaps[gaps.len() - 1],
                gaps.iter().filter(|gap| **gap > 50.0).count()
            );
        }

        say!("");
    }
}

/// The time until every thread has entered a batch, from workers spinning or woken from a futex.
/// Each item waits for all the others, so this is the true wake latency of the slowest worker.
fn bench_pool(topology: &Topology) {
    say_load("pool dispatch: until every thread has joined the batch");
    say!("placement  workers-state   gap        p50 us  p99 us  p99.9 us  max us");
    let cases = [
        (
            "spinning",
            Duration::from_micros(500),
            Duration::from_micros(75),
        ),
        ("parked", Duration::ZERO, Duration::from_millis(1)),
        (
            "parked",
            Duration::from_micros(50),
            Duration::from_millis(5),
        ),
    ];
    for name in ["P4", "P7", "P7+core0", "P7+SMT=14"] {
        for (state, spin, gap) in cases {
            let cpus = placement(topology, name);
            let threads = cpus.len();
            let mut pool = WorkerPool::new(&PoolConfig {
                threads,
                cpus,
                pin_caller: true,
                spin,
            })
            .unwrap();
            let mut samples = Vec::new();
            let begin = Instant::now();
            while begin.elapsed() < Duration::from_secs(1) {
                let start = Instant::now();
                while start.elapsed() < gap {
                    std::hint::spin_loop();
                }

                let dispatch = Instant::now();
                let arrived = AtomicU64::new(0);
                pool.run((threads, &|_: Item| {
                    arrived.fetch_add(1, Ordering::AcqRel);
                    while arrived.load(Ordering::Acquire) < threads as u64 {
                        std::hint::spin_loop();
                    }
                }));
                samples.push(dispatch.elapsed().as_secs_f64() * 1e6);
            }

            samples.sort_by(f64::total_cmp);
            say!(
                "{:<10} {:<15} {:>8.1?} {:>7.2} {:>7.2} {:>8.2} {:>8.2}",
                name,
                state,
                gap,
                percentile(&samples, 0.5),
                percentile(&samples, 0.99),
                percentile(&samples, 0.999),
                samples[samples.len() - 1]
            );
        }
    }
}

/// BF16 activations of about unit variance with a heavier tail than a Gaussian.
fn activations(rows: usize) -> Vec<u16> {
    let mut rng = Rng(0x1357_9bdf_0246_8ace);
    (0..rows * 2048)
        .map(|_| {
            let base = (0..4).map(|_| rng.float() - 0.5).sum::<f32>() * 1.7;
            let value = if rng.next().is_multiple_of(100) {
                base * 6.0
            } else {
                base
            };
            (value.to_bits() >> 16) as u16
        })
        .collect()
}

/// A layer of K cold experts that all serve the same T rows, on every placement.
fn bench_layer(topology: &Topology) {
    let pack = Pack::open(Path::new(PACK)).unwrap();
    let mut memory = vec![0u8; EXPERTS * EXPERT_BYTES + HUGE];
    let start = (HUGE - memory.as_ptr() as usize % HUGE) % HUGE;
    let mut payload = vec![0u8; EXPERT_BYTES];
    let mut globals = Vec::new();
    for (index, tiled) in memory[start..]
        .as_chunks_mut::<EXPERT_BYTES>()
        .0
        .iter_mut()
        .enumerate()
        .take(EXPERTS)
    {
        let location = pack.expert((index / 256, index % 256)).unwrap();
        pack.read((location.offset, &mut payload)).unwrap();
        tile_payload((&payload, tiled)).unwrap();
        let scalars = pack.expert_scalars(location).unwrap();
        globals.push([
            scalars.gate.global_scale,
            scalars.up.global_scale,
            scalars.down.global_scale,
        ]);
    }

    let experts: Vec<TiledExpert<'_>> = memory[start..]
        .as_chunks::<EXPERT_BYTES>()
        .0
        .iter()
        .zip(&globals)
        .map(|(weights, globals)| TiledExpert::new((weights, *globals)).unwrap())
        .collect();
    let inputs = activations(8);
    let rows: Vec<u32> = (0..8).collect();
    let weights = [0.125f32; 8];
    say_load("layer: K cold experts for T rows, 75 us gap between layers");
    say!("placement   K  T   p50 us   p99 us  p99.9 us  share of 75 us * T (p50)");
    for name in ["P1", "P4", "P6", "P7", "P7+core0"] {
        let cpus = placement(topology, name);
        let pool = WorkerPool::new(&PoolConfig {
            threads: cpus.len(),
            cpus,
            pin_caller: true,
            spin: Duration::from_millis(1),
        })
        .unwrap();
        let mut executor = PartialExecutor::detect((pool, 8)).unwrap();
        let mut rng = Rng(21);
        for (tokens, count) in [1usize, 2, 4, 8]
            .into_iter()
            .flat_map(|tokens| [1usize, 2, 3, 4, 8, 16].map(|count| (tokens, count)))
            .filter(|(tokens, count)| *count <= tokens * 8)
        {
            let mut partial = vec![0.0f32; tokens * 2048];
            let mut samples = Vec::new();
            let begin = Instant::now();
            while begin.elapsed() < Duration::from_millis(600) {
                let groups: Vec<ExpertRows<'_>> = (0..count)
                    .map(|_| ExpertRows {
                        expert: experts[rng.next() as usize % experts.len()],
                        rows: &rows[..tokens],
                        weights: &weights[..tokens],
                    })
                    .collect();
                let gap = Instant::now();
                while gap.elapsed() < Duration::from_micros(75) {
                    std::hint::spin_loop();
                }

                let start = Instant::now();
                executor
                    .run(PartialJob {
                        experts: &groups,
                        inputs: TokenInputs::Bf16(&inputs[..tokens * 2048]),
                        partial: &mut partial,
                    })
                    .unwrap();
                samples.push(start.elapsed().as_secs_f64() * 1e6);
                black_box(&mut partial);
            }

            samples.sort_by(f64::total_cmp);
            let median = percentile(&samples, 0.5);
            say!(
                "{:<10} {:>2} {:>2} {:>8.1} {:>8.1} {:>9.1}  {:>6.0}%",
                name,
                count,
                tokens,
                median,
                percentile(&samples, 0.99),
                percentile(&samples, 0.999),
                median / (LAYER_BUDGET_US * tokens as f64) * 100.0
            );
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let wants = |section: &str| args.is_empty() || args.iter().any(|arg| arg == section);
    let topology = Topology::detect().unwrap();
    if wants("noise") {
        bench_noise();
    }

    if wants("memory") {
        bench_memory(&topology);
    }

    if wants("pool") {
        bench_pool(&topology);
    }

    if wants("layer") {
        bench_layer(&topology);
    }
}
