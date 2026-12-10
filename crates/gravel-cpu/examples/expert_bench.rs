//! Benchmarks of the CPU expert tier on real checkpoint experts.
//!
//! `cargo run --release -p gravel-cpu --example expert_bench -- [sections] [--experts N]`, with
//! sections among `kernel threads split layer layout memory pool`, by default all of them. Reads experts
//! from `models/Qwen4-35B-A3B-NVFP4`.
//!
//! "cold" draws each expert at random from a pool far larger than the 30 MiB L3, so its weights
//! come from RAM. "warm" repeats a single expert per thread, which stays in L2 and L3. All experts
//! share one 2 MiB-aligned arena, as a pack mapping would, unless `--no-arena` keeps them in separate
//! allocations of small pages.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::too_many_lines,
    reason = "a benchmark tool, not engine code"
)]

use gravel_cpu::{
    CoreOrder, Executor, ExpertJob, ExpertParts, ExpertRows, ExpertScratch, ExpertTask,
    ExpertWeights, Item, Kernel, KernelVariant, LayerJob, PartialExecutor, PartialJob, PoolConfig,
    SplitJob, TiledExpert, TokenInputs, Topology, WorkerPool, tile_payload,
};
use std::fs::File;
use std::hint::black_box;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The checkpoint directory, relative to the workspace root.
const MODEL_DIR: &str = "models/Qwen4-35B-A3B-NVFP4";
/// Time of one measurement.
const RUN: Duration = Duration::from_millis(150);
/// Repeats of each cell, half in each direction of the A-B-B-A order.
const REPEATS: usize = 5;
/// The alignment of the arena, for transparent huge pages.
const HUGE: usize = 2 << 20;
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

/// One expert's bytes.
struct ExpertData {
    /// Gate codes, scales and global.
    gate: (Vec<u8>, Vec<u8>, f32),
    /// Up codes, scales and global.
    up: (Vec<u8>, Vec<u8>, f32),
    /// Down codes, scales and global.
    down: (Vec<u8>, Vec<u8>, f32),
}

/// The tensor lookup across the shards.
struct Checkpoint {
    /// The text of the index.
    index: String,
    /// Open shards with their header text, by file name.
    shards: Vec<(String, File, String, u64)>,
}

impl Checkpoint {
    /// Opens the index.
    fn open() -> Self {
        let index =
            std::fs::read_to_string(Path::new(MODEL_DIR).join("model.safetensors.index.json"))
                .expect("the checkpoint index");
        Self {
            index,
            shards: Vec::new(),
        }
    }

    /// Finds the position of a tensor's shard, opening it on first use.
    fn shard_of(&mut self, key: &str) -> usize {
        let needle = format!("\"{key}\"");
        let at = self.index.find(&needle).expect("a tensor in the index") + needle.len();
        let rest = &self.index[at..];
        let start = rest.find("model-").unwrap();
        let name = rest[start..start + rest[start..].find('"').unwrap()].to_owned();
        if let Some(position) = self.shards.iter().position(|shard| shard.0 == name) {
            return position;
        }

        let file = File::open(Path::new(MODEL_DIR).join(&name)).unwrap();
        let mut length = [0; 8];
        file.read_exact_at(&mut length, 0).unwrap();
        let length = u64::from_le_bytes(length);
        let mut header = vec![0; length as usize];
        file.read_exact_at(&mut header, 8).unwrap();
        self.shards
            .push((name, file, String::from_utf8(header).unwrap(), 8 + length));
        self.shards.len() - 1
    }

    /// Reads one tensor.
    fn tensor(&mut self, key: &str) -> Vec<u8> {
        let shard = self.shard_of(key);
        let (_, file, header, base) = &self.shards[shard];
        let needle = format!("\"{key}\"");
        let entry = &header[header.find(&needle).unwrap()..];
        let offsets = &entry[entry.find("data_offsets").unwrap()..];
        let open = offsets.find('[').unwrap();
        let close = offsets.find(']').unwrap();
        let (first, last) = offsets[open + 1..close].split_once(',').unwrap();
        let first: u64 = first.trim().parse().unwrap();
        let last: u64 = last.trim().parse().unwrap();
        let mut bytes = vec![0; (last - first) as usize];
        file.read_exact_at(&mut bytes, base + first).unwrap();
        bytes
    }

    /// Reads one matrix of an expert.
    fn matrix(&mut self, (layer, expert, name): (usize, usize, &str)) -> (Vec<u8>, Vec<u8>, f32) {
        let prefix = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{name}");
        let codes = self.tensor(&format!("{prefix}.weight"));
        let scales = self.tensor(&format!("{prefix}.weight_scale"));
        let global = self.tensor(&format!("{prefix}.weight_scale_2"));
        let global = f32::from_le_bytes(global[..4].try_into().unwrap());
        (codes, scales, global)
    }

    /// Reads a set of experts, walking through layers.
    fn experts(&mut self, count: usize) -> Vec<ExpertData> {
        (0..count)
            .map(|index| {
                let (layer, expert) = (index / 256, index % 256);
                ExpertData {
                    gate: self.matrix((layer, expert, "gate_proj")),
                    up: self.matrix((layer, expert, "up_proj")),
                    down: self.matrix((layer, expert, "down_proj")),
                }
            })
            .collect()
    }
}

/// Views one expert's bytes through the checked API.
fn view(data: &ExpertData) -> ExpertWeights<'_> {
    ExpertWeights::new(ExpertParts {
        gate_codes: &data.gate.0,
        gate_scales: &data.gate.1,
        gate_global: data.gate.2,
        up_codes: &data.up.0,
        up_scales: &data.up.1,
        up_global: data.up.2,
        down_codes: &data.down.0,
        down_scales: &data.down.1,
        down_global: data.down.2,
    })
    .unwrap()
}

/// Sequential bytes of an expert for the arena, and their position in it.
fn arena_len(data: &[ExpertData]) -> usize {
    data.iter()
        .map(|expert| {
            expert.gate.0.len()
                + expert.gate.1.len()
                + expert.up.0.len()
                + expert.up.1.len()
                + expert.down.0.len()
                + expert.down.1.len()
        })
        .sum()
}

/// Copies experts into one buffer and views them there.
fn view_in_arena<'a>((data, arena): (&[ExpertData], &'a mut [u8])) -> Vec<ExpertWeights<'a>> {
    let mut cursor = 0;
    for expert in data {
        for tensor in [
            &expert.gate.0,
            &expert.gate.1,
            &expert.up.0,
            &expert.up.1,
            &expert.down.0,
            &expert.down.1,
        ] {
            arena[cursor..cursor + tensor.len()].copy_from_slice(tensor);
            cursor += tensor.len();
        }
    }

    let arena: &'a [u8] = arena;
    let mut views = Vec::with_capacity(data.len());
    let mut cursor = 0;
    let mut take = |len: usize| {
        let part = &arena[cursor..cursor + len];
        cursor += len;
        part
    };
    for expert in data {
        let (gate_codes, gate_scales) = (take(expert.gate.0.len()), take(expert.gate.1.len()));
        let (up_codes, up_scales) = (take(expert.up.0.len()), take(expert.up.1.len()));
        let (down_codes, down_scales) = (take(expert.down.0.len()), take(expert.down.1.len()));
        views.push(
            ExpertWeights::new(ExpertParts {
                gate_codes,
                gate_scales,
                gate_global: expert.gate.2,
                up_codes,
                up_scales,
                up_global: expert.up.2,
                down_codes,
                down_scales,
                down_global: expert.down.2,
            })
            .unwrap(),
        );
    }

    views
}

/// Activations of about unit variance with a heavier tail than a Gaussian.
fn activations(tokens: usize) -> Vec<f32> {
    let mut rng = Rng(0x1357_9bdf_0246_8ace);
    (0..tokens * 2048)
        .map(|_| {
            let base = (0..4).map(|_| rng.float() - 0.5).sum::<f32>() * 1.7;
            if rng.next().is_multiple_of(100) {
                base * 6.0
            } else {
                base
            }
        })
        .collect()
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

/// The logical CPUs of a named thread placement, with the caller's first. CPU 0 goes last among the
/// P-cores because it takes more interrupts.
fn placement(topology: &Topology, name: &str) -> Vec<usize> {
    let mut primaries = topology.performance.clone();
    primaries.rotate_left(1);
    let e_cores = topology.efficiency.clone();
    let siblings = topology.siblings.clone();
    match name {
        "P1" => primaries[..1].to_vec(),
        "P4" => primaries[..4].to_vec(),
        "P8" => primaries,
        "P8+SMT=16" => [primaries, siblings].concat(),
        "P8+E8=16" => [primaries, e_cores].concat(),
        "all=24" => [primaries, e_cores, siblings].concat(),
        "E1" => e_cores[..1].to_vec(),
        "E4" => e_cores[..4].to_vec(),
        "E8" => e_cores,
        _ => panic!("unknown placement {name}"),
    }
}

/// An executor on a placement.
fn executor(
    (cpus, variant, spin): (Vec<usize>, KernelVariant, Duration),
    capacity: usize,
) -> Executor {
    let pool = WorkerPool::new(&PoolConfig {
        threads: cpus.len(),
        cpus,
        pin_caller: true,
        spin,
    })
    .unwrap();
    Executor::new((pool, Kernel::with_variant(variant).unwrap()), capacity)
}

/// Single-thread cost of each variant by token count, warm and cold.
fn bench_kernel(experts: &[ExpertWeights<'_>], inputs: &[f32]) {
    say_load("single thread on one P-core, one expert job");
    say!("variant    tokens  cache   us/job (min..max)        us/token  GB/s of weights");
    gravel_cpu::topology::pin_current_thread(2).unwrap();
    let variants = [
        KernelVariant::Avx2Float,
        KernelVariant::Avx2,
        KernelVariant::AvxVnni,
    ];
    let expert_bytes = 1_769_472.0;
    let mut scratch = ExpertScratch::new(64);
    let mut out = vec![0.0; 64 * 2048];
    for tokens in [1, 2, 3, 4, 8, 16, 64] {
        for cold in [false, true] {
            let mut results = vec![Vec::new(); variants.len()];
            let mut rng = Rng(99);
            for repeat in 0..REPEATS {
                let order: Vec<usize> = if repeat % 2 == 0 {
                    (0..variants.len()).collect()
                } else {
                    (0..variants.len()).rev().collect()
                };
                for which in order {
                    let kernel = Kernel::with_variant(variants[which]).unwrap();
                    let start = Instant::now();
                    let mut jobs = 0u32;
                    while start.elapsed() < RUN {
                        let index = if cold {
                            (rng.next() as usize) % experts.len()
                        } else {
                            0
                        };
                        kernel
                            .forward(ExpertJob {
                                weights: &experts[index],
                                inputs: TokenInputs::F32(&inputs[..tokens * 2048]),
                                tokens: None,
                                out: &mut out[..tokens * 2048],
                                scratch: &mut scratch,
                            })
                            .unwrap();
                        black_box(&mut out);
                        jobs += 1;
                    }

                    results[which].push(start.elapsed().as_secs_f64() * 1e6 / f64::from(jobs));
                }
            }

            for (variant, samples) in variants.iter().zip(&mut results) {
                let (median, low, high) = spread(samples);
                say!(
                    "{:<10} {:>6}  {:<5} {:>9.1} ({:>7.1}..{:>7.1})  {:>8.1}  {:>6.1}",
                    format!("{variant:?}"),
                    tokens,
                    if cold { "cold" } else { "warm" },
                    median,
                    low,
                    high,
                    median / tokens as f64,
                    expert_bytes / median / 1e3
                );
            }
        }
    }
}

/// Throughput with one expert per item across placements.
fn bench_threads(experts: &[ExpertWeights<'_>], (inputs, topology): (&[f32], &Topology)) {
    say_load("throughput: experts spread over threads, one expert per item");
    say!(
        "placement  tokens cache  variant    jobs/s (min..max)         us/job*thread  GB/s of weights"
    );
    let picks: Vec<u32> = (0..64).collect();
    let expert_bytes = 1_769_472.0;
    for name in [
        "P1",
        "P4",
        "P8",
        "P8+SMT=16",
        "P8+E8=16",
        "all=24",
        "E1",
        "E8",
    ] {
        for variant in [KernelVariant::Avx2, KernelVariant::AvxVnni] {
            let cpus = placement(topology, name);
            let threads = cpus.len();
            let mut executor = executor((cpus, variant, Duration::from_micros(100)), 64);
            for tokens in [1, 8, 64] {
                for cold in [false, true] {
                    let mut rng = Rng(7);
                    let batch = threads * 4;
                    let mut samples = Vec::new();
                    let mut out = vec![0.0; batch * tokens * 2048];
                    for _ in 0..REPEATS {
                        let start = Instant::now();
                        let mut jobs = 0u64;
                        while start.elapsed() < RUN {
                            let tasks: Vec<ExpertTask<'_>> = (0..batch)
                                .map(|task| ExpertTask {
                                    expert: if cold {
                                        (rng.next() as usize % experts.len()) as u32
                                    } else {
                                        (task % threads) as u32
                                    },
                                    tokens: &picks[..tokens],
                                })
                                .collect();
                            executor
                                .run_layer(LayerJob {
                                    weights: experts,
                                    inputs: TokenInputs::F32(inputs),
                                    tasks: &tasks,
                                    out: &mut out,
                                })
                                .unwrap();
                            jobs += batch as u64;
                        }

                        samples.push(jobs as f64 / start.elapsed().as_secs_f64());
                    }

                    let (median, low, high) = spread(&mut samples);
                    say!(
                        "{:<10} {:>5}  {:<5} {:<8} {:>9.0} ({:>7.0}..{:>7.0})  {:>10.1}  {:>6.1}",
                        name,
                        tokens,
                        if cold { "cold" } else { "warm" },
                        format!("{variant:?}"),
                        median,
                        low,
                        high,
                        threads as f64 * 1e6 / median,
                        median * expert_bytes / 1e9
                    );
                }
            }
        }
    }
}

/// Latency of a single expert with its rows split over the threads.
fn bench_split(experts: &[ExpertWeights<'_>], (inputs, topology): (&[f32], &Topology)) {
    say_load("latency: one expert with rows split over threads (AVX2)");
    say!("placement  tokens cache   p50 us   p99 us");
    let picks: Vec<u32> = (0..64).collect();
    for name in ["P1", "P4", "P8", "P8+SMT=16", "P8+E8=16", "all=24"] {
        let cpus = placement(topology, name);
        let mut executor = executor((cpus, KernelVariant::Avx2, Duration::from_micros(100)), 64);
        for tokens in [1, 2, 4, 8, 64] {
            for cold in [false, true] {
                let mut rng = Rng(11);
                let mut out = vec![0.0; tokens * 2048];
                let mut samples = Vec::new();
                let begin = Instant::now();
                while begin.elapsed() < RUN * 3 {
                    let index = if cold {
                        rng.next() as usize % experts.len()
                    } else {
                        0
                    };
                    let start = Instant::now();
                    executor
                        .run_split(SplitJob {
                            weights: &experts[index],
                            inputs: TokenInputs::F32(inputs),
                            tokens: Some(&picks[..tokens]),
                            out: &mut out,
                        })
                        .unwrap();
                    samples.push(start.elapsed().as_secs_f64() * 1e6);
                }

                samples.sort_by(f64::total_cmp);
                say!(
                    "{:<10} {:>5}  {:<5} {:>8.1} {:>8.1}",
                    name,
                    tokens,
                    if cold { "cold" } else { "warm" },
                    percentile(&samples, 0.5),
                    percentile(&samples, 0.99)
                );
            }
        }
    }
}

/// The key scenario: `count` random cold experts per layer, one token each, with a gap between
/// layers in which workers spin or sleep as they would while the GPU runs.
fn bench_layer(experts: &[ExpertWeights<'_>], (inputs, topology): (&[f32], &Topology)) {
    say_load("decode layer: K cold experts of T tokens each, 75 us gap between layers");
    say!("placement   K  T variant   p50 us   p99 us  p99.9 us  budget-share-of-75us*T (p50)");
    for name in ["P4", "P8", "P8+E8=16", "P8+SMT=16", "all=24"] {
        let cpus = placement(topology, name);
        let mut executor = executor((cpus, KernelVariant::Avx2, Duration::from_micros(200)), 8);
        let mut rng = Rng(21);
        let variant = KernelVariant::Avx2;
        for tokens in [1usize, 2, 4, 8] {
            for count in [1, 2, 3, 4, 6, 8, 16] {
                let picks: Vec<u32> = (0..tokens as u32).collect();
                let picks = &picks[..];
                let mut out = vec![0.0; count * tokens * 2048];
                let mut samples = Vec::new();
                let begin = Instant::now();
                while begin.elapsed() < Duration::from_millis(600) {
                    let tasks: Vec<ExpertTask<'_>> = (0..count)
                        .map(|_| ExpertTask {
                            expert: (rng.next() as usize % experts.len()) as u32,
                            tokens: picks,
                        })
                        .collect();
                    let gap = Instant::now();
                    while gap.elapsed() < Duration::from_micros(75) {
                        std::hint::spin_loop();
                    }

                    let start = Instant::now();
                    executor
                        .run_layer(LayerJob {
                            weights: experts,
                            inputs: TokenInputs::F32(inputs),
                            tasks: &tasks,
                            out: &mut out,
                        })
                        .unwrap();
                    samples.push(start.elapsed().as_secs_f64() * 1e6);
                }

                samples.sort_by(f64::total_cmp);
                let median = percentile(&samples, 0.5);
                say!(
                    "{:<10} {:>2} {:>2} {:<8} {:>7.1} {:>8.1} {:>9.1}  {:>6.0}%",
                    name,
                    count,
                    tokens,
                    format!("{variant:?}"),
                    median,
                    percentile(&samples, 0.99),
                    percentile(&samples, 0.999),
                    median / (LAYER_BUDGET_US * tokens as f64) * 100.0
                );
            }
        }
    }
}

/// The contenders of [`bench_layout`].
const LAYOUTS: [(&str, KernelVariant); 4] = [
    ("rows", KernelVariant::Avx2),
    ("tiled", KernelVariant::Avx2),
    ("tiled", KernelVariant::AvxVnni),
    ("rows", KernelVariant::AvxVnni),
];

/// One thread pool's executor of either layout.
enum LayoutRunner {
    /// Row-major weights, outputs per expert.
    Rows(Executor),
    /// Tile-major weights, one weighted partial sum.
    Tiled(Box<PartialExecutor>),
}

/// Builds the pool of a placement and the executor of one contender.
fn layout_runner((cpus, layout, variant): (Vec<usize>, &str, KernelVariant)) -> LayoutRunner {
    let pool = WorkerPool::new(&PoolConfig {
        threads: cpus.len(),
        cpus,
        pin_caller: true,
        spin: Duration::from_micros(200),
    })
    .unwrap();
    if layout == "rows" {
        return LayoutRunner::Rows(Executor::new(
            (pool, Kernel::with_variant(variant).unwrap()),
            8,
        ));
    }

    LayoutRunner::Tiled(Box::new(PartialExecutor::new((pool, variant, 8)).unwrap()))
}

/// Copies the experts tile-major into one arena, 2 MiB aligned.
fn tile_all((data, arena): (&[ExpertData], &mut Vec<u8>)) -> usize {
    let bytes = 3 * gravel_cpu::partial::TILED_MATRIX_BYTES;
    arena.resize(data.len() * bytes + HUGE, 0);
    let start = (HUGE - arena.as_ptr() as usize % HUGE) % HUGE;
    let mut payload = Vec::with_capacity(bytes);
    for (expert, out) in data.iter().zip(arena[start..].chunks_exact_mut(bytes)) {
        payload.clear();
        for part in [&expert.gate.0, &expert.up.0, &expert.down.0] {
            payload.extend_from_slice(part);
        }

        for part in [&expert.gate.1, &expert.up.1, &expert.down.1] {
            payload.extend_from_slice(part);
        }

        tile_payload((&payload, out)).unwrap();
    }

    start
}

/// Row-major against tile-major weights on the same real experts, both as one layer of K cold experts
/// serving the same T rows. Every placement runs the contenders forwards and then backwards.
fn bench_layout(
    (data, experts): (&[ExpertData], &[ExpertWeights<'_>]),
    (inputs, topology): (&[f32], &Topology),
) {
    say_load("layout: a layer of K cold experts for T rows, p50 us forwards / backwards (p99)");
    let mut arena = Vec::new();
    let start = tile_all((data, &mut arena));
    let bytes = 3 * gravel_cpu::partial::TILED_MATRIX_BYTES;
    let tiled: Vec<TiledExpert<'_>> = data
        .iter()
        .zip(arena[start..].chunks_exact(bytes))
        .map(|(data, weights)| {
            TiledExpert::new((weights, [data.gate.2, data.up.2, data.down.2])).unwrap()
        })
        .collect();
    say!("placement   K  T  layout kernel        first   second      p99");
    let rows: Vec<u32> = (0..8).collect();
    let ones = [1.0f32; 8];
    for name in ["P1", "P4", "P8"] {
        for (count, tokens) in [
            (1, 1),
            (2, 1),
            (4, 1),
            (8, 1),
            (1, 2),
            (2, 2),
            (4, 2),
            (1, 8),
            (4, 8),
        ] {
            let mut results = vec![Vec::new(); LAYOUTS.len()];
            for which in [0, 1, 2, 3, 3, 2, 1, 0] {
                let (layout, variant) = LAYOUTS[which];
                let mut runner = layout_runner((placement(topology, name), layout, variant));
                let mut rng = Rng(21);
                let mut samples = Vec::new();
                let mut out = vec![0.0f32; count * tokens * 2048];
                let begin = Instant::now();
                while begin.elapsed() < Duration::from_millis(300) {
                    let picks: Vec<usize> = (0..count)
                        .map(|_| rng.next() as usize % experts.len())
                        .collect();
                    let gap = Instant::now();
                    while gap.elapsed() < Duration::from_micros(75) {
                        std::hint::spin_loop();
                    }

                    let inputs = TokenInputs::F32(&inputs[..tokens * 2048]);
                    let start = Instant::now();
                    match &mut runner {
                        LayoutRunner::Rows(executor) => {
                            let tasks: Vec<ExpertTask<'_>> = picks
                                .iter()
                                .map(|pick| ExpertTask {
                                    expert: *pick as u32,
                                    tokens: &rows[..tokens],
                                })
                                .collect();
                            executor
                                .run_layer(LayerJob {
                                    weights: experts,
                                    inputs,
                                    tasks: &tasks,
                                    out: &mut out,
                                })
                                .unwrap();
                        }
                        LayoutRunner::Tiled(executor) => {
                            let groups: Vec<ExpertRows<'_>> = picks
                                .iter()
                                .map(|pick| ExpertRows {
                                    expert: tiled[*pick],
                                    rows: &rows[..tokens],
                                    weights: &ones[..tokens],
                                })
                                .collect();
                            executor
                                .run(PartialJob {
                                    experts: &groups,
                                    inputs,
                                    partial: &mut out[..tokens * 2048],
                                })
                                .unwrap();
                        }
                    }

                    samples.push(start.elapsed().as_secs_f64() * 1e6);
                    black_box(&mut out);
                }

                samples.sort_by(f64::total_cmp);
                results[which].push((percentile(&samples, 0.5), percentile(&samples, 0.99)));
            }

            for ((layout, variant), runs) in LAYOUTS.iter().zip(&results) {
                say!(
                    "{:<10} {:>2} {:>2}  {:<6} {:<10} {:>8.1} {:>8.1} {:>8.1}",
                    name,
                    count,
                    tokens,
                    layout,
                    format!("{variant:?}"),
                    runs[0].0,
                    runs[1].0,
                    runs[0].1.max(runs[1].1)
                );
            }
        }
    }
}

/// Read bandwidth of plain 256-bit loads over per-thread buffers larger than the L3.
fn bench_memory(topology: &Topology) {
    say_load("memory read bandwidth, each thread over its own 512 MiB");
    say!("placement  GB/s total (min..max)   GB/s per thread");
    for name in [
        "P1",
        "P4",
        "P8",
        "P8+E8=16",
        "P8+SMT=16",
        "all=24",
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
    for name in ["P4", "P8", "P8+E8=16", "all=24"] {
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let wants = |section: &str| {
        let named = args
            .iter()
            .any(|arg| !arg.starts_with("--") && arg.parse::<usize>().is_err());
        !named || args.iter().any(|arg| arg == section)
    };
    let use_arena = !args.iter().any(|arg| arg == "--no-arena");
    let count = args
        .iter()
        .position(|arg| arg == "--experts")
        .map_or(1024, |at| args[at + 1].parse().unwrap());
    let topology = Topology::detect().unwrap();
    assert_eq!(
        topology
            .cpus_for((CoreOrder::PhysicalFirst, 16))
            .unwrap()
            .len(),
        16
    );
    let inputs = activations(64);
    say!(
        "detected kernel: {:?}; thp: {}; governor: {}",
        Kernel::detect().variant(),
        std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
            .unwrap_or_default()
            .trim(),
        std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
            .unwrap_or_default()
            .trim()
    );
    if wants("memory") {
        bench_memory(&topology);
    }

    if wants("pool") {
        bench_pool(&topology);
    }

    let wants_experts = ["kernel", "threads", "split", "layer", "layout"]
        .iter()
        .any(|name| wants(name));
    if !wants_experts {
        return;
    }

    let start = Instant::now();
    let data = Checkpoint::open().experts(count);
    let mut arena_store = vec![0u8; arena_len(&data) + HUGE];
    let misalignment = arena_store.as_ptr() as usize % HUGE;
    let arena = &mut arena_store[(HUGE - misalignment) % HUGE..];
    let experts: Vec<ExpertWeights<'_>> = if use_arena {
        view_in_arena((&data, arena))
    } else {
        data.iter().map(view).collect()
    };
    say!(
        "loaded {count} real experts in {:.1?}, arena: {use_arena}",
        start.elapsed()
    );
    if wants("kernel") {
        bench_kernel(&experts, &inputs);
    }

    if wants("threads") {
        bench_threads(&experts, (&inputs, &topology));
    }

    if wants("split") {
        bench_split(&experts, (&inputs, &topology));
    }

    if wants("layout") {
        bench_layout((&data, &experts), (&inputs, &topology));
    }

    if wants("layer") {
        bench_layer(&experts, (&inputs, &topology));
    }
}
