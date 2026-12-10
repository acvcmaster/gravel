//! Microbenchmarks of the expert paths, launch overhead, host-mapped memory and doorbells.
//!
//! Run with `cargo run --release -p gravel-kernels --example kernel_bench`. Each table prints the
//! median and the spread `(max - min) / median` over A-B-B-A samples. Nothing here is a claim about
//! a whole-model target: these are single-expert primitives on synthetic checkpoint-shaped data.

#![allow(clippy::unwrap_used, reason = "a benchmark fails by panicking")]
#![allow(
    clippy::cast_precision_loss,
    reason = "timing arithmetic tolerates rounding"
)]
#![allow(
    clippy::cast_possible_truncation,
    reason = "timing arithmetic tolerates rounding"
)]
#![allow(
    clippy::cast_sign_loss,
    reason = "timing arithmetic tolerates rounding"
)]

use gravel_kernels::expert::{Batch, ExpertOnDevice, Trace};
use gravel_kernels::fixture::{self, ScaleRange};
use gravel_kernels::params::{DoorbellParams, HostTrafficParams, NoopParams};
use gravel_kernels::{HOST_TRAFFIC_THREAD_BYTES, HOST_TRAFFIC_THREADS, Kernels};
use gravel_sys::cuda::{Context, Device, DevicePtr, HostRange, HostView, Stream};
use gravel_sys::nvml::Nvml;
use gravel_sys::pinned::PinPool;
use std::io::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// The batch sizes the plan asks about.
const BATCHES: [usize; 9] = [1, 2, 4, 8, 16, 32, 64, 256, 1024];
/// Distinct experts in the cycled measurement. At 1.6875 MiB each this is 108 MiB, past any L2 here.
const CYCLED_EXPERTS: usize = 64;
/// Time spent on one sample.
const DWELL: Duration = Duration::from_millis(120);
/// A-B-B-A repetitions per batch size.
const ROUNDS: usize = 3;
/// Size of the pinned region for bandwidth runs: past any cache on the way.
const TRAFFIC_BYTES: usize = 512 << 20;
/// Bandwidth samples per direction.
const TRAFFIC_SAMPLES: usize = 7;
/// Round trips per doorbell run.
const DOORBELL_TRIPS: u32 = 20_000;
/// Reads a doorbell side waits before giving up.
const SPIN_LIMIT: u32 = 20_000_000;

/// Writes one line to stdout.
macro_rules! say {
    ($($argument:tt)*) => {
        writeln!(std::io::stdout().lock(), $($argument)*).unwrap()
    };
}

/// An execution path of an expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    /// E2M1 decoded in registers, FP16 activations.
    E2m1,
    /// Native FP4 tensor core, W4A4.
    Fp4,
}

impl Path {
    /// Returns the launches one expert takes.
    fn launches(self) -> usize {
        match self {
            Self::E2m1 => 2,
            Self::Fp4 => 4,
        }
    }
}

/// One card with its experts.
struct Rig {
    /// The device.
    device: Device,
    /// The context.
    context: Context,
    /// The kernels.
    kernels: Kernels,
    /// A stream.
    stream: Stream,
    /// Experts to cycle through; index 0 alone is the warm case.
    experts: Vec<ExpertOnDevice>,
}

/// Summary statistics of samples.
#[derive(Clone, Copy, Debug)]
struct Stats {
    /// The median.
    median: f64,
    /// `(max - min) / median`, in percent.
    spread: f64,
}

/// Computes [`Stats`].
fn stats(samples: &[f64]) -> Stats {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    let (first, last) = (sorted[0], sorted[sorted.len() - 1]);
    Stats {
        median,
        spread: 100.0 * (last - first) / median,
    }
}

/// Returns the sample at this rank, in thousandths.
fn permille(sorted: &[f64], rank: usize) -> f64 {
    sorted[(sorted.len() - 1) * rank / 1000]
}

/// Opens one card and uploads its experts.
fn open(ordinal: u32) -> Rig {
    let device = Device::get(ordinal).unwrap();
    let context = Context::new(&device).unwrap();
    let kernels = Kernels::load(&context).unwrap();
    let stream = context.stream().unwrap();
    let experts = (0..CYCLED_EXPERTS)
        .map(|index| {
            let expert = fixture::expert((100 + index as u64, ScaleRange::CHECKPOINT));
            ExpertOnDevice::upload(&context, &expert).unwrap()
        })
        .collect();
    Rig {
        device,
        context,
        kernels,
        stream,
        experts,
    }
}

/// Queues one expert.
fn queue(rig: &Rig, (path, expert, batch): (Path, usize, &Batch)) {
    let on_device = &rig.experts[expert];
    match path {
        Path::E2m1 => rig
            .kernels
            .queue_expert_e2m1((&rig.stream, on_device, batch, Trace::Off))
            .unwrap(),
        Path::Fp4 => rig
            .kernels
            .queue_expert_fp4((&rig.stream, on_device, batch, Trace::Off))
            .unwrap(),
    }
}

/// Runs queued experts for one dwell and returns rows per second.
fn throughput(rig: &Rig, (path, cycled, batch): (Path, bool, &Batch)) -> f64 {
    let span = if cycled { CYCLED_EXPERTS } else { 1 };
    let mut chunk = 1usize;
    let mut done = 0usize;
    let mut next = 0usize;
    let start = Instant::now();
    while start.elapsed() < DWELL {
        let before = Instant::now();
        for _ in 0..chunk {
            queue(rig, (path, next % span, batch));
            next += 1;
        }

        rig.stream.sync().unwrap();
        done += chunk;
        if before.elapsed() < Duration::from_millis(10) {
            chunk *= 2;
        }
    }

    (done * batch.tokens as usize) as f64 / start.elapsed().as_secs_f64()
}

/// Runs one expert at a time, waiting for each. Returns the median latency in microseconds.
fn latency(rig: &Rig, (path, batch): (Path, &Batch)) -> f64 {
    let mut samples = Vec::new();
    let start = Instant::now();
    while start.elapsed() < DWELL {
        let before = Instant::now();
        queue(rig, (path, 0, batch));
        rig.stream.sync().unwrap();
        samples.push(before.elapsed().as_secs_f64() * 1e6);
    }

    stats(&samples).median
}

/// Returns the GPU-side time of one expert in microseconds, from events around it.
fn gpu_time(rig: &Rig, (path, batch): (Path, &Batch)) -> f64 {
    let begin = rig.context.event().unwrap();
    let end = rig.context.event().unwrap();
    let samples: Vec<f64> = (0..32)
        .map(|_| {
            begin.record(&rig.stream).unwrap();
            queue(rig, (path, 0, batch));
            end.record(&rig.stream).unwrap();
            rig.stream.sync().unwrap();
            f64::from(end.elapsed_ms_since(&begin).unwrap()) * 1e3
        })
        .collect();
    stats(&samples).median
}

/// Prices launches with the empty kernel.
fn launch_overhead(rig: &Rig) {
    let params = NoopParams::default();
    let mut round_trip = Vec::new();
    for _ in 0..4000 {
        let before = Instant::now();
        rig.kernels.noop((&rig.stream, &params)).unwrap();
        rig.stream.sync().unwrap();
        round_trip.push(before.elapsed().as_secs_f64() * 1e6);
    }

    round_trip.sort_by(f64::total_cmp);
    let mut queue_only = Vec::new();
    for _ in 0..200 {
        for _ in 0..16 {
            let before = Instant::now();
            rig.kernels.noop((&rig.stream, &params)).unwrap();
            queue_only.push(before.elapsed().as_secs_f64() * 1e6);
        }

        rig.stream.sync().unwrap();
    }

    queue_only.sort_by(f64::total_cmp);
    let mut idle_sync = Vec::new();
    for _ in 0..4000 {
        let before = Instant::now();
        rig.stream.sync().unwrap();
        idle_sync.push(before.elapsed().as_secs_f64() * 1e6);
    }

    idle_sync.sort_by(f64::total_cmp);
    say!(
        "launch overhead: noop launch+sync p50 {:.2} us, p99 {:.2} us; launch call alone p50 {:.3} us, p99 {:.2} us; sync on idle stream p50 {:.3} us",
        permille(&round_trip, 500),
        permille(&round_trip, 990),
        permille(&queue_only, 500),
        permille(&queue_only, 990),
        permille(&idle_sync, 500),
    );
}

/// What a telemetry thread saw.
#[derive(Debug, Default)]
struct Seen {
    /// Graphics clocks of busy samples, in MHz.
    clocks: Vec<f64>,
    /// Highest memory clock.
    memory_clock: u32,
    /// Highest board power in watts.
    power_watts: f64,
    /// The enforced power limit in watts.
    limit_watts: f64,
    /// Highest temperature.
    temperature: u32,
    /// Highest `PCIe` generation and width while loaded.
    link: (u32, u32),
    /// Maximum link generation and width.
    max_link: (u32, u32),
    /// The sysfs link reading while loaded.
    sysfs: Option<(String, u32)>,
    /// Highest TX and RX traffic in MiB/s.
    traffic: (f64, f64),
}

/// Samples NVML until `stop`, and returns what it saw. Clock figures count only busy samples.
fn watch((bus_id, stop, with_traffic): (&str, &AtomicBool, bool)) -> Seen {
    let nvml = Nvml::init().unwrap();
    let gpu = nvml.gpu(bus_id).unwrap();
    let mut seen = Seen::default();
    while !stop.load(Ordering::Relaxed) {
        let sample = gpu.sample().unwrap();
        if sample.gpu_utilization > 0 {
            seen.clocks.push(f64::from(sample.graphics_clock_mhz));
        }

        seen.memory_clock = seen.memory_clock.max(sample.memory_clock_mhz);
        seen.power_watts = seen.power_watts.max(f64::from(sample.power_mw) / 1e3);
        seen.limit_watts = f64::from(sample.power_limit_mw) / 1e3;
        seen.temperature = seen.temperature.max(sample.temperature_c);
        seen.link = (
            seen.link.0.max(sample.link.generation),
            seen.link.1.max(sample.link.width),
        );
        seen.max_link = (sample.link.max_generation, sample.link.max_width);
        seen.sysfs = gpu.sysfs_link();
        if with_traffic {
            let traffic = gpu.pcie_throughput().unwrap();
            seen.traffic = (
                seen.traffic.0.max(f64::from(traffic.tx_kib_s) / 1024.0),
                seen.traffic.1.max(f64::from(traffic.rx_kib_s) / 1024.0),
            );
        }

        thread::sleep(Duration::from_millis(50));
    }

    seen
}

/// Formats a [`Seen`] as one line.
fn describe(seen: &Seen) -> String {
    let mut clocks = seen.clocks.clone();
    clocks.sort_by(f64::total_cmp);
    let (low, middle, high) = if clocks.is_empty() {
        (0.0, 0.0, 0.0)
    } else {
        (
            permille(&clocks, 50),
            permille(&clocks, 500),
            permille(&clocks, 950),
        )
    };
    format!(
        "power limit {:.0} W, peak {:.0} W; graphics clock p5/p50/p95 {low:.0}/{middle:.0}/{high:.0} MHz over {} busy samples, memory clock {} MHz; \
         peak {} C; NVML link peak Gen{} x{} (max Gen{} x{}); sysfs {:?}; NVML traffic peak TX {:.0} / RX {:.0} MiB/s",
        seen.limit_watts,
        seen.power_watts,
        clocks.len(),
        seen.memory_clock,
        seen.temperature,
        seen.link.0,
        seen.link.1,
        seen.max_link.0,
        seen.max_link.1,
        seen.sysfs,
        seen.traffic.0,
        seen.traffic.1,
    )
}

/// Prints warm FP4 throughput for several single experts, showing dependence on their addresses.
fn address_sensitivity(rig: &Rig) {
    let tokens = 256;
    let activations = fixture::activations((7, tokens));
    let batch = Batch::new(&rig.context, &activations).unwrap();
    let rates: Vec<String> = [0usize, 1, 2, 3, 7, 15, 31, 63]
        .iter()
        .map(|expert| {
            let start = Instant::now();
            let mut done = 0usize;
            while start.elapsed() < DWELL {
                for _ in 0..64 {
                    queue(rig, (Path::Fp4, *expert, &batch));
                }

                rig.stream.sync().unwrap();
                done += 64;
            }

            let rate = (done * tokens) as f64 / start.elapsed().as_secs_f64();
            format!("#{expert}: {:.2}M", rate / 1e6)
        })
        .collect();
    say!(
        "FP4 rows/s at T=256 by which expert is repeated: {}",
        rates.join(", ")
    );
}

/// One row of the expert table.
struct Row {
    /// Tokens per expert.
    tokens: usize,
    /// The path.
    path: Path,
    /// Rows per second on one expert.
    warm: Stats,
    /// Rows per second cycling distinct experts.
    cycled: Stats,
    /// Median launch-to-sync latency of one expert, in microseconds.
    latency: Stats,
    /// GPU-side time of one expert, in microseconds.
    gpu: Stats,
}

/// Measures both paths at one batch size in A-B-B-A order.
fn measure_batch(rig: &Rig, tokens: usize) -> [Row; 2] {
    let activations = fixture::activations((tokens as u64, tokens));
    let batch = Batch::new(&rig.context, &activations).unwrap();
    let order = [Path::E2m1, Path::Fp4, Path::Fp4, Path::E2m1];
    let mut samples: [[Vec<f64>; 4]; 2] = Default::default();
    for _ in 0..ROUNDS {
        for path in order {
            let slot = &mut samples[usize::from(path == Path::Fp4)];
            slot[0].push(throughput(rig, (path, false, &batch)));
            slot[1].push(throughput(rig, (path, true, &batch)));
            slot[2].push(latency(rig, (path, &batch)));
            slot[3].push(gpu_time(rig, (path, &batch)));
        }
    }

    [Path::E2m1, Path::Fp4].map(|path| {
        let slot = &samples[usize::from(path == Path::Fp4)];
        Row {
            tokens,
            path,
            warm: stats(&slot[0]),
            cycled: stats(&slot[1]),
            latency: stats(&slot[2]),
            gpu: stats(&slot[3]),
        }
    })
}

/// Prints the expert table and the crossover for one card.
fn expert_table(rig: &Rig) {
    let bus_id = rig.device.pci_bus_id().unwrap();
    let stop = AtomicBool::new(false);
    let (rows, seen) = thread::scope(|scope| {
        let watcher = scope.spawn(|| watch((&bus_id, &stop, false)));
        let rows: Vec<Row> = BATCHES
            .iter()
            .flat_map(|tokens| measure_batch(rig, *tokens))
            .collect();
        stop.store(true, Ordering::Relaxed);
        (rows, watcher.join().unwrap())
    });

    say!(
        "\n| T | path | launches | rows/s warm | spread | rows/s cycled | spread | latency us | spread | GPU us | per-launch us |"
    );
    say!("|---|---|---|---|---|---|---|---|---|---|---|");
    for row in &rows {
        say!(
            "| {} | {:?} | {} | {:.0} | {:.1}% | {:.0} | {:.1}% | {:.1} | {:.1}% | {:.1} | {:.1} |",
            row.tokens,
            row.path,
            row.path.launches(),
            row.warm.median,
            row.warm.spread,
            row.cycled.median,
            row.cycled.spread,
            row.latency.median,
            row.latency.spread,
            row.gpu.median,
            row.latency.median / row.path.launches() as f64,
        );
    }

    say!("\nconditions during this table: {}", describe(&seen));
    crossover((&rows, "warm", |row| row.warm.median));
    crossover((&rows, "cycled", |row| row.cycled.median));
    crossover((&rows, "latency", |row| 1.0 / row.latency.median));
}

/// Prints the smallest batch from which FP4 beats E2M1 at every larger size, if any.
fn crossover((rows, label, metric): (&[Row], &str, fn(&Row) -> f64)) {
    let wins: Vec<(usize, bool)> = rows
        .chunks(2)
        .map(|pair| (pair[0].tokens, metric(&pair[1]) > metric(&pair[0])))
        .collect();
    let lasting = wins
        .iter()
        .rposition(|(_, win)| !*win)
        .map_or(Some(0), |last| (last + 1 < wins.len()).then_some(last + 1));
    match lasting {
        Some(index) => say!(
            "crossover ({label}): FP4 wins from T={} up (at every measured size above)",
            wins[index].0
        ),
        None => say!("crossover ({label}): FP4 never wins at the largest size measured"),
    }

    let pairs: Vec<String> = rows
        .chunks(2)
        .map(|pair| {
            format!(
                "T={}: {:.2}x",
                pair[0].tokens,
                metric(&pair[1]) / metric(&pair[0])
            )
        })
        .collect();
    say!("FP4 / E2M1 ({label}): {}", pairs.join(", "));
}

/// Access widths measured against mapped memory, in bytes.
const ACCESSES: [u32; 3] = [4, 8, 16];

/// Mapped-memory traffic numbers, per entry of [`ACCESSES`].
struct Traffic {
    /// GPU reads of host memory, in GB/s.
    read: [Stats; 3],
    /// GPU writes to host memory, in GB/s.
    write: [Stats; 3],
}

impl Traffic {
    /// Formats the numbers.
    fn describe(&self) -> String {
        let cell = |stats: &[Stats; 3]| {
            let parts: Vec<String> = ACCESSES
                .iter()
                .zip(stats)
                .map(|(bytes, stat)| {
                    format!("{bytes} B {:.2} GB/s ({:.1}%)", stat.median, stat.spread)
                })
                .collect();
            parts.join(", ")
        };
        format!(
            "mapped read {}; mapped write {}",
            cell(&self.read),
            cell(&self.write)
        )
    }
}

/// Runs traffic in one direction, returning GB/s of one run.
fn traffic_run(rig: &Rig, (params, bytes): (&HostTrafficParams, usize)) -> f64 {
    let before = Instant::now();
    rig.kernels
        .host_traffic((&rig.stream, params, bytes))
        .unwrap();
    rig.stream.sync().unwrap();
    bytes as f64 / before.elapsed().as_secs_f64() / 1e9
}

/// Measures GPU bandwidth to host-mapped memory in both directions.
fn host_traffic(rig: &Rig, (region, sink): (DevicePtr, DevicePtr)) -> Traffic {
    let per_block = HOST_TRAFFIC_THREADS as usize * HOST_TRAFFIC_THREAD_BYTES;
    let bytes = TRAFFIC_BYTES / per_block * per_block;
    let sample = |write: u32, access_bytes: u32| {
        let params = HostTrafficParams {
            region: region.0,
            sink: sink.0,
            sink_words: 1 << 16,
            write,
            access_bytes,
            reserved: 0,
        };
        let samples: Vec<f64> = (0..TRAFFIC_SAMPLES)
            .map(|_| traffic_run(rig, (&params, bytes)))
            .collect();
        stats(&samples)
    };
    Traffic {
        read: ACCESSES.map(|access| sample(0, access)),
        write: ACCESSES.map(|access| sample(1, access)),
    }
}

/// Measures the copy engine against pinned memory, the path a tier transfer would take.
fn copy_engine(rig: &Rig, view: &HostView) -> (Stats, Stats) {
    let buffer = rig.context.alloc(TRAFFIC_BYTES).unwrap();
    let range = HostRange {
        view,
        offset: 0,
        bytes: TRAFFIC_BYTES,
    };
    let down: Vec<f64> = (0..TRAFFIC_SAMPLES)
        .map(|_| {
            let before = Instant::now();
            buffer.copy_from_host((0, range)).unwrap();
            TRAFFIC_BYTES as f64 / before.elapsed().as_secs_f64() / 1e9
        })
        .collect();
    let up: Vec<f64> = (0..TRAFFIC_SAMPLES)
        .map(|_| {
            let before = Instant::now();
            buffer.copy_to_host((0, range)).unwrap();
            TRAFFIC_BYTES as f64 / before.elapsed().as_secs_f64() / 1e9
        })
        .collect();
    (stats(&down), stats(&up))
}

/// Measures traffic on each card alone, then on both at once, with link telemetry during each.
fn host_memory_section(rigs: &[Rig]) {
    let pool = PinPool::new(2 * (TRAFFIC_BYTES + (2 << 20)));
    let regions: Vec<_> = rigs
        .iter()
        .map(|rig| pool.pin((&rig.context, TRAFFIC_BYTES)).unwrap())
        .collect();
    let report = pool.report();
    say!(
        "\npinned: {} B in {} regions, budget {} B, peak {} B",
        report.pinned,
        report.regions,
        report.budget,
        report.peak
    );
    let sinks: Vec<_> = rigs
        .iter()
        .map(|rig| rig.context.alloc(8 << 16).unwrap())
        .collect();
    let pointers: Vec<(DevicePtr, DevicePtr)> = rigs
        .iter()
        .zip(&regions)
        .zip(&sinks)
        .map(|((rig, region), sink)| {
            (
                rig.context.device_pointer(region.view()).unwrap(),
                sink.ptr(),
            )
        })
        .collect();

    for (index, rig) in rigs.iter().enumerate() {
        let bus_id = rig.device.pci_bus_id().unwrap();
        let stop = AtomicBool::new(false);
        let (traffic, seen) = thread::scope(|scope| {
            let watcher = scope.spawn(|| watch((&bus_id, &stop, true)));
            let traffic = host_traffic(rig, pointers[index]);
            stop.store(true, Ordering::Relaxed);
            (traffic, watcher.join().unwrap())
        });
        let (down, up) = copy_engine(rig, regions[index].view());
        say!(
            "\n{} alone: {}; pinned copy engine to device {:.2} GB/s ({:.1}%), to host {:.2} GB/s ({:.1}%)",
            rig.device.name().unwrap(),
            traffic.describe(),
            down.median,
            down.spread,
            up.median,
            up.spread,
        );
        say!("  under load: {}", describe(&seen));
    }

    let together: Vec<Traffic> = thread::scope(|scope| {
        let handles: Vec<_> = rigs
            .iter()
            .enumerate()
            .map(|(index, rig)| {
                let pointer = pointers[index];
                scope.spawn(move || host_traffic(rig, pointer))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect()
    });
    for (rig, traffic) in rigs.iter().zip(&together) {
        say!(
            "{} with both cards loaded: {}",
            rig.device.name().unwrap(),
            traffic.describe()
        );
    }
}

/// The byte offset of the first doorbell word; words are on separate cache lines.
const WORD_A: usize = 0;
/// The byte offset of the second doorbell word.
const WORD_B: usize = 256;
/// The byte offset of the first status word.
const STATUS_A: usize = 512;
/// The byte offset of the second status word.
const STATUS_B: usize = 768;

/// Prints percentiles of successive differences of timestamps.
fn print_trips((label, stamps): (&str, &mut Vec<f64>)) {
    stamps.sort_by(f64::total_cmp);
    say!(
        "{label}: {} round trips, p50 {:.2} us, p90 {:.2} us, p99 {:.2} us, p99.9 {:.2} us, max {:.1} us",
        stamps.len(),
        permille(stamps, 500),
        permille(stamps, 900),
        permille(stamps, 990),
        permille(stamps, 999),
        stamps[stamps.len() - 1],
    );
}

/// Host rings, one GPU thread answers: the host measures every round trip.
fn doorbell_host(rig: &Rig) {
    let host = rig.context.alloc_mapped_host(4096).unwrap();
    let view = host.view();
    view.write((0, &[0u8; 4096][..])).unwrap();
    let base = rig.context.device_pointer(view).unwrap();
    rig.kernels
        .doorbell((
            &rig.stream,
            &DoorbellParams {
                request: base.offset(WORD_A).0,
                reply: base.offset(WORD_B).0,
                status: base.offset(STATUS_A).0,
                iterations: DOORBELL_TRIPS,
                spin_limit: SPIN_LIMIT,
                initiator: 0,
                reserved: 0,
            },
        ))
        .unwrap();
    let request = view.atomic_u32(WORD_A);
    let reply = view.atomic_u32(WORD_B);
    let mut trips = Vec::with_capacity(DOORBELL_TRIPS as usize);
    for trip in 1..=DOORBELL_TRIPS {
        let before = Instant::now();
        request.store(trip, Ordering::Release);
        while reply.load(Ordering::Acquire) != trip {
            std::hint::spin_loop();
            assert!(
                before.elapsed() < Duration::from_secs(5),
                "doorbell stalled at {trip}"
            );
        }

        trips.push(before.elapsed().as_secs_f64() * 1e6);
    }

    rig.stream.sync().unwrap();
    assert_eq!(view.atomic_u32(STATUS_A).load(Ordering::Acquire), u32::MAX);
    print_trips((
        &format!("host <-> {} doorbell", rig.device.name().unwrap()),
        &mut trips,
    ));
}

/// Repeats [`doorbell_host`] while the copy engine saturates the same link in both directions, which
/// is the latency peer mode would see with rows in flight.
fn doorbell_under_copies(rig: &Rig, region: &HostView) {
    let buffer = rig.context.alloc(TRAFFIC_BYTES).unwrap();
    let range = HostRange {
        view: region,
        offset: 0,
        bytes: TRAFFIC_BYTES,
    };
    let stop = AtomicBool::new(false);
    thread::scope(|scope| {
        let copies = scope.spawn(|| {
            let mut bytes = 0usize;
            let start = Instant::now();
            while !stop.load(Ordering::Relaxed) {
                buffer.copy_from_host((0, range)).unwrap();
                buffer.copy_to_host((0, range)).unwrap();
                bytes += 2 * TRAFFIC_BYTES;
            }

            bytes as f64 / start.elapsed().as_secs_f64() / 1e9
        });
        thread::sleep(Duration::from_millis(100));
        doorbell_host(rig);
        stop.store(true, Ordering::Relaxed);
        say!(
            "  ^ with copies running at {:.2} GB/s",
            copies.join().unwrap()
        );
    });
}

/// One GPU rings the other through host memory, the shape of peer mode. The host only watches.
fn doorbell_peer((first, second): (&Rig, &Rig)) {
    let host = first.context.alloc_mapped_host(4096).unwrap();
    let view = host.view();
    view.write((0, &[0u8; 4096][..])).unwrap();
    let base_a = first.context.device_pointer(view).unwrap();
    let base_b = second.context.device_pointer(view).unwrap();
    first
        .kernels
        .doorbell((
            &first.stream,
            &DoorbellParams {
                request: base_a.offset(WORD_B).0,
                reply: base_a.offset(WORD_A).0,
                status: base_a.offset(STATUS_A).0,
                iterations: DOORBELL_TRIPS,
                spin_limit: SPIN_LIMIT,
                initiator: 1,
                reserved: 0,
            },
        ))
        .unwrap();
    second
        .kernels
        .doorbell((
            &second.stream,
            &DoorbellParams {
                request: base_b.offset(WORD_A).0,
                reply: base_b.offset(WORD_B).0,
                status: base_b.offset(STATUS_B).0,
                iterations: DOORBELL_TRIPS,
                spin_limit: SPIN_LIMIT,
                initiator: 0,
                reserved: 0,
            },
        ))
        .unwrap();

    // Watch the echoing side's word from the host: the time between successive values is one trip.
    // A spinning host can miss a value, so trips spanning a miss are divided by the values covered.
    let word = view.atomic_u32(WORD_B);
    let mut trips = Vec::with_capacity(DOORBELL_TRIPS as usize);
    let start = Instant::now();
    let mut last_value = word.load(Ordering::Acquire);
    let mut last_time = Instant::now();
    while last_value < DOORBELL_TRIPS {
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "peer doorbell stalled at {last_value}"
        );
        let value = word.load(Ordering::Acquire);
        if value != last_value {
            let now = Instant::now();
            let per_trip =
                now.duration_since(last_time).as_secs_f64() * 1e6 / f64::from(value - last_value);
            trips.push(per_trip);
            last_value = value;
            last_time = now;
        }
    }

    first.stream.sync().unwrap();
    second.stream.sync().unwrap();
    assert_eq!(view.atomic_u32(STATUS_A).load(Ordering::Acquire), u32::MAX);
    assert_eq!(view.atomic_u32(STATUS_B).load(Ordering::Acquire), u32::MAX);
    print_trips((
        &format!(
            "{} -> {} -> back, through host memory",
            first.device.name().unwrap(),
            second.device.name().unwrap()
        ),
        &mut trips,
    ));
}

fn main() {
    let rigs: Vec<Rig> = (0..2).map(open).collect();
    for rig in &rigs {
        say!(
            "\n## {} ({} SMs, {} MiB, {}): DWELL {} ms, {} A-B-B-A rounds",
            rig.device.name().unwrap(),
            rig.device.sm_count().unwrap(),
            rig.device.total_memory().unwrap() >> 20,
            rig.device.pci_bus_id().unwrap(),
            DWELL.as_millis(),
            ROUNDS,
        );
        launch_overhead(rig);
        expert_table(rig);
        address_sensitivity(rig);
    }

    say!("\n## Host-mapped memory");
    host_memory_section(&rigs);
    say!("\n## Doorbells");
    for rig in &rigs {
        doorbell_host(rig);
    }

    doorbell_peer((&rigs[0], &rigs[1]));
    say!("\n## Doorbells with the link busy");
    let pool = PinPool::new(2 * TRAFFIC_BYTES);
    for rig in &rigs {
        let region = pool.pin((&rig.context, TRAFFIC_BYTES)).unwrap();
        doorbell_under_copies(rig, region.view());
    }
}
