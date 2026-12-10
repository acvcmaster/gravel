//! Finds what limits the rate of cold experts. Each section tests one hypothesis by experiment.
//!
//! `cargo run --release -p gravel-kernels --example cold_limit -- SECTION...`, where a section is
//! `dram`, `chase`, `loads`, `group`, `sweep`, `launch`, `layout`, `tiled`, `exchange` or `all`. Sections use real expert bytes from
//! `models/qwen4-35b-a3b.gravel`.

#![allow(clippy::unwrap_used, reason = "a measurement tool fails by panicking")]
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
#![allow(clippy::too_many_lines, reason = "linear measurement scripts")]

use gravel_kernels::expert::{WeightShape, tile_weights};
use gravel_kernels::fixture::{self, Rng};
use gravel_kernels::params::{
    ChaseParams, DownE2m1Params, DownFp4Params, DramReadParams, GateUpE2m1Params, GateUpFp4Params,
    GroupParams, LayoutEntry, LayoutParams, NoopParams, ProbeParams, RowEchoParams, TiledEntry,
    TiledGroupParams, TouchParams,
};
use gravel_kernels::{Kernels, LIMIT_PROBE_IMAGE};
use gravel_model::pack::{EXPERT_STRIDE, Pack, Projection};
use gravel_sys::cuda::{Context, Device, DeviceBuffer, Dims, HostRange, Module, Stream};
use gravel_sys::nvml::Nvml;
use gravel_sys::pinned::PinPool;
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Time spent on one sample.
const DWELL: Duration = Duration::from_millis(150);
/// Samples per measurement.
const SAMPLES: usize = 5;

/// Writes one line to stdout.
macro_rules! say {
    ($($argument:tt)*) => {
        writeln!(std::io::stdout().lock(), $($argument)*).unwrap()
    };
}

/// A card with what the measurements need.
struct Rig {
    /// The device.
    device: Device,
    /// The context.
    context: Context,
    /// The production kernels.
    kernels: Kernels,
    /// The measurement module.
    module: Module,
    /// A stream.
    stream: Stream,
    /// Device memory that keeps results alive.
    sink: DeviceBuffer,
}

/// Opens one card.
fn open(ordinal: u32) -> Rig {
    let device = Device::get(ordinal).unwrap();
    let context = Context::new(&device).unwrap();
    Rig {
        kernels: Kernels::load(&context).unwrap(),
        module: Module::load(&context, LIMIT_PROBE_IMAGE).unwrap(),
        stream: context.stream().unwrap(),
        sink: context.alloc(16 << 20).unwrap(),
        device,
        context,
    }
}

/// A median and a spread.
#[derive(Clone, Copy)]
struct Stats {
    /// The median.
    median: f64,
    /// `(max - min) / median`, in percent.
    spread: f64,
}

/// Summarizes samples.
fn stats(samples: &[f64]) -> Stats {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    Stats {
        median,
        spread: 100.0 * (sorted[sorted.len() - 1] - sorted[0]) / median,
    }
}

/// Repeats a measurement of a rate.
fn sampled(mut sample: impl FnMut() -> f64) -> Stats {
    let samples: Vec<f64> = (0..SAMPLES).map(|_| sample()).collect();
    stats(&samples)
}

/// Experts in checkpoint bytes, in one allocation, at the pack's stride.
struct Store {
    /// The allocation.
    blob: DeviceBuffer,
    /// Experts held.
    count: usize,
    /// The global scales of each expert's three projections, gate, up, down.
    globals: Vec<[f32; 3]>,
}

impl Store {
    /// Reads `count` experts in layer order from the pack into one allocation.
    fn load(rig: &Rig, count: usize) -> Self {
        let pack = Pack::open(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/qwen4-35b-a3b.gravel"
        )))
        .unwrap();
        let blob = rig.context.alloc(count * EXPERT_STRIDE).unwrap();
        let mut host = vec![0u8; EXPERT_STRIDE];
        let mut globals = Vec::with_capacity(count);
        for index in 0..count {
            let location = pack.expert((index / 256, index % 256)).unwrap();
            pack.read((
                location.payload().offset,
                &mut host[..location.payload().length as usize],
            ))
            .unwrap();
            blob.write((
                index * EXPERT_STRIDE,
                &host[..location.payload().length as usize],
            ))
            .unwrap();
            let scalars = pack.expert_scalars(location).unwrap();
            globals.push([
                scalars.gate.global_scale,
                scalars.up.global_scale,
                scalars.down.global_scale,
            ]);
        }

        Self {
            blob,
            count,
            globals,
        }
    }

    /// Returns the address of a projection's codes in an expert.
    fn codes(&self, (expert, projection): (usize, Projection)) -> u64 {
        self.blob.ptr().0 + (expert * EXPERT_STRIDE + projection.codes_offset()) as u64
    }

    /// Returns the address of a projection's scales in an expert.
    fn scales(&self, (expert, projection): (usize, Projection)) -> u64 {
        self.blob.ptr().0 + (expert * EXPERT_STRIDE + projection.scales_offset()) as u64
    }
}

/// The buffers one batch of activations needs for either path.
struct Inputs {
    /// Tokens.
    tokens: u32,
    /// FP16 activations.
    f16: DeviceBuffer,
    /// E2M1 activation codes.
    codes: DeviceBuffer,
    /// Activation block scales.
    scales: DeviceBuffer,
    /// E2M1 hidden codes for down.
    hidden_codes: DeviceBuffer,
    /// Hidden block scales for down.
    hidden_scales: DeviceBuffer,
}

impl Inputs {
    /// Generates activations for `tokens` tokens. FP4 inputs are random codes with unit scales,
    /// since these runs measure timing rather than values.
    fn new(rig: &Rig, tokens: usize) -> Self {
        let f16 = rig.context.alloc(tokens * 4096).unwrap();
        f16.write((0, fixture::activations((5, tokens)).as_slice()))
            .unwrap();
        let mut rng = Rng::new(9);
        let codes = rig.context.alloc(tokens * 1024).unwrap();
        let bytes: Vec<u8> = (0..tokens * 1024).map(|_| rng.byte()).collect();
        codes.write((0, bytes.as_slice())).unwrap();
        let scales = rig.context.alloc(tokens * 128).unwrap();
        scales
            .write((0, vec![0x38u8; tokens * 128].as_slice()))
            .unwrap();
        let hidden_codes = rig.context.alloc(tokens * 256).unwrap();
        hidden_codes.write((0, &bytes[..tokens * 256])).unwrap();
        let hidden_scales = rig.context.alloc(tokens * 32).unwrap();
        hidden_scales
            .write((0, vec![0x38u8; tokens * 32].as_slice()))
            .unwrap();
        Self {
            tokens: tokens as u32,
            f16,
            codes,
            scales,
            hidden_codes,
            hidden_scales,
        }
    }
}

/// Telemetry over a closure's run.
fn with_telemetry<T: Send>(rig: &Rig, work: impl FnOnce() -> T + Send) -> (T, String) {
    let bus = rig.device.pci_bus_id().unwrap();
    let stop = AtomicBool::new(false);
    thread::scope(|scope| {
        let watcher = scope.spawn(|| {
            let nvml = Nvml::init().unwrap();
            let gpu = nvml.gpu(&bus).unwrap();
            let (mut clocks, mut memory, mut power, mut temperature) = (Vec::new(), 0u32, 0u32, 0u32);
            let (mut limit, mut rx, mut tx) = (0u32, 0u32, 0u32);
            while !stop.load(Ordering::Relaxed) {
                let sample = gpu.sample().unwrap();
                if sample.gpu_utilization > 0 {
                    clocks.push(sample.graphics_clock_mhz);
                }

                memory = memory.max(sample.memory_clock_mhz);
                power = power.max(sample.power_mw);
                limit = sample.power_limit_mw;
                temperature = temperature.max(sample.temperature_c);
                let traffic = gpu.pcie_throughput().unwrap();
                rx = rx.max(traffic.rx_kib_s);
                tx = tx.max(traffic.tx_kib_s);
                thread::sleep(Duration::from_millis(30));
            }

            clocks.sort_unstable();
            let middle = clocks.get(clocks.len() / 2).copied().unwrap_or(0);
            let lowest = clocks.first().copied().unwrap_or(0);
            format!(
                "power peak {} of {} W; graphics clock median {middle}, low {lowest} MHz; memory clock {memory} MHz; {temperature} C; PCIe peak TX {} RX {} MiB/s",
                power / 1000,
                limit / 1000,
                tx / 1024,
                rx / 1024
            )
        });
        let result = work();
        stop.store(true, Ordering::Relaxed);
        (result, watcher.join().unwrap())
    })
}

/// H1: plain reads of device memory, by access width, stride and concurrency.
fn dram(rig: &Rig) {
    let sms = rig.device.sm_count().unwrap() as usize;
    let total_bytes: usize = 6usize << 30;
    let buffer = rig.context.alloc(total_bytes).unwrap();
    // Write it once so every page is backed by real memory.
    let chunk = vec![0x5au8; 1 << 30];
    for offset in (0..total_bytes).step_by(1 << 30) {
        buffer.write((offset, chunk.as_slice())).unwrap();
    }

    let function = rig.module.function("dram_read").unwrap();
    say!(
        "\n### H1 device memory read, {} ({sms} SMs), {} GiB buffer",
        rig.device.name().unwrap(),
        total_bytes >> 30
    );
    say!(
        "| pattern | stride B | access B | threads/block | blocks | useful GB/s | spread | Maccess/s |"
    );
    say!("|---|---|---|---|---|---|---|---|");
    let mut peak = 0f64;
    let run = |(access, stride, threads, blocks): (u32, u32, u32, usize)| -> Stats {
        // Each block moves the same bytes, chosen so one launch takes a measurable time.
        let per_block: u64 = 64 << 20;
        // A power of two, so the kernel wraps with a mask and spends its time on loads.
        let span = 1u64 << (total_bytes / blocks).ilog2();
        // A stride above the access width never wraps, so no location is read twice.
        let wide = (per_block / (u64::from(threads) * u64::from(access))) as u32;
        let once = (span / (u64::from(threads) * u64::from(stride))) as u32;
        let iterations = if stride > access {
            wide.min(once)
        } else {
            wide
        };
        let params = DramReadParams {
            base: buffer.ptr().0,
            sink: rig.sink.ptr().0,
            span,
            iterations,
            access_bytes: access,
            stride,
            reserved: 0,
        };
        let dims = Dims {
            blocks: blocks as u32,
            threads,
            shared_bytes: 0,
        };
        sampled(|| {
            let before = Instant::now();
            rig.stream.launch((&function, dims, &params)).unwrap();
            rig.stream.sync().unwrap();
            let bytes =
                u64::from(iterations) * u64::from(threads) * u64::from(access) * blocks as u64;
            bytes as f64 / before.elapsed().as_secs_f64() / 1e9
        })
    };
    let (result, telemetry) = with_telemetry(rig, || {
        let mut rows = Vec::new();
        for blocks in [1usize, 2, 4, 8, 16, sms / 2, sms, sms * 2, sms * 4] {
            for access in [4u32, 8, 16] {
                rows.push((
                    "sequential",
                    access,
                    access,
                    256u32,
                    blocks,
                    run((access, access, 256, blocks)),
                ));
            }
        }

        for blocks in [1usize, sms, sms * 4] {
            for threads in [32u32, 1024] {
                rows.push((
                    "sequential",
                    16u32,
                    16,
                    threads,
                    blocks,
                    run((16, 16, threads, blocks)),
                ));
            }
        }

        // Striped: each thread slot steps by a large stride, as tile loads do across rows.
        for stride in [64u32, 128, 1024, 4096, 65536] {
            rows.push((
                "striped",
                stride,
                8,
                32u32,
                sms * 4,
                run((8, stride, 32, sms * 4)),
            ));
            rows.push((
                "striped",
                stride,
                16,
                32u32,
                sms * 4,
                run((16, stride, 32, sms * 4)),
            ));
        }

        rows
    });
    for (pattern, stride, access, threads, blocks, stat) in &result {
        peak = peak.max(stat.median);
        say!(
            "| {pattern} | {stride} | {access} | {threads} | {blocks} | {:.1} | {:.1}% | {:.0} |",
            stat.median,
            stat.spread,
            stat.median * 1e3 / f64::from(*access)
        );
    }

    say!("peak {peak:.1} GB/s against the 72 GB/s the cold rate implies");
    say!("conditions: {telemetry}");
}

/// H2 and H6: latency of a random pointer chase by working set and stride, to expose L2 and TLB.
fn chase(rig: &Rig) {
    let function = rig.module.function("pointer_chase").unwrap();
    say!(
        "\n### Pointer chase latency, {}",
        rig.device.name().unwrap()
    );
    say!("| working set | stride | ns per hop |");
    say!("|---|---|---|");
    let sizes: [usize; 13] = [
        1 << 20,
        4 << 20,
        8 << 20,
        16 << 20,
        24 << 20,
        32 << 20,
        48 << 20,
        64 << 20,
        128 << 20,
        512 << 20,
        1 << 30,
        2 << 30,
        4 << 30,
    ];
    for stride in [128usize, 65536] {
        for size in sizes {
            let count = size / stride;
            if count < 16 {
                continue;
            }

            // A single random cycle through all slots (Sattolo).
            let mut order: Vec<u64> = (0..count as u64).collect();
            let mut rng = Rng::new(size as u64 ^ stride as u64);
            for index in (1..count).rev() {
                let other = (rng.next_u64() % index as u64) as usize;
                order.swap(index, other);
            }

            let buffer = rig.context.alloc(size).unwrap();
            let mut chain = vec![0u64; size / 8];
            for index in 0..count {
                let from = order[index] as usize;
                let to = order[(index + 1) % count];
                chain[from * stride / 8] = to * stride as u64;
            }

            buffer.write((0, chain.as_slice())).unwrap();
            // Enough hops to visit 256 MiB of distinct lines, past any L2, before a line repeats.
            let hops = 2_000_000u32;
            let params = ChaseParams {
                base: buffer.ptr().0,
                sink: rig.sink.ptr().0,
                hops,
                reserved: 0,
            };
            let dims = Dims {
                blocks: 1,
                threads: 1,
                shared_bytes: 0,
            };
            // The first pass warms whatever can be warmed.
            rig.stream.launch((&function, dims, &params)).unwrap();
            rig.stream.sync().unwrap();
            let stat = sampled(|| {
                let before = Instant::now();
                rig.stream.launch((&function, dims, &params)).unwrap();
                rig.stream.sync().unwrap();
                before.elapsed().as_secs_f64() * 1e9 / f64::from(hops)
            });
            say!(
                "| {} MiB | {stride} | {:.0} ({:.0}%) |",
                size >> 20,
                stat.median,
                stat.spread
            );
        }
    }
}

/// Runs a closure that queues `launches` launches repeatedly for one dwell; returns launches/s.
fn launch_rate(rig: &Rig, mut queue_one: impl FnMut(usize)) -> f64 {
    let mut chunk = 1usize;
    let mut done = 0usize;
    let start = Instant::now();
    while start.elapsed() < DWELL {
        let before = Instant::now();
        for index in 0..chunk {
            queue_one(done + index);
        }

        rig.stream.sync().unwrap();
        done += chunk;
        if before.elapsed() < Duration::from_millis(10) {
            chunk *= 2;
        }
    }

    done as f64 / start.elapsed().as_secs_f64()
}

/// H3: how the time of a gate+up tile divides between loads and the tensor core, warm and cold.
fn loads(rig: &Rig) {
    let store = Store::load(rig, 256);
    let inputs = Inputs::new(rig, 8);
    let ((), telemetry) = with_telemetry(rig, || {
        say!(
            "\n### H3 gate+up variants at T=8, 32 tiles, {} ({} SMs)",
            rig.device.name().unwrap(),
            rig.device.sm_count().unwrap()
        );
        say!(
            "| kernel | what it does | warm us per launch | spread | cold us per launch | spread | steps | warm clocks per step | cold clocks per step |"
        );
        say!("|---|---|---|---|---|---|---|---|---|");
        let noop = NoopParams::default();
        let empty =
            sampled(|| 1e6 / launch_rate(rig, |_| rig.kernels.noop((&rig.stream, &noop)).unwrap()));
        say!(
            "empty launch queued: {:.2} us ({:.1}%)",
            empty.median,
            empty.spread
        );
        let clock_mhz = current_clock(rig);
        say!("graphics clock used for clocks-per-step: {clock_mhz:.0} MHz");
        for (name, label, steps, fp4) in [
            ("probe_e2m1_full", "full: load, decode, mma", 128.0, false),
            ("probe_e2m1_load", "load and decode, no mma", 128.0, false),
            ("probe_e2m1_raw", "load only", 128.0, false),
            ("probe_e2m1_mma", "mma on fixed registers", 128.0, false),
            ("probe_fp4_full", "full: load, mma", 32.0, true),
            ("probe_fp4_load", "load only", 32.0, true),
            ("probe_fp4_mma", "mma on fixed registers", 32.0, true),
        ] {
            let function = rig.module.function(name).unwrap();
            let params_for = |expert: usize| ProbeParams {
                gate_codes: store.codes((expert, Projection::Gate)),
                gate_scales: store.scales((expert, Projection::Gate)),
                up_codes: store.codes((expert, Projection::Up)),
                up_scales: store.scales((expert, Projection::Up)),
                inputs: if fp4 {
                    inputs.codes.ptr().0
                } else {
                    inputs.f16.ptr().0
                },
                input_scales: inputs.scales.ptr().0,
                sink: rig.sink.ptr().0,
            };
            let dims = Dims {
                blocks: 32,
                threads: 32,
                shared_bytes: 0,
            };
            let warm = sampled(|| {
                let params = params_for(0);
                1e6 / launch_rate(rig, |_| {
                    rig.stream.launch((&function, dims, &params)).unwrap();
                })
            });
            let cold = sampled(|| {
                1e6 / launch_rate(rig, |index| {
                    let params = params_for(index % store.count);
                    rig.stream.launch((&function, dims, &params)).unwrap();
                })
            });
            let per_step = |us: f64| (us - empty.median) * clock_mhz / (steps / 1.0);
            say!(
                "| {name} | {label} | {:.2} | {:.1}% | {:.2} | {:.1}% | {steps} | {:.1} | {:.1} |",
                warm.median,
                warm.spread,
                cold.median,
                cold.spread,
                per_step(warm.median),
                per_step(cold.median),
            );
        }
    });
    say!("conditions: {telemetry}");
    say!(
        "note: at T=8 each of the 32 blocks is one warp on its own SM if the scheduler spreads them, so clocks per step are per warp, not per SM."
    );
}

/// Reads the current graphics clock, under a little load.
fn current_clock(rig: &Rig) -> f64 {
    let nvml = Nvml::init().unwrap();
    let gpu = nvml.gpu(&rig.device.pci_bus_id().unwrap()).unwrap();
    let noop = NoopParams::default();
    for _ in 0..20_000 {
        rig.kernels.noop((&rig.stream, &noop)).unwrap();
    }

    let clock = f64::from(gpu.sample().unwrap().graphics_clock_mhz);
    rig.stream.sync().unwrap();
    clock
}

/// Tables for group launches over a cycle of experts, E2M1.
struct GroupTables {
    /// One gate+up table per group start.
    gate_up: DeviceBuffer,
    /// One down table per group start.
    down: DeviceBuffer,
    /// Keeps hidden outputs alive.
    _hidden: DeviceBuffer,
    /// Keeps outputs alive.
    _output: DeviceBuffer,
    /// Experts per group.
    group: usize,
    /// Groups available.
    starts: usize,
}

impl GroupTables {
    /// Builds tables of the decode shape for consecutive groups over the store.
    fn e2m1(rig: &Rig, (store, inputs, group, cycle): (&Store, &Inputs, usize, usize)) -> Self {
        let tokens = inputs.tokens as usize;
        let hidden = rig.context.alloc(group * tokens * 1024).unwrap();
        let output = rig.context.alloc(group * tokens * 8192).unwrap();
        let starts = (cycle / group).max(1);
        let mut gate_up = Vec::with_capacity(starts * group);
        let mut down = Vec::with_capacity(starts * group);
        for start in 0..starts {
            for slot in 0..group {
                let expert = (start * group + slot) % store.count;
                let [gate_global, up_global, down_global] = store.globals[expert];
                gate_up.push(GateUpE2m1Params {
                    gate_codes: store.codes((expert, Projection::Gate)),
                    gate_scales: store.scales((expert, Projection::Gate)),
                    up_codes: store.codes((expert, Projection::Up)),
                    up_scales: store.scales((expert, Projection::Up)),
                    activations: inputs.f16.ptr().0,
                    hidden: hidden.ptr().0 + (slot * tokens * 1024) as u64,
                    trace_gate: 0,
                    trace_up: 0,
                    gate_global,
                    up_global,
                    tokens: inputs.tokens,
                    reserved: 0,
                });
                down.push(DownE2m1Params {
                    codes: store.codes((expert, Projection::Down)),
                    scales: store.scales((expert, Projection::Down)),
                    hidden: hidden.ptr().0 + (slot * tokens * 1024) as u64,
                    output: output.ptr().0 + (slot * tokens * 8192) as u64,
                    global: down_global,
                    tokens: inputs.tokens,
                });
            }
        }

        let gate_up_table = rig.context.alloc(size_of_val(gate_up.as_slice())).unwrap();
        gate_up_table
            .write_structs((0, gate_up.as_slice()))
            .unwrap();
        let down_table = rig.context.alloc(size_of_val(down.as_slice())).unwrap();
        down_table.write_structs((0, down.as_slice())).unwrap();
        Self {
            gate_up: gate_up_table,
            down: down_table,
            _hidden: hidden,
            _output: output,
            group,
            starts,
        }
    }

    /// Builds W4A4 tables, with fixed quantized inputs, for consecutive groups over the store.
    fn fp4(rig: &Rig, (store, inputs, group, cycle): (&Store, &Inputs, usize, usize)) -> Self {
        let tokens = inputs.tokens as usize;
        let hidden = rig.context.alloc(group * tokens * 2048).unwrap();
        let output = rig.context.alloc(group * tokens * 8192).unwrap();
        let starts = (cycle / group).max(1);
        let mut gate_up = Vec::with_capacity(starts * group);
        let mut down = Vec::with_capacity(starts * group);
        for start in 0..starts {
            for slot in 0..group {
                let expert = (start * group + slot) % store.count;
                let [gate_global, up_global, down_global] = store.globals[expert];
                gate_up.push(GateUpFp4Params {
                    gate_codes: store.codes((expert, Projection::Gate)),
                    gate_scales: store.scales((expert, Projection::Gate)),
                    up_codes: store.codes((expert, Projection::Up)),
                    up_scales: store.scales((expert, Projection::Up)),
                    gate_inputs: inputs.codes.ptr().0,
                    gate_input_scales: inputs.scales.ptr().0,
                    up_inputs: inputs.codes.ptr().0,
                    up_input_scales: inputs.scales.ptr().0,
                    hidden: hidden.ptr().0 + (slot * tokens * 2048) as u64,
                    trace_gate: 0,
                    trace_up: 0,
                    gate_factor: gate_global,
                    up_factor: up_global,
                    tokens: inputs.tokens,
                    reserved: 0,
                });
                down.push(DownFp4Params {
                    codes: store.codes((expert, Projection::Down)),
                    scales: store.scales((expert, Projection::Down)),
                    inputs: inputs.hidden_codes.ptr().0,
                    input_scales: inputs.hidden_scales.ptr().0,
                    output: output.ptr().0 + (slot * tokens * 8192) as u64,
                    factor: down_global,
                    tokens: inputs.tokens,
                });
            }
        }

        let gate_up_table = rig.context.alloc(size_of_val(gate_up.as_slice())).unwrap();
        gate_up_table
            .write_structs((0, gate_up.as_slice()))
            .unwrap();
        let down_table = rig.context.alloc(size_of_val(down.as_slice())).unwrap();
        down_table.write_structs((0, down.as_slice())).unwrap();
        Self {
            gate_up: gate_up_table,
            down: down_table,
            _hidden: hidden,
            _output: output,
            group,
            starts,
        }
    }
}

/// Runs one path over tables for one dwell and returns experts per second.
fn group_rate(rig: &Rig, (tables, inputs, fp4): (&GroupTables, &Inputs, bool)) -> f64 {
    let tile_tokens = inputs.tokens.div_ceil(8);
    let gate_tiles = 32 * tile_tokens;
    let down_tiles = 128 * tile_tokens;
    let group = tables.group as u32;
    let entry_gate = if fp4 {
        size_of::<GateUpFp4Params>()
    } else {
        size_of::<GateUpE2m1Params>()
    };
    let entry_down = if fp4 {
        size_of::<DownFp4Params>()
    } else {
        size_of::<DownE2m1Params>()
    };
    let launches = launch_rate(rig, |index| {
        let start = index % tables.starts;
        let gate = GroupParams {
            table: tables.gate_up.ptr().0 + (start * tables.group * entry_gate) as u64,
            tiles_per_expert: gate_tiles,
            reserved: 0,
        };
        let down = GroupParams {
            table: tables.down.ptr().0 + (start * tables.group * entry_down) as u64,
            tiles_per_expert: down_tiles,
            reserved: 0,
        };
        if fp4 {
            rig.kernels
                .gate_up_fp4_group((&rig.stream, &gate, group))
                .unwrap();
            rig.kernels
                .down_fp4_group((&rig.stream, &down, group))
                .unwrap();
        } else {
            rig.kernels
                .gate_up_e2m1_group((&rig.stream, &gate, group))
                .unwrap();
            rig.kernels
                .down_e2m1_group((&rig.stream, &down, group))
                .unwrap();
        }
    });
    launches * f64::from(group)
}

/// H5 and H4: many experts in one launch against one launch per expert, warm and cold.
fn group(rig: &Rig) {
    let cycle = 1024;
    let store = Store::load(rig, cycle);
    let sms = rig.device.sm_count().unwrap();
    say!(
        "\n### H5 experts per launch, cycling {cycle} real experts, {} ({sms} SMs)",
        rig.device.name().unwrap()
    );
    say!(
        "Gate+up and down are 2 launches per group. FP4 here has fixed inputs and no quantization stage."
    );
    say!(
        "| path | T | experts per launch | cold experts/s | spread | warm experts/s (1 group repeated) | spread | cold rows/s |"
    );
    say!("|---|---|---|---|---|---|---|---|");
    let ((), telemetry) = with_telemetry(rig, || {
        for tokens in [1usize, 8, 64] {
            let inputs = Inputs::new(rig, tokens);
            for fp4 in [false, true] {
                for experts in [1usize, 2, 4, 8, 16, 32, 64, 128, 256] {
                    let build = |range: usize| {
                        if fp4 {
                            GroupTables::fp4(rig, (&store, &inputs, experts, range))
                        } else {
                            GroupTables::e2m1(rig, (&store, &inputs, experts, range))
                        }
                    };
                    let cold_tables = build(cycle);
                    let warm_tables = build(experts);
                    let cold = sampled(|| group_rate(rig, (&cold_tables, &inputs, fp4)));
                    let warm = sampled(|| group_rate(rig, (&warm_tables, &inputs, fp4)));
                    say!(
                        "| {} | {tokens} | {experts} | {:.0} | {:.1}% | {:.0} | {:.1}% | {:.0} |",
                        if fp4 { "FP4" } else { "E2M1" },
                        cold.median,
                        cold.spread,
                        warm.median,
                        warm.spread,
                        cold.median * tokens as f64,
                    );
                }
            }
        }
    });
    say!("conditions: {telemetry}");
}

/// H2 and H6: serial launches by working set, in order and shuffled, at real size.
fn sweep(rig: &Rig) {
    let total = rig.device.total_memory().unwrap();
    let fit = if total > (14usize << 30) { 5900 } else { 2950 };
    let store = Store::load(rig, fit);
    let inputs = Inputs::new(rig, 8);
    let hidden = rig.context.alloc(8 * 1024).unwrap();
    let output = rig.context.alloc(8 * 8192).unwrap();
    say!(
        "\n### H2/H6 serial experts by working set, real bytes in one {} GiB allocation, {}",
        (fit * EXPERT_STRIDE) >> 30,
        rig.device.name().unwrap()
    );
    say!(
        "| experts in cycle | MiB | order | E2M1 experts/s, T=8 | spread | touch-first experts/s | spread |"
    );
    say!("|---|---|---|---|---|---|---|");
    let touch = rig.module.function("touch_lines").unwrap();
    let run = |(cycle, shuffled, prefetch): (usize, bool, bool)| -> Stats {
        let mut order: Vec<usize> = (0..cycle).collect();
        if shuffled {
            let mut rng = Rng::new(3);
            for index in (1..cycle).rev() {
                order.swap(index, (rng.next_u64() % (index as u64 + 1)) as usize);
            }
        }

        sampled(|| {
            launch_rate(rig, |index| {
                let expert = order[index % cycle];
                let [gate_global, up_global, down_global] = store.globals[expert];
                if prefetch {
                    let params = TouchParams {
                        base: store.blob.ptr().0 + (expert * EXPERT_STRIDE) as u64,
                        sink: rig.sink.ptr().0,
                        stride: 128,
                        reserved: 0,
                    };
                    // 1.6875 MiB in 128-byte lines is 13,824 touches: 54 blocks of 256 threads.
                    let dims = Dims {
                        blocks: 54,
                        threads: 256,
                        shared_bytes: 0,
                    };
                    rig.stream.launch((&touch, dims, &params)).unwrap();
                }

                rig.kernels
                    .gate_up_e2m1((
                        &rig.stream,
                        &GateUpE2m1Params {
                            gate_codes: store.codes((expert, Projection::Gate)),
                            gate_scales: store.scales((expert, Projection::Gate)),
                            up_codes: store.codes((expert, Projection::Up)),
                            up_scales: store.scales((expert, Projection::Up)),
                            activations: inputs.f16.ptr().0,
                            hidden: hidden.ptr().0,
                            trace_gate: 0,
                            trace_up: 0,
                            gate_global,
                            up_global,
                            tokens: 8,
                            reserved: 0,
                        },
                    ))
                    .unwrap();
                rig.kernels
                    .down_e2m1((
                        &rig.stream,
                        &DownE2m1Params {
                            codes: store.codes((expert, Projection::Down)),
                            scales: store.scales((expert, Projection::Down)),
                            hidden: hidden.ptr().0,
                            output: output.ptr().0,
                            global: down_global,
                            tokens: 8,
                        },
                    ))
                    .unwrap();
            })
        })
    };
    let ((), telemetry) = with_telemetry(rig, || {
        for cycle in [1usize, 2, 4, 8, 16, 32, 64, 256, 1024, fit] {
            for shuffled in [false, true] {
                if cycle == 1 && shuffled {
                    continue;
                }

                let plain = run((cycle, shuffled, false));
                let prefetched = run((cycle, shuffled, true));
                say!(
                    "| {cycle} | {} | {} | {:.0} | {:.1}% | {:.0} | {:.1}% |",
                    (cycle * EXPERT_STRIDE) >> 20,
                    if shuffled { "shuffled" } else { "in order" },
                    plain.median,
                    plain.spread,
                    prefetched.median,
                    prefetched.spread,
                );
            }
        }
    });
    say!("conditions: {telemetry}");
}

/// H4: what a launch costs with no host sync, against a graph and a replay.
fn launch(rig: &Rig) {
    say!(
        "\n### H4 launch cost with no per-launch sync, {}",
        rig.device.name().unwrap()
    );
    let noop = NoopParams::default();
    let queued = sampled(|| launch_rate(rig, |_| rig.kernels.noop((&rig.stream, &noop)).unwrap()));
    say!(
        "empty kernel, 1 warp, queued: {:.0} launches/s ({:.1}%), {:.2} us each",
        queued.median,
        queued.spread,
        1e6 / queued.median
    );
    let store = Store::load(rig, 64);
    let inputs = Inputs::new(rig, 8);
    let hidden = rig.context.alloc(8 * 1024).unwrap();
    let output = rig.context.alloc(8 * 8192).unwrap();
    let queue_expert = |expert: usize| {
        let [gate_global, up_global, down_global] = store.globals[expert];
        rig.kernels
            .gate_up_e2m1((
                &rig.stream,
                &GateUpE2m1Params {
                    gate_codes: store.codes((expert, Projection::Gate)),
                    gate_scales: store.scales((expert, Projection::Gate)),
                    up_codes: store.codes((expert, Projection::Up)),
                    up_scales: store.scales((expert, Projection::Up)),
                    activations: inputs.f16.ptr().0,
                    hidden: hidden.ptr().0,
                    trace_gate: 0,
                    trace_up: 0,
                    gate_global,
                    up_global,
                    tokens: 8,
                    reserved: 0,
                },
            ))
            .unwrap();
        rig.kernels
            .down_e2m1((
                &rig.stream,
                &DownE2m1Params {
                    codes: store.codes((expert, Projection::Down)),
                    scales: store.scales((expert, Projection::Down)),
                    hidden: hidden.ptr().0,
                    output: output.ptr().0,
                    global: down_global,
                    tokens: 8,
                },
            ))
            .unwrap();
    };
    let serial = sampled(|| launch_rate(rig, |index| queue_expert(index % 64)));
    say!(
        "64 cold experts, 2 launches each, queued: {:.0} experts/s ({:.1}%)",
        serial.median,
        serial.spread
    );
    let capture = rig.stream.begin_capture().unwrap();
    for expert in 0..64 {
        queue_expert(expert);
    }

    let graph = capture.end().unwrap();
    let exec = graph.instantiate().unwrap();
    let replay = sampled(|| 64.0 * launch_rate(rig, |_| rig.stream.launch_graph(&exec).unwrap()));
    say!(
        "the same 64 experts as one captured graph: {:.0} experts/s ({:.1}%)",
        replay.median,
        replay.spread
    );
}

/// Rewrites a `[512, 1024]` codes and `[512, 128]` scales pair into the E2M1 tiled layout.
fn tile_e2m1((codes, scales): (&[u8], &[u8])) -> Vec<u8> {
    let mut out = vec![0u8; 32 * 128 * 144];
    for tile in 0..32 {
        for step in 0..128 {
            let at = (tile * 128 + step) * 144;
            for thread in 0..32 {
                let (group, x) = (thread / 4, thread % 4);
                let row = tile * 16 + group * 2;
                for pair in 0..2 {
                    let from = (row + pair) * 1024 + step * 8 + x * 2;
                    out[at + thread * 4 + pair * 2] = codes[from];
                    out[at + thread * 4 + pair * 2 + 1] = codes[from + 1];
                }
            }

            for row in 0..16 {
                out[at + 128 + row] = scales[(tile * 16 + row) * 128 + step];
            }
        }
    }

    out
}

/// Rewrites a `[512, 1024]` codes and `[512, 128]` scales pair into the FP4 tiled layout.
fn tile_fp4((codes, scales): (&[u8], &[u8])) -> Vec<u8> {
    let mut out = vec![0u8; 32 * 32 * 576];
    for tile in 0..32 {
        for step in 0..32 {
            let at = (tile * 32 + step) * 576;
            for thread in 0..32 {
                let (group, x) = (thread / 4, thread % 4);
                let row = tile * 16 + group * 2;
                let sources = [
                    row * 1024 + step * 32 + x * 4,
                    (row + 1) * 1024 + step * 32 + x * 4,
                    row * 1024 + step * 32 + x * 4 + 16,
                    (row + 1) * 1024 + step * 32 + x * 4 + 16,
                ];
                for (word, from) in sources.iter().enumerate() {
                    let to = at + thread * 16 + word * 4;
                    out[to..to + 4].copy_from_slice(&codes[*from..*from + 4]);
                }
            }

            for row in 0..16 {
                let to = at + 512 + row * 4;
                let from = (tile * 16 + row) * 128 + step * 4;
                out[to..to + 4].copy_from_slice(&scales[from..from + 4]);
            }
        }
    }

    out
}

/// H3: weight layout and load mechanism, in group launches of gate+up.
fn layout(rig: &Rig) {
    const EXPERTS: usize = 512;
    let store = Store::load(rig, EXPERTS);
    let mut codes = vec![0u8; 524_288];
    let mut scales = vec![0u8; 65_536];
    let tiled_e2m1 = rig.context.alloc(EXPERTS * 2 * 589_824).unwrap();
    let tiled_fp4 = rig.context.alloc(EXPERTS * 2 * 589_824).unwrap();
    for expert in 0..EXPERTS {
        for (slot, projection) in [Projection::Gate, Projection::Up].into_iter().enumerate() {
            let offset = expert * EXPERT_STRIDE;
            store
                .blob
                .read((offset + projection.codes_offset(), codes.as_mut_slice()))
                .unwrap();
            store
                .blob
                .read((offset + projection.scales_offset(), scales.as_mut_slice()))
                .unwrap();
            let at = (expert * 2 + slot) * 589_824;
            tiled_e2m1
                .write((at, tile_e2m1((&codes, &scales)).as_slice()))
                .unwrap();
            tiled_fp4
                .write((at, tile_fp4((&codes, &scales)).as_slice()))
                .unwrap();
        }
    }

    let inputs = Inputs::new(rig, 8);
    let table_for = |base: Option<&DeviceBuffer>| {
        let entries: Vec<LayoutEntry> = (0..EXPERTS)
            .map(|expert| match base {
                Some(tiled) => LayoutEntry {
                    gate: tiled.ptr().0 + (expert * 2 * 589_824) as u64,
                    up: tiled.ptr().0 + ((expert * 2 + 1) * 589_824) as u64,
                    gate_scales: 0,
                    up_scales: 0,
                },
                None => LayoutEntry {
                    gate: store.codes((expert, Projection::Gate)),
                    up: store.codes((expert, Projection::Up)),
                    gate_scales: store.scales((expert, Projection::Gate)),
                    up_scales: store.scales((expert, Projection::Up)),
                },
            })
            .collect();
        let table = rig.context.alloc(size_of_val(entries.as_slice())).unwrap();
        table.write_structs((0, entries.as_slice())).unwrap();
        table
    };
    let rows_table = table_for(None);
    let e2m1_table = table_for(Some(&tiled_e2m1));
    let fp4_table = table_for(Some(&tiled_fp4));
    say!(
        "\n### H3 layout and loader, gate+up only, cycling {EXPERTS} real experts, T=8, {}",
        rig.device.name().unwrap()
    );
    say!("| kernel | shared B per block | experts per launch | cold experts/s | spread |");
    say!("|---|---|---|---|---|");
    let ((), telemetry) = with_telemetry(rig, || {
        for (name, table, fp4_inputs, shared) in [
            ("group_e2m1_rows", &rows_table, false, 0u32),
            ("group_e2m1_tiled", &e2m1_table, false, 0),
            (
                "group_e2m1_ring",
                &e2m1_table,
                false,
                4 * (2 * 144 + 64 + 16),
            ),
            ("group_fp4_rows", &rows_table, true, 0),
            ("group_fp4_tiled", &fp4_table, true, 0),
            ("group_fp4_ring", &fp4_table, true, 4 * 2 * 576),
            ("group_fp4_tma", &fp4_table, true, 4 * 2 * 576 + 32),
        ] {
            let function = rig.module.function(name).unwrap();
            for experts in [1usize, 8, 16, 64, 256] {
                let rate = sampled(|| {
                    let launches = launch_rate(rig, |index| {
                        let start = (index * experts) % (EXPERTS - experts + 1);
                        let params = LayoutParams {
                            table: table.ptr().0 + (start * size_of::<LayoutEntry>()) as u64,
                            inputs: if fp4_inputs {
                                inputs.codes.ptr().0
                            } else {
                                inputs.f16.ptr().0
                            },
                            input_scales: inputs.scales.ptr().0,
                            sink: rig.sink.ptr().0,
                        };
                        let dims = Dims {
                            blocks: 32 * experts as u32,
                            threads: 32,
                            shared_bytes: shared,
                        };
                        rig.stream.launch((&function, dims, &params)).unwrap();
                    });
                    launches * experts as f64
                });
                say!(
                    "| {name} | {shared} | {experts} | {:.0} | {:.1}% |",
                    rate.median,
                    rate.spread
                );
            }
        }
    });
    say!("conditions: {telemetry}");
}

/// A store of tile-major experts.
struct TiledStore {
    /// Three matrices per expert.
    blob: DeviceBuffer,
    /// The globals of each expert.
    globals: Vec<[f32; 3]>,
}

impl TiledStore {
    /// Rewrites `count` real experts from the pack.
    fn load(rig: &Rig, count: usize) -> Self {
        let store = Store::load(rig, count);
        let blob = rig.context.alloc(count * 3 * 589_824).unwrap();
        let mut codes = vec![0u8; 524_288];
        let mut scales = vec![0u8; 65_536];
        for expert in 0..count {
            for (slot, projection, shape) in [
                (0, Projection::Gate, WeightShape::GATE_UP),
                (1, Projection::Up, WeightShape::GATE_UP),
                (2, Projection::Down, WeightShape::DOWN),
            ] {
                let offset = expert * EXPERT_STRIDE;
                store
                    .blob
                    .read((offset + projection.codes_offset(), codes.as_mut_slice()))
                    .unwrap();
                store
                    .blob
                    .read((offset + projection.scales_offset(), scales.as_mut_slice()))
                    .unwrap();
                let tiled = tile_weights((&codes, &scales, shape));
                blob.write(((expert * 3 + slot) * 589_824, tiled.as_slice()))
                    .unwrap();
            }
        }

        Self {
            blob,
            globals: store.globals,
        }
    }

    /// Builds table entries for one group of experts, each serving `tokens` tokens.
    fn entries(
        &self,
        (start, group, tokens, outputs): (usize, usize, u32, (&DeviceBuffer, &DeviceBuffer)),
    ) -> Vec<TiledEntry> {
        (0..group)
            .map(|slot| {
                let expert = (start + slot) % self.globals.len();
                let [gate_global, up_global, down_global] = self.globals[expert];
                let matrix =
                    |index: usize| self.blob.ptr().0 + ((expert * 3 + index) * 589_824) as u64;
                TiledEntry {
                    gate: matrix(0),
                    up: matrix(1),
                    down: matrix(2),
                    hidden: outputs.0.ptr().0 + (slot * 8 * 1024) as u64,
                    output: outputs.1.ptr().0 + (slot * 8 * 8192) as u64,
                    gate_global,
                    up_global,
                    down_global,
                    tokens,
                    rows: [0, 1, 2, 3, 4, 5, 6, 7],
                }
            })
            .collect()
    }
}

/// The whole expert in the tile-major group kernels, against the row-major serial rate.
fn tiled(rig: &Rig) {
    const EXPERTS: usize = 1024;
    let store = TiledStore::load(rig, EXPERTS);
    let activations = rig.context.alloc(8 * 4096).unwrap();
    activations
        .write((0, fixture::activations((5, 8)).as_slice()))
        .unwrap();
    say!(
        "\n### Whole expert, tile-major group kernels, cycling {EXPERTS} real experts, {}",
        rig.device.name().unwrap()
    );
    say!(
        "| tokens per expert | experts per launch | cold experts/s | spread | cold rows/s | us per group |"
    );
    say!("|---|---|---|---|---|---|");
    let hidden = rig.context.alloc(1024 * 8 * 1024).unwrap();
    let output = rig.context.alloc(1024 * 8 * 8192).unwrap();
    let ((), telemetry) = with_telemetry(rig, || {
        for tokens in [1u32, 2, 4, 8] {
            for group in [1usize, 2, 4, 8, 16, 32, 64, 128, 256] {
                let groups = EXPERTS / group;
                let entries: Vec<TiledEntry> = (0..groups)
                    .flat_map(|index| {
                        store.entries((index * group, group, tokens, (&hidden, &output)))
                    })
                    .collect();
                let table = rig.context.alloc(size_of_val(entries.as_slice())).unwrap();
                table.write_structs((0, entries.as_slice())).unwrap();
                let rate = sampled(|| {
                    let launches = launch_rate(rig, |index| {
                        let params = TiledGroupParams {
                            table: table.ptr().0
                                + ((index % groups) * group * size_of::<TiledEntry>()) as u64,
                            activations: activations.ptr().0,
                        };
                        rig.kernels
                            .tiled_gate_up((&rig.stream, &params, group as u32))
                            .unwrap();
                        rig.kernels
                            .tiled_down((&rig.stream, &params, group as u32))
                            .unwrap();
                    });
                    launches * group as f64
                });
                say!(
                    "| {tokens} | {group} | {:.0} | {:.1}% | {:.0} | {:.1} |",
                    rate.median,
                    rate.spread,
                    rate.median * f64::from(tokens),
                    group as f64 / rate.median * 1e6,
                );
            }
        }
    });
    say!("conditions: {telemetry}");
}

/// Sends computing load to a card until `stop`.
fn background_load(rig: &Rig, (store, stop): (&TiledStore, &AtomicBool)) {
    let stream = rig.context.stream().unwrap();
    let activations = rig.context.alloc(8 * 4096).unwrap();
    activations
        .write((0, fixture::activations((5, 8)).as_slice()))
        .unwrap();
    let hidden = rig.context.alloc(16 * 8 * 1024).unwrap();
    let output = rig.context.alloc(16 * 8 * 8192).unwrap();
    let entries = store.entries((0, 16, 8, (&hidden, &output)));
    let table = rig.context.alloc(size_of_val(entries.as_slice())).unwrap();
    table.write_structs((0, entries.as_slice())).unwrap();
    let params = TiledGroupParams {
        table: table.ptr().0,
        activations: activations.ptr().0,
    };
    while !stop.load(Ordering::Relaxed) {
        rig.kernels.tiled_gate_up((&stream, &params, 16)).unwrap();
        rig.kernels.tiled_down((&stream, &params, 16)).unwrap();
        stream.sync().unwrap();
    }
}

/// The peer pattern main -> host -> peer -> host -> main, driven by kernels on mapped memory.
fn exchange_mapped(rigs: &[Rig], (out_bytes, back_bytes, iterations): (u32, u32, u32)) -> Vec<f64> {
    let host = rigs[0].context.alloc_mapped_host(1 << 20).unwrap();
    let view = host.view();
    view.write((0, vec![0u8; 1 << 20].as_slice())).unwrap();
    let function = |rig: &Rig| rig.module.function("row_echo").unwrap();
    let functions = [function(&rigs[0]), function(&rigs[1])];
    let scratch: Vec<_> = rigs
        .iter()
        .map(|rig| rig.context.alloc(1 << 20).unwrap())
        .collect();
    let dims = Dims {
        blocks: 1,
        threads: 256,
        shared_bytes: 0,
    };
    let samples: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            view.write((0, vec![0u8; 4096].as_slice())).unwrap();
            let bases = [
                rigs[0].context.device_pointer(view).unwrap(),
                rigs[1].context.device_pointer(view).unwrap(),
            ];
            let params = |side: usize| RowEchoParams {
                device_out: scratch[side].ptr().0,
                device_in: scratch[side].ptr().0 + (512 << 10),
                host_out: bases[side]
                    .offset(if side == 0 { 4096 } else { 512 << 10 })
                    .0,
                host_in: bases[side]
                    .offset(if side == 0 { 512 << 10 } else { 4096 })
                    .0,
                out_signal: bases[side].offset(if side == 0 { 0 } else { 256 }).0,
                in_signal: bases[side].offset(if side == 0 { 256 } else { 0 }).0,
                status: bases[side].offset(if side == 0 { 1024 } else { 1280 }).0,
                out_bytes: if side == 0 { out_bytes } else { back_bytes },
                in_bytes: if side == 0 { back_bytes } else { out_bytes },
                iterations,
                spin_limit: 20_000_000,
                initiator: u32::from(side == 0),
                reserved: 0,
            };
            let before = Instant::now();
            rigs[1]
                .stream
                .launch((&functions[1], dims, &params(1)))
                .unwrap();
            rigs[0]
                .stream
                .launch((&functions[0], dims, &params(0)))
                .unwrap();
            rigs[0].stream.sync().unwrap();
            rigs[1].stream.sync().unwrap();
            let elapsed = before.elapsed().as_secs_f64();
            assert_eq!(view.atomic_u32(1024).load(Ordering::Acquire), u32::MAX);
            assert_eq!(view.atomic_u32(1280).load(Ordering::Acquire), u32::MAX);
            elapsed * 1e6 / f64::from(iterations)
        })
        .collect();
    samples
}

/// The same pattern with the copy engine, from a host thread.
fn exchange_copies(rigs: &[Rig], (out_bytes, back_bytes): (u32, u32)) -> Vec<f64> {
    let pool = PinPool::new(4 << 20);
    let region = pool.pin((&rigs[0].context, 1 << 20)).unwrap();
    let view = region.view();
    let device: Vec<_> = rigs
        .iter()
        .map(|rig| rig.context.alloc(1 << 20).unwrap())
        .collect();
    let forward = HostRange {
        view,
        offset: 0,
        bytes: out_bytes as usize,
    };
    let back = HostRange {
        view,
        offset: 512 << 10,
        bytes: back_bytes as usize,
    };
    (0..SAMPLES)
        .map(|_| {
            let iterations = 2000;
            let before = Instant::now();
            for _ in 0..iterations {
                device[0].copy_to_host((0, forward)).unwrap();
                device[1].copy_from_host((0, forward)).unwrap();
                device[1].copy_to_host((1 << 19, back)).unwrap();
                device[0].copy_from_host((1 << 19, back)).unwrap();
            }

            before.elapsed().as_secs_f64() * 1e6 / f64::from(iterations)
        })
        .collect()
}

/// The small-transfer round trip of peer mode, idle and with both cards computing.
fn exchange(rigs: &[Rig]) {
    say!(
        "\n### Row exchange main -> host -> peer -> host -> main, main = {}",
        rigs[0].device.name().unwrap()
    );
    say!(
        "Each row of T tokens is 4 KB out per token (FP16 input) and 4 or 8 KB back per token. Round trip in us, median of {SAMPLES}, spread in brackets."
    );
    say!(
        "| T | back per token | mapped idle | mapped busy | copy engine idle | copy engine busy |"
    );
    say!("|---|---|---|---|---|---|");
    let stores: Vec<TiledStore> = rigs.iter().map(|rig| TiledStore::load(rig, 16)).collect();
    for tokens in 1..=8u32 {
        for back in [4096u32, 8192] {
            let shape = (tokens * 4096, tokens * back);
            let cell = |samples: &[f64]| {
                let stat = stats(samples);
                format!("{:.1} ({:.0}%)", stat.median, stat.spread)
            };
            let mapped_idle = cell(&exchange_mapped(rigs, (shape.0, shape.1, 5000)));
            let copies_idle = cell(&exchange_copies(rigs, shape));
            let stop = AtomicBool::new(false);
            let (mapped_busy, copies_busy) = thread::scope(|scope| {
                for (rig, store) in rigs.iter().zip(&stores) {
                    let stop = &stop;
                    scope.spawn(move || background_load(rig, (store, stop)));
                }

                thread::sleep(Duration::from_millis(50));
                let mapped = cell(&exchange_mapped(rigs, (shape.0, shape.1, 5000)));
                let copies = cell(&exchange_copies(rigs, shape));
                stop.store(true, Ordering::Relaxed);
                (mapped, copies)
            });
            say!(
                "| {tokens} | {} KB | {mapped_idle} | {mapped_busy} | {copies_idle} | {copies_busy} |",
                back / 1024
            );
        }
    }
}

/// A named per-card section.
type Section = (&'static str, fn(&Rig));

fn main() {
    let sections: Vec<String> = std::env::args().skip(1).collect();
    let wants = |name: &str| {
        sections
            .iter()
            .any(|section| section == name || section == "all")
    };
    // `GRAVEL_CARD=n` restricts the per-card sections to one card.
    let only: Option<u32> = std::env::var("GRAVEL_CARD")
        .ok()
        .map(|text| text.parse().unwrap());
    let rigs: Vec<Rig> = (0..2).map(open).collect();
    let table: [Section; 8] = [
        ("dram", dram),
        ("chase", chase),
        ("loads", loads),
        ("group", group),
        ("sweep", sweep),
        ("launch", launch),
        ("layout", layout),
        ("tiled", tiled),
    ];
    for (name, section) in table {
        if wants(name) {
            for rig in rigs
                .iter()
                .filter(|rig| only.is_none_or(|card| rig.device.ordinal() == card))
            {
                section(rig);
            }
        }
    }

    if wants("exchange") {
        exchange(&rigs);
        let swapped: Vec<Rig> = rigs.into_iter().rev().collect();
        exchange(&swapped);
    }
}
