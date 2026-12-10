//! Measures the host side of the experts: loading the store, swaps, boundaries and the miss service.
//!
//! `cargo run --release -p gravel-core --example tier_bench -- PACK LAYERS [load|swap|serve]...`
//!
//! 40 layers pin 16.9 GiB. `serve` plays the device with a host thread, so it measures everything of a
//! round trip except `PCIe` and the device's own polling.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::unwrap_used,
    reason = "a benchmark tool, not engine code"
)]

use gravel_core::experts::ExpertId;
use gravel_core::experts::card::{CardSetup, CardTier};
use gravel_core::experts::policy::Policy;
use gravel_core::experts::service::MissService;
use gravel_core::experts::store::{HostStore, LoadRequest};
use gravel_cpu::{PartialExecutor, PoolConfig, Topology, WorkerPool};
use gravel_kernels::moe::SLOT_STRIDE;
use gravel_model::pack::Pack;
use gravel_sys::cuda::{Context, Device, device_count, init};
use gravel_sys::pinned::PinPool;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Writes one line to stdout.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*).unwrap()
    };
}

/// A small seeded generator.
fn next(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize
}

/// The median, 99th percentile and largest of some samples.
fn summary(samples: &mut [f64]) -> String {
    samples.sort_by(f64::total_cmp);
    let at = |share: f64| samples[((samples.len() - 1) as f64 * share) as usize];
    format!("p50 {:.1} p99 {:.1} max {:.1}", at(0.5), at(0.99), at(1.0))
}

/// The machine's load average.
fn load_average() -> String {
    std::fs::read_to_string("/proc/loadavg").unwrap_or_default()
}

/// Loads the store.
fn load((pack, context, layers, threads): (&Pack, &Context, usize, usize)) -> Arc<HostStore> {
    let pool = PinPool::new(HostStore::bytes(layers).next_multiple_of(2 << 20));
    let store = HostStore::load(&LoadRequest {
        pack,
        context,
        pool: &pool,
        layers,
        keep_free: 1 << 30,
        threads,
    })
    .unwrap();
    let report = store.report();
    say!(
        "load {layers} layers, {threads:>2} threads: pinned {} B in {:.2} s, read and tiled in {:.2} s \
         ({:.2} GB/s), load average {}",
        report.pinned,
        report.pin_time.as_secs_f64(),
        report.fill_time.as_secs_f64(),
        HostStore::bytes(layers) as f64 / report.fill_time.as_secs_f64() / 1e9,
        load_average().trim()
    );
    Arc::new(store)
}

/// The copy rate into each card, and the host's cost of a window boundary.
fn swap((contexts, store): (&[Context], &Arc<HostStore>)) {
    let order: Vec<ExpertId> = ExpertId::interleaved()
        .into_iter()
        .filter(|id| store.holds(*id))
        .collect();
    for context in contexts {
        let name = context.device().name().unwrap();
        let slots = context.alloc(256 * SLOT_STRIDE).unwrap();
        let stream = context.stream().unwrap();
        for batch in [1usize, 8, 64] {
            let mut samples = Vec::new();
            for round in 0..40 {
                let start = Instant::now();
                for index in 0..batch {
                    let id = order[(round * batch + index) % order.len()];
                    let source = store.slot(id).unwrap();
                    stream
                        .copy_frozen((&slots, index * SLOT_STRIDE, &source))
                        .unwrap();
                }

                stream.sync().unwrap();
                samples.push(start.elapsed().as_secs_f64() * 1e6 / batch as f64);
            }

            let text = summary(&mut samples);
            let rate = SLOT_STRIDE as f64 / samples[samples.len() / 2] / 1e3;
            say!("{name}: {batch:>2} copies at once, us each: {text} ({rate:.1} GB/s at p50)");
        }

        drop(slots);
        let mut card = CardTier::new(&CardSetup {
            context,
            store,
            // Few enough that the moving routes below always miss some.
            slots: 1800.min(order.len() / 4),
            copies_per_window: 32,
            policy: Policy::Decayed { half_life: 64.0 },
            order: &order,
        })
        .unwrap();
        let windows = context.stream().unwrap();
        let (mut begin, mut end) = (Vec::new(), Vec::new());
        let mut state = 0x1234_5678_9abc_def1u64;
        for window in 0..400 {
            let routes: Vec<u16> = (0..40 * 8 * 8)
                .map(|_| ((next(&mut state) % 64 + window / 4) % 256) as u16)
                .collect();
            let start = Instant::now();
            card.begin_window(&windows).unwrap();
            begin.push(start.elapsed().as_secs_f64() * 1e6);
            windows.sync().unwrap();
            std::thread::sleep(Duration::from_millis(5));
            let start = Instant::now();
            card.end_window((&routes, 8)).unwrap();
            end.push(start.elapsed().as_secs_f64() * 1e6);
        }

        say!("{name}: begin_window us: {}", summary(&mut begin));
        say!("{name}: end_window us:   {}", summary(&mut end));
        say!("{name}: {:?}", card.counters());
        assert!(
            card.counters().copies_started > 1000,
            "the run hardly swapped"
        );
    }
}

/// The service's round trip for a request, with a host thread as the device.
fn serve((context, store): (&Context, &Arc<HostStore>)) {
    let topology = Topology::detect().unwrap();
    // The last P-core plays the device, so the service has the other seven.
    let cpus = topology.performance[..topology.performance.len() - 1].to_vec();
    let device_cpu = topology.performance[topology.performance.len() - 1];
    let pool = WorkerPool::new(&PoolConfig {
        threads: cpus.len(),
        cpus,
        pin_caller: true,
        spin: Duration::from_millis(20),
    })
    .unwrap();
    let executor = PartialExecutor::detect((pool, 8)).unwrap();
    let mut service = MissService::new((Arc::clone(store), executor, 8));
    let layout = service.layout();
    let memory = context.alloc_mapped_host(40 * layout.stride()).unwrap();
    let view = memory.view();
    view.write((0, vec![0u8; view.len()].as_slice())).unwrap();
    say!(
        "service on 7 P-cores, requests for experts drawn at random, load average {}",
        load_average().trim()
    );
    let mut window = 0u32;
    for (experts, rows) in [
        (1usize, 1usize),
        (2, 1),
        (4, 1),
        (8, 1),
        (1, 8),
        (4, 8),
        (12, 8),
    ] {
        let finished = AtomicBool::new(false);
        let first = window + 1;
        let mut samples = std::thread::scope(|scope| {
            let device = scope.spawn(|| {
                gravel_cpu::topology::pin_current_thread(device_cpu).unwrap();
                let mut state = 0x0bad_cafe_0bad_cafeu64;
                let x: Vec<u16> = (0..rows * 2048)
                    .map(|_| {
                        ((next(&mut state) as f32 % 4096.0 / 2048.0 - 1.0).to_bits() >> 16) as u16
                    })
                    .collect();
                let mut samples = Vec::new();
                for request in 0..1200u32 {
                    let number = first + request / 40;
                    let layer = request as usize % 40;
                    let base = layer * layout.stride();
                    // Every request draws other experts, so their weights come from RAM.
                    let mut picks: Vec<usize> = Vec::new();
                    while picks.len() < experts {
                        let pick = next(&mut state) % 256;
                        if !picks.contains(&pick) {
                            picks.push(pick);
                        }
                    }

                    picks.sort_unstable();
                    let per_expert = if experts == 12 { 1 } else { rows };
                    let words: Vec<u32> = picks
                        .iter()
                        .enumerate()
                        .flat_map(|(index, expert)| {
                            (0..per_expert).flat_map(move |row| {
                                let row = if per_expert == 1 { index % rows } else { row };
                                [row as u32 | (*expert as u32) << 16, 0.125f32.to_bits()]
                            })
                        })
                        .collect();
                    view.write((base + 192, &words)).unwrap();
                    view.write((base + layout.inputs(), &x)).unwrap();
                    let gap = Instant::now();
                    while gap.elapsed() < Duration::from_micros(60) {
                        std::hint::spin_loop();
                    }

                    let start = Instant::now();
                    view.write((
                        base + 4,
                        &[rows as u32, words.len() as u32 / 2, layer as u32],
                    ))
                    .unwrap();
                    view.atomic_u32(base).store(number, Ordering::Release);
                    while view.atomic_u32(base + 64).load(Ordering::Acquire) != number {
                        std::hint::spin_loop();
                    }

                    samples.push(start.elapsed().as_secs_f64() * 1e6);
                    assert_eq!(view.atomic_u32(base + 68).load(Ordering::Relaxed), 0);
                    if layer == 39 {
                        finished.store(true, Ordering::Release);
                        while finished.load(Ordering::Acquire) {
                            std::hint::spin_loop();
                        }
                    }
                }

                samples
            });
            for _ in 0..30 {
                window += 1;
                service
                    .serve((view, window, &mut || Ok(finished.load(Ordering::Acquire))))
                    .unwrap();
                finished.store(false, Ordering::Release);
            }

            device.join().unwrap()
        });
        say!(
            "{experts:>2} experts, {rows} rows: round trip us: {}",
            summary(&mut samples)
        );
    }

    say!("{:?}", service.counters());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pack = Pack::open(Path::new(&args[0])).unwrap();
    let layers: usize = args[1].parse().unwrap();
    let wants = |name: &str| args.iter().any(|arg| arg == name);
    init().unwrap();
    let contexts: Vec<Context> = (0..device_count().unwrap())
        .map(|ordinal| Context::new(&Device::get(ordinal).unwrap()).unwrap())
        .collect();
    if wants("load") {
        for threads in [1, 4, 16, 8] {
            drop(load((&pack, &contexts[0], layers, threads)));
        }
    }

    if wants("swap") || wants("serve") {
        let store = load((&pack, &contexts[0], layers, 8));
        if wants("swap") {
            swap((&contexts, &store));
        }

        if wants("serve") {
            assert_eq!(layers, 40, "serve asks for experts of every layer");
            serve((&contexts[0], &store));
        }
    }
}
