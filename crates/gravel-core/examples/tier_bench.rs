//! Measures the host side of the experts: loading the store, swaps, boundaries and the miss service.
//!
//! `cargo run --release -p gravel-core --example tier_bench -- PACK LAYERS [load|swap|profile|boundary|serve|device]...`
//!
//! 40 layers pin 16.9 GiB. `serve` plays the device with a host thread, so it measures everything of a
//! round trip except `PCIe` and the device's own polling. `device` runs the real expert block of layer 1
//! with some of its experts missing, so the difference to none missing is the price of the misses.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::unwrap_used,
    reason = "a benchmark tool, not engine code"
)]

use gravel_core::experts::ExpertId;
use gravel_core::experts::card::{CardSetup, CardTier, RouteReport};
use gravel_core::experts::policy::{Heat, Policy};
use gravel_core::experts::residency::{Load, Residency};
use gravel_core::experts::service::{MissService, decode_pool};
use gravel_core::experts::store::{HostStore, LoadRequest};
use gravel_cpu::{PartialExecutor, PoolConfig, Topology, WorkerPool};
use gravel_kernels::Kernels;
use gravel_kernels::moe::mailbox::Mailbox;
use gravel_kernels::moe::{
    MoeKernels, MoeLayer, MoeScratch, MoeTier, MoeWeights, MoeWindow, SLOT_STRIDE,
};
use gravel_kernels::params::NoopParams;
use gravel_model::pack::{Pack, SectionKind};
use gravel_sys::cuda::{Context, Device, DevicePtr, Event, device_count, init};
use gravel_sys::pinned::PinPool;
use std::collections::VecDeque;
use std::fmt::Write as _;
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

/// The copy rate into each card.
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
    }
}

/// Copies per window compared.
const COPIES: [usize; 4] = [0, 11, 32, 64];
/// Rows of a window in the boundary measurements.
const ROWS: usize = 8;
/// How long a window lasts.
const WINDOW: Duration = Duration::from_millis(7);

/// Routes that use `fresh` experts for the first time in a long while, from a ring over all loaded experts,
/// and otherwise only a few that stay resident.
struct MovingRoutes {
    /// Loaded experts.
    loaded: usize,
    /// The next expert of the ring.
    next: usize,
    /// Experts that enter per window.
    fresh: usize,
}

impl MovingRoutes {
    /// The routes of the next window, `[40][ROWS][8]`.
    fn window(&mut self) -> Vec<u16> {
        // Layers that are not loaded repeat their first experts; the store does not hold them.
        let mut routes: Vec<u16> = (0..40 * ROWS * 8).map(|index| (index % 8) as u16).collect();
        for _ in 0..self.fresh {
            // The first 8 experts of each layer are in every window already.
            while self.next % 256 < 8 {
                self.next = (self.next + 1) % self.loaded;
            }

            let (layer, expert) = (self.next / 256, self.next % 256);
            let place = layer * ROWS * 8 + expert % (ROWS * 8 - 8) + 8;
            routes[place] = expert as u16;
            self.next = (self.next + 1) % self.loaded;
        }

        routes
    }
}

/// Spins for the rest of a window, as the window thread does.
fn spin_until(end: Instant) {
    while Instant::now() < end {
        std::hint::spin_loop();
    }
}

/// Where the time of a window boundary goes: the same steps as `CardTier`, timed one by one.
fn profile((contexts, store): (&[Context], &Arc<HostStore>)) {
    let order: Vec<ExpertId> = ExpertId::interleaved()
        .into_iter()
        .filter(|id| store.holds(*id))
        .collect();
    say!(
        "steps of a boundary, us per window, p50 / p99; load average {}",
        load_average().trim()
    );
    for (context, copies) in contexts
        .iter()
        .flat_map(|context| COPIES.map(|n| (context, n)))
    {
        let count = order.len() / 4;
        let slots = context.alloc(count * SLOT_STRIDE).unwrap();
        let table = context.alloc(40 * 1024).unwrap();
        let (swaps, windows) = (context.stream().unwrap(), context.stream().unwrap());
        let mut residency = Residency::new((count, 2 * copies)).unwrap();
        let mut heat = Heat::new(Policy::DEFAULT);
        for id in order.iter().take(residency.capacity()) {
            let load = residency.start_load(*id).unwrap();
            residency.finish_load(load);
        }

        let mut routes = MovingRoutes {
            loaded: order.len(),
            next: 0,
            fresh: copies,
        };
        let mut batches: VecDeque<(Vec<Load>, Event)> = VecDeque::new();
        let names = [
            "query", "publish", "table", "heat", "plan", "copies", "record",
        ];
        let mut samples = vec![Vec::new(); names.len()];
        let mut copied = 0;
        for window in 0..300 {
            let begin = Instant::now();
            let mut laps = Vec::with_capacity(names.len());
            let mut last = begin;
            let mut lap = || {
                let now = Instant::now();
                laps.push(now.duration_since(last).as_secs_f64() * 1e6);
                last = now;
            };
            while batches
                .front()
                .is_some_and(|batch| batch.1.is_done().unwrap())
            {
                for load in batches.pop_front().unwrap().0 {
                    residency.finish_load(load);
                }
            }

            lap();
            let changed = residency.begin_window(&heat);
            lap();
            if changed > 0 {
                windows.write((&table, 0, residency.table())).unwrap();
            }

            lap();
            let next = routes.window();
            // The window itself is not part of any step.
            spin_until(begin + WINDOW);
            lap();
            laps.pop();
            let mut last = Instant::now();
            let mut lap = || {
                let now = Instant::now();
                laps.push(now.duration_since(last).as_secs_f64() * 1e6);
                last = now;
            };
            residency.end_window();
            heat.advance(ROWS);
            let mut missed = Vec::new();
            for (layer, picks) in next.as_chunks::<{ ROWS * 8 }>().0.iter().enumerate() {
                for expert in picks {
                    let id = ExpertId::new((layer, usize::from(*expert))).unwrap();
                    heat.touch(id);
                    if !residency.is_resident(id) && store.holds(id) {
                        missed.push(id);
                    }
                }
            }

            lap();
            let loads = residency.plan((&heat, &missed, copies));
            lap();
            for load in &loads {
                let source = store.slot(load.expert).unwrap();
                swaps
                    .copy_frozen((&slots, load.slot as usize * SLOT_STRIDE, &source))
                    .unwrap();
            }

            lap();
            if !loads.is_empty() {
                let event = context.event().unwrap();
                event.record(&swaps).unwrap();
                copied += loads.len();
                batches.push_back((loads, event));
            }

            lap();
            if window >= 50 {
                for (samples, lap) in samples.iter_mut().zip(laps) {
                    samples.push(lap);
                }
            }
        }

        let mut line = format!(
            "{}, {copies:>2} wanted, {:.1} copied:",
            context.device().name().unwrap(),
            f64::from(copied as u32) / 300.0
        );
        for (name, samples) in names.iter().zip(&mut samples) {
            samples.sort_by(f64::total_cmp);
            let at = |share: f64| samples[((samples.len() - 1) as f64 * share) as usize];
            write!(line, " {name} {:.1}/{:.1}", at(0.5), at(0.99)).unwrap();
        }

        say!("{line}");
    }
}

/// Empty kernels launched at the start of each measured window, about what 40 layers launch.
const LAUNCHES: usize = 200;

/// What `CardTier` costs the window thread per window: both boundaries, and whatever its swaps do to the
/// launches that follow them, since both go through the driver.
fn boundary((contexts, store): (&[Context], &Arc<HostStore>)) {
    let order: Vec<ExpertId> = ExpertId::interleaved()
        .into_iter()
        .filter(|id| store.holds(*id))
        .collect();
    say!(
        "boundaries, us per window; load average {}",
        load_average().trim()
    );
    for (context, copies) in contexts
        .iter()
        .flat_map(|context| COPIES.map(|n| (context, n)))
    {
        let mut card = CardTier::new(&CardSetup {
            context,
            store,
            slots: order.len() / 4,
            copies_per_window: copies,
            policy: Policy::DEFAULT,
            order: &order,
        })
        .unwrap();
        let windows = context.stream().unwrap();
        let mut routes = MovingRoutes {
            loaded: order.len(),
            next: 0,
            fresh: copies,
        };
        let kernels = Kernels::load(context).unwrap();
        let (mut begin, mut end, mut both) = (Vec::new(), Vec::new(), Vec::new());
        let mut launches = Vec::new();
        for window in 0..400 {
            let next = routes.window();
            let start = Instant::now();
            card.begin_window(&windows).unwrap();
            let opening = start.elapsed().as_secs_f64() * 1e6;
            let launching = Instant::now();
            for _ in 0..LAUNCHES {
                kernels.noop((&windows, &NoopParams::default())).unwrap();
            }

            let spent = launching.elapsed().as_secs_f64() * 1e6;
            spin_until(start + WINDOW);
            let start = Instant::now();
            card.end_window((&next, ROWS)).unwrap();
            let ended = start.elapsed().as_secs_f64() * 1e6;
            if window >= 50 {
                begin.push(opening);
                launches.push(spent);
                end.push(ended);
                both.push(opening + ended);
            }
        }

        say!(
            "{}, {copies:>2} wanted, {:.1} copied: begin {} | end {} | both {} | {LAUNCHES} launches {}",
            context.device().name().unwrap(),
            card.counters().copies_landed as f64 / 400.0,
            summary(&mut begin),
            summary(&mut end),
            summary(&mut both),
            summary(&mut launches)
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

/// The dense weights of a layer's expert block on a card.
fn dense_layer((pack, context, layer): (&Pack, &Context, u32)) -> MoeLayer {
    let tensor = |suffix: &str| {
        let name = format!("model.language_model.layers.{layer}.mlp.{suffix}.weight");
        let location = pack.tensor((SectionKind::Dense, &name)).unwrap();
        let mut bytes = vec![0u8; location.range.length as usize];
        pack.read((location.range.offset, &mut bytes)).unwrap();
        bytes
    };
    let [router, gate, up, down, switch] = [
        "gate",
        "shared_expert.gate_proj",
        "shared_expert.up_proj",
        "shared_expert.down_proj",
        "shared_expert_gate",
    ]
    .map(tensor);
    let weights = MoeWeights {
        router: &router,
        shared_gate: &gate,
        shared_up: &up,
        shared_down: &down,
        shared_switch: &switch,
    };
    MoeLayer::upload((context, layer, &weights)).unwrap()
}

/// The expert block of layer 1 on one card, for windows of one size.
struct Block<'a> {
    /// The card.
    context: &'a Context,
    /// Where the experts come from.
    store: &'a Arc<HostStore>,
    /// The layer.
    dense: &'a MoeLayer,
    /// Rows of a window.
    rows: usize,
    /// The block's inputs, BF16.
    inputs: &'a [u16],
}

/// Runs windows of the block with some experts missing. Returns the microseconds from launch to idle, the
/// host's own microseconds per request, and the routes of the last window.
fn run_block(
    (block, service, missing): (&Block<'_>, &mut MissService, &[u16]),
) -> (Vec<f64>, f64, Vec<u16>) {
    let Block {
        context,
        store,
        dense,
        rows,
        inputs,
    } = *block;
    let order: Vec<ExpertId> = (0..256u16)
        .filter(|expert| !missing.contains(expert))
        .map(|expert| ExpertId::new((1, usize::from(expert))).unwrap())
        .collect();
    let mut card = CardTier::new(&CardSetup {
        context,
        store,
        slots: order.len() + 2,
        copies_per_window: 1,
        policy: Policy::Lru,
        order: &order,
    })
    .unwrap();
    let kernels = MoeKernels::load(context).unwrap();
    let scratch = MoeScratch::new(context, rows).unwrap();
    let (stream, number) = (context.stream().unwrap(), context.alloc(4).unwrap());
    let (x, y) = (
        context.alloc(rows * 4096).unwrap(),
        context.alloc(rows * 4096).unwrap(),
    );
    x.write((0, &inputs[..rows * 2048])).unwrap();
    let mut report = RouteReport::new(rows);
    let routes = context.alloc_mapped_host(report.bytes()).unwrap();
    let layout = service.layout();
    let mailboxes = context.alloc_mapped_host(40 * layout.stride()).unwrap();
    for memory in [&routes, &mailboxes] {
        let zeros = vec![0u8; memory.view().len()];
        memory.view().write((0, zeros.as_slice())).unwrap();
    }

    let tier = MoeTier {
        slots: card.slots(),
        residency: card.table(),
        window: &number,
        mailboxes: context.device_pointer(mailboxes.view()).unwrap(),
        layout,
        timeout_ns: 1_000_000_000,
    };
    let window = MoeWindow {
        x: x.ptr(),
        y: y.ptr(),
        report: context
            .device_pointer(routes.view())
            .unwrap()
            .offset(report.stride()),
        partial: DevicePtr::NULL,
        rows: rows as u32,
    };
    let params = MoeKernels::params((dense, &scratch, &tier, &window)).unwrap();
    let before = service.counters();
    let mut samples = Vec::new();
    for window in 1..=2000u32 {
        card.begin_window(&stream).unwrap();
        stream.write((&number, 0, &[window])).unwrap();
        stream.sync().unwrap();
        let start = Instant::now();
        kernels.forward((&stream, &params)).unwrap();
        let served = service
            .serve((mailboxes.view(), window, &mut || stream.is_idle()))
            .unwrap();
        // The first windows load kernels and caches.
        if window > 200 {
            samples.push(start.elapsed().as_secs_f64() * 1e6);
        }

        assert_eq!(served.failure, None);
        assert_eq!(served.requests, u32::from(!missing.is_empty()));
        assert!(
            Mailbox::new((mailboxes.view(), layout, 1))
                .fault(window)
                .is_none()
        );
    }

    let after = service.counters();
    let requests = (after.requests - before.requests).max(1) as f64;
    let busy = after.busy.saturating_sub(before.busy).as_secs_f64() * 1e6 / requests;
    let routes = report.read((routes.view(), rows)).unwrap();
    let per_layer = rows * 8;
    (samples, busy, routes[per_layer..2 * per_layer].to_vec())
}

/// What misses cost a window of the real expert block.
fn device((pack, contexts, store): (&Pack, &[Context], &Arc<HostStore>)) {
    let pool = WorkerPool::new(&decode_pool(&Topology::detect().unwrap())).unwrap();
    let executor = PartialExecutor::detect((pool, 8)).unwrap();
    let mut service = MissService::new((Arc::clone(store), executor, 8));
    let mut state = 0x7777_5555_3333_1111u64;
    let inputs: Vec<u16> = (0..8 * 2048)
        .map(|_| ((next(&mut state) as f32 % 4096.0 / 4096.0 - 0.5).to_bits() >> 16) as u16)
        .collect();
    say!(
        "expert block of layer 1, synthetic inputs, host on 8 P-cores with warm weights, load average {}",
        load_average().trim()
    );
    for context in contexts {
        let name = context.device().name().unwrap();
        let dense = dense_layer((pack, context, 1));
        for rows in [1usize, 8] {
            let block = Block {
                context,
                store,
                dense: &dense,
                rows,
                inputs: &inputs,
            };
            let (_, _, mut chosen) = run_block((&block, &mut service, &[]));
            chosen.sort_unstable();
            chosen.dedup();
            let counts = [0usize, 1, 2, 4, 8, 16];
            for pass in ["first", "second"] {
                for missing in counts.into_iter().filter(|count| *count <= chosen.len()) {
                    let (mut samples, busy, _) =
                        run_block((&block, &mut service, &chosen[..missing]));
                    say!(
                        "{name}, {rows} rows, {} experts, {missing:>2} missing, {pass}: window us {}, \
                         host busy {busy:.1} per request",
                        chosen.len(),
                        summary(&mut samples)
                    );
                }
            }
        }
    }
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

    if args.len() > 2 && args[2..] != ["load"] {
        let store = load((&pack, &contexts[0], layers, 8));
        if wants("swap") {
            swap((&contexts, &store));
        }

        if wants("profile") {
            profile((&contexts, &store));
        }

        if wants("boundary") {
            boundary((&contexts, &store));
        }

        if wants("device") {
            device((&pack, &contexts, &store));
        }

        if wants("serve") {
            assert_eq!(layers, 40, "serve asks for experts of every layer");
            serve((&contexts[0], &store));
        }
    }
}
