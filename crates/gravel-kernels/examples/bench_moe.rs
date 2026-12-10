//! Times the expert block on real experts: per layer, per stage, with misses, and filling slots.
//!
//! `cargo run --release -p gravel-kernels --example bench_moe -- INPUTS`, where `INPUTS` is the
//! `moe_inputs.bin` that the `parity_moe` test leaves under the target directory.
//!
//! Every window runs several layers in turn, each with all 256 of its experts resident, so that
//! weights come from device memory and not from the L2.

#![allow(clippy::unwrap_used, reason = "a benchmark fails by panicking")]
#![allow(
    clippy::cast_precision_loss,
    reason = "timing arithmetic tolerates rounding"
)]

use gravel_kernels::dense::{DenseKernels, Uploader, WeightFormat};
use gravel_kernels::moe::mailbox::{Mailbox, MailboxLayout};
use gravel_kernels::moe::{
    MoeKernels, MoeLayer, MoeScratch, MoeTier, MoeUpload, MoeWeights, MoeWindow, NOT_RESIDENT,
    SLOT_SCALARS, SLOT_STRIDE, Stage,
};
use gravel_kernels::params::moe::{MoeParams, MoeTileParams};
use gravel_model::pack::{Pack, SectionKind};
use gravel_sys::cuda::{Context, Device, DeviceBuffer, DevicePtr, GraphExec, MappedHost, Stream};
use gravel_sys::nvml::Nvml;
use gravel_sys::pinned::PinPool;
use std::fs;
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Instant;

/// Hidden size.
const HIDDEN: usize = 2048;
/// Rows per layer in the inputs file.
const INPUT_ROWS: usize = 17;
/// Layers per window.
const LAYERS: usize = 8;
/// The first of them.
const FIRST_LAYER: usize = 3;
/// Windows per sample.
const WINDOWS: u32 = 200;
/// Samples per figure.
const SAMPLES: usize = 7;
/// The shared expert's formats.
const FORMATS: [WeightFormat; 2] = [WeightFormat::Bf16, WeightFormat::Int8Rows];
/// The mailbox layout.
const LAYOUT: MailboxLayout = MailboxLayout::new(8);

/// Writes one line to stdout.
macro_rules! say {
    ($($argument:tt)*) => {
        writeln!(std::io::stdout().lock(), $($argument)*).unwrap()
    };
}

/// A median with its spread, `(max - min) / median`.
fn summary(samples: &[f64]) -> String {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    let spread = 100.0 * (sorted[sorted.len() - 1] - sorted[0]) / median;
    format!("{median:.1} us ({spread:.1}%)")
}

/// A card with its layers loaded.
struct Rig {
    /// The device.
    device: Device,
    /// The context.
    context: Context,
    /// A stream.
    stream: Stream,
    /// The kernels.
    kernels: MoeKernels,
    /// One expert per slot, layer after layer.
    slots: DeviceBuffer,
    /// The residency table.
    residency: DeviceBuffer,
    /// The window number.
    window: DeviceBuffer,
    /// The mailboxes.
    host: MappedHost,
    /// Scratch.
    scratch: MoeScratch,
    /// Every layer's input.
    x: DeviceBuffer,
    /// Block output.
    y: DeviceBuffer,
    /// The chosen experts of every layer.
    report: MappedHost,
    /// The dense weights, with the shared expert in BF16 and in int8.
    layers: [Vec<MoeLayer>; 2],
}

/// Reads a dense tensor.
fn tensor((pack, layer, suffix): (&Pack, usize, &str)) -> Vec<u8> {
    let name = format!("model.language_model.layers.{layer}.mlp.{suffix}.weight");
    let range = pack.tensor((SectionKind::Dense, &name)).unwrap().range;
    let mut bytes = vec![0u8; usize::try_from(range.length).unwrap()];
    pack.read((range.offset, &mut bytes)).unwrap();
    bytes
}

/// Reads an expert's payload and scalars.
fn payload((pack, layer, expert): (&Pack, usize, usize)) -> Vec<u8> {
    let location = pack.expert((layer, expert)).unwrap();
    let mut bytes = vec![0u8; SLOT_SCALARS + 24];
    pack.read((location.payload().offset, &mut bytes)).unwrap();
    bytes
}

/// Opens a card and loads the layers.
fn open((ordinal, pack, inputs): (u32, &Pack, &[u16])) -> Rig {
    let device = Device::get(ordinal).unwrap();
    let context = Context::new(&device).unwrap();
    let stream = context.stream().unwrap();
    let kernels = MoeKernels::load(&context).unwrap();
    let slots = context.alloc(LAYERS * 256 * SLOT_STRIDE).unwrap();
    let staging = context.alloc(SLOT_STRIDE).unwrap();
    let dense = DenseKernels::load(&context).unwrap();
    let uploader = Uploader::new((&context, &dense, 4 << 20)).unwrap();
    let mut layers = [Vec::new(), Vec::new()];
    let pairs: Vec<[MoeLayer; 2]> = (0..LAYERS)
        .map(|index| {
            let layer = FIRST_LAYER + index;
            for expert in 0..256 {
                staging
                    .write((0, payload((pack, layer, expert)).as_slice()))
                    .unwrap();
                let slot = slots.ptr().offset((index * 256 + expert) * SLOT_STRIDE);
                let params = MoeTileParams {
                    payload: staging.ptr().0,
                    slot: slot.0,
                };
                kernels.tile_expert((&stream, &params)).unwrap();
                stream.sync().unwrap();
            }

            let parts = [
                "gate",
                "shared_expert.gate_proj",
                "shared_expert.up_proj",
                "shared_expert.down_proj",
                "shared_expert_gate",
            ]
            .map(|suffix| tensor((pack, layer, suffix)));
            let weights = MoeWeights {
                router: &parts[0],
                shared_gate: &parts[1],
                shared_up: &parts[2],
                shared_down: &parts[3],
                shared_switch: &parts[4],
            };
            FORMATS.map(|format| {
                let upload = MoeUpload {
                    context: &context,
                    stream: &stream,
                    uploader: &uploader,
                    format,
                };
                MoeLayer::upload_as(&upload, (u32::try_from(layer).unwrap(), &weights)).unwrap()
            })
        })
        .collect();
    for [bf16, int8] in pairs {
        layers[0].push(bf16);
        layers[1].push(int8);
    }

    let host = context.alloc_mapped_host(40 * LAYOUT.stride()).unwrap();
    host.view()
        .write((0, vec![0u8; host.view().len()].as_slice()))
        .unwrap();
    let x = context.alloc(LAYERS * 8 * HIDDEN * 2).unwrap();
    for index in 0..LAYERS {
        let from = (FIRST_LAYER + index) * INPUT_ROWS * HIDDEN;
        x.write((index * 8 * HIDDEN * 2, &inputs[from..from + 8 * HIDDEN]))
            .unwrap();
    }

    Rig {
        residency: context.alloc(40 * 1024).unwrap(),
        window: context.alloc(4).unwrap(),
        scratch: MoeScratch::new(&context, 8).unwrap(),
        y: context.alloc(8 * HIDDEN * 2).unwrap(),
        report: context.alloc_mapped_host(LAYERS * 128).unwrap(),
        device,
        context,
        stream,
        kernels,
        slots,
        host,
        x,
        layers,
    }
}

impl Rig {
    /// Builds every layer's parameters for windows of `rows` rows.
    fn params(&self, (rows, format): (u32, usize)) -> Vec<MoeParams> {
        let tier = MoeTier {
            slots: &self.slots,
            residency: &self.residency,
            window: &self.window,
            mailboxes: self.context.device_pointer(self.host.view()).unwrap(),
            layout: LAYOUT,
            timeout_ns: 1_000_000_000,
        };
        let report = self.context.device_pointer(self.report.view()).unwrap();
        self.layers[format]
            .iter()
            .enumerate()
            .map(|(index, layer)| {
                let window = MoeWindow {
                    x: self.x.ptr().offset(index * 8 * HIDDEN * 2),
                    y: self.y.ptr(),
                    report: report.offset(index * 128),
                    partial: DevicePtr::NULL,
                    rows,
                };
                MoeKernels::params((layer, &self.scratch, &tier, &window)).unwrap()
            })
            .collect()
    }

    /// Writes the residency table, with `missing[layer]` absent.
    fn reside(&self, missing: &[Vec<usize>]) {
        for (index, absent) in missing.iter().enumerate() {
            let row: Vec<u32> = (0..256)
                .map(|expert| {
                    if absent.contains(&expert) {
                        NOT_RESIDENT
                    } else {
                        u32::try_from(index * 256 + expert).unwrap()
                    }
                })
                .collect();
            self.residency
                .write(((FIRST_LAYER + index) * 1024, row.as_slice()))
                .unwrap();
        }
    }

    /// Captures a window of every layer.
    fn capture(&self, params: &[MoeParams]) -> GraphExec {
        let capture = self.stream.begin_capture().unwrap();
        for layer in params {
            self.kernels.forward((&self.stream, layer)).unwrap();
        }

        capture.end().unwrap().instantiate().unwrap()
    }

    /// Runs windows numbered from `first`, one at a time, and returns microseconds per layer.
    fn run(&self, (graph, params, first): (Option<&GraphExec>, &[MoeParams], u32)) -> f64 {
        let started = Instant::now();
        for window in first..first + WINDOWS {
            self.stream.write((&self.window, 0, &[window])).unwrap();
            match graph {
                Some(exec) => self.stream.launch_graph(exec).unwrap(),
                None => params.iter().for_each(|layer| {
                    self.kernels.forward((&self.stream, layer)).unwrap();
                }),
            }

            self.stream.sync().unwrap();
        }

        started.elapsed().as_secs_f64() * 1e6 / f64::from(WINDOWS) / LAYERS as f64
    }

    /// Runs windows while a stub host answers every layer's misses at once with zeros.
    fn run_with_host(&self, (graph, params, first): (&GraphExec, &[MoeParams], u32)) -> f64 {
        let stop = AtomicBool::new(false);
        thread::scope(|scope| {
            scope.spawn(|| {
                for window in first..first + WINDOWS {
                    for index in 0..LAYERS {
                        let mailbox = Mailbox::new((self.host.view(), LAYOUT, FIRST_LAYER + index));
                        while mailbox.request(window).is_none() {
                            if stop.load(Ordering::Relaxed) {
                                return;
                            }

                            std::hint::spin_loop();
                        }

                        mailbox.reply((window, 0));
                    }
                }
            });
            let time = self.run((Some(graph), params, first));
            stop.store(true, Ordering::Relaxed);
            time
        })
    }

    /// Microseconds of each stage, averaged over the layers, from events around it.
    fn stages(&self, params: &[MoeParams]) -> Vec<f64> {
        let events: Vec<_> = (0..=Stage::ALL.len())
            .map(|_| self.context.event().unwrap())
            .collect();
        let mut totals = vec![0.0; Stage::ALL.len()];
        for layer in params {
            events[0].record(&self.stream).unwrap();
            for (index, stage) in Stage::ALL.into_iter().enumerate() {
                self.kernels.stage((&self.stream, layer, stage)).unwrap();
                events[index + 1].record(&self.stream).unwrap();
            }

            self.stream.sync().unwrap();
            for (index, total) in totals.iter_mut().enumerate() {
                let ms = events[index + 1].elapsed_ms_since(&events[index]).unwrap();
                *total += f64::from(ms) * 1e3 / params.len() as f64;
            }
        }

        totals
    }

    /// The experts each layer chose in the last window, `[layers][rows * 8]`.
    fn chosen(&self, rows: usize) -> Vec<Vec<usize>> {
        (0..LAYERS)
            .map(|index| {
                let mut report = vec![0u16; rows * 8];
                self.report
                    .view()
                    .read((index * 128, report.as_mut_slice()))
                    .unwrap();
                report.into_iter().map(usize::from).collect()
            })
            .collect()
    }
}

/// Times a window of `rows` rows.
fn block((rig, rows, format): (&Rig, u32, usize)) {
    let params = rig.params((rows, format));
    rig.reside(&vec![Vec::new(); LAYERS]);
    let graph = rig.capture(&params);
    let mut next = 1u32;
    let mut sample = |run: &dyn Fn(u32) -> f64| -> String {
        let samples: Vec<f64> = (0..SAMPLES)
            .map(|_| {
                let time = run(next);
                next += WINDOWS;
                time
            })
            .collect();
        summary(&samples)
    };
    let direct = sample(&|first| rig.run((None, &params, first)));
    let captured = sample(&|first| rig.run((Some(&graph), &params, first)));
    let chosen = rig.chosen(rows as usize);
    let distinct: Vec<usize> = chosen
        .iter()
        .map(|experts| {
            let mut sorted = experts.clone();
            sorted.sort_unstable();
            sorted.dedup();
            sorted.len()
        })
        .collect();
    say!(
        "\nT={rows}, shared expert {:?}, experts per layer {distinct:?}: per layer, all resident: launches {direct}, graph {captured}",
        FORMATS[format]
    );
    let stages: Vec<Vec<f64>> = (0..SAMPLES * 5).map(|_| rig.stages(&params)).collect();
    for (index, stage) in Stage::ALL.into_iter().enumerate() {
        let samples: Vec<f64> = stages.iter().map(|run| run[index]).collect();
        say!("  {stage:?}: {}", summary(&samples));
    }

    for misses in [1usize, 2] {
        // The last experts of row 0, by rank, so each layer misses exactly this many of its experts.
        let missing: Vec<Vec<usize>> = chosen
            .iter()
            .map(|experts| experts[8 - misses..8].to_vec())
            .collect();
        let evaluations: usize = chosen
            .iter()
            .zip(&missing)
            .map(|(experts, absent)| {
                experts
                    .iter()
                    .filter(|expert| absent.contains(expert))
                    .count()
            })
            .sum();
        rig.reside(&missing);
        let time = sample(&|first| rig.run_with_host((&graph, &params, first)));
        say!(
            "  {misses} missed experts in every layer ({:.1} evaluations on average), stub host: {time}",
            evaluations as f64 / LAYERS as f64
        );
    }
}

/// Times filling a slot from pinned host memory: tiled bytes, or the pack's bytes and rearranging.
fn slots((rig, pack): (&Rig, &Pack)) {
    const COUNT: usize = 64;
    let pool = PinPool::new(COUNT * SLOT_STRIDE + (4 << 20));
    let mut bytes = pool.pin_bytes((&rig.context, COUNT * SLOT_STRIDE)).unwrap();
    for (expert, chunk) in bytes
        .as_mut_slice()
        .as_chunks_mut::<SLOT_STRIDE>()
        .0
        .iter_mut()
        .take(COUNT)
        .enumerate()
    {
        chunk[..SLOT_SCALARS + 24].copy_from_slice(&payload((pack, 20, expert)));
    }

    let frozen = bytes.freeze();
    let ranges: Vec<_> = (0..COUNT)
        .map(|expert| {
            frozen
                .range((expert * SLOT_STRIDE, SLOT_SCALARS + 24))
                .unwrap()
        })
        .collect();
    let staging = rig.context.alloc(SLOT_STRIDE).unwrap();
    let copy_only = || {
        let started = Instant::now();
        for (expert, range) in ranges.iter().enumerate() {
            rig.stream
                .copy_frozen((&rig.slots, expert * SLOT_STRIDE, range))
                .unwrap();
        }

        rig.stream.sync().unwrap();
        started.elapsed().as_secs_f64() * 1e6 / COUNT as f64
    };
    let copy_and_tile = || {
        let started = Instant::now();
        for (expert, range) in ranges.iter().enumerate() {
            rig.stream.copy_frozen((&staging, 0, range)).unwrap();
            let slot = rig.slots.ptr().offset(expert * SLOT_STRIDE);
            let params = MoeTileParams {
                payload: staging.ptr().0,
                slot: slot.0,
            };
            rig.kernels.tile_expert((&rig.stream, &params)).unwrap();
        }

        rig.stream.sync().unwrap();
        started.elapsed().as_secs_f64() * 1e6 / COUNT as f64
    };
    let tile_only = || {
        let started = Instant::now();
        for expert in 0..COUNT {
            let params = MoeTileParams {
                payload: rig.slots.ptr().offset((COUNT + expert) * SLOT_STRIDE).0,
                slot: rig.slots.ptr().offset(expert * SLOT_STRIDE).0,
            };
            rig.kernels.tile_expert((&rig.stream, &params)).unwrap();
        }

        rig.stream.sync().unwrap();
        started.elapsed().as_secs_f64() * 1e6 / COUNT as f64
    };
    let (mut plain, mut both, mut alone) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..SAMPLES {
        plain.push(copy_only());
        both.push(copy_and_tile());
        both.push(copy_and_tile());
        plain.push(copy_only());
        alone.push(tile_only());
    }

    say!(
        "\nslot fill, per expert, {COUNT} in a row: copy of tiled bytes {}, copy and rearrange {}, rearranging alone {}",
        summary(&plain),
        summary(&both),
        summary(&alone)
    );
}

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let inputs: Vec<u16> = fs::read(path)
        .unwrap()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect();
    let pack = Pack::open(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/qwen4-35b-a3b.gravel"),
    )
    .unwrap();
    let nvml = Nvml::init().unwrap();
    for ordinal in 0..2 {
        let rig = open((ordinal, &pack, &inputs));
        say!(
            "\n## {} ({} SMs)",
            rig.device.name().unwrap(),
            rig.device.sm_count().unwrap()
        );
        let gpu = nvml.gpu(&rig.device.pci_bus_id().unwrap()).unwrap();
        for (rows, format) in [
            (1, 0),
            (1, 1),
            (8, 0),
            (8, 1),
            (8, 1),
            (8, 0),
            (1, 1),
            (1, 0),
        ] {
            block((&rig, rows, format));
            let sample = gpu.sample().unwrap();
            say!(
                "  right after: {} of {} W, graphics {} MHz, memory {} MHz, {} C",
                sample.power_mw / 1000,
                sample.power_limit_mw / 1000,
                sample.graphics_clock_mhz,
                sample.memory_clock_mhz,
                sample.temperature_c
            );
        }

        // Last, because it overwrites slots.
        slots((&rig, &pack));
    }
}
