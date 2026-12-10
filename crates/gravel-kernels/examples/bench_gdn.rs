//! Times Gated `DeltaNet` per layer, cycling through all 30 real layers so that weights are cold.
//!
//! `cargo run --release -p gravel-kernels --example bench_gdn -- [SAMPLES]`. Needs the checkpoint and
//! 2.5 GB on each card.

#![allow(clippy::unwrap_used, reason = "a measurement tool fails by panicking")]
#![allow(clippy::cast_precision_loss, reason = "the counts are small")]

use std::io::Write as _;
use std::path::Path;
use std::time::Instant;

use gravel_kernels::dense::{DenseKernels, Uploader, WeightFormat};
use gravel_kernels::fixture::{Rng, f32_to_bf16_bits};
use gravel_kernels::gdn::{
    GdnCommitTable, GdnForward, GdnKernels, GdnLayer, GdnScratch, GdnState, GdnTensors, GdnUpload,
    GdnWindow, HIDDEN,
};
use gravel_model::safetensors::SafetensorsIndex;
use gravel_sys::cuda::{Context, Device, DeviceBuffer, Stream};

/// Layers of the decoder.
const DECODER_LAYERS: usize = 40;
/// The most rows timed.
const CAPACITY: usize = 8;
/// Passes over all layers in one sample.
const PASSES: usize = 10;

/// One card with every GDN layer.
struct Rig {
    /// The kernels.
    kernels: GdnKernels,
    /// A stream.
    stream: Stream,
    /// The weights.
    layers: Vec<GdnLayer>,
    /// The state of each layer.
    states: Vec<GdnState>,
    /// The window buffers of each layer.
    windows: Vec<GdnWindow>,
    /// Scratch of all layers.
    scratch: GdnScratch,
    /// The commit of all layers.
    table: GdnCommitTable,
    /// `x`.
    input: DeviceBuffer,
    /// `y`.
    output: DeviceBuffer,
}

/// Uploads one layer.
fn upload((to, index, layer): (GdnUpload<'_>, &SafetensorsIndex, usize)) -> GdnLayer {
    let bytes = |name: &str| {
        let name = format!("model.language_model.layers.{layer}.linear_attn.{name}");
        let mut bytes = vec![0; index.tensor(&name).unwrap().byte_len];
        index.read((&name, &mut bytes)).unwrap();
        bytes
    };
    let tensors = GdnTensors {
        in_qkv: &bytes("in_proj_qkv.weight"),
        in_z: &bytes("in_proj_z.weight"),
        in_b: &bytes("in_proj_b.weight"),
        in_a: &bytes("in_proj_a.weight"),
        conv: &bytes("conv1d.weight"),
        a_log: &bytes("A_log"),
        dt_bias: &bytes("dt_bias"),
        norm: &bytes("norm.weight"),
        out: &bytes("out_proj.weight"),
    };
    GdnLayer::upload((to, &tensors)).unwrap()
}

/// Opens a card and uploads every GDN layer.
fn open((device, format): (&Device, WeightFormat)) -> Rig {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-NVFP4");
    let index = SafetensorsIndex::open(&root).unwrap();
    let context = Context::new(device).unwrap();
    let stream = context.stream().unwrap();
    let dense = DenseKernels::load(&context).unwrap();
    let uploader = Uploader::new((&context, &dense, 16 << 20)).unwrap();
    let to = GdnUpload {
        context: &context,
        stream: &stream,
        uploader: &uploader,
        format,
    };
    let layers: Vec<GdnLayer> = (0..DECODER_LAYERS)
        .filter(|layer| (layer + 1) % 4 != 0)
        .map(|layer| upload((to, &index, layer)))
        .collect();
    let states: Vec<GdnState> = layers
        .iter()
        .map(|_| GdnState::new(&context).unwrap())
        .collect();
    let windows: Vec<GdnWindow> = layers
        .iter()
        .map(|_| GdnWindow::new((&context, CAPACITY)).unwrap())
        .collect();
    let pairs: Vec<(&GdnState, &GdnWindow)> = states.iter().zip(&windows).collect();
    let table = GdnCommitTable::new((&context, &pairs)).unwrap();
    let mut rng = Rng::new(7);
    let values: Vec<u16> = (0..CAPACITY * HIDDEN)
        .map(|_| f32_to_bf16_bits(rng.normal() * 0.3))
        .collect();
    let input = context.alloc(CAPACITY * HIDDEN * 2).unwrap();
    input.write((0, &values)).unwrap();
    Rig {
        kernels: GdnKernels::load(&context).unwrap(),
        scratch: GdnScratch::new((&context, CAPACITY)).unwrap(),
        output: context.alloc(CAPACITY * HIDDEN * 2).unwrap(),
        layers,
        states,
        windows,
        table,
        input,
        stream,
    }
}

/// What to time.
#[derive(Clone, Copy, Debug)]
enum Part {
    /// The input projections.
    Project,
    /// The convolution, the recurrence and the gated norm.
    Recur,
    /// The output projection.
    Out,
    /// All three.
    Forward,
    /// The commit of every layer.
    Commit,
    /// All three, then the commit of every layer.
    Window,
}

/// Queues one pass over every layer.
fn queue(rig: &Rig, (part, tokens): (Part, u32)) {
    let stream = &rig.stream;
    for ((layer, state), window) in rig.layers.iter().zip(&rig.states).zip(&rig.windows) {
        let forward = GdnForward {
            layer,
            state,
            window,
            scratch: &rig.scratch,
            input: rig.input.ptr(),
            output: rig.output.ptr(),
            tokens,
        };
        match part {
            Part::Project => rig.kernels.project((stream, &forward)).unwrap(),
            Part::Recur => rig.kernels.recur((stream, &forward)).unwrap(),
            Part::Out => rig.kernels.project_out((stream, &forward)).unwrap(),
            Part::Forward | Part::Window => rig.kernels.forward((stream, &forward)).unwrap(),
            Part::Commit => {}
        }
    }

    if matches!(part, Part::Commit | Part::Window) {
        rig.kernels.commit((stream, &rig.table, tokens)).unwrap();
    }
}

/// Microseconds per layer of one sample.
fn sample(rig: &Rig, (part, tokens): (Part, u32)) -> f64 {
    rig.stream.sync().unwrap();
    let start = Instant::now();
    (0..PASSES).for_each(|_| queue(rig, (part, tokens)));
    rig.stream.sync().unwrap();
    start.elapsed().as_secs_f64() * 1e6 / (PASSES * rig.layers.len()) as f64
}

fn main() {
    let samples: usize = std::env::args()
        .nth(1)
        .map_or(15, |text| text.parse().unwrap());
    let mut out = std::io::stdout().lock();
    let load = std::fs::read_to_string("/proc/loadavg").unwrap();
    writeln!(out, "load average {}", load.trim()).unwrap();
    writeln!(
        out,
        "us per layer, 30 layers cycled, median of {samples} samples [min to max]"
    )
    .unwrap();
    let formats = [
        WeightFormat::Bf16,
        WeightFormat::Int8Rows,
        WeightFormat::Int8Rows,
        WeightFormat::Bf16,
    ];
    for (ordinal, format) in (0..2).flat_map(|ordinal| formats.map(|format| (ordinal, format))) {
        let device = Device::get(ordinal).unwrap();
        let rig = open((&device, format));
        for tokens in [1, 8] {
            for part in [
                Part::Project,
                Part::Recur,
                Part::Out,
                Part::Forward,
                Part::Commit,
                Part::Window,
            ] {
                let _ = sample(&rig, (part, tokens));
                let mut times: Vec<f64> =
                    (0..samples).map(|_| sample(&rig, (part, tokens))).collect();
                times.sort_by(f64::total_cmp);
                writeln!(
                    out,
                    "{} {format:?} T={tokens} {part:?}: {:.2} [{:.2} to {:.2}]",
                    device.name().unwrap(),
                    times[samples / 2],
                    times[0],
                    times[samples - 1]
                )
                .unwrap();
            }
        }
    }
}
