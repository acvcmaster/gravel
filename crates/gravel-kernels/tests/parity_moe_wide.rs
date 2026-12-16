//! Parity of the routed experts of prompt passes in wide tiles (`gravel_kernels::moe::wide`), on one card, with a
//! layer's real weights from the pack and random inputs.
//!
//! # What is compared
//!
//! - **Bits against 8-row jobs:** the same rows through `MoeKernels::forward` in windows of 512 rows. The wide
//!   kernels do the same operations in the same order, so every hidden value, every weighted expert output and every
//!   block output must have the same bits.
//! - **The CPU:** for a sample of rows, each hidden value must lie in the range that the FP32 error of its sums allows
//!   around the exact sums of the decoded weights, as `parity_moe.rs` checks the 8-row kernels, and each weighted
//!   output within `(steps + 24) * 2^-24` of the sum of magnitudes of the exact down product of the kernel's own
//!   hidden values.
//! - **Reports and misses:** the reported rows' experts, and a fault when an expert has no slot.
//!
//! `GRAVEL_TEST_PACK` names the pack in `models/` (by default the v2 pack) and `GRAVEL_TEST_CARD` the card (0).

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(
    clippy::print_stdout,
    reason = "tests report their measured errors and times"
)]

use gravel_kernels::fixture::{Rng, bf16_bits_to_f32, f32_to_bf16_bits};
use gravel_kernels::moe::mailbox::{Mailbox, MailboxLayout};
use gravel_kernels::moe::wide::{WideKernels, WideScratch, WideStage, WideWindow};
use gravel_kernels::moe::{
    MoeFp4Scratch, MoeKernels, MoeLayer, MoeScratch, MoeTier, MoeWeights, MoeWindow, NOT_RESIDENT,
    SLOT_SCALARS, SLOT_STRIDE, Stage,
};
use gravel_kernels::params::moe::MoeTileParams;
use gravel_model::nvfp4::{decode_e2m1, decode_ue4m3};
use gravel_model::pack::{Pack, Projection, SectionKind};
use gravel_sys::cuda::{Context, Device, DeviceBuffer, DevicePtr, MappedHost, Stream};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

/// Hidden size.
const HIDDEN: usize = 2048;
/// Expert width.
const WIDTH: usize = 512;
/// Rows of the pass: about 72 per expert, so some experts have two tasks and most a partial one.
const ROWS: usize = 2300;
/// Rows of a window of the 8-row kernels.
const CHUNK: usize = 512;
/// Rows of the timed passes: those of a pass of the default size.
const TIMED_ROWS: usize = 4096;
/// Times each pass is timed.
const TIMED_RUNS: usize = 5;
/// Rows reported, from the end.
const REPORTED: usize = 100;
/// Every this many rows are checked on the CPU.
const SAMPLE: usize = 41;
/// The window number.
const WINDOW: u32 = 7;
/// The mailbox layout, with room for the rows of every pass: the wide kernels refuse a mailbox with less.
const LAYOUT: MailboxLayout = MailboxLayout::new(TIMED_ROWS);
/// The layer as the kernels see it: the rig loads one layer's weights, and its residency row and mailbox are the
/// first, so that one mailbox of [`LAYOUT`] is enough.
const RIG_LAYER: usize = 0;

/// The pack: `GRAVEL_TEST_PACK` in `models/`, by default the v2 pack.
fn open_pack() -> Pack {
    let name =
        std::env::var("GRAVEL_TEST_PACK").unwrap_or_else(|_| "qwen4-35b-a3b.v2.gravel".to_owned());
    Pack::open(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models")
            .join(name),
    )
    .unwrap()
}

/// The card: `GRAVEL_TEST_CARD`, by default 0.
fn ordinal() -> u32 {
    std::env::var("GRAVEL_TEST_CARD").map_or(0, |card| card.parse().unwrap())
}

/// The slot of an expert: scrambled, so that mixing up slots and experts cannot pass.
fn slot_of(expert: usize) -> usize {
    (expert * 37 + 11) % 256
}

/// Reads an expert's payload and scalars from the pack.
fn read_expert((pack, layer, expert): (&Pack, usize, usize)) -> Vec<u8> {
    let location = pack.expert((layer, expert)).unwrap();
    let mut bytes = vec![0u8; SLOT_SCALARS + 24];
    pack.read((location.payload().offset, &mut bytes)).unwrap();
    bytes
}

/// One projection of an expert decoded from its payload: the values of codes times block scales, row-major, and the
/// global scale.
fn decode((payload, projection): (&[u8], Projection)) -> (Vec<f32>, f32) {
    let [rows, code_bytes] = projection.codes_shape();
    let cols = code_bytes * 2;
    let codes = &payload[projection.codes_offset()..];
    let scales = &payload[projection.scales_offset()..];
    let values = (0..rows * cols)
        .map(|at| {
            let byte = codes[at / 2];
            let code = if at % 2 == 0 { byte & 0xf } else { byte >> 4 };
            decode_e2m1(code) * decode_ue4m3(scales[at / 16]).unwrap()
        })
        .collect();
    let at = projection.scalars_offset();
    let global = f32::from_le_bytes(payload[at..at + 4].try_into().unwrap());
    (values, global)
}

/// A card with one layer's block loaded.
struct Rig {
    /// The context.
    context: Context,
    /// A stream.
    stream: Stream,
    /// The block's kernels.
    kernels: MoeKernels,
    /// The wide kernels.
    wide: WideKernels,
    /// 256 slots.
    slots: DeviceBuffer,
    /// The residency table for 40 layers.
    residency: DeviceBuffer,
    /// The window number.
    window: DeviceBuffer,
    /// The mailbox of [`RIG_LAYER`].
    host: MappedHost,
    /// The route report, `u16 [ROWS, 8]`.
    report: MappedHost,
    /// Block input.
    x: DeviceBuffer,
    /// Block output.
    y: DeviceBuffer,
    /// Its dense weights.
    dense: MoeLayer,
    /// Each expert's payload.
    payloads: Vec<Vec<u8>>,
}

/// What a run of the block left: block output, and each run's hidden values and weighted output by `(row, rank)`.
struct Ran {
    /// BF16 `[ROWS, 2048]`.
    y: Vec<u16>,
    /// BF16 `[512]` by `(row, rank)`.
    hidden: BTreeMap<(u32, u32), Vec<u16>>,
    /// FP32 bits `[2048]` by `(row, rank)`, and the router weight.
    outputs: BTreeMap<(u32, u32), (Vec<u32>, f32)>,
}

impl Rig {
    /// Opens the card and loads a layer with every expert in a slot.
    fn open((pack, layer): (&Pack, usize)) -> Self {
        let context = Context::new(&Device::get(ordinal()).unwrap()).unwrap();
        let host = context.alloc_mapped_host(LAYOUT.stride()).unwrap();
        host.view()
            .write((0, vec![0u8; host.view().len()].as_slice()))
            .unwrap();
        let stream = context.stream().unwrap();
        let kernels = MoeKernels::load(&context).unwrap();
        let slots = context.alloc(256 * SLOT_STRIDE).unwrap();
        let staging = context.alloc(SLOT_STRIDE).unwrap();
        let payloads: Vec<Vec<u8>> = (0..256)
            .map(|expert| read_expert((pack, layer, expert)))
            .collect();
        for (expert, payload) in payloads.iter().enumerate() {
            staging.write((0, payload.as_slice())).unwrap();
            let params = MoeTileParams {
                payload: staging.ptr().0,
                slot: slots.ptr().offset(slot_of(expert) * SLOT_STRIDE).0,
            };
            kernels.tile_expert((&stream, &params)).unwrap();
            stream.sync().unwrap();
        }

        let dense = with_weights((pack, layer), |weights| {
            MoeLayer::upload((&context, u32::try_from(RIG_LAYER).unwrap(), weights)).unwrap()
        });
        let rig = Self {
            wide: WideKernels::load(&context).unwrap(),
            residency: context.alloc(40 * 1024).unwrap(),
            window: context.alloc(4).unwrap(),
            report: context.alloc_mapped_host(TIMED_ROWS * 16).unwrap(),
            x: context.alloc(TIMED_ROWS * HIDDEN * 2).unwrap(),
            y: context.alloc(TIMED_ROWS * HIDDEN * 2).unwrap(),
            host,
            kernels,
            slots,
            stream,
            context,
            dense,
            payloads,
        };
        rig.window.write((0, &[WINDOW])).unwrap();
        rig.reside(&[]);
        rig
    }

    /// Writes the layer's residency row, with `missing` experts absent.
    fn reside(&self, missing: &[usize]) {
        let row: Vec<u32> = (0..256)
            .map(|expert| {
                if missing.contains(&expert) {
                    NOT_RESIDENT
                } else {
                    u32::try_from(slot_of(expert)).unwrap()
                }
            })
            .collect();
        self.residency
            .write((RIG_LAYER * 1024, row.as_slice()))
            .unwrap();
    }

    /// The tier.
    fn tier(&self, timeout_ns: u64) -> MoeTier<'_> {
        MoeTier {
            slots: &self.slots,
            residency: &self.residency,
            window: &self.window,
            mailboxes: self.context.device_pointer(self.host.view()).unwrap(),
            layout: LAYOUT,
            timeout_ns,
        }
    }

    /// Clears the output and the mailboxes.
    fn clear(&self) {
        self.y
            .write((0, vec![0x7fc0u16; TIMED_ROWS * HIDDEN].as_slice()))
            .unwrap();
        self.host
            .view()
            .write((0, vec![0u8; self.host.view().len()].as_slice()))
            .unwrap();
    }

    /// Runs the rows through `MoeKernels::forward` in windows of [`CHUNK`] rows, reporting every row.
    fn run_jobs(&self, fp4: bool) -> Ran {
        self.clear();
        let scratch = MoeScratch::new(&self.context, CHUNK).unwrap();
        let rounded = MoeFp4Scratch::new(&self.context, CHUNK).unwrap();
        let report = self.context.device_pointer(self.report.view()).unwrap();
        let mut ran = Ran {
            y: Vec::new(),
            hidden: BTreeMap::new(),
            outputs: BTreeMap::new(),
        };
        for first in (0..ROWS).step_by(CHUNK) {
            let rows = CHUNK.min(ROWS - first);
            let window = MoeWindow {
                x: self.x.ptr().offset(first * HIDDEN * 2),
                y: self.y.ptr().offset(first * HIDDEN * 2),
                report: report.offset(first * 16),
                partial: DevicePtr::NULL,
                rows: u32::try_from(rows).unwrap(),
            };
            let mut params =
                MoeKernels::params((&self.dense, &scratch, &self.tier(1_000_000), &window))
                    .unwrap();
            if fp4 {
                rounded.attach(&mut params).unwrap();
                self.kernels.forward_fp4((&self.stream, &params)).unwrap();
            } else {
                self.kernels.forward((&self.stream, &params)).unwrap();
            }

            self.stream.sync().unwrap();
            collect((&scratch, first, rows, &mut ran));
        }

        ran.y = self.output();
        ran
    }

    /// Runs all rows through the wide path, reporting the last [`REPORTED`], and returns the parameters' time.
    fn run_wide(&self, (scratch, timeout_ns): (&WideScratch, u64)) -> f64 {
        self.clear();
        let report = self.context.device_pointer(self.report.view()).unwrap();
        let window = WideWindow {
            x: self.x.ptr(),
            y: self.y.ptr(),
            report,
            report_first: u32::try_from(ROWS - REPORTED).unwrap(),
            report_rows: u32::try_from(REPORTED).unwrap(),
            rows: u32::try_from(ROWS).unwrap(),
        };
        let params =
            WideKernels::params((&self.dense, scratch, &self.tier(timeout_ns), &window)).unwrap();
        let start = Instant::now();
        self.wide
            .forward((&self.stream, &self.kernels, &params))
            .unwrap();
        self.stream.sync().unwrap();
        start.elapsed().as_secs_f64()
    }

    /// Reads the block output.
    fn output(&self) -> Vec<u16> {
        let mut out = vec![0u16; ROWS * HIDDEN];
        self.y.read((0, out.as_mut_slice())).unwrap();
        out
    }

    /// Reads the reported experts, `[rows, 8]` from the first reported row.
    fn reported(&self, rows: usize) -> Vec<u16> {
        let mut out = vec![0u16; rows * 8];
        self.report.view().read((0, out.as_mut_slice())).unwrap();
        out
    }
}

/// Adds what a window left in its scratch to `ran`: its rows start at `first`.
fn collect((scratch, first, rows, ran): (&MoeScratch, usize, usize, &mut Ran)) {
    let trace = scratch.read_trace().unwrap();
    let offset = u32::try_from(first).unwrap();
    let mut seen = std::collections::BTreeSet::new();
    for (index, (row, rank, _)) in trace.runs.iter().enumerate().take(rows * 8) {
        if (*row as usize) < rows && seen.insert((*row, *rank)) {
            let hidden = trace.hidden[index * WIDTH..][..WIDTH].to_vec();
            ran.hidden.insert((row + offset, *rank), hidden);
        }
    }

    let weights = {
        let mut weights = vec![0f32; rows * 8];
        scratch.read_weights(&mut weights).unwrap();
        weights
    };
    for row in 0..rows {
        let outputs = scratch.read_outputs(row).unwrap();
        for rank in 0..8u32 {
            let key = (u32::try_from(row).unwrap(), rank);
            if seen.contains(&key) {
                let bits = outputs[rank as usize * HIDDEN..][..HIDDEN]
                    .iter()
                    .map(|value| value.to_bits())
                    .collect();
                ran.outputs.insert(
                    (key.0 + offset, rank),
                    (bits, weights[row * 8 + rank as usize]),
                );
            }
        }
    }
}

/// Reads a layer's dense weights from the pack and hands them to `load`.
fn with_weights<T>((pack, layer): (&Pack, usize), load: impl Fn(&MoeWeights<'_>) -> T) -> T {
    let tensor = |suffix: &str| {
        let name = format!("model.language_model.layers.{layer}.mlp.{suffix}.weight");
        let location = pack.tensor((SectionKind::Dense, &name)).unwrap();
        let mut bytes = vec![0u8; usize::try_from(location.range.length).unwrap()];
        pack.read((location.range.offset, &mut bytes)).unwrap();
        bytes
    };
    let (router, gate, up, down, switch) = (
        tensor("gate"),
        tensor("shared_expert.gate_proj"),
        tensor("shared_expert.up_proj"),
        tensor("shared_expert.down_proj"),
        tensor("shared_expert_gate"),
    );
    load(&MoeWeights {
        router: &router,
        shared_gate: &gate,
        shared_up: &up,
        shared_down: &down,
        shared_switch: &switch,
    })
}

/// Random block inputs of a realistic size, BF16 `[ROWS, 2048]`.
fn inputs(seed: u64) -> Vec<u16> {
    inputs_of((seed, ROWS))
}

/// Random block inputs of a realistic size, BF16 `[rows, 2048]`.
fn inputs_of((seed, rows): (u64, usize)) -> Vec<u16> {
    let mut rng = Rng::new(seed);
    (0..rows * HIDDEN)
        .map(|_| f32_to_bf16_bits(rng.normal() * 0.8))
        .collect()
}

/// The exact sums of a row-major matrix with a vector, with the sums of magnitudes.
fn exact((matrix, cols, input): (&[f32], usize, &[f32])) -> Vec<(f64, f64)> {
    matrix
        .chunks_exact(cols)
        .map(|row| {
            row.iter()
                .zip(input)
                .fold((0.0, 0.0), |(sum, mass), (w, x)| {
                    let product = f64::from(*w) * f64::from(*x);
                    (sum + product, mass + product.abs())
                })
        })
        .collect()
}

/// Rounds to BF16, to nearest with ties to even.
fn round_bf16(value: f64) -> f32 {
    #[expect(clippy::cast_possible_truncation, reason = "rounding is the point")]
    let narrow = value as f32;
    bf16_bits_to_f32(f32_to_bf16_bits(narrow))
}

/// The smallest and largest hidden value an FP32 kernel may give, as `parity_moe.rs` bounds them: each sum may be
/// off by `(steps + 24) * 2^-24` of its magnitude, times its global scale, before it is rounded, and silu by a few
/// FP32 steps.
fn hidden_range((gate, up): ((f64, f64, f32), (f64, f64, f32))) -> (f32, f32) {
    let sides = |(sum, mass, global): (f64, f64, f32)| {
        let bound = (128.0 + 24.0) * 2f64.powi(-24) * mass;
        let global = f64::from(global);
        [
            round_bf16((sum - bound) * global),
            round_bf16((sum + bound) * global),
        ]
    };
    let mut range = (f32::INFINITY, f32::NEG_INFINITY);
    for g in sides(gate) {
        let exact = f64::from(g) / (1.0 + (-f64::from(g)).exp());
        for activation in
            [1.0 - 2f64.powi(-21), 1.0 + 2f64.powi(-21)].map(|s| round_bf16(exact * s))
        {
            for u in sides(up) {
                let product = round_bf16(f64::from(activation) * f64::from(u));
                range = (range.0.min(product), range.1.max(product));
            }
        }
    }

    range
}

/// What the CPU check of a layer found.
#[derive(Default)]
struct CpuCheck {
    /// Hidden values checked.
    hidden: usize,
    /// Of those, outside their range.
    hidden_outside: usize,
    /// Outputs checked.
    outputs: usize,
    /// Of those, outside their bound.
    outputs_outside: usize,
    /// The largest error over its bound.
    worst: f64,
}

/// Checks the sampled rows' hidden values and weighted outputs of a run against the CPU.
fn check_cpu((rig, ran, experts, x): (&Rig, &Ran, &[u16], &[u16])) -> CpuCheck {
    let mut check = CpuCheck::default();
    let mut decoded = BTreeMap::new();
    for row in (0..ROWS).step_by(SAMPLE) {
        let input: Vec<f32> = x[row * HIDDEN..][..HIDDEN]
            .iter()
            .map(|bits| bf16_bits_to_f32(*bits))
            .collect();
        for rank in 0..8 {
            let expert = usize::from(experts[row * 8 + rank]);
            let [gate, up, down] = decoded.entry(expert).or_insert_with(|| {
                Projection::ALL.map(|projection| decode((&rig.payloads[expert], projection)))
            });
            let key = (u32::try_from(row).unwrap(), u32::try_from(rank).unwrap());
            let hidden = &ran.hidden[&key];
            let gates = exact((&gate.0, HIDDEN, &input));
            let ups = exact((&up.0, HIDDEN, &input));
            for (at, value) in hidden.iter().enumerate() {
                let (low, high) = hidden_range((
                    (gates[at].0, gates[at].1, gate.1),
                    (ups[at].0, ups[at].1, up.1),
                ));
                let value = bf16_bits_to_f32(*value);
                check.hidden += 1;
                check.hidden_outside += usize::from(!(low..=high).contains(&value));
            }

            let hidden: Vec<f32> = hidden.iter().map(|bits| bf16_bits_to_f32(*bits)).collect();
            let (outputs, weight) = &ran.outputs[&key];
            let factor = f64::from(down.1) * f64::from(*weight);
            for ((sum, mass), bits) in exact((&down.0, WIDTH, &hidden)).into_iter().zip(outputs) {
                let bound = (32.0 + 24.0) * 2f64.powi(-24) * mass * factor.abs();
                let error = (f64::from(f32::from_bits(*bits)) - sum * factor).abs();
                check.outputs += 1;
                check.outputs_outside += usize::from(error > bound);
                check.worst = check.worst.max(error / bound.max(f64::MIN_POSITIVE));
            }
        }
    }

    check
}

/// Runs a layer both ways on the FP4 tensor core and compares them bit for bit.
fn check_layer_fp4((pack, layer): (&Pack, usize)) {
    let rig = Rig::open((pack, layer));
    let x = inputs(0xf4 + layer as u64);
    rig.x.write((0, x.as_slice())).unwrap();
    let jobs = rig.run_jobs(true);
    let scratch = WideScratch::new(&rig.context, (ROWS, true)).unwrap();
    rig.run_wide((&scratch, 1_000_000));
    let mut wide = Ran {
        y: rig.output(),
        hidden: BTreeMap::new(),
        outputs: BTreeMap::new(),
    };
    collect((scratch.block(), 0, ROWS, &mut wide));
    let differing = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(a, b)| a != b).count();
    let hidden_differing: usize = jobs
        .hidden
        .iter()
        .map(|(key, values)| differing(values, &wide.hidden[key]))
        .sum();
    let outputs_differing = jobs
        .outputs
        .iter()
        .filter(|(key, (bits, weight))| wide.outputs[*key] != (bits.clone(), *weight))
        .count();
    let rounded = scratch.fp4().unwrap().read(ROWS * 8).unwrap();
    let finite = wide
        .y
        .iter()
        .all(|bits| bf16_bits_to_f32(*bits).is_finite());
    println!(
        "layer {layer}, FP4: {} of {} block outputs differ from 8-row jobs, {hidden_differing} hidden values, \
         {outputs_differing} of {} weighted outputs; {} of {} rounded input codes are not 0",
        differing(&jobs.y, &wide.y),
        jobs.y.len(),
        jobs.outputs.len(),
        rounded[0].iter().filter(|byte| **byte != 0).count(),
        rounded[0].len(),
    );
    assert!(finite, "layer {layer}: not finite");
    assert_eq!(
        differing(&jobs.y, &wide.y),
        0,
        "layer {layer}: block outputs"
    );
    assert_eq!(hidden_differing, 0, "layer {layer}: hidden values");
    assert_eq!(outputs_differing, 0, "layer {layer}: weighted outputs");
}

/// Whether the kernel variant of card 0 lacks the FP4 tensor core, in which case a W4A4 test has nothing to check
/// and says so: the host refuses those kernels there (`gravel_kernels::arch::Variant::fp4_mma`).
fn lacks_fp4_mma() -> bool {
    let capability = gravel_sys::cuda::Device::get(0)
        .unwrap()
        .compute_capability()
        .unwrap();
    let variant = gravel_kernels::arch::Variant::pick(capability).unwrap();
    if !variant.fp4_mma {
        println!("skipped: the kernel variant {variant} has no FP4 tensor core");
    }

    !variant.fp4_mma
}

/// Runs a layer both ways and compares them bit for bit and against the CPU.
fn check_layer((pack, layer): (&Pack, usize)) {
    let rig = Rig::open((pack, layer));
    let x = inputs(0x5eed + layer as u64);
    rig.x.write((0, x.as_slice())).unwrap();
    let jobs = rig.run_jobs(false);
    let experts = rig.reported(ROWS);
    let scratch = WideScratch::new(&rig.context, (ROWS, false)).unwrap();
    let seconds = rig.run_wide((&scratch, 1_000_000));
    let mut wide = Ran {
        y: rig.output(),
        hidden: BTreeMap::new(),
        outputs: BTreeMap::new(),
    };
    collect((scratch.block(), 0, ROWS, &mut wide));
    let fault = Mailbox::new((rig.host.view(), LAYOUT, RIG_LAYER)).fault(WINDOW);
    assert!(fault.is_none(), "layer {layer}: {fault:?}");
    assert_eq!(wide.hidden.len(), ROWS * 8, "layer {layer}: runs");
    let differing = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(a, b)| a != b).count();
    let hidden_differing: usize = jobs
        .hidden
        .iter()
        .map(|(key, values)| differing(values, &wide.hidden[key]))
        .sum();
    let outputs_differing = jobs
        .outputs
        .iter()
        .filter(|(key, (bits, weight))| wide.outputs[*key] != (bits.clone(), *weight))
        .count();
    let reported = rig.reported(REPORTED);
    let cpu = check_cpu((&rig, &wide, &experts, &x));
    let counts = experts.iter().fold(vec![0usize; 256], |mut counts, e| {
        counts[usize::from(*e)] += 1;
        counts
    });
    println!(
        "layer {layer}: {} of {} block outputs differ from 8-row jobs, {hidden_differing} hidden values, \
         {outputs_differing} of {} weighted outputs; CPU: {} of {} hidden values outside their range, {} of {} \
         outputs outside their bound, worst {:.3} of it; runs per expert {} to {}; wide block {:.2} ms with the \
         launch",
        differing(&jobs.y, &wide.y),
        jobs.y.len(),
        jobs.outputs.len(),
        cpu.hidden_outside,
        cpu.hidden,
        cpu.outputs_outside,
        cpu.outputs,
        cpu.worst,
        counts.iter().min().unwrap(),
        counts.iter().max().unwrap(),
        seconds * 1e3,
    );
    assert_eq!(
        differing(&jobs.y, &wide.y),
        0,
        "layer {layer}: block outputs"
    );
    assert_eq!(hidden_differing, 0, "layer {layer}: hidden values");
    assert_eq!(outputs_differing, 0, "layer {layer}: weighted outputs");
    assert_eq!(
        reported,
        experts[(ROWS - REPORTED) * 8..],
        "layer {layer}: report"
    );
    assert_eq!(
        (cpu.hidden_outside, cpu.outputs_outside),
        (0, 0),
        "layer {layer}: CPU"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn compiled_kernels_take_the_rust_parameter_sizes() {
    let context = Context::new(&Device::get(ordinal()).unwrap()).unwrap();
    for (function, size) in WideKernels::load(&context).unwrap().param_sizes() {
        assert_eq!(function.param_bytes(), size, "{}", function.name());
    }
}

#[test]
#[ignore = "needs a GPU and the pack; run in release mode"]
fn a_pass_gives_the_bits_of_8_row_jobs_and_stays_in_the_cpu_bounds() {
    let pack = open_pack();
    for layer in [0, 3, 39] {
        check_layer((&pack, layer));
    }
}

#[test]
#[ignore = "needs a GPU and the pack; run in release mode"]
fn fp4_passes_give_the_bits_of_8_row_jobs() {
    if lacks_fp4_mma() {
        return;
    }

    let pack = open_pack();
    for layer in [0, 3, 39] {
        check_layer_fp4((&pack, layer));
    }
}

#[test]
#[ignore = "needs a GPU and the pack; run in release mode"]
fn a_missing_expert_faults_and_leaves_the_other_rows_alone() {
    let pack = open_pack();
    let layer = 1;
    let rig = Rig::open((&pack, layer));
    rig.x.write((0, inputs(0xfa11).as_slice())).unwrap();
    let scratch = WideScratch::new(&rig.context, (ROWS, false)).unwrap();
    rig.run_wide((&scratch, 1_000_000));
    let full = rig.output();
    let mut experts = vec![0u16; ROWS * 8];
    let trace = scratch.block().read_trace().unwrap();
    assert_eq!(trace.runs.len(), ROWS * 8);
    rig.run_jobs(false);
    rig.report.view().read((0, experts.as_mut_slice())).unwrap();
    let missing = usize::from(experts[5 * 8 + 3]);
    rig.reside(&[missing]);
    rig.run_wide((&scratch, 1_000_000));
    let fault = Mailbox::new((rig.host.view(), LAYOUT, RIG_LAYER)).fault(WINDOW);
    let partial = rig.output();
    let rows_with = (0..ROWS)
        .filter(|row| experts[row * 8..][..8].contains(&u16::try_from(missing).unwrap()))
        .collect::<Vec<_>>();
    let other_rows_differing = (0..ROWS)
        .filter(|row| !rows_with.contains(row))
        .filter(|row| full[row * HIDDEN..][..HIDDEN] != partial[row * HIDDEN..][..HIDDEN])
        .count();
    println!(
        "expert {missing} missing: {} rows chose it, fault {fault:?}, {other_rows_differing} other rows differ",
        rows_with.len()
    );
    assert!(fault.is_some());
    assert_ne!(rows_with.len(), 0);
    assert_eq!(other_rows_differing, 0);
}

/// The median of some times.
fn median(mut times: Vec<f32>) -> f32 {
    times.sort_by(f32::total_cmp);
    times[times.len() / 2]
}

#[test]
#[ignore = "needs a GPU and the pack; run in release mode; prints times, checks nothing"]
fn stage_times() {
    let pack = open_pack();
    let layer = 20;
    let rig = Rig::open((&pack, layer));
    rig.x
        .write((0, inputs_of((0x7173, TIMED_ROWS)).as_slice()))
        .unwrap();
    let events: Vec<_> = (0..=WideStage::ALL.len())
        .map(|_| rig.context.event().unwrap())
        .collect();
    let scratch = WideScratch::new(&rig.context, (TIMED_ROWS, false)).unwrap();
    let window = WideWindow {
        x: rig.x.ptr(),
        y: rig.y.ptr(),
        report: DevicePtr::NULL,
        report_first: 0,
        report_rows: 0,
        rows: u32::try_from(TIMED_ROWS).unwrap(),
    };
    let params =
        WideKernels::params((&rig.dense, &scratch, &rig.tier(1_000_000), &window)).unwrap();
    let mut wide = vec![Vec::new(); WideStage::ALL.len()];
    for run in 0..=TIMED_RUNS {
        events[0].record(&rig.stream).unwrap();
        for (index, stage) in WideStage::ALL.into_iter().enumerate() {
            rig.wide
                .stage((&rig.stream, &rig.kernels, &params, stage))
                .unwrap();
            events[index + 1].record(&rig.stream).unwrap();
        }

        rig.stream.sync().unwrap();
        for (index, times) in wide.iter_mut().enumerate().filter(|_| run > 0) {
            times.push(events[index + 1].elapsed_ms_since(&events[index]).unwrap());
        }
    }

    let scratch = MoeScratch::new(&rig.context, CHUNK).unwrap();
    let mut jobs = vec![Vec::new(); Stage::ALL.len()];
    for run in 0..=TIMED_RUNS {
        let mut sums = vec![0f32; Stage::ALL.len()];
        for first in (0..TIMED_ROWS).step_by(CHUNK) {
            let window = MoeWindow {
                x: rig.x.ptr().offset(first * HIDDEN * 2),
                y: rig.y.ptr().offset(first * HIDDEN * 2),
                report: DevicePtr::NULL,
                partial: DevicePtr::NULL,
                rows: u32::try_from(CHUNK).unwrap(),
            };
            let params =
                MoeKernels::params((&rig.dense, &scratch, &rig.tier(1_000_000), &window)).unwrap();
            events[0].record(&rig.stream).unwrap();
            for (index, stage) in Stage::ALL.into_iter().enumerate() {
                rig.kernels.stage((&rig.stream, &params, stage)).unwrap();
                events[index + 1].record(&rig.stream).unwrap();
            }

            rig.stream.sync().unwrap();
            for (index, sum) in sums.iter_mut().enumerate() {
                *sum += events[index + 1].elapsed_ms_since(&events[index]).unwrap();
            }
        }

        for (times, sum) in jobs.iter_mut().zip(sums).filter(|_| run > 0) {
            times.push(sum);
        }
    }

    let card = Device::get(ordinal()).unwrap().name().unwrap();
    let wide: Vec<f32> = wide.into_iter().map(median).collect();
    let jobs: Vec<f32> = jobs.into_iter().map(median).collect();
    println!(
        "{card}, layer {layer}, {TIMED_ROWS} random rows, medians of {TIMED_RUNS} runs in ms. Wide: {}, total {:.3}. \
         8-row jobs in windows of {CHUNK}: {}, total {:.3}",
        WideStage::ALL
            .iter()
            .zip(&wide)
            .map(|(stage, ms)| format!("{stage:?} {ms:.3}"))
            .collect::<Vec<_>>()
            .join(", "),
        wide.iter().sum::<f32>(),
        Stage::ALL
            .iter()
            .zip(&jobs)
            .map(|(stage, ms)| format!("{stage:?} {ms:.3}"))
            .collect::<Vec<_>>()
            .join(", "),
        jobs.iter().sum::<f32>(),
    );
}
