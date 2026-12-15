//! Parity of the expert block on real weights and real activations, on both cards.
//!
//! # What is compared
//!
//! - **Router:** experts and weights against `gravel_model::reference::Moe::route`, bit for bit.
//! - **Hidden values:** against the reference's operations, which round gate, silu, up and their product
//!   to BF16. Each must lie in the range that the FP32 error of its sums allows, which is one value almost
//!   everywhere and two next to a midpoint. The test prints how many differ from the scalar ones.
//! - **Block output:** against the exact sum over the kernel's own hidden values, so that stages do not
//!   compound. The output may miss it by the half step of its one rounding plus the FP32 error of the
//!   sums, `(steps + 24) * 2^-24 * sum of magnitudes`. Counting BF16 steps alone would not do: an output
//!   near zero is many steps from an equally good one.
//! - **End to end:** the distance to a scalar model of the decode contract, and of that model to the
//!   reference's block, which rounds after every product and addition. Both are printed.
//!
//! # The FP4 path
//!
//! `MoeKernels::forward_fp4` rounds each routed expert's inputs to NVFP4 (W4A4) by the inferred rule of
//! `gravel_model::nvfp4::quantize_activations`. Its check follows the same steps:
//!
//! - **Rounded inputs:** byte for byte against the rule, for every run.
//! - **Hidden values:** against the reference's operations on the rounded inputs, in the same FP32 range.
//! - **Rounded hidden values:** byte for byte against the rule applied to the kernel's own hidden values.
//! - **Block output:** against the exact sum over the kernel's own rounded hidden values, with the bound above.
//! - **End to end:** the distance to the reference's block with `ExpertActivations::W4a4`, and to the 16-bit
//!   contract, both printed.
//!
//! # Inputs
//!
//! Tokens of the traced prose run through the reference model. Each layer's stream input then goes
//! through that layer's own `mlp_hyper_connection`. The layer's attention is skipped, so these are real
//! activations of the right scale and structure, but not exactly what the block sees in the model. They
//! are cached under the target directory, because making them takes minutes and about 10 GB of RAM.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(clippy::print_stdout, reason = "tests report their measured errors")]

use gravel_kernels::dense::{DenseKernels, Uploader, WeightFormat};
use gravel_kernels::expert::{WeightShape, tile_weights};
use gravel_kernels::moe::mailbox::{Fault, Mailbox, MailboxLayout, MissEntry};
use gravel_kernels::moe::{
    MoeFp4Scratch, MoeKernels, MoeLayer, MoeScratch, MoeTier, MoeTrace, MoeUpload, MoeWeights,
    MoeWindow, NOT_RESIDENT, SLOT_SCALARS, SLOT_STRIDE, Stage,
};
use gravel_kernels::params::moe::{MoeParams, MoeTileParams};
use gravel_model::nvfp4::quantize_activations;
use gravel_model::pack::{Pack, Projection, SectionKind};
use gravel_model::reference::{
    ExpertActivations, ExpertWeights, GatedResidual, Matrix, Moe, Nvfp4Weights, Precision,
    ReferenceModel, Shape, Weights,
};
use gravel_sys::cuda::{Context, Device, DeviceBuffer, DevicePtr, MappedHost, Stream};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Hidden size.
const HIDDEN: usize = 2048;
/// Expert width.
const WIDTH: usize = 512;
/// Rows of real activations per layer.
const ROWS: usize = 17;
/// The layers every check covers.
const LAYERS: [usize; 4] = [0, 1, 3, 39];
/// A generous wait for a host that does answer.
const PATIENT_NS: u64 = 5_000_000_000;

/// The checkpoint directory.
fn checkpoint() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-NVFP4")
}

/// The pack.
fn open_pack() -> Pack {
    Pack::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/qwen4-35b-a3b.gravel"))
        .unwrap()
}

/// BF16 bits of a value that is already BF16.
fn bits(value: f32) -> u16 {
    u16::try_from(value.to_bits() >> 16).unwrap()
}

/// The value of BF16 bits.
fn value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Makes every layer's block inputs, BF16 `[40, ROWS, 2048]`, or reads them from the cache.
fn real_inputs() -> Vec<u16> {
    let cache = Path::new(env!("CARGO_TARGET_TMPDIR")).join("moe_inputs.bin");
    if let Ok(bytes) = fs::read(&cache) {
        return bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect();
    }

    let dir = checkpoint();
    let trace =
        fs::read_to_string(dir.join("../reference-logits/routing-trace/routing.jsonl")).unwrap();
    let tokens: Vec<u32> = trace
        .lines()
        .take(ROWS)
        .map(|line| {
            let row: serde_json::Value = serde_json::from_str(line).unwrap();
            u32::try_from(row["token"].as_u64().unwrap()).unwrap()
        })
        .collect();
    let shape = Shape::from_dir(&dir).unwrap();
    let weights = Nvfp4Weights::open((&dir, &shape)).unwrap();
    let mixers: Vec<GatedResidual> = (0..40)
        .map(|layer| {
            let name = format!("model.language_model.layers.{layer}.mlp_hyper_connection");
            GatedResidual::load((&weights, &name, &shape, true)).unwrap()
        })
        .collect();
    let model =
        ReferenceModel::load((Box::new(Nvfp4Weights::open((&dir, &shape)).unwrap()), shape))
            .unwrap();
    let mut state = model.new_state();
    state.enable_trace();
    let mut inputs = vec![0u16; 40 * ROWS * HIDDEN];
    for (row, token) in tokens.iter().enumerate() {
        model.step((&mut state, *token)).unwrap();
        let mut embedded = vec![0.0; HIDDEN];
        weights
            .row((
                "model.language_model.embed_tokens.weight",
                *token as usize,
                &mut embedded,
            ))
            .unwrap();
        let outputs = &state.trace().unwrap().layer_outputs;
        for (layer, mixer) in mixers.iter().enumerate() {
            let streams = if layer == 0 {
                embedded.repeat(4)
            } else {
                outputs[layer - 1].clone()
            };
            let mixed = mixer.forward(&streams).mixed;
            let start = (layer * ROWS + row) * HIDDEN;
            inputs[start..start + HIDDEN]
                .copy_from_slice(&mixed.iter().map(|v| bits(*v)).collect::<Vec<_>>());
        }
    }

    let bytes: Vec<u8> = inputs.iter().flat_map(|half| half.to_le_bytes()).collect();
    fs::write(cache, bytes).unwrap();
    inputs
}

/// A matrix with each row rounded to int8 by the contract's rule: codes of `max_abs / 127`, to nearest
/// with ties to even. Written here again so that the kernels' rounding is checked, not trusted.
fn int8_rows(mut matrix: Matrix) -> Matrix {
    for row in matrix.data.chunks_exact_mut(matrix.cols) {
        let scale = row.iter().fold(0f32, |most, v| most.max(v.abs())) / 127.0;
        for v in row.iter_mut().filter(|_| scale > 0.0) {
            *v = (*v / scale).round_ties_even().clamp(-127.0, 127.0) * scale;
        }
    }

    matrix
}

/// One layer of the scalar model.
struct Scalar {
    /// The layer.
    layer: usize,
    /// The reference's block.
    moe: Moe,
    /// The shared expert.
    shared: ExpertWeights,
    /// Its switch, `[1, 2048]`.
    switch: Matrix,
    /// Experts already decoded.
    experts: BTreeMap<usize, ExpertWeights>,
}

/// The exact inner products of a matrix with a vector.
fn exact_linear(matrix: &Matrix, input: &[f32]) -> Vec<f64> {
    matrix
        .rows_iter()
        .map(|row| {
            row.iter()
                .zip(input)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum()
        })
        .collect()
}

/// The hidden value as the reference rounds it.
fn hidden_of(weights: &ExpertWeights, input: &[f32]) -> Vec<f32> {
    let round = Precision::Bf16;
    let gate = round.linear((&weights.gate, input));
    let gate = round.map((&gate, |x: f32| x / (1.0 + (-x).exp())));
    let up = round.linear((&weights.up, input));
    round.multiply((&gate, &up))
}

/// An expert's exact output on the hidden value the reference rounds.
fn exact_expert(weights: &ExpertWeights, input: &[f32]) -> Vec<f64> {
    exact_linear(&weights.down, &hidden_of(weights, input))
}

/// The smallest and largest hidden value an FP32 kernel may give for a row of gate and one of up: each
/// sum may be off by its FP32 bound before it is rounded, and silu by a few FP32 steps.
fn hidden_range((gate, up, input): (&[f32], &[f32], &[f32])) -> (f32, f32) {
    let round = |v: f64| Precision::Bf16.round_exact(v);
    let sides = |line: &[f32]| {
        let products = line
            .iter()
            .zip(input)
            .map(|(w, x)| f64::from(*w) * f64::from(*x));
        let (sum, mass) = products.fold((0.0, 0.0), |(sum, mass), p| (sum + p, mass + p.abs()));
        let bound = (128.0 + 24.0) * 2f64.powi(-24) * mass;
        [round(sum - bound), round(sum + bound)]
    };
    let mut range = (f32::INFINITY, f32::NEG_INFINITY);
    for g in sides(gate) {
        let exact = f64::from(g) / (1.0 + (-f64::from(g)).exp());
        for activation in
            [1.0 - 2f64.powi(-21), 1.0 + 2f64.powi(-21)].map(|slack| round(exact * slack))
        {
            for u in sides(up) {
                let product = round(f64::from(activation) * f64::from(u));
                range = (range.0.min(product), range.1.max(product));
            }
        }
    }

    range
}

/// The exact contribution of one evaluation, from the kernel's own hidden values, and its magnitude.
type Contribution = (Vec<f64>, Vec<f64>);

/// What the stage checks of a layer found.
#[derive(Default)]
struct Stages {
    /// Hidden values against the scalar ones.
    hidden: Distance,
    /// Hidden values outside the range of [`hidden_range`].
    hidden_outside: usize,
    /// Largest output error over its bound.
    worst: f64,
    /// Outputs outside their bound.
    outside: usize,
    /// Outputs checked.
    outputs: usize,
}

impl Stages {
    /// Checks one evaluation's hidden values and returns its contribution.
    fn evaluate(
        &mut self,
        (experts, halves, input, factor): (&ExpertWeights, &[u16], &[f32], f64),
    ) -> Contribution {
        let scalar: Vec<u16> = hidden_of(experts, input).iter().map(|v| bits(*v)).collect();
        self.hidden.add((halves, &scalar));
        let hidden: Vec<f32> = halves.iter().map(|half| value(*half)).collect();
        // A value equal to the scalar one is in range by construction, so only the others are checked.
        let lines = experts.gate.rows_iter().zip(experts.up.rows_iter());
        for (index, (gate, up)) in lines.enumerate() {
            if halves[index] != scalar[index] {
                let (low, high) = hidden_range((gate, up, input));
                self.hidden_outside += usize::from(!(low..=high).contains(&hidden[index]));
            }
        }

        experts
            .down
            .rows_iter()
            .map(|line| {
                line.iter()
                    .zip(&hidden)
                    .fold((0.0, 0.0), |(sum, mass), (w, h)| {
                        let product = f64::from(*w) * f64::from(*h) * factor;
                        (sum + product, mass + product.abs())
                    })
            })
            .unzip()
    }

    /// Checks every hidden value of a window in which every expert was resident. Returns the
    /// contribution of each `(row, expert)`, with the shared expert as expert 256.
    fn contributions(
        &mut self,
        (scalar, weights, trace, inputs): (&mut Scalar, &Nvfp4Weights, &MoeTrace, &[u16]),
    ) -> BTreeMap<(usize, usize), Contribution> {
        let mut all = BTreeMap::new();
        for (row, input) in inputs.as_chunks::<HIDDEN>().0.iter().enumerate() {
            let input: Vec<f32> = input.iter().map(|half| value(*half)).collect();
            let selected = scalar.moe.route(&input).selected;
            let runs = trace
                .runs
                .iter()
                .take(inputs.len() / HIDDEN * 8)
                .enumerate();
            for (index, (_, rank, weight)) in runs.filter(|(_, run)| run.0 as usize == row) {
                let (expert, expected) = selected[*rank as usize];
                assert_eq!(weight.to_bits(), expected.to_bits());
                let halves = &trace.hidden[index * WIDTH..(index + 1) * WIDTH];
                let decoded = scalar.decoded((weights, expert));
                let one = self.evaluate((decoded, halves, &input, f64::from(*weight)));
                all.insert((row, expert), one);
            }

            let halves = &trace.shared_hidden[row * WIDTH..(row + 1) * WIDTH];
            let switch = f64::from(scalar.switch_of(&input));
            let one = self.evaluate((&scalar.shared, halves, &input, switch));
            all.insert((row, 256), one);
        }

        all
    }

    /// Checks a window's output against the exact sum of its contributions.
    fn check(&mut self, (all, output): (&BTreeMap<(usize, usize), Contribution>, &[u16])) {
        for (row, values) in output.as_chunks::<HIDDEN>().0.iter().enumerate() {
            let parts: Vec<&Contribution> = all
                .range((row, 0)..=(row, 256))
                .map(|(_, one)| one)
                .collect();
            assert_eq!(parts.len(), 9);
            for (index, half) in values.iter().enumerate() {
                let exact: f64 = parts.iter().map(|(sum, _)| sum[index]).sum();
                let mass: f64 = parts.iter().map(|(_, mass)| mass[index]).sum();
                let step = f64::from(value((half & 0x7fff) + 1) - value(half & 0x7fff));
                let bound = 0.5 * step + (32.0 + 24.0) * 2f64.powi(-24) * mass;
                let error = (f64::from(value(*half)) - exact).abs();
                self.worst = self.worst.max(error / bound);
                self.outside += usize::from(error.is_nan() || error > bound);
                self.outputs += 1;
            }
        }
    }
}

impl Scalar {
    /// Loads a layer.
    fn load((weights, shape, layer, format): (&Nvfp4Weights, &Shape, usize, WeightFormat)) -> Self {
        let name = format!("model.language_model.layers.{layer}.mlp");
        let matrix = |suffix: &str, rows: usize, cols: usize| Matrix {
            rows,
            cols,
            data: weights
                .tensor(&format!("{name}.{suffix}.weight"))
                .unwrap()
                .data,
        };
        let shared = |suffix: &str, rows: usize, cols: usize| match format {
            WeightFormat::Bf16 => matrix(suffix, rows, cols),
            WeightFormat::Int8Rows => int8_rows(matrix(suffix, rows, cols)),
        };
        Self {
            layer,
            moe: Moe::load((weights, &name, layer, shape)).unwrap(),
            shared: ExpertWeights {
                gate: shared("shared_expert.gate_proj", WIDTH, HIDDEN),
                up: shared("shared_expert.up_proj", WIDTH, HIDDEN),
                down: shared("shared_expert.down_proj", HIDDEN, WIDTH),
            },
            switch: matrix("shared_expert_gate", 1, HIDDEN),
            experts: BTreeMap::new(),
        }
    }

    /// An expert's decoded weights.
    fn decoded(&mut self, (weights, expert): (&Nvfp4Weights, usize)) -> &ExpertWeights {
        let layer = self.layer;
        self.experts
            .entry(expert)
            .or_insert_with(|| weights.expert((layer, expert)).unwrap())
    }

    /// The shared expert's switch for a row.
    fn switch_of(&self, input: &[f32]) -> f32 {
        let logit = Precision::Bf16.linear((&self.switch, input))[0];
        Precision::Bf16.round(1.0 / (1.0 + (-logit).exp()))
    }

    /// The exact weighted output of some of a row's experts.
    fn partial(
        &mut self,
        (weights, chosen, input): (&Nvfp4Weights, &[(usize, f32)], &[f32]),
    ) -> Vec<f64> {
        let mut total = vec![0.0; HIDDEN];
        for (expert, weight) in chosen {
            for (sum, out) in total
                .iter_mut()
                .zip(exact_expert(self.decoded((weights, *expert)), input))
            {
                *sum += f64::from(*weight) * out;
            }
        }

        total
    }

    /// The contract's block output for a row, as BF16 bits.
    fn forward(&mut self, (weights, input): (&Nvfp4Weights, &[f32])) -> Vec<u16> {
        let round = Precision::Bf16;
        let routing = self.moe.route(input);
        let partial = self.partial((weights, &routing.selected, input));
        let switch = self.switch_of(input);
        partial
            .iter()
            .zip(exact_expert(&self.shared, input))
            .map(|(sum, shared)| bits(round.round_exact(sum + f64::from(switch) * shared)))
            .collect()
    }
}

/// A card with one layer's block loaded.
struct Rig {
    /// The card's name.
    name: String,
    /// The context.
    context: Context,
    /// A stream.
    stream: Stream,
    /// The kernels.
    kernels: MoeKernels,
    /// 256 slots.
    slots: DeviceBuffer,
    /// The residency table for 40 layers.
    residency: DeviceBuffer,
    /// The window number.
    window: DeviceBuffer,
    /// The mailboxes.
    host: MappedHost,
    /// Scratch.
    scratch: MoeScratch,
    /// Block input.
    x: DeviceBuffer,
    /// Block output.
    y: DeviceBuffer,
    /// This card's partial sum.
    partial: DeviceBuffer,
    /// The route report.
    report: MappedHost,
}

/// The mailbox layout of the tests.
const LAYOUT: MailboxLayout = MailboxLayout::new(ROWS);

/// The slot of an expert: scrambled, so that mixing up slots and experts cannot pass.
fn slot_of(expert: usize) -> usize {
    (expert * 37 + 11) % 256
}

impl Rig {
    /// Opens a card.
    fn open(ordinal: u32) -> Self {
        let device = Device::get(ordinal).unwrap();
        let context = Context::new(&device).unwrap();
        let host = context.alloc_mapped_host(40 * LAYOUT.stride()).unwrap();
        host.view()
            .write((0, vec![0u8; host.view().len()].as_slice()))
            .unwrap();
        let report = context.alloc_mapped_host(ROWS * 16).unwrap();
        Self {
            name: device.name().unwrap(),
            stream: context.stream().unwrap(),
            kernels: MoeKernels::load(&context).unwrap(),
            slots: context.alloc(256 * SLOT_STRIDE).unwrap(),
            residency: context.alloc(40 * 1024).unwrap(),
            window: context.alloc(4).unwrap(),
            scratch: MoeScratch::new(&context, ROWS).unwrap(),
            x: context.alloc(ROWS * HIDDEN * 2).unwrap(),
            y: context.alloc(ROWS * HIDDEN * 2).unwrap(),
            partial: context.alloc(ROWS * HIDDEN * 4).unwrap(),
            host,
            report,
            context,
        }
    }

    /// Puts all of a layer's experts in slots and loads its dense weights.
    fn load_layer(&self, (pack, layer): (&Pack, usize)) -> MoeLayer {
        let staging = self.context.alloc(SLOT_STRIDE).unwrap();
        for expert in 0..256 {
            staging
                .write((0, read_expert((pack, layer, expert)).as_slice()))
                .unwrap();
            let params = MoeTileParams {
                payload: staging.ptr().0,
                slot: self.slots.ptr().offset(slot_of(expert) * SLOT_STRIDE).0,
            };
            self.kernels.tile_expert((&self.stream, &params)).unwrap();
            self.stream.sync().unwrap();
        }

        self.load_dense((pack, layer))
    }

    /// Loads a layer's dense weights, with the shared expert in BF16.
    fn load_dense(&self, (pack, layer): (&Pack, usize)) -> MoeLayer {
        with_weights((pack, layer), |weights| {
            MoeLayer::upload((&self.context, u32::try_from(layer).unwrap(), weights)).unwrap()
        })
    }

    /// Loads a layer's dense weights through the dense uploader, in either format.
    fn load_dense_as(&self, (pack, layer, format): (&Pack, usize, WeightFormat)) -> MoeLayer {
        let dense = DenseKernels::load(&self.context).unwrap();
        let upload = MoeUpload {
            context: &self.context,
            stream: &self.stream,
            uploader: &Uploader::new((&self.context, &dense, 4 << 20)).unwrap(),
            format,
        };
        with_weights((pack, layer), |weights| {
            MoeLayer::upload_as(&upload, (u32::try_from(layer).unwrap(), weights)).unwrap()
        })
    }

    /// Writes a layer's residency row, with `missing` experts absent.
    fn reside(&self, (layer, missing): (usize, &[usize])) {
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
            .write((layer * 1024, row.as_slice()))
            .unwrap();
    }

    /// Builds the parameters of a window and uploads its rows and number.
    fn window(
        &self,
        (layer, rows, number, timeout_ns): (&MoeLayer, &[u16], u32, u64),
    ) -> MoeParams {
        self.x.write((0, rows)).unwrap();
        self.window.write((0, &[number])).unwrap();
        let tier = MoeTier {
            slots: &self.slots,
            residency: &self.residency,
            window: &self.window,
            mailboxes: self.context.device_pointer(self.host.view()).unwrap(),
            layout: LAYOUT,
            timeout_ns,
        };
        let window = MoeWindow {
            x: self.x.ptr(),
            y: self.y.ptr(),
            report: self.context.device_pointer(self.report.view()).unwrap(),
            partial: self.partial.ptr(),
            rows: u32::try_from(rows.len() / HIDDEN).unwrap(),
        };
        MoeKernels::params((layer, &self.scratch, &tier, &window)).unwrap()
    }

    /// Runs a window and returns the output.
    fn run(&self, params: &MoeParams) -> Vec<u16> {
        self.y
            .write((0, vec![0x7fc0u16; ROWS * HIDDEN].as_slice()))
            .unwrap();
        self.kernels.forward((&self.stream, params)).unwrap();
        self.stream.sync().unwrap();
        self.output(params.rows as usize)
    }

    /// Reads the output of the last window.
    fn output(&self, rows: usize) -> Vec<u16> {
        let mut out = vec![0u16; rows * HIDDEN];
        self.y.read((0, out.as_mut_slice())).unwrap();
        out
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
    let weights = MoeWeights {
        router: &router,
        shared_gate: &gate,
        shared_up: &up,
        shared_down: &down,
        shared_switch: &switch,
    };
    load(&weights)
}

/// Reads an expert's payload and scalars from the pack.
fn read_expert((pack, layer, expert): (&Pack, usize, usize)) -> Vec<u8> {
    let location = pack.expert((layer, expert)).unwrap();
    let mut bytes = vec![0u8; SLOT_SCALARS + 24];
    pack.read((location.payload().offset, &mut bytes)).unwrap();
    bytes
}

/// How far two BF16 vectors are apart.
#[derive(Default)]
struct Distance {
    /// Values compared.
    values: usize,
    /// Values that differ by one step.
    one: usize,
    /// Values that differ by more.
    more: usize,
    /// The largest difference in steps.
    worst: i32,
    /// Sum of squared differences.
    error: f64,
    /// Sum of squared expected values.
    power: f64,
}

impl Distance {
    /// Compares two vectors.
    fn add(&mut self, (actual, expected): (&[u16], &[u16])) {
        let ordered = |half: u16| match half & 0x8000 {
            0 => i32::from(half),
            _ => -i32::from(half & 0x7fff),
        };
        for (a, b) in actual.iter().zip(expected) {
            let steps = (ordered(*a) - ordered(*b)).abs();
            self.values += 1;
            self.one += usize::from(steps == 1);
            self.more += usize::from(steps > 1);
            self.worst = self.worst.max(steps);
            self.error += (f64::from(value(*a)) - f64::from(value(*b))).powi(2);
            self.power += f64::from(value(*b)).powi(2);
        }
    }

    /// Describes the result.
    fn describe(&self) -> String {
        format!(
            "{} values, {} off by one BF16 step, {} by more, worst {}, relative error {:.1e}",
            self.values,
            self.one,
            self.more,
            self.worst,
            (self.error / self.power).sqrt()
        )
    }
}

/// The scalar side of every layer under test, with each row's expected output.
struct Expected {
    /// The layer's inputs, `[ROWS, 2048]`.
    inputs: Vec<u16>,
    /// The contract's outputs.
    contract: Vec<u16>,
    /// The reference block's outputs.
    reference: Vec<u16>,
    /// The scalar layer.
    scalar: Scalar,
}

/// Computes the scalar side of a layer.
fn expect(
    (weights, shape, layer, inputs, format): (&Nvfp4Weights, &Shape, usize, &[u16], WeightFormat),
) -> Expected {
    let inputs = inputs[layer * ROWS * HIDDEN..(layer + 1) * ROWS * HIDDEN].to_vec();
    let mut scalar = Scalar::load((weights, shape, layer, format));
    let (mut contract, mut reference) = (Vec::new(), Vec::new());
    for row in inputs.as_chunks::<HIDDEN>().0 {
        let row: Vec<f32> = row.iter().map(|half| value(*half)).collect();
        contract.extend(scalar.forward((weights, &row)));
        let routing = scalar.moe.route(&row);
        let output = scalar.moe.forward((weights, &routing, &row)).unwrap();
        reference.extend(output.iter().map(|v| bits(*v)));
    }

    Expected {
        inputs,
        contract,
        reference,
        scalar,
    }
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

/// Fills the cache of real inputs without a GPU, so that it can run on its own. They are finite, and no
/// row is empty.
#[test]
#[ignore = "needs the checkpoint and about 10 GB of RAM; run in release mode"]
fn real_inputs_are_finite_and_not_empty() {
    let inputs = real_inputs();
    assert_eq!(inputs.len(), 40 * ROWS * HIDDEN);
    for row in inputs.as_chunks::<HIDDEN>().0 {
        assert!(row.iter().all(|half| value(*half).is_finite()));
        assert!(row.iter().any(|half| value(*half).abs() > 1e-3));
    }
}

/// The GPU's rearranged slot is the CPU's `tile_weights`, scalars included.
#[test]
#[ignore = "needs both GPUs and the pack"]
fn the_gpu_rearranges_an_expert_as_tile_weights_does() {
    let pack = open_pack();
    for ordinal in 0..2 {
        let rig = Rig::open(ordinal);
        for (layer, expert) in [(0, 0), (3, 77), (39, 255)] {
            let payload = read_expert((&pack, layer, expert));
            let staging = rig.context.alloc(SLOT_STRIDE).unwrap();
            staging.write((0, payload.as_slice())).unwrap();
            let params = MoeTileParams {
                payload: staging.ptr().0,
                slot: rig.slots.ptr().0,
            };
            rig.kernels.tile_expert((&rig.stream, &params)).unwrap();
            rig.stream.sync().unwrap();
            let mut slot = vec![0u8; SLOT_SCALARS + 24];
            rig.slots.read((0, slot.as_mut_slice())).unwrap();
            let mut expected = Vec::new();
            for (projection, shape) in [
                (Projection::Gate, WeightShape::GATE_UP),
                (Projection::Up, WeightShape::GATE_UP),
                (Projection::Down, WeightShape::DOWN),
            ] {
                let codes = &payload[projection.codes_offset()..][..shape.rows * shape.row_bytes];
                let scales =
                    &payload[projection.scales_offset()..][..shape.rows * shape.scale_bytes];
                expected.extend(tile_weights((codes, scales, shape)));
            }

            expected.extend(&payload[SLOT_SCALARS..]);
            assert!(
                slot == expected,
                "{} layer {layer} expert {expert}",
                rig.name
            );
        }
    }
}

/// The compiled kernels take the Rust struct.
#[test]
#[ignore = "needs both GPUs"]
fn compiled_kernels_take_the_rust_parameter_sizes() {
    for ordinal in 0..2 {
        let context = Context::new(&Device::get(ordinal).unwrap()).unwrap();
        for (function, size) in MoeKernels::load(&context).unwrap().param_sizes() {
            assert_eq!(function.param_bytes(), size, "{}", function.name());
        }
    }
}

/// Checks every window size from 1 to 8 and one larger one, with every expert resident.
fn check_block(format: WeightFormat) {
    let inputs = real_inputs();
    let pack = open_pack();
    let shape = Shape::from_dir(&checkpoint()).unwrap();
    let weights = Nvfp4Weights::open((&checkpoint(), &shape)).unwrap();
    let rigs: Vec<Rig> = (0..2).map(Rig::open).collect();
    let mut failures = 0;
    for layer in LAYERS {
        let mut expected = expect((&weights, &shape, layer, &inputs, format));
        let mut apart = Distance::default();
        apart.add((&expected.contract, &expected.reference));
        println!(
            "layer {layer} {format:?}: contract against the reference block: {}",
            apart.describe()
        );
        let mut outputs = Vec::new();
        for rig in &rigs {
            rig.load_layer((&pack, layer));
            let block = rig.load_dense_as((&pack, layer, format));
            assert_eq!(block.format(), format);
            rig.reside((layer, &[]));
            let mut distance = Distance::default();
            let mut stages = Stages::default();
            let mut whole = Vec::new();
            for (number, rows) in (1..=8).chain([ROWS]).enumerate() {
                // Windows start at different rows, so that rows move between tile columns.
                let first = if rows == ROWS { 0 } else { number };
                let range = first * HIDDEN..(first + rows) * HIDDEN;
                let params = rig.window((
                    &block,
                    &expected.inputs[range.clone()],
                    u32::try_from(number + 1).unwrap(),
                    PATIENT_NS,
                ));
                let output = rig.run(&params);
                distance.add((&output, &expected.contract[range.clone()]));
                let trace = rig.scratch.read_trace().unwrap();
                let rows_in = &expected.inputs[range];
                let parts = stages.contributions((&mut expected.scalar, &weights, &trace, rows_in));
                stages.check((&parts, &output));
                assert!(
                    Mailbox::new((rig.host.view(), LAYOUT, layer))
                        .request(u32::try_from(number + 1).unwrap())
                        .is_none()
                );
                if rows == ROWS {
                    whole = output;
                }
            }

            println!("{} layer {layer}:", rig.name);
            println!(
                "  hidden: {}; {} outside their FP32 range",
                stages.hidden.describe(),
                stages.hidden_outside
            );
            println!(
                "  output on its own hidden values: {} values, worst {:.2} of the bound, {} outside",
                stages.outputs, stages.worst, stages.outside
            );
            println!("  end to end against the contract: {}", distance.describe());
            failures += stages.outside + stages.hidden_outside;
            outputs.push(whole);
        }

        println!(
            "layer {layer}: both cards bitwise equal: {}",
            outputs[0] == outputs[1]
        );
    }

    assert_eq!(failures, 0, "outputs or hidden values outside their bounds");
}

/// The block with the shared expert in BF16.
#[test]
#[ignore = "needs both GPUs, the pack and the checkpoint; run in release mode"]
fn the_block_matches_the_contract_on_real_weights() {
    check_block(WeightFormat::Bf16);
}

/// The block with the shared expert in int8 rows. The distance to the reference then includes what the
/// rounding of the weights costs.
#[test]
#[ignore = "needs both GPUs, the pack and the checkpoint; run in release mode"]
fn the_block_matches_the_contract_with_an_int8_shared_expert() {
    check_block(WeightFormat::Int8Rows);
}

/// Bytes of NVFP4 codes of a run's input.
const INPUT_CODES: usize = HIDDEN / 2;
/// Block scales of a run's input.
const INPUT_SCALES: usize = HIDDEN / 16;
/// Bytes of NVFP4 codes of a run's hidden values.
const HIDDEN_CODES: usize = WIDTH / 2;
/// Block scales of a run's hidden values.
const HIDDEN_SCALES: usize = WIDTH / 16;

/// How many bytes of two equally long slices differ.
fn differing((actual, expected): (&[u8], &[u8])) -> usize {
    assert_eq!(actual.len(), expected.len());
    actual.iter().zip(expected).filter(|(a, b)| a != b).count()
}

/// One evaluation of a routed expert on the FP4 path.
struct Fp4Run<'a> {
    /// The expert's decoded weights.
    expert: &'a ExpertWeights,
    /// Its `input_scale` of gate, up and down.
    scales: [f32; 3],
    /// The row's input.
    input: &'a [f32],
    /// The run's index in the scratch.
    index: usize,
    /// The router's weight.
    weight: f32,
}

/// What an FP4 window left.
#[derive(Clone, Copy)]
struct Fp4Window<'a> {
    /// The 16-bit trace: runs and hidden values.
    trace: &'a MoeTrace,
    /// The rounded inputs and hidden values.
    fp4: &'a [Vec<u8>; 4],
    /// The window's inputs.
    inputs: &'a [u16],
    /// Its output.
    output: &'a [u16],
}

/// What the FP4 checks of a layer found.
#[derive(Default)]
struct Fp4Stages {
    /// Bytes of rounded inputs, codes and scales, that differ from the rule.
    inputs_differing: usize,
    /// Bytes of rounded hidden values that differ from the rule on the kernel's own hidden values.
    hidden_bytes_differing: usize,
    /// Hidden values against the scalar W4A4 ones.
    hidden: Distance,
    /// Hidden values outside the range of [`hidden_range`].
    hidden_outside: usize,
    /// The shared expert's hidden values and the output, as on the 16-bit path.
    stages: Stages,
}

impl Fp4Stages {
    /// Checks one routed evaluation and returns its contribution.
    fn evaluate(
        &mut self,
        (run, trace, fp4): (&Fp4Run<'_>, &MoeTrace, &[Vec<u8>; 4]),
    ) -> Contribution {
        let [codes, scales, hidden_codes, hidden_scales] = fp4;
        let index = run.index;
        let rounded = quantize_activations((run.input, run.scales[0]));
        self.inputs_differing +=
            differing((&codes[index * INPUT_CODES..][..INPUT_CODES], &rounded.codes));
        self.inputs_differing += differing((
            &scales[index * INPUT_SCALES..][..INPUT_SCALES],
            &rounded.scales,
        ));
        let input = rounded.dequantized(run.scales[0]);
        let halves = &trace.hidden[index * WIDTH..(index + 1) * WIDTH];
        let scalar: Vec<u16> = hidden_of(run.expert, &input)
            .iter()
            .map(|v| bits(*v))
            .collect();
        self.hidden.add((halves, &scalar));
        let lines = run.expert.gate.rows_iter().zip(run.expert.up.rows_iter());
        for (at, (gate, up)) in lines.enumerate() {
            if halves[at] != scalar[at] {
                let (low, high) = hidden_range((gate, up, &input));
                self.hidden_outside += usize::from(!(low..=high).contains(&value(halves[at])));
            }
        }

        let hidden: Vec<f32> = halves.iter().map(|half| value(*half)).collect();
        let rounded = quantize_activations((&hidden, run.scales[2]));
        self.hidden_bytes_differing += differing((
            &hidden_codes[index * HIDDEN_CODES..][..HIDDEN_CODES],
            &rounded.codes,
        ));
        self.hidden_bytes_differing += differing((
            &hidden_scales[index * HIDDEN_SCALES..][..HIDDEN_SCALES],
            &rounded.scales,
        ));
        let down_input = rounded.dequantized(run.scales[2]);
        let factor = f64::from(run.weight);
        run.expert
            .down
            .rows_iter()
            .map(|line| {
                line.iter()
                    .zip(&down_input)
                    .fold((0.0, 0.0), |(sum, mass), (w, h)| {
                        let product = f64::from(*w) * f64::from(*h) * factor;
                        (sum + product, mass + product.abs())
                    })
            })
            .unzip()
    }

    /// Checks every value of a window in which every expert was resident, and its output.
    fn check(&mut self, (scalar, weights, window): (&mut Scalar, &Nvfp4Weights, &Fp4Window<'_>)) {
        let Fp4Window {
            trace,
            fp4,
            inputs,
            output,
        } = *window;
        let mut all = BTreeMap::new();
        let rows = inputs.len() / HIDDEN;
        let rows_f32: Vec<Vec<f32>> = inputs
            .as_chunks::<HIDDEN>()
            .0
            .iter()
            .map(|row| row.iter().map(|half| value(*half)).collect())
            .collect();
        for (index, (row, rank, weight)) in trace.runs.iter().take(rows * 8).enumerate() {
            let input = &rows_f32[*row as usize];
            let (expert, expected) = scalar.moe.route(input).selected[*rank as usize];
            assert_eq!(weight.to_bits(), expected.to_bits());
            let scales = weights.input_scales((scalar.layer, expert)).unwrap();
            let run = Fp4Run {
                expert: scalar.decoded((weights, expert)),
                scales,
                input,
                index,
                weight: *weight,
            };
            all.insert((*row as usize, expert), self.evaluate((&run, trace, fp4)));
        }

        for (row, input) in rows_f32.iter().enumerate() {
            let halves = &trace.shared_hidden[row * WIDTH..(row + 1) * WIDTH];
            let switch = f64::from(scalar.switch_of(input));
            let one = self
                .stages
                .evaluate((&scalar.shared, halves, input, switch));
            all.insert((row, 256), one);
        }

        self.stages.check((&all, output));
    }
}

/// Checks the FP4 block on every window size from 1 to 8 and one larger one, with every expert resident.
#[test]
#[ignore = "needs both GPUs, the pack and the checkpoint; run in release mode"]
fn the_fp4_block_follows_the_w4a4_rule_on_real_weights() {
    if lacks_fp4_mma() {
        return;
    }

    let inputs = real_inputs();
    let pack = open_pack();
    let shape = Shape::from_dir(&checkpoint()).unwrap();
    let rounded_shape = Shape {
        expert_activations: ExpertActivations::W4a4,
        ..shape.clone()
    };
    let weights = Nvfp4Weights::open((&checkpoint(), &shape)).unwrap();
    let rigs: Vec<Rig> = (0..2).map(Rig::open).collect();
    let mut failures = 0;
    for layer in LAYERS {
        let mut expected = expect((&weights, &shape, layer, &inputs, WeightFormat::Bf16));
        let reference = w4a4_reference((&weights, &rounded_shape, layer, &expected.inputs));
        for rig in &rigs {
            rig.load_layer((&pack, layer));
            let block = rig.load_dense((&pack, layer));
            rig.reside((layer, &[]));
            let fp4 = MoeFp4Scratch::new(&rig.context, ROWS).unwrap();
            let mut checks = Fp4Stages::default();
            let (mut to_reference, mut to_contract) = (Distance::default(), Distance::default());
            for (number, rows) in (1..=8).chain([ROWS]).enumerate() {
                let first = if rows == ROWS { 0 } else { number };
                let range = first * HIDDEN..(first + rows) * HIDDEN;
                let mut params = rig.window((
                    &block,
                    &expected.inputs[range.clone()],
                    u32::try_from(number + 1).unwrap(),
                    PATIENT_NS,
                ));
                fp4.attach(&mut params).unwrap();
                rig.y
                    .write((0, vec![0x7fc0u16; ROWS * HIDDEN].as_slice()))
                    .unwrap();
                rig.kernels.forward_fp4((&rig.stream, &params)).unwrap();
                rig.stream.sync().unwrap();
                let output = rig.output(rows);
                to_reference.add((&output, &reference[range.clone()]));
                to_contract.add((&output, &expected.contract[range.clone()]));
                let trace = rig.scratch.read_trace().unwrap();
                let quantized = fp4.read(rows * 8).unwrap();
                let window = Fp4Window {
                    trace: &trace,
                    fp4: &quantized,
                    inputs: &expected.inputs[range],
                    output: &output,
                };
                checks.check((&mut expected.scalar, &weights, &window));
            }

            println!("{} layer {layer} FP4:", rig.name);
            checks.print((&to_reference, &to_contract));
            failures += checks.inputs_differing
                + checks.hidden_bytes_differing
                + checks.hidden_outside
                + checks.stages.hidden_outside
                + checks.stages.outside;
        }
    }

    assert_eq!(
        failures, 0,
        "rounded bytes, hidden values or outputs off the rule or outside their bounds"
    );
}

/// The reference block's outputs with W4A4 experts, BF16 `[rows, 2048]`.
fn w4a4_reference(
    (weights, shape, layer, inputs): (&Nvfp4Weights, &Shape, usize, &[u16]),
) -> Vec<u16> {
    let name = format!("model.language_model.layers.{layer}.mlp");
    let block = Moe::load((weights, &name, layer, shape)).unwrap();
    inputs
        .as_chunks::<HIDDEN>()
        .0
        .iter()
        .flat_map(|row| {
            let row: Vec<f32> = row.iter().map(|half| value(*half)).collect();
            let routing = block.route(&row);
            let output = block.forward((weights, &routing, &row)).unwrap();
            output.into_iter().map(bits).collect::<Vec<u16>>()
        })
        .collect()
}

impl Fp4Stages {
    /// Prints what the checks of a layer found, with the distances of its outputs to the W4A4 reference and to the
    /// 16-bit contract.
    fn print(&self, (to_reference, to_contract): (&Distance, &Distance)) {
        let checks = self;
        println!(
            "  rounded bytes differing from the rule: inputs {}, hidden {}",
            checks.inputs_differing, checks.hidden_bytes_differing
        );
        println!(
            "  routed hidden: {}; {} outside their FP32 range",
            checks.hidden.describe(),
            checks.hidden_outside
        );
        println!(
            "  shared hidden: {}; {} outside",
            checks.stages.hidden.describe(),
            checks.stages.hidden_outside
        );
        println!(
            "  output on its own rounded hidden values: {} values, worst {:.2} of the bound, {} outside",
            checks.stages.outputs, checks.stages.worst, checks.stages.outside
        );
        println!(
            "  end to end against the W4A4 reference block: {}",
            to_reference.describe()
        );
        println!(
            "  end to end against the 16-bit contract: {}",
            to_contract.describe()
        );
    }
}

/// Orders logits as the router does: larger first, then the lowest expert. Both zeros are equal.
fn before(left: (f32, usize), right: (f32, usize)) -> bool {
    left.0 > right.0 || (left.0 >= right.0 && left.1 < right.1)
}

/// Whether FP32 error can explain a routing: some rounding of the exact logits, each moved by no more
/// than the FP32 bound of its own sum, gives exactly these experts and these weights.
fn explained((router, input, experts, weights): (&Matrix, &[f32], &[usize], &[f32])) -> bool {
    let round = |v: f64| Precision::Bf16.round_exact(v);
    let sides: Vec<[f32; 2]> = router
        .rows_iter()
        .map(|line| {
            let products = line
                .iter()
                .zip(input)
                .map(|(w, x)| f64::from(*w) * f64::from(*x));
            let (sum, mass) = products.fold((0.0, 0.0), |(sum, mass), p| (sum + p, mass + p.abs()));
            let bound = (128.0 + 24.0) * 2f64.powi(-24) * mass;
            [round(sum - bound), round(sum + bound)]
        })
        .collect();
    (0..1usize << experts.len()).any(|choice| {
        let logits: Vec<f32> = experts
            .iter()
            .enumerate()
            .map(|(place, expert)| sides[*expert][choice >> place & 1])
            .collect();
        let wins = (0..256)
            .filter(|other| !experts.contains(other))
            .all(|other| {
                let pairs = experts.iter().zip(&logits);
                pairs
                    .into_iter()
                    .all(|(expert, logit)| before((*logit, *expert), (sides[other][0], other)))
            });
        let largest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let shares: Vec<f64> = logits
            .iter()
            .map(|l| (f64::from(*l) - f64::from(largest)).exp())
            .collect();
        let total: f64 = shares.iter().sum();
        wins && shares
            .iter()
            .zip(weights)
            .all(|(share, w)| round(share / total).to_bits() == w.to_bits())
    })
}

/// The router alone on every layer, since a logit that rounds the other way could change a choice. The
/// kernel sums in FP32 and the reference in FP64, so a logit on a BF16 midpoint may differ: every
/// disagreement has to be [`explained`] by that, and there may be few.
#[test]
#[ignore = "needs both GPUs, the pack and the checkpoint; run in release mode"]
fn the_router_agrees_with_the_reference_on_every_layer() {
    let inputs = real_inputs();
    let pack = open_pack();
    let shape = Shape::from_dir(&checkpoint()).unwrap();
    let weights = Nvfp4Weights::open((&checkpoint(), &shape)).unwrap();
    let routers: Vec<Matrix> = (0..40)
        .map(|layer| {
            let name = format!("model.language_model.layers.{layer}.mlp.gate.weight");
            Matrix {
                rows: 256,
                cols: HIDDEN,
                data: weights.tensor(&name).unwrap().data,
            }
        })
        .collect();
    let expected: Vec<_> = (0..40)
        .map(|layer| {
            let name = format!("model.language_model.layers.{layer}.mlp");
            let moe = Moe::load((&weights, &name, layer, &shape)).unwrap();
            inputs[layer * ROWS * HIDDEN..(layer + 1) * ROWS * HIDDEN]
                .as_chunks::<HIDDEN>()
                .0
                .iter()
                .map(|row| moe.route(&row.iter().map(|half| value(*half)).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
        })
        .collect();
    let ties = expected
        .iter()
        .flatten()
        .filter(|routing| routing.tied)
        .count();
    for ordinal in 0..2 {
        let rig = Rig::open(ordinal);
        let (mut sets, mut probabilities, mut unexplained) = (0, 0, 0);
        for (layer, routings) in expected.iter().enumerate() {
            let block = rig.load_dense((&pack, layer));
            let rows = &inputs[layer * ROWS * HIDDEN..(layer + 1) * ROWS * HIDDEN];
            let params = rig.window((&block, rows, 1, PATIENT_NS));
            for stage in [Stage::Logits, Stage::Route] {
                rig.kernels.stage((&rig.stream, &params, stage)).unwrap();
            }

            rig.stream.sync().unwrap();
            let mut report = vec![0u16; ROWS * 8];
            rig.report.view().read((0, report.as_mut_slice())).unwrap();
            let mut chosen = vec![0f32; ROWS * 8];
            rig.scratch.read_weights(&mut chosen).unwrap();
            for (row, routing) in routings.iter().enumerate() {
                let places = row * 8..row * 8 + 8;
                let experts: Vec<usize> = report[places.clone()]
                    .iter()
                    .map(|e| usize::from(*e))
                    .collect();
                let actual = &chosen[places];
                let same_set = routing.selected.iter().map(|(e, _)| e).eq(experts.iter());
                let bits_of = routing.selected.iter().map(|(_, w)| w.to_bits());
                let same_weights = bits_of.eq(actual.iter().map(|w| w.to_bits()));
                sets += usize::from(!same_set);
                probabilities += usize::from(same_set && !same_weights);
                if !same_set || !same_weights {
                    let input: Vec<f32> = rows[row * HIDDEN..(row + 1) * HIDDEN]
                        .iter()
                        .map(|h| value(*h))
                        .collect();
                    let reason = explained((&routers[layer], &input, &experts, actual));
                    unexplained += usize::from(!reason);
                    println!(
                        "  layer {layer} row {row}: {experts:?}, reference {:?}, tied {}, explained {reason}",
                        routing.selected, routing.tied
                    );
                }
            }
        }

        println!(
            "{}: {} routings on 40 layers, {ties} tied at the cut, {sets} different sets, {probabilities} more with different weights, {unexplained} unexplained",
            rig.name,
            40 * ROWS
        );
        assert_eq!(unexplained, 0);
        assert!(
            sets + probabilities <= 40 * ROWS / 100,
            "more than 1% disagree"
        );
    }
}

/// A row's output has the same bits alone, at any place in a window, and when one expert serves more
/// rows than a job holds. Drafting on or off must not change greedy output.
#[test]
#[ignore = "needs both GPUs and the pack; run in release mode"]
fn a_row_has_the_same_bits_alone_and_in_any_window() {
    let layer = 3;
    let inputs = real_inputs()[layer * ROWS * HIDDEN..(layer + 1) * ROWS * HIDDEN].to_vec();
    let pack = open_pack();
    for ordinal in 0..2 {
        let rig = Rig::open(ordinal);
        let plain = rig.load_layer((&pack, layer));
        rig.reside((layer, &[]));
        let through = |block: &MoeLayer| rig.run(&rig.window((block, &inputs, 1, PATIENT_NS)));
        let [bf16, int8] = [WeightFormat::Bf16, WeightFormat::Int8Rows]
            .map(|format| rig.load_dense_as((&pack, layer, format)));
        assert!(
            through(&plain) == through(&bf16),
            "{}: two ways to upload BF16",
            rig.name
        );
        assert!(
            through(&bf16) != through(&int8),
            "{}: int8 changes something",
            rig.name
        );
        for block in [&bf16, &int8] {
            same_bits((&rig, block, &inputs));
        }
    }
}

/// Checks one block for [`a_row_has_the_same_bits_alone_and_in_any_window`].
fn same_bits((rig, block, inputs): (&Rig, &MoeLayer, &[u16])) {
    let run = |rows: &[u16]| rig.run(&rig.window((block, rows, 1, PATIENT_NS)));
    let alone: Vec<u16> = inputs
        .as_chunks::<HIDDEN>()
        .0
        .iter()
        .flat_map(|row| run(row))
        .collect();
    assert!(run(inputs) == alone, "{}: all rows at once", rig.name);
    for rows in 2..=8 {
        let range = (ROWS - rows) * HIDDEN..ROWS * HIDDEN;
        assert!(
            run(&inputs[range.clone()]) == alone[range],
            "{}: T={rows}",
            rig.name
        );
    }

    let repeated = run(&inputs[..HIDDEN].repeat(ROWS));
    assert!(
        repeated == alone[..HIDDEN].repeat(ROWS),
        "{}: one row {ROWS} times",
        rig.name
    );
    println!(
        "{} {:?}: every window gives the same bits",
        rig.name,
        block.format()
    );
}

/// What the stub host does.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Host {
    /// Computes the missed experts.
    Answers,
    /// Replies with this status.
    Fails(u32),
    /// Never replies.
    Silent,
}

/// What a stub host needs to answer a request and to check it.
struct Answers<'a> {
    /// The contribution of each `(row, expert)`.
    parts: &'a BTreeMap<(usize, usize), Contribution>,
    /// The router's weight of each `(row, expert)` that misses.
    misses: &'a BTreeMap<(usize, usize), f32>,
    /// The window's inputs.
    inputs: &'a [u16],
}

/// Serves one request, checking its entries and inputs. Returns whether it came.
fn serve((mailbox, answers, window, stop): (Mailbox<'_>, &Answers<'_>, u32, &AtomicBool)) -> bool {
    let request = loop {
        if let Some(request) = mailbox.request(window) {
            break request;
        }

        if stop.load(Ordering::Relaxed) {
            return false;
        }

        std::hint::spin_loop();
    };
    assert_eq!(request.rows as usize * HIDDEN, answers.inputs.len());
    let mut entries = vec![
        MissEntry {
            row: 0,
            expert: 0,
            weight: 0.0
        };
        request.entries as usize
    ];
    mailbox.entries(&mut entries).unwrap();
    assert!(entries.is_sorted_by_key(|entry| (entry.expert, entry.row)));
    let posted: BTreeMap<(usize, usize), f32> = entries
        .iter()
        .map(|entry| {
            (
                (usize::from(entry.row), usize::from(entry.expert)),
                entry.weight,
            )
        })
        .collect();
    assert_eq!(
        (&posted, entries.len()),
        (answers.misses, answers.misses.len())
    );
    let mut sums: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for key in posted.keys() {
        let total = sums.entry(key.0).or_insert_with(|| vec![0.0; HIDDEN]);
        total
            .iter_mut()
            .zip(&answers.parts[key].0)
            .for_each(|(sum, part)| *sum += part);
    }

    for (row, sum) in sums {
        let mut halves = vec![0u16; HIDDEN];
        mailbox.input((row, &mut halves)).unwrap();
        assert_eq!(halves, answers.inputs[row * HIDDEN..(row + 1) * HIDDEN]);
        #[expect(clippy::cast_possible_truncation, reason = "partials are FP32")]
        let sum: Vec<f32> = sum.iter().map(|v| *v as f32).collect();
        mailbox.write_partial((row, &sum)).unwrap();
    }

    mailbox.reply((window, 0));
    true
}

/// Plays the host's part for one window. Returns whether a request was answered.
fn play(
    (host, mailbox, answers, window, stop): (Host, Mailbox<'_>, &Answers<'_>, u32, &AtomicBool),
) -> bool {
    match host {
        Host::Answers => serve((mailbox, answers, window, stop)),
        Host::Fails(status) => {
            while mailbox.request(window).is_none() && !stop.load(Ordering::Relaxed) {
                std::hint::spin_loop();
            }

            mailbox.reply((window, status));
            false
        }
        Host::Silent => false,
    }
}

/// The contribution of every `(row, expert)` of a window.
type Parts = BTreeMap<(usize, usize), Contribution>;

/// Checks what a window with misses left behind.
fn check_window((rig, host, parts, output, fault): (&Rig, Host, &Parts, &[u16], Option<Fault>)) {
    match host {
        Host::Answers => {
            let mut checked = Stages::default();
            checked.check((parts, output));
            println!(
                "{} answered: {} values, worst {:.2} of the bound, {} outside",
                rig.name, checked.outputs, checked.worst, checked.outside
            );
            assert_eq!((checked.outside, fault), (0, None));
        }
        Host::Fails(status) => assert_eq!(fault, Some(Fault::Host(status))),
        Host::Silent => assert_eq!(fault, Some(Fault::Timeout)),
    }
}

/// Misses answered by a host, refused by it, and never answered.
#[test]
#[ignore = "needs both GPUs, the pack and the checkpoint; run in release mode"]
fn misses_go_through_the_mailbox_and_failures_are_reported() {
    let inputs = real_inputs();
    let pack = open_pack();
    let shape = Shape::from_dir(&checkpoint()).unwrap();
    let weights = Nvfp4Weights::open((&checkpoint(), &shape)).unwrap();
    let layer = 3;
    let rows = 8;
    let mut expected = expect((&weights, &shape, layer, &inputs, WeightFormat::Bf16));
    let window_rows = expected.inputs[..rows * HIDDEN].to_vec();
    let routings: Vec<_> = window_rows
        .as_chunks::<HIDDEN>()
        .0
        .iter()
        .map(|row| {
            expected
                .scalar
                .moe
                .route(&row.iter().map(|h| value(*h)).collect::<Vec<_>>())
        })
        .collect();
    // One expert of row 0 and every expert of row 5: a row with one miss and one with nothing local.
    let mut missing: Vec<usize> = routings[5]
        .selected
        .iter()
        .map(|(expert, _)| *expert)
        .collect();
    missing.push(routings[0].selected[2].0);
    let misses: BTreeMap<(usize, usize), f32> = routings
        .iter()
        .enumerate()
        .flat_map(|(row, routing)| routing.selected.iter().map(move |(e, w)| ((row, *e), *w)))
        .filter(|((_, expert), _)| missing.contains(expert))
        .collect();
    for ordinal in 0..2 {
        let rig = Rig::open(ordinal);
        let block = rig.load_layer((&pack, layer));
        let mailbox = Mailbox::new((rig.host.view(), LAYOUT, layer));
        // With every expert resident first, to know what each one contributes.
        rig.reside((layer, &[]));
        rig.run(&rig.window((&block, &window_rows, 100, PATIENT_NS)));
        let trace = rig.scratch.read_trace().unwrap();
        let mut stages = Stages::default();
        let parts = stages.contributions((&mut expected.scalar, &weights, &trace, &window_rows));
        let answers = Answers {
            parts: &parts,
            misses: &misses,
            inputs: &window_rows,
        };
        rig.reside((layer, &missing));
        for (window, host) in [
            (1, Host::Answers),
            (2, Host::Fails(7)),
            (3, Host::Silent),
            (4, Host::Answers),
        ] {
            let timeout = if host == Host::Silent {
                20_000_000
            } else {
                PATIENT_NS
            };
            let params = rig.window((&block, &window_rows, window, timeout));
            let stop = AtomicBool::new(false);
            let started = Instant::now();
            let (output, served) = thread::scope(|scope| {
                let (answers, stop) = (&answers, &stop);
                let server = scope.spawn(move || play((host, mailbox, answers, window, stop)));
                let output = rig.run(&params);
                stop.store(true, Ordering::Relaxed);
                (output, server.join().unwrap())
            });
            assert_eq!(served, host == Host::Answers);
            assert!(started.elapsed() < Duration::from_secs(2));
            check_window((&rig, host, &parts, &output, mailbox.fault(window)));
        }
    }
}

/// One captured graph serves windows that choose different experts, because the amount of work comes
/// from device memory.
#[test]
#[ignore = "needs both GPUs and the pack; run in release mode"]
fn one_graph_serves_windows_with_different_experts() {
    let (layer, rows) = (3, 8);
    let inputs = real_inputs()[layer * ROWS * HIDDEN..(layer + 1) * ROWS * HIDDEN].to_vec();
    // Real rows, real rows further on, and one row repeated: many experts, others, and only 8.
    let windows = [
        inputs[..rows * HIDDEN].to_vec(),
        inputs[9 * HIDDEN..].to_vec(),
        inputs[..HIDDEN].repeat(rows),
    ];
    let pack = open_pack();
    for ordinal in 0..2 {
        let rig = Rig::open(ordinal);
        let block = rig.load_layer((&pack, layer));
        rig.reside((layer, &[]));
        let direct: Vec<Vec<u16>> = windows
            .iter()
            .map(|window| rig.run(&rig.window((&block, window, 1, PATIENT_NS))))
            .collect();
        assert_ne!(direct[0], direct[1]);
        let params = rig.window((&block, &windows[0], 1, PATIENT_NS));
        let capture = rig.stream.begin_capture().unwrap();
        rig.kernels.forward((&rig.stream, &params)).unwrap();
        let exec = capture.end().unwrap().instantiate().unwrap();
        for (number, (window, expected)) in (2u32..).zip(windows.iter().zip(&direct)) {
            rig.stream.write((&rig.x, 0, window.as_slice())).unwrap();
            rig.stream.write((&rig.window, 0, &[number])).unwrap();
            rig.stream.launch_graph(&exec).unwrap();
            rig.stream.sync().unwrap();
            assert!(
                rig.output(rows) == *expected,
                "{} graph run {number}",
                rig.name
            );
        }
    }
}

/// Windows the buffers have no room for are refused before anything runs.
#[test]
#[ignore = "needs a GPU and the pack"]
fn refuses_windows_without_rows_or_room() {
    let rig = Rig::open(0);
    let block = rig.load_layer((&open_pack(), 0));
    let tier = MoeTier {
        slots: &rig.slots,
        residency: &rig.residency,
        window: &rig.window,
        mailboxes: rig.context.device_pointer(rig.host.view()).unwrap(),
        layout: LAYOUT,
        timeout_ns: 1,
    };
    for rows in [0, 18] {
        let window = MoeWindow {
            x: rig.x.ptr(),
            y: rig.y.ptr(),
            report: DevicePtr::NULL,
            partial: DevicePtr::NULL,
            rows,
        };
        assert!(MoeKernels::params((&block, &rig.scratch, &tier, &window)).is_err());
    }
}
