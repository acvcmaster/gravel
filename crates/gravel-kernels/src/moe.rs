//! The kernels of the expert block. See `docs/spec/decode-contract.md`.
//!
//! A layer is six launches on grids fixed at load: logits, route, plan, gate+up, down and combine. The plan
//! groups the window's selections by expert on the device and posts the misses to the layer's
//! [`mailbox`], the two expert kernels run every resident expert and the shared expert together, and
//! the combine waits for the host only for rows with misses. Nothing is read back, so a window can be
//! captured as a graph.
//!
//! With a second card, parameters that a [`peer::PeerLink`] was attached to make the plan and the combine use it.
//!
//! # FP4
//!
//! [`MoeKernels::forward_fp4`] runs the routed experts on the FP4 tensor core instead (W4A4): each run's input and
//! hidden values are rounded to NVFP4 with the expert's `input_scale`, by the rule of
//! [`gravel_model::nvfp4::quantize_activations`], which is inferred. The shared expert stays as it is. It needs a
//! [`MoeFp4Scratch`] and experts whose gate and up share their `input_scale`.
//!
//! # Rounding
//!
//! Router logits and weights, the gated hidden value, the shared expert's switch and the block output
//! are rounded to BF16 where the reference rounds them. Differences from the table in
//! `docs/spec/text-decoder.md`: an expert's output, its product with the router weight and the sums
//! stay FP32 until the one rounding of the block output, as the contract asks.

pub mod ahead;
pub mod mailbox;
pub mod peer;
pub mod wide;

use crate::arch::Variant;
use crate::dense::{Linear, LinearShape, RowRange, Uploader, WeightFormat};
use crate::expert::TILED_STEP_BYTES;
use crate::params::moe::{MoeJob, MoeParams, MoePlan, MoeRun, MoeTileParams, PeerAddresses};
use crate::params::{EXPERT_HIDDEN, EXPERT_INPUT};
use crate::{KernelError, Result};
use gravel_sys::cuda::{Context, CudaError, DeviceBuffer, DevicePtr, Dims, Function, Stream};
use mailbox::MailboxLayout;

/// The kernels of the expert block.
static MOE_IMAGE: &crate::arch::KernelImage = &crate::arch::MOE;
/// The slot kernels.
static MOE_SLOTS_IMAGE: &crate::arch::KernelImage = &crate::arch::MOE_SLOTS;

/// Bytes of one tile-major matrix of an expert.
pub const MATRIX_BYTES: usize = 4096 * TILED_STEP_BYTES;
/// Offset of the six FP32 scalars in a slot, in the pack's order: gate global, gate input, up global,
/// up input, down global, down input.
pub const SLOT_SCALARS: usize = 3 * MATRIX_BYTES;
/// Distance between two slots: gate, up and down tile-major, the scalars, then zeros up to a page.
pub const SLOT_STRIDE: usize = 433 * 4096;
/// The residency table's value for an expert without a slot.
pub const NOT_RESIDENT: u32 = u32::MAX;
/// Rows a window may have.
pub const MAX_ROWS: usize = 1024;
/// Routed experts in a layer.
const EXPERTS: usize = 256;
/// Routed experts selected per row.
const PER_ROW: usize = 8;
/// Units of one job, as in `kernels/nvidia/common/moe.cuh`.
const JOB_UNITS: u32 = 32;
/// Blocks of an expert kernel per SM: what fits at 128 threads each, so every block can be resident.
const BLOCKS_PER_SM: u32 = 16;

/// One layer's dense weights as the checkpoint has them: little-endian BF16, row-major.
#[derive(Clone, Copy, Debug)]
pub struct MoeWeights<'a> {
    /// `gate.weight`, `[256, 2048]`.
    pub router: &'a [u8],
    /// `shared_expert.gate_proj.weight`, `[512, 2048]`.
    pub shared_gate: &'a [u8],
    /// `shared_expert.up_proj.weight`, `[512, 2048]`.
    pub shared_up: &'a [u8],
    /// `shared_expert.down_proj.weight`, `[2048, 512]`.
    pub shared_down: &'a [u8],
    /// `shared_expert_gate.weight`, `[1, 2048]`.
    pub shared_switch: &'a [u8],
}

/// Rewrites a row-major BF16 matrix into the tile-major layout of the shared expert: for each tile of
/// 16 rows and step of 16 columns, 16 contiguous bytes for each of the 32 threads of a warp.
#[must_use]
pub fn tile_bf16((weights, cols): (&[u8], usize)) -> Vec<u8> {
    let steps = cols / 16;
    let row_bytes = cols * 2;
    let mut out = vec![0u8; weights.len()];
    for (index, share) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let (thread, step, tile) = (index % 32, index / 32 % steps, index / 32 / steps);
        let row = tile * 16 + thread / 4 * 2;
        let column = step * 32 + thread % 4 * 8;
        let low = &weights[row * row_bytes + column..][..8];
        let high = &weights[(row + 1) * row_bytes + column..][..8];
        share[..4].copy_from_slice(&low[..4]);
        share[4..8].copy_from_slice(&high[..4]);
        share[8..12].copy_from_slice(&low[4..]);
        share[12..].copy_from_slice(&high[4..]);
    }

    out
}

/// One layer's dense weights on the card.
#[derive(Debug)]
pub struct MoeLayer {
    /// Router, switch, shared gate, up and down, in this order.
    buffer: DeviceBuffer,
    /// The shared expert's gate, up and down in that buffer.
    shared: [Linear; 3],
    /// The layer's index.
    layer: u32,
}

/// Bytes of the router and the switch, which stay BF16 in every format.
const ROUTER_BYTES: usize = EXPERTS * EXPERT_INPUT * 2;
/// Bytes of the shared expert's switch.
const SWITCH_BYTES: usize = EXPERT_INPUT * 2;
/// The shapes of the shared expert's gate, up and down.
const SHARED_SHAPES: [LinearShape; 3] = [
    LinearShape {
        rows: 512,
        cols: 2048,
    },
    LinearShape {
        rows: 512,
        cols: 2048,
    },
    LinearShape {
        rows: 2048,
        cols: 512,
    },
];

/// What [`MoeLayer::upload_as`] works with.
#[derive(Clone, Copy, Debug)]
pub struct MoeUpload<'a> {
    /// The card.
    pub context: &'a Context,
    /// The stream the weights are rearranged on.
    pub stream: &'a Stream,
    /// Stores the shared expert's weights.
    pub uploader: &'a Uploader,
    /// The shared expert's format. The router and the switch are BF16 in both.
    pub format: WeightFormat,
}

impl MoeLayer {
    /// Uploads a layer's weights, with the shared expert in BF16.
    ///
    /// # Errors
    ///
    /// Fails if a tensor has the wrong size, or the card has no room.
    pub fn upload((context, layer, weights): (&Context, u32, &MoeWeights<'_>)) -> Result<Self> {
        let placed = Self::place((context, layer, weights, WeightFormat::Bf16))?;
        let sources = [weights.shared_gate, weights.shared_up, weights.shared_down];
        for ((source, shape), linear) in sources.iter().zip(SHARED_SHAPES).zip(placed.shared) {
            let offset = placed.offset_of(linear);
            let tiled = tile_bf16((source, shape.cols as usize));
            placed.buffer.write((offset, tiled.as_slice()))?;
        }

        Ok(placed)
    }

    /// Uploads a layer's weights with the shared expert in either format. Int8 is rounded on the card,
    /// once, by the rule every dense weight follows.
    ///
    /// # Errors
    ///
    /// Fails if a tensor has the wrong size, the uploader's staging buffer is too small, or the card
    /// has no room.
    pub fn upload_as(
        upload: &MoeUpload<'_>,
        (layer, weights): (u32, &MoeWeights<'_>),
    ) -> Result<Self> {
        let placed = Self::place((upload.context, layer, weights, upload.format))?;
        let sources = [weights.shared_gate, weights.shared_up, weights.shared_down];
        for (bytes, weight) in sources.into_iter().zip(placed.shared) {
            let range = RowRange {
                weight,
                first_row: 0,
                bytes,
            };
            upload.uploader.upload((upload.stream, &range))?;
        }

        Ok(placed)
    }

    /// Checks the tensors, allocates a layer and stores what does not depend on the format.
    fn place(
        (context, layer, weights, format): (&Context, u32, &MoeWeights<'_>, WeightFormat),
    ) -> Result<Self> {
        let matrix_bytes = EXPERT_HIDDEN * EXPERT_INPUT * 2;
        let sizes = [
            (weights.router.len(), ROUTER_BYTES),
            (weights.shared_gate.len(), matrix_bytes),
            (weights.shared_up.len(), matrix_bytes),
            (weights.shared_down.len(), matrix_bytes),
            (weights.shared_switch.len(), SWITCH_BYTES),
        ];
        if let Some((actual, expected)) = sizes.iter().find(|(actual, expected)| actual != expected)
        {
            return Err(KernelError::Invalid {
                kernel: "moe",
                reason: format!("a dense tensor has {actual} B instead of {expected} B"),
            });
        }

        let shared_bytes: usize = SHARED_SHAPES
            .iter()
            .map(|shape| shape.device_bytes(format))
            .sum();
        let buffer = context.alloc(ROUTER_BYTES + SWITCH_BYTES + shared_bytes)?;
        buffer.write((0, weights.router))?;
        buffer.write((ROUTER_BYTES, weights.shared_switch))?;
        let [gate, up, down] = SHARED_SHAPES;
        let first = buffer.ptr().offset(ROUTER_BYTES + SWITCH_BYTES);
        let second = first.offset(gate.device_bytes(format));
        let third = second.offset(up.device_bytes(format));
        Ok(Self {
            shared: [
                Linear::at((first, gate, format))?,
                Linear::at((second, up, format))?,
                Linear::at((third, down, format))?,
            ],
            buffer,
            layer,
        })
    }

    /// Returns where one of the shared expert's weights starts in the buffer.
    fn offset_of(&self, linear: Linear) -> usize {
        usize::try_from(linear.tiles().0 - self.buffer.ptr().0).unwrap_or(usize::MAX)
    }

    /// The shared expert's format.
    #[must_use]
    pub fn format(&self) -> WeightFormat {
        self.shared[0].format()
    }
}

/// The device memory a window's expert blocks share. Layers run one after the other, so one is enough.
#[derive(Debug)]
pub struct MoeScratch {
    /// Every array, one after the other.
    buffer: DeviceBuffer,
    /// Rows it has room for.
    rows: usize,
}

impl MoeScratch {
    /// The size of each array for a number of rows, in the order of [`Self::addresses`].
    fn sizes(rows: usize) -> [usize; 11] {
        [
            rows * PER_ROW * 2,
            rows * PER_ROW * 4,
            rows * 4,
            size_of::<MoePlan>(),
            (rows * PER_ROW) * size_of::<MoeJob>(),
            rows * PER_ROW * size_of::<MoeRun>(),
            rows * PER_ROW * EXPERT_HIDDEN * 2,
            rows * PER_ROW * EXPERT_INPUT * 4,
            rows * EXPERT_HIDDEN * 2,
            rows * EXPERT_INPUT * 4,
            rows * EXPERTS * 2,
        ]
    }

    /// Bytes of the scratch for windows of up to `rows` rows.
    #[must_use]
    pub fn bytes(rows: usize) -> usize {
        Self::sizes(rows)
            .iter()
            .map(|size| size.next_multiple_of(128))
            .sum()
    }

    /// Allocates scratch for windows of up to `rows` rows.
    ///
    /// # Errors
    ///
    /// Fails if `rows` is 0 or above [`MAX_ROWS`], or the card has no room.
    pub fn new(context: &Context, rows: usize) -> Result<Self> {
        if rows == 0 || rows > MAX_ROWS {
            return Err(KernelError::Invalid {
                kernel: "moe",
                reason: format!("{rows} rows is not between 1 and {MAX_ROWS}"),
            });
        }

        Ok(Self {
            buffer: context.alloc(Self::bytes(rows))?,
            rows,
        })
    }

    /// Copies the router weights of the last window, `[rows, 8]` in ascending expert order, for checks
    /// and metrics.
    ///
    /// # Errors
    ///
    /// Fails if `out` is longer than the scratch's rows.
    pub fn read_weights(&self, out: &mut [f32]) -> Result<()> {
        if out.len() > self.rows * PER_ROW {
            return Err(KernelError::Invalid {
                kernel: "moe",
                reason: format!(
                    "{} weights are more than {} rows have",
                    out.len(),
                    self.rows
                ),
            });
        }

        let offset = self.addresses()[1] - self.buffer.ptr().0;
        let offset = usize::try_from(offset).unwrap_or(usize::MAX);
        Ok(self.buffer.read((offset, out))?)
    }

    /// Copies the hidden values of the last window, for checks. Entry `i` of the runs describes row `i`
    /// of `hidden`; runs past those of this card are stale.
    ///
    /// # Errors
    ///
    /// Fails if a copy fails.
    pub fn read_trace(&self) -> Result<MoeTrace> {
        let base = self.buffer.ptr().0;
        let offsets = self
            .addresses()
            .map(|at| usize::try_from(at - base).unwrap_or(usize::MAX));
        let runs = self.rows * PER_ROW;
        let mut words = vec![0u32; runs * size_of::<MoeRun>() / 4];
        let mut hidden = vec![0u16; runs * EXPERT_HIDDEN];
        let mut shared_hidden = vec![0u16; self.rows * EXPERT_HIDDEN];
        self.buffer.read((offsets[5], words.as_mut_slice()))?;
        self.buffer.read((offsets[6], hidden.as_mut_slice()))?;
        self.buffer
            .read((offsets[8], shared_hidden.as_mut_slice()))?;
        Ok(MoeTrace {
            runs: words
                .as_chunks::<4>()
                .0
                .iter()
                .map(|[row, rank, weight, _]| (*row, *rank, f32::from_bits(*weight)))
                .collect(),
            hidden,
            shared_hidden,
        })
    }

    /// Copies the weighted outputs of one row of the last window, FP32 `[8, 2048]` by rank, for checks. The places of
    /// experts that did not run on this card are stale.
    ///
    /// # Errors
    ///
    /// Fails if the row does not exist.
    pub fn read_outputs(&self, row: usize) -> Result<Vec<f32>> {
        if row >= self.rows {
            return Err(KernelError::Invalid {
                kernel: "moe",
                reason: format!("row {row} of {}", self.rows),
            });
        }

        let mut outputs = vec![0.0; PER_ROW * EXPERT_INPUT];
        let offset = self.addresses()[7] - self.buffer.ptr().0;
        let offset = usize::try_from(offset).unwrap_or(usize::MAX);
        let row = row * outputs.len() * 4;
        self.buffer.read((offset + row, outputs.as_mut_slice()))?;
        Ok(outputs)
    }

    /// Returns the address of each array.
    fn addresses(&self) -> [u64; 11] {
        let mut next = self.buffer.ptr().0;
        Self::sizes(self.rows).map(|size| {
            let at = next;
            next += size.next_multiple_of(128) as u64;
            at
        })
    }
}

/// The device memory of the FP4 kernels for windows of up to some number of rows: each run's input and hidden values
/// as NVFP4 codes and block scales.
#[derive(Debug)]
pub struct MoeFp4Scratch {
    /// Every array, one after the other.
    buffer: DeviceBuffer,
    /// Rows it has room for.
    rows: usize,
}

impl MoeFp4Scratch {
    /// The size of each array for a number of rows, in the order of the `fp4_` fields of [`MoeParams`].
    fn sizes(rows: usize) -> [usize; 4] {
        let runs = rows * PER_ROW;
        [
            runs * EXPERT_INPUT / 2,
            runs * EXPERT_INPUT / 16,
            runs * EXPERT_HIDDEN / 2,
            runs * EXPERT_HIDDEN / 16,
        ]
    }

    /// Bytes of the scratch for windows of up to `rows` rows: 11.8 MB for 1,024.
    #[must_use]
    pub fn bytes(rows: usize) -> usize {
        Self::sizes(rows)
            .iter()
            .map(|size| size.next_multiple_of(128))
            .sum()
    }

    /// Allocates scratch for windows of up to `rows` rows.
    ///
    /// # Errors
    ///
    /// Fails if `rows` is 0 or above [`MAX_ROWS`], or the card has no room.
    pub fn new(context: &Context, rows: usize) -> Result<Self> {
        if rows == 0 || rows > MAX_ROWS {
            return Err(KernelError::Invalid {
                kernel: "moe",
                reason: format!("{rows} rows is not between 1 and {MAX_ROWS}"),
            });
        }

        Ok(Self {
            buffer: context.alloc(Self::bytes(rows))?,
            rows,
        })
    }

    /// Points the `fp4_` fields of a layer's parameters at this scratch.
    ///
    /// # Errors
    ///
    /// Fails if the parameters are for more rows than the scratch has room for.
    pub fn attach(&self, params: &mut MoeParams) -> Result<()> {
        if params.rows as usize > self.rows {
            return Err(KernelError::Invalid {
                kernel: "moe",
                reason: format!(
                    "{} rows are more than the FP4 scratch's {}",
                    params.rows, self.rows
                ),
            });
        }

        let mut next = self.buffer.ptr().0;
        let [inputs, input_scales, hidden, hidden_scales] = Self::sizes(self.rows).map(|size| {
            let at = next;
            next += size.next_multiple_of(128) as u64;
            at
        });
        params.fp4_inputs = inputs;
        params.fp4_input_scales = input_scales;
        params.fp4_hidden = hidden;
        params.fp4_hidden_scales = hidden_scales;
        Ok(())
    }

    /// Copies the quantized input and hidden values of the first `runs` runs of the last window, for checks:
    /// `(input codes, input scales, hidden codes, hidden scales)`.
    ///
    /// # Errors
    ///
    /// Fails if there are more runs than room, or a copy fails.
    pub fn read(&self, runs: usize) -> Result<[Vec<u8>; 4]> {
        if runs > self.rows * PER_ROW {
            return Err(KernelError::Invalid {
                kernel: "moe",
                reason: format!("{runs} runs of {} rows", self.rows),
            });
        }

        let mut offset = 0;
        let mut out = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for (size, part) in Self::sizes(self.rows).into_iter().zip(&mut out) {
            let wanted = size / (self.rows * PER_ROW) * runs;
            *part = vec![0u8; wanted];
            self.buffer.read((offset, part.as_mut_slice()))?;
            offset += size.next_multiple_of(128);
        }

        Ok(out)
    }
}

/// Intermediate values of the last window.
#[derive(Clone, Debug)]
pub struct MoeTrace {
    /// `(row, rank, weight)` of each evaluation on this card.
    pub runs: Vec<(u32, u32, f32)>,
    /// The gated hidden values of each evaluation, BF16 `[runs, 512]`.
    pub hidden: Vec<u16>,
    /// The shared expert's, BF16 `[rows, 512]`.
    pub shared_hidden: Vec<u16>,
}

/// The expert slots and the tables the host changes between windows.
#[derive(Clone, Copy, Debug)]
pub struct MoeTier<'a> {
    /// The slots, [`SLOT_STRIDE`] bytes each.
    pub slots: &'a DeviceBuffer,
    /// The residency table, `u32 [layers, 256]`.
    pub residency: &'a DeviceBuffer,
    /// The window number, one `u32`, never 0.
    pub window: &'a DeviceBuffer,
    /// This device's address of the mailbox region.
    pub mailboxes: DevicePtr,
    /// The mailbox layout.
    pub layout: MailboxLayout,
    /// Longest wait for the host, in nanoseconds.
    pub timeout_ns: u64,
}

/// What a window passes through the block.
#[derive(Clone, Copy, Debug)]
pub struct MoeWindow {
    /// Block input, BF16 `[rows, 2048]`.
    pub x: DevicePtr,
    /// Block output, BF16 `[rows, 2048]`.
    pub y: DevicePtr,
    /// Mapped host memory for the chosen experts, `u16 [rows, 8]`, or null.
    pub report: DevicePtr,
    /// Where to copy this card's partial sum, FP32 `[rows, 2048]`, or null.
    pub partial: DevicePtr,
    /// Rows, at least 1.
    pub rows: u32,
}

/// One launch of the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Computes the router logits.
    Logits,
    /// Picks each row's experts and their weights.
    Route,
    /// Groups them by expert and posts the misses.
    Plan,
    /// Gate, up and the gated unit of every resident expert and the shared expert.
    GateUp,
    /// Down of the same.
    Down,
    /// Waits for the host if it has to, adds everything up and rounds.
    Combine,
}

impl Stage {
    /// Every stage, in order.
    pub const ALL: [Self; 6] = [
        Self::Logits,
        Self::Route,
        Self::Plan,
        Self::GateUp,
        Self::Down,
        Self::Combine,
    ];
}

/// The expert block's kernels, loaded on one context.
#[derive(Clone, Debug)]
pub struct MoeKernels {
    /// `moe_logits`.
    logits: Function,
    /// `moe_route`.
    route: Function,
    /// `moe_plan`.
    plan: Function,
    /// `moe_gate_up`.
    gate_up: Function,
    /// `moe_down`.
    down: Function,
    /// `moe_combine`.
    combine: Function,
    /// `moe_plan_peer`.
    plan_peer: Function,
    /// `moe_combine_peer`.
    combine_peer: Function,
    /// `moe_tile_expert`.
    tile: Function,
    /// `moe_quantize_fp4`.
    quantize_fp4: Function,
    /// `moe_gate_up_fp4`.
    gate_up_fp4: Function,
    /// `moe_down_fp4`.
    down_fp4: Function,
    /// Whether the card's kernel variant has the FP4 tensor core, which the `_fp4` kernels need.
    fp4_mma: bool,
    /// Most blocks of an expert kernel.
    blocks: u32,
}

impl MoeKernels {
    /// Loads the kernels.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects an image.
    pub fn load(context: &Context) -> Result<Self> {
        let moe = MOE_IMAGE.load(context)?;
        let slots = MOE_SLOTS_IMAGE.load(context)?;
        Ok(Self {
            logits: moe.function("moe_logits")?,
            route: moe.function("moe_route")?,
            plan: moe.function("moe_plan")?,
            gate_up: moe.function("moe_gate_up")?,
            down: moe.function("moe_down")?,
            combine: moe.function("moe_combine")?,
            plan_peer: moe.function("moe_plan_peer")?,
            combine_peer: moe.function("moe_combine_peer")?,
            tile: slots.function("moe_tile_expert")?,
            quantize_fp4: moe.function("moe_quantize_fp4")?,
            gate_up_fp4: moe.function("moe_gate_up_fp4")?,
            down_fp4: moe.function("moe_down_fp4")?,
            fp4_mma: Variant::for_context(context)?.fp4_mma,
            blocks: context.device().sm_count()?.max(1) * BLOCKS_PER_SM,
        })
    }

    /// Checks that the FP4 kernels can run: the card's variant has the FP4 tensor core, and `params` an FP4 scratch.
    ///
    /// # Errors
    ///
    /// Fails if either is missing.
    pub fn check_fp4(&self, params: &MoeParams) -> Result<()> {
        if !self.fp4_mma {
            return Err(KernelError::Invalid {
                kernel: "moe",
                reason: format!(
                    "the FP4 kernels need the FP4 tensor core, which this card's kernels lack; the variants with it \
                     are: {}",
                    crate::arch::fp4_supported()
                ),
            });
        }

        if params.fp4_inputs == 0 || params.fp4_hidden == 0 {
            return Err(KernelError::Invalid {
                kernel: "moe",
                reason: "the FP4 kernels need an FP4 scratch".to_owned(),
            });
        }

        Ok(())
    }

    /// Returns every kernel with the size of its Rust parameter struct.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        let block = size_of::<MoeParams>();
        vec![
            (&self.logits, block),
            (&self.route, block),
            (&self.plan, block),
            (&self.gate_up, block),
            (&self.down, block),
            (&self.combine, block),
            (&self.plan_peer, block),
            (&self.combine_peer, block),
            (&self.tile, size_of::<MoeTileParams>()),
            (&self.quantize_fp4, block),
            (&self.gate_up_fp4, block),
            (&self.down_fp4, block),
        ]
    }

    /// Builds the parameters of one layer for windows of one size. They stay valid for as long as the
    /// buffers do, so they can be built once.
    ///
    /// # Errors
    ///
    /// Fails if the window has no rows or more than the scratch or the mailboxes have room for.
    pub fn params(
        (layer, scratch, tier, window): (&MoeLayer, &MoeScratch, &MoeTier<'_>, &MoeWindow),
    ) -> Result<MoeParams> {
        let capacity = scratch.rows.min(tier.layout.rows());
        if window.rows == 0 || window.rows as usize > capacity {
            return Err(KernelError::Invalid {
                kernel: "moe",
                reason: format!("{} rows is not between 1 and {capacity}", window.rows),
            });
        }

        let index = layer.layer as usize;
        let residency = (index * EXPERTS * 4, EXPERTS * 4);
        if residency.0 + residency.1 > tier.residency.len() {
            return Err(KernelError::Invalid {
                kernel: "moe",
                reason: format!("the residency table has no row for layer {index}"),
            });
        }

        let slot_count = tier.slots.len() / SLOT_STRIDE;
        let dense = layer.buffer.ptr();
        let [gate, up, down] = layer.shared;
        let [
            experts,
            weights,
            resident,
            plan,
            jobs,
            runs,
            hidden,
            outputs,
            shared_hidden,
            shared_output,
            logits,
        ] = scratch.addresses();
        Ok(MoeParams {
            x: window.x.0,
            y: window.y.0,
            router: dense.0,
            shared_gate_weights: gate.tiles().0,
            shared_up_weights: up.tiles().0,
            shared_down_weights: down.tiles().0,
            shared_gate_scales: gate.scales().0,
            shared_up_scales: up.scales().0,
            shared_down_scales: down.scales().0,
            shared_switch: dense.offset(ROUTER_BYTES).0,
            slots: tier.slots.ptr().0,
            residency: tier.residency.ptr().offset(residency.0).0,
            window: tier.window.ptr().0,
            report: window.report.0,
            partial: window.partial.0,
            experts,
            weights,
            resident,
            plan,
            jobs,
            runs,
            hidden,
            outputs,
            shared_hidden,
            shared_output,
            logits,
            fp4_inputs: 0,
            fp4_input_scales: 0,
            fp4_hidden: 0,
            fp4_hidden_scales: 0,
            mailbox: tier.layout.addresses((tier.mailboxes, index)),
            peer: PeerAddresses::default(),
            timeout_ns: tier.timeout_ns,
            rows: window.rows,
            layer: layer.layer,
            slot_count: u32::try_from(slot_count).map_err(|_| CudaError::TooLarge(slot_count))?,
            reserved: 0,
        })
    }

    /// Queues the whole block: logits, route, plan, gate+up, down, combine.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses a launch. A host that does not answer is not an error here: see
    /// [`mailbox::Mailbox::fault`].
    pub fn forward(&self, (stream, params): (&Stream, &MoeParams)) -> Result<()> {
        Stage::ALL
            .into_iter()
            .try_for_each(|stage| self.stage((stream, params, stage)))
    }

    /// Queues one stage of the block, for measuring them apart.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn stage(&self, (stream, params, stage): (&Stream, &MoeParams, Stage)) -> Result<()> {
        let rows = params.rows;
        let (plan, combine) = if params.peer.residency == 0 {
            (&self.plan, &self.combine)
        } else {
            (&self.plan_peer, &self.combine_peer)
        };
        let (function, threads, blocks) = match stage {
            Stage::Logits => (&self.logits, 256, 16 * rows.div_ceil(8)),
            Stage::Route => (&self.route, 256, rows),
            Stage::Plan => (plan, 256, 1),
            Stage::GateUp => (&self.gate_up, 128, self.expert_blocks(rows)),
            Stage::Down => (&self.down, 128, self.expert_blocks(rows)),
            Stage::Combine => (combine, 256, rows),
        };
        let dims = Dims {
            blocks,
            threads,
            shared_bytes: 0,
        };
        Ok(stream.launch((function, dims, params))?)
    }

    /// Queues the whole block with the routed experts on the FP4 tensor core: logits, route, plan, the rounding of
    /// the inputs, gate+up, down, combine. The parameters need a [`MoeFp4Scratch`] attached, and every expert of the
    /// layer the same `input_scale` for gate and up.
    ///
    /// # Errors
    ///
    /// Fails if no FP4 scratch is attached, or the driver refuses a launch.
    pub fn forward_fp4(&self, (stream, params): (&Stream, &MoeParams)) -> Result<()> {
        self.check_fp4(params)?;

        for stage in [Stage::Logits, Stage::Route, Stage::Plan] {
            self.stage((stream, params, stage))?;
        }

        self.experts((stream, params, true))?;
        self.stage((stream, params, Stage::Combine))
    }

    /// Queues the experts of planned parameters, between the plan and the combine: gate+up and down, or with `fp4` the
    /// rounding of the inputs and the FP4 kernels. A peer runs its share of a prompt pass with this too, so that both
    /// cards compute an expert the same way.
    ///
    /// # Errors
    ///
    /// Fails if `fp4` is asked for without an FP4 scratch attached, or the driver refuses a launch.
    pub fn experts(&self, (stream, params, fp4): (&Stream, &MoeParams, bool)) -> Result<()> {
        if !fp4 {
            self.stage((stream, params, Stage::GateUp))?;
            return self.stage((stream, params, Stage::Down));
        }

        self.check_fp4(params)?;

        let dims = |blocks| Dims {
            blocks,
            threads: 128,
            shared_bytes: 0,
        };
        let rows = params.rows;
        let runs = (rows * 8).min(self.blocks);
        stream.launch((&self.quantize_fp4, dims(runs), params))?;
        stream.launch((&self.gate_up_fp4, dims(self.expert_blocks(rows)), params))?;
        Ok(stream.launch((&self.down_fp4, dims(self.expert_blocks(rows)), params))?)
    }

    /// The grid of an expert kernel: enough for every unit the window could have, but no more than fit
    /// on the card at once.
    fn expert_blocks(&self, rows: u32) -> u32 {
        (rows * 8 + rows.div_ceil(8))
            .saturating_mul(JOB_UNITS)
            .min(self.blocks)
    }

    /// Queues rearranging an expert from the pack's payload, in device memory, into a slot.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn tile_expert(&self, (stream, params): (&Stream, &MoeTileParams)) -> Result<()> {
        // 12,288 steps of 36 words in 288 threads, and one more block for the scalars.
        let dims = Dims {
            blocks: 1537,
            threads: 288,
            shared_bytes: 0,
        };
        Ok(stream.launch((&self.tile, dims, params))?)
    }
}

#[cfg(test)]
mod tests {
    use super::{SLOT_SCALARS, SLOT_STRIDE, tile_bf16};
    use gravel_model::pack;

    mod slot_layout {
        use super::{SLOT_SCALARS, SLOT_STRIDE, pack};

        #[test]
        fn has_the_packs_stride_and_scalar_offset() {
            assert_eq!(SLOT_STRIDE, pack::EXPERT_STRIDE);
            assert_eq!(SLOT_SCALARS, pack::EXPERT_PAYLOAD_BYTES);
            assert_eq!(SLOT_SCALARS, pack::Projection::Gate.scalars_offset());
        }
    }

    mod tile_bf16_layout {
        use super::tile_bf16;

        #[test]
        fn places_each_value_where_the_kernel_reads_it() {
            let cols = 64;
            let weights: Vec<u8> = (0..32u16 * 64).flat_map(u16::to_le_bytes).collect();
            let tiled = tile_bf16((&weights, cols));
            let value = |at: usize| u16::from_le_bytes([tiled[at], tiled[at + 1]]);
            // Tile 1, step 2, thread 6: group 1, x 2, so rows 18 and 19 from column 40.
            let at = ((4 + 2) * 32 + 6) * 16;
            assert_eq!([value(at), value(at + 2)], [18 * 64 + 40, 18 * 64 + 41]);
            assert_eq!([value(at + 4), value(at + 6)], [19 * 64 + 40, 19 * 64 + 41]);
            assert_eq!(
                [value(at + 8), value(at + 12)],
                [18 * 64 + 42, 19 * 64 + 42]
            );
        }
    }
}
