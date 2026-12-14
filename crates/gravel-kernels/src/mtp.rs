//! The MTP drafter: the checkpoint's own extra layer. See `docs/spec/drafting.md`.
//!
//! The layer is one QSA layer with experts, so it runs on the kernels of the target. Only its input is made here.
//!
//! - [`MtpKernels::follow`] makes the cells of committed positions. Those depend only on the layer's input, so neither
//!   attention nor experts run.
//! - [`MtpKernels::step`] runs the layer for one row and leaves its logits. The next step of a chain starts from the streams
//!   that this one leaves.
//!
//! Cell `i` belongs to the target's streams at position `i` and the token at `i + 1`. A step writes its cell like any QSA
//! window, and a later write replaces it. Every expert is on the card, rounded to NVFP4, so a step never waits for the host.
//!
//! Cells are rotated by the rotary positions that the caller gives, in time, rows and columns, as the target's are with
//! images. The embedding of the token after a row can be replaced by a row of the caller's, which is what an image's tokens
//! have in the target's input.

use gravel_sys::cuda::{
    Context, DeviceBuffer, DevicePtr, Dims, Function, MappedHost, Module, Stream,
};

use crate::dense::{
    Activations, DenseKernels, Linear, LinearShape, Output, Product, RowRange, Uploader,
    WeightFormat,
};
use crate::head::{HeadKernels, Logits, logits_bytes};
use crate::hyper::{HyperKernels, HyperWeights, Read, Residual, scratch_bytes};
use crate::moe::mailbox::MailboxLayout;
use crate::moe::{
    MoeKernels, MoeLayer, MoeScratch, MoeTier, MoeUpload, MoeWeights, MoeWindow, SLOT_STRIDE,
};
use crate::params::moe::{MoeParams, MoeTileParams};
use crate::params::mtp::{MtpFuseParams, MtpKeepParams, MtpNormParams};
use crate::qsa::{self, NO_PLACE, QsaKernels, Stage};
use crate::{KernelError, Result};

/// The compiled kernels.
const MTP_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mtp.cubin"));

/// Values of a stream.
const HIDDEN: usize = 2048;
/// Values of one row's streams.
const WIDTH: usize = 4 * HIDDEN;
/// Bytes of one row's streams, BF16.
pub const STREAM_BYTES: usize = WIDTH * 2;
/// Experts of the layer.
pub const EXPERTS: usize = 256;
/// The most rows [`MtpKernels::follow`] takes at once: the dense kernels see four streams of each.
pub const MAX_FOLLOW: usize = 256;
/// Nanoseconds that a step waits for a missing expert. None is missing.
const MISS_LIMIT_NS: u64 = 1_000_000;

/// The shape of both input projections.
const PROJECTION: LinearShape = LinearShape {
    rows: 2048,
    cols: 2048,
};

/// Builds an error of this family.
fn invalid(reason: String) -> KernelError {
    KernelError::Invalid {
        kernel: "mtp",
        reason,
    }
}

/// A count far below the limit of `u32`.
#[expect(clippy::cast_possible_truncation, reason = "counts stay below 2^20")]
const fn small(value: usize) -> u32 {
    value as u32
}

/// Reads a tensor of the checkpoint by its name, as little-endian BF16.
pub type ReadTensor<'a> = dyn Fn(&str) -> std::result::Result<Vec<u8>, String> + 'a;

/// Reads a routed expert by its number, rounded to NVFP4, in the pack's layout.
pub type ReadExpert<'a> = dyn Fn(usize) -> std::result::Result<Vec<u8>, String> + 'a;

/// What an upload needs besides the tensors.
#[derive(Clone, Copy, Debug)]
pub struct MtpUpload<'a> {
    /// The card.
    pub context: &'a Context,
    /// A stream for the conversion.
    pub stream: &'a Stream,
    /// The converter.
    pub uploader: &'a Uploader,
    /// The format of every linear layer but the router.
    pub format: WeightFormat,
}

/// The drafter's weights on a card, without the embedding and the head.
#[derive(Debug)]
pub struct MtpWeights {
    /// `fc_embedding`.
    token_projection: Linear,
    /// `fc_hidden`.
    stream_projection: Linear,
    /// Around attention, around the experts, and the final mixer.
    mixes: [HyperWeights; 3],
    /// The memory of all of those, and after it the two input norms: `pre_fc_norm_hidden`, `pre_fc_norm_embedding`.
    memory: DeviceBuffer,
    /// Where the norms start in it.
    norms: usize,
    /// Attention.
    attention: qsa::Layer,
    /// The router and the shared expert.
    experts: MoeLayer,
    /// The routed experts, in slots.
    slots: DeviceBuffer,
    /// The residency table: expert `e` is in slot `e`.
    table: DeviceBuffer,
}

/// The shape of a mix's `down`.
const fn down_shape(index: usize) -> LinearShape {
    if index == 2 {
        HyperWeights::DOWN_OF_MIXER
    } else {
        HyperWeights::DOWN_AND_INJECT
    }
}

/// The names of the mixes.
const MIXES: [&str; 3] = [
    "layers.0.attn_hyper_connection",
    "layers.0.mlp_hyper_connection",
    "hyper_connection_mixer",
];

impl MtpWeights {
    /// Bytes of the projections, the mixes and the norms.
    fn memory_bytes(format: WeightFormat) -> usize {
        2 * PROJECTION.device_bytes(format)
            + (0..3)
                .map(|index| {
                    down_shape(index).device_bytes(format)
                        + HyperWeights::UP.device_bytes(format)
                        + WIDTH * 2
                })
                .sum::<usize>()
            + (WIDTH + HIDDEN) * 2
    }

    /// Device bytes of the weights.
    #[must_use]
    pub fn bytes(format: WeightFormat) -> usize {
        let linear = |rows, cols| LinearShape { rows, cols }.device_bytes(format);
        let attention = linear(9856, 2048) + linear(2048, 4096) + (2 * 256 + 2 * 128) * 2;
        let experts = (256 + 1) * HIDDEN * 2 + 2 * linear(512, 2048) + linear(2048, 512);
        Self::memory_bytes(format) + attention + experts + EXPERTS * (SLOT_STRIDE + 4)
    }

    /// Reads and uploads them. `read_expert` gives an expert in the pack's layout.
    ///
    /// # Errors
    ///
    /// Fails if a tensor is missing or has the wrong size, or the card has no room.
    pub fn upload(
        (to, kernels, read, read_expert): (
            &MtpUpload<'_>,
            &MtpKernels,
            &ReadTensor<'_>,
            &ReadExpert<'_>,
        ),
    ) -> Result<Self> {
        let format = to.format;
        let memory = to.context.alloc(Self::memory_bytes(format))?;
        let mut next = memory.ptr();
        let mut place = |bytes: usize| {
            let at = next;
            next = next.offset(bytes);
            at
        };
        let token_projection =
            Linear::at((place(PROJECTION.device_bytes(format)), PROJECTION, format))?;
        let stream_projection =
            Linear::at((place(PROJECTION.device_bytes(format)), PROJECTION, format))?;
        let mut mixes = Vec::with_capacity(3);
        for (index, name) in MIXES.into_iter().enumerate() {
            let shape = down_shape(index);
            let down = Linear::at((place(shape.device_bytes(format)), shape, format))?;
            let up_shape = HyperWeights::UP;
            let up = Linear::at((place(up_shape.device_bytes(format)), up_shape, format))?;
            let norm = place(WIDTH * 2);
            let tensor = |suffix: &str| named((read, &format!("{name}.{suffix}.weight")));
            store((to, down, 0, &tensor("input_mix_weight_down")?))?;
            store((to, up, 0, &tensor("input_mix_weight_up")?))?;
            if index < 2 {
                store((to, down, 256, &tensor("block_inject_weight")?))?;
            }

            let offset = usize::try_from(norm.0 - memory.ptr().0).unwrap_or(usize::MAX);
            write((&memory, offset, WIDTH, &tensor("hc_norm")?))?;
            mixes.push(HyperWeights::new((down, up, norm))?);
        }

        let mixes = <[HyperWeights; 3]>::try_from(mixes)
            .map_err(|_| invalid("the layer has three mixes".to_owned()))?;
        let norms = Self::memory_bytes(format) - (WIDTH + HIDDEN) * 2;
        store((
            to,
            token_projection,
            0,
            &named((read, "fc_embedding.weight"))?,
        ))?;
        store((
            to,
            stream_projection,
            0,
            &named((read, "fc_hidden.weight"))?,
        ))?;
        let hidden = named((read, "pre_fc_norm_hidden.weight"))?;
        write((&memory, norms, WIDTH, &hidden))?;
        let embedding = named((read, "pre_fc_norm_embedding.weight"))?;
        write((&memory, norms + WIDTH * 2, HIDDEN, &embedding))?;
        Ok(Self {
            token_projection,
            stream_projection,
            mixes,
            memory,
            norms,
            attention: attention((to, read))?,
            experts: router((to, read))?,
            slots: routed((to, kernels, read_expert))?,
            table: {
                let table = to.context.alloc(EXPERTS * 4)?;
                table.write((0, (0..small(EXPERTS)).collect::<Vec<u32>>().as_slice()))?;
                table
            },
        })
    }

    /// `pre_fc_norm_hidden`, `[4, 2048]`.
    fn stream_norm(&self) -> DevicePtr {
        self.memory.ptr().offset(self.norms)
    }

    /// `pre_fc_norm_embedding`, `[2048]`.
    fn token_norm(&self) -> DevicePtr {
        self.stream_norm().offset(WIDTH * 2)
    }
}

/// Reads an MTP tensor.
fn named((read, name): (&ReadTensor<'_>, &str)) -> Result<Vec<u8>> {
    read(&format!("mtp.{name}")).map_err(invalid)
}

/// Stores rows in a weight.
fn store((to, weight, first_row, bytes): (&MtpUpload<'_>, Linear, u32, &[u8])) -> Result<()> {
    let range = RowRange {
        weight,
        first_row,
        bytes,
    };
    to.uploader.upload((to.stream, &range))
}

/// Writes a small tensor of `values` values.
fn write((memory, offset, values, bytes): (&DeviceBuffer, usize, usize, &[u8])) -> Result<()> {
    if bytes.len() == values * 2 {
        return Ok(memory.write((offset, bytes))?);
    }

    Err(invalid(format!(
        "a norm has {} bytes, expected {}",
        bytes.len(),
        values * 2
    )))
}

/// Uploads the attention block.
fn attention((to, read): (&MtpUpload<'_>, &ReadTensor<'_>)) -> Result<qsa::Layer> {
    let tensor = |suffix: &str| named((read, &format!("layers.0.self_attn.{suffix}.weight")));
    let tensors = qsa::Tensors {
        q_proj: &tensor("q_proj")?,
        k_proj: &tensor("k_proj")?,
        v_proj: &tensor("v_proj")?,
        index_qk_proj: &tensor("indexer.index_qk_proj")?,
        o_proj: &tensor("o_proj")?,
        q_norm: &tensor("q_norm")?,
        k_norm: &tensor("k_norm")?,
        index_q_norm: &tensor("indexer.q_layernorm")?,
        index_k_norm: &tensor("indexer.k_layernorm")?,
    };
    let target = qsa::Target {
        context: to.context,
        stream: to.stream,
        uploader: to.uploader,
        format: to.format,
    };
    qsa::Layer::upload((&target, &tensors))
}

/// Uploads the router and the shared expert.
fn router((to, read): (&MtpUpload<'_>, &ReadTensor<'_>)) -> Result<MoeLayer> {
    let tensor = |suffix: &str| named((read, &format!("layers.0.mlp.{suffix}.weight")));
    let weights = MoeWeights {
        router: &tensor("gate")?,
        shared_gate: &tensor("shared_expert.gate_proj")?,
        shared_up: &tensor("shared_expert.up_proj")?,
        shared_down: &tensor("shared_expert.down_proj")?,
        shared_switch: &tensor("shared_expert_gate")?,
    };
    let upload = MoeUpload {
        context: to.context,
        stream: to.stream,
        uploader: to.uploader,
        format: to.format,
    };
    MoeLayer::upload_as(&upload, (0, &weights))
}

/// Uploads the routed experts into slots.
fn routed(
    (to, kernels, read_expert): (&MtpUpload<'_>, &MtpKernels, &ReadExpert<'_>),
) -> Result<DeviceBuffer> {
    let slots = to.context.alloc(EXPERTS * SLOT_STRIDE)?;
    let payload = to.context.alloc(SLOT_STRIDE)?;
    for expert in 0..EXPERTS {
        let bytes = read_expert(expert).map_err(invalid)?;
        if bytes.len() != SLOT_STRIDE {
            return Err(invalid(format!(
                "expert {expert} has {} bytes",
                bytes.len()
            )));
        }

        payload.write((0, bytes.as_slice()))?;
        let params = MoeTileParams {
            payload: payload.ptr().0,
            slot: slots.ptr().offset(expert * SLOT_STRIDE).0,
        };
        kernels.moe.tile_expert((to.stream, &params))?;
        to.stream.sync()?;
    }

    Ok(slots)
}

/// What one sequence keeps.
#[derive(Debug)]
pub struct MtpState {
    /// The layer's cells and indexer keys.
    cells: qsa::State,
    /// The target's streams of the last position followed, BF16 `[4, 2048]`, which the first step starts from.
    last: DeviceBuffer,
}

/// Steps that a chain can have.
pub const MAX_STEPS: usize = 7;

impl MtpState {
    /// Positions that a sequence of `context` tokens needs cells for: a chain writes some past the last token.
    fn capacity(context: usize) -> usize {
        (context + MAX_STEPS).next_multiple_of(64)
    }

    /// Device bytes of one.
    #[must_use]
    pub fn bytes(context: usize) -> usize {
        Self::capacity(context) * (2 * 1024 + 64) + qsa::RAW_RING * 256 + STREAM_BYTES
    }

    /// Allocates one for a sequence of up to `context` tokens.
    ///
    /// # Errors
    ///
    /// Fails if the card has no room.
    pub fn new((context, tokens): (&Context, usize)) -> Result<Self> {
        Ok(Self {
            cells: qsa::State::alloc((context, Self::capacity(tokens)))?,
            last: context.alloc(STREAM_BYTES)?,
        })
    }
}

/// The buffers that sequences share.
#[derive(Debug)]
pub struct MtpWorkspace {
    /// `u32`: the window number 1, then each step's cell, then the cell of the first row followed.
    words: DeviceBuffer,
    /// Rotary positions: those of a chain's cells from [`PLACES_BEFORE`] before its first, then those of the rows followed
    /// from [`PLACES_BEFORE`] before the first.
    places: DeviceBuffer,
    /// The tokens followed, `u32 [256]`.
    followed: DeviceBuffer,
    /// Normalized embeddings, then their projections, BF16 `[rows, 2048]` each.
    tokens: DeviceBuffer,
    /// Normalized streams, BF16 `[rows, 4, 2048]`.
    normed: DeviceBuffer,
    /// The layer's input, and after a step its output, BF16 `[rows, 4, 2048]`.
    streams: DeviceBuffer,
    /// A block's input, BF16 `[rows, 2048]`.
    mixed: DeviceBuffer,
    /// A block's injection weights, BF16 `[rows, 4]`.
    injection: DeviceBuffer,
    /// A block's output, BF16 `[rows, 2048]`.
    output: DeviceBuffer,
    /// Scratch of the mixes.
    hyper: DeviceBuffer,
    /// Scratch of attention.
    attention: qsa::Workspace,
    /// Scratch of the experts.
    experts: MoeScratch,
    /// Where misses would go.
    misses: MappedHost,
    /// BF16 `[248320]`.
    logits: DeviceBuffer,
    /// The most rows followed at once.
    rows: usize,
    /// Positions that windows are launched for.
    capacity: usize,
}

/// Place of the first step's cell in [`MtpWorkspace::words`].
const STEP_WORD: usize = 1;
/// Place of the followed rows' first cell.
const FOLLOW_WORD: usize = STEP_WORD + MAX_STEPS;
/// Cells before a window whose rotary positions it needs: an indexer group that it completes is rotated by the position of its
/// first cell.
pub const PLACES_BEFORE: usize = 3;
/// Rotary positions of a chain: [`PLACES_BEFORE`] cells, then one for each step.
pub const CHAIN_PLACES: usize = PLACES_BEFORE + MAX_STEPS;
/// Bytes of one [`Place`].
const PLACE_BYTES: usize = size_of::<Place>();

/// A cell's rotary position in time, rows and columns, which are equal for text, or [`NO_PLACE`] for a cell before the
/// first. Only differences of positions matter, so any amount that is the same on all three axes may be taken off.
pub type Place = [u32; 3];

/// Rows that stand in for the embeddings of the tokens after some of the rows followed: those of an image's tokens.
#[derive(Clone, Copy, Debug)]
pub struct InputRows<'a> {
    /// The first row followed whose next token they stand for.
    pub first: usize,
    /// BF16 bits, `[rows, 2048]`.
    pub rows: &'a [u16],
}

impl MtpWorkspace {
    /// Device bytes of one, for sequences of up to `context` tokens and `rows` rows followed at once.
    #[must_use]
    pub fn bytes((context, rows): (usize, usize)) -> usize {
        let capacity = MtpState::capacity(context);
        let row = (2 * HIDDEN + 2 * WIDTH + 2 * HIDDEN + 4) * 2 + 4;
        // Attention's scratch, as the engine's plan counts it.
        let attention = 4_230_000 + rows * 39_300 + rows.min(64) * capacity;
        rows * row
            + (CHAIN_PLACES + PLACES_BEFORE + rows) * PLACE_BYTES
            + scratch_bytes(small(rows))
            + attention
            + 100_000
            + logits_bytes(1)
            + (FOLLOW_WORD + 1) * 4
    }

    /// Allocates one.
    ///
    /// # Errors
    ///
    /// Fails if `rows` is 0 or above [`MAX_FOLLOW`], or the card has no room.
    pub fn new((context, tokens, rows): (&Context, usize, usize)) -> Result<Self> {
        if rows == 0 || rows > MAX_FOLLOW {
            return Err(invalid(format!("{rows} rows is not 1 to {MAX_FOLLOW}")));
        }

        let words = context.alloc((FOLLOW_WORD + 1) * 4)?;
        words.write((0, [1u32].as_slice()))?;
        let layout = MailboxLayout::new(1);
        let misses = context.alloc_mapped_host(layout.stride())?;
        misses
            .view()
            .write((0, vec![0u8; layout.stride()].as_slice()))?;
        let capacity = MtpState::capacity(tokens);
        Ok(Self {
            words,
            places: context.alloc((CHAIN_PLACES + PLACES_BEFORE + rows) * PLACE_BYTES)?,
            followed: context.alloc(rows * 4)?,
            tokens: context.alloc(rows * 2 * HIDDEN * 2)?,
            normed: context.alloc(rows * STREAM_BYTES)?,
            streams: context.alloc(rows * STREAM_BYTES)?,
            mixed: context.alloc(rows * HIDDEN * 2)?,
            injection: context.alloc(rows * 8)?,
            output: context.alloc(rows * HIDDEN * 2)?,
            hyper: context.alloc(scratch_bytes(small(rows)))?,
            attention: qsa::Workspace::alloc((
                context,
                qsa::Limits {
                    rows,
                    context: capacity,
                },
            ))?,
            experts: MoeScratch::new(context, 1)?,
            misses,
            logits: context.alloc(logits_bytes(1))?,
            rows,
            capacity,
        })
    }

    /// Where a step leaves its logits, BF16 `[248320]`.
    #[must_use]
    pub fn logits(&self) -> DevicePtr {
        self.logits.ptr()
    }

    /// Queues the cells that the steps of a chain belong to, `first` and those after it, and their rotary positions: those of
    /// the [`PLACES_BEFORE`] cells before `first`, then one for each step.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn begin(
        (stream, workspace, (first, places)): (&Stream, &Self, (u32, &[Place; CHAIN_PLACES])),
    ) -> Result<()> {
        let cells: Vec<u32> = (0..small(MAX_STEPS)).map(|step| first + step).collect();
        stream.write((&workspace.words, STEP_WORD * 4, cells.as_slice()))?;
        Ok(stream.write((&workspace.places, 0, places.as_slice()))?)
    }

    /// The rotary positions of a chain's step `index` and the cells before it.
    fn step_places(&self, index: usize) -> DevicePtr {
        self.places.ptr().offset(index * PLACE_BYTES)
    }

    /// The rotary positions of the rows followed and the cells before them.
    fn follow_places(&self) -> DevicePtr {
        self.places.ptr().offset(CHAIN_PLACES * PLACE_BYTES)
    }

    /// Reads the streams that the last step left and what the head read, BF16 bits `[8192]` and `[2048]`, for checks. The
    /// stream must be idle.
    ///
    /// # Errors
    ///
    /// Fails if a copy fails.
    pub fn read_step(&self) -> Result<(Vec<u16>, Vec<u16>)> {
        let (mut streams, mut hidden) = (vec![0; WIDTH], vec![0; HIDDEN]);
        self.streams.read((0, streams.as_mut_slice()))?;
        self.mixed.read((0, hidden.as_mut_slice()))?;
        Ok((streams, hidden))
    }
}

/// Committed positions to make cells of.
#[derive(Clone, Copy, Debug)]
pub struct Follow<'a> {
    /// The weights.
    pub weights: &'a MtpWeights,
    /// The sequence.
    pub state: &'a MtpState,
    /// The buffers.
    pub workspace: &'a MtpWorkspace,
    /// The target's embedding, BF16 `[248320, 2048]`.
    pub embedding: DevicePtr,
    /// The streams that the target's last layer left, BF16 `[rows, 4, 2048]`.
    pub streams: DevicePtr,
    /// The token after each row.
    pub next: &'a [u32],
    /// What stands in for the embeddings of some of those tokens, in order and within the rows.
    pub images: &'a [InputRows<'a>],
    /// The rotary positions of the [`PLACES_BEFORE`] cells before the first row's and of each row's: `rows + 3`.
    pub places: &'a [Place],
    /// The first row's cell.
    pub cell: u32,
}

/// What the layer's input is made of.
#[derive(Clone, Copy, Debug)]
struct Input<'a> {
    /// The target's embedding.
    embedding: DevicePtr,
    /// BF16 streams, `[rows, 4, 2048]`.
    streams: DevicePtr,
    /// The tokens after them, `u32 [rows]`.
    ids: DevicePtr,
    /// What stands in for the embeddings of some of those tokens.
    images: &'a [InputRows<'a>],
    /// Rows.
    rows: usize,
}

/// One step of a chain.
#[derive(Clone, Copy, Debug)]
pub struct Step<'a> {
    /// The weights.
    pub weights: &'a MtpWeights,
    /// The sequence.
    pub state: &'a MtpState,
    /// The buffers, with the cells from [`MtpWorkspace::begin`].
    pub workspace: &'a MtpWorkspace,
    /// The target's embedding.
    pub embedding: DevicePtr,
    /// The target's output head.
    pub head: Linear,
    /// The token that the step runs, one `u32` in device memory.
    pub token: DevicePtr,
    /// The step's number, from 0. The first starts from the target's streams and the others from those of the one before.
    pub index: usize,
}

/// The kernels that the drafter shares with the target, and its own, loaded on one context.
#[derive(Clone, Debug)]
pub struct MtpKernels {
    /// The linear layers.
    dense: DenseKernels,
    /// The head.
    head: HeadKernels,
    /// The mixes.
    hyper: HyperKernels,
    /// Attention.
    attention: QsaKernels,
    /// Experts.
    moe: MoeKernels,
    /// `mtp_norm`.
    norm: Function,
    /// `mtp_fuse`.
    fuse: Function,
    /// `mtp_keep`.
    keep: Function,
}

/// Launch dimensions.
fn dims(blocks: usize) -> Dims {
    Dims {
        blocks: small(blocks),
        threads: 256,
        shared_bytes: 0,
    }
}

impl MtpKernels {
    /// Loads them, with the linear layers and the head already loaded on the same context.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects an image or a kernel is missing.
    pub fn load((context, dense, head): (&Context, &DenseKernels, &HeadKernels)) -> Result<Self> {
        let module = Module::load(context, MTP_IMAGE)?;
        Ok(Self {
            dense: dense.clone(),
            head: head.clone(),
            hyper: HyperKernels::load(context)?,
            attention: QsaKernels::load(context)?,
            moe: MoeKernels::load(context)?,
            norm: module.function("mtp_norm")?,
            fuse: module.function("mtp_fuse")?,
            keep: module.function("mtp_keep")?,
        })
    }

    /// The drafter's own kernels with the sizes of their Rust parameter structs.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        vec![
            (&self.norm, size_of::<MtpNormParams>()),
            (&self.fuse, size_of::<MtpFuseParams>()),
            (&self.keep, size_of::<MtpKeepParams>()),
        ]
    }

    /// Queues a product with BF16 on both sides.
    fn product(
        &self,
        (stream, weight, (from, to), tokens): (&Stream, Linear, (DevicePtr, DevicePtr), usize),
    ) -> Result<()> {
        let product = Product {
            weight,
            inputs: Activations::Bf16(from),
            output: Output::Bf16(to),
            tokens: small(tokens),
        };
        self.dense.product((stream, &product))
    }

    /// Queues the layer's input from streams and the tokens after them, into the workspace's streams.
    fn fuse(
        &self,
        (stream, (weights, workspace), input): (&Stream, (&MtpWeights, &MtpWorkspace), Input<'_>),
    ) -> Result<()> {
        let Input {
            embedding,
            streams,
            ids,
            images,
            rows,
        } = input;
        let tokens = workspace.tokens.ptr();
        let projected = tokens.offset(workspace.rows * HIDDEN * 2);
        let params = MtpNormParams {
            input: embedding.0,
            ids: ids.0,
            weight: weights.token_norm().0,
            output: tokens.0,
            groups: 1,
            reserved: 0,
        };
        stream.launch((&self.norm, dims(rows), &params))?;
        // An image's rows replace what its tokens' embeddings gave. They wait where the projections go next.
        for image in images {
            let at = image.first * HIDDEN * 2;
            let staged = workspace.rows * HIDDEN * 2 + at;
            stream.write((&workspace.tokens, staged, image.rows))?;
            let params = MtpNormParams {
                input: projected.offset(at).0,
                ids: 0,
                weight: weights.token_norm().0,
                output: tokens.offset(at).0,
                groups: 1,
                reserved: 0,
            };
            stream.launch((&self.norm, dims(image.rows.len() / HIDDEN), &params))?;
        }

        self.product((stream, weights.token_projection, (tokens, projected), rows))?;
        let normed = workspace.normed.ptr();
        let params = MtpNormParams {
            input: streams.0,
            ids: 0,
            weight: weights.stream_norm().0,
            output: normed.0,
            groups: 4,
            reserved: 0,
        };
        stream.launch((&self.norm, dims(rows * 4), &params))?;
        let fused = workspace.streams.ptr();
        self.product((stream, weights.stream_projection, (normed, fused), rows * 4))?;
        let params = MtpFuseParams {
            tokens: projected.0,
            streams: fused.0,
        };
        Ok(stream.launch((&self.fuse, dims(rows * 4), &params))?)
    }

    /// Queues one of the mixes.
    fn read(
        &self,
        (stream, (weights, workspace), (index, rows)): (
            &Stream,
            (&MtpWeights, &MtpWorkspace),
            (usize, usize),
        ),
    ) -> Result<()> {
        let pending = (index > 0).then(|| Residual {
            output: workspace.output.ptr(),
            injection: workspace.injection.ptr(),
        });
        let read = Read {
            weights: weights.mixes[index],
            streams: workspace.streams.ptr(),
            pending,
            mixed: workspace.mixed.ptr(),
            injection: workspace.injection.ptr(),
            scratch: workspace.hyper.ptr(),
            tokens: small(rows),
        };
        self.hyper.read((stream, &read))
    }

    /// The attention window of some rows, whose first cell is in a word.
    fn window<'a>(
        (weights, state, workspace): (&'a MtpWeights, &'a MtpState, &'a MtpWorkspace),
        (word, rows): (usize, usize),
    ) -> qsa::Window<'a> {
        qsa::Window {
            layer: &weights.attention,
            state: &state.cells,
            workspace: &workspace.attention,
            position: workspace.words.ptr().offset(word * 4),
            rows,
            bound: workspace.capacity,
            input: workspace.mixed.ptr(),
            output: workspace.output.ptr(),
        }
    }

    /// Queues the cells of committed positions, and keeps the last row's streams for [`Self::step`].
    ///
    /// # Errors
    ///
    /// Fails if the rows do not fit the workspace or the driver refuses.
    pub fn follow(&self, (stream, follow): (&Stream, &Follow<'_>)) -> Result<()> {
        let Follow {
            weights,
            state,
            workspace,
            embedding,
            streams,
            next,
            images,
            places,
            cell,
        } = *follow;
        let rows = next.len();
        if rows == 0 || rows > workspace.rows || cell as usize + rows > workspace.capacity {
            return Err(invalid(format!(
                "{rows} rows at cell {cell}, the workspace takes {} and {} cells",
                workspace.rows, workspace.capacity
            )));
        }

        check_follow((rows, images, places))?;
        stream.write((&workspace.followed, 0, next))?;
        stream.write((&workspace.words, FOLLOW_WORD * 4, [cell].as_slice()))?;
        stream.write((&workspace.places, CHAIN_PLACES * PLACE_BYTES, places))?;
        let ids = workspace.followed.ptr();
        let input = Input {
            embedding,
            streams,
            ids,
            images,
            rows,
        };
        self.fuse((stream, (weights, workspace), input))?;
        self.read((stream, (weights, workspace), (0, rows)))?;
        let window = Self::window((weights, state, workspace), (FOLLOW_WORD, rows));
        self.attention
            .rotations_at((stream, &window, workspace.follow_places()))?;
        self.attention.stage((stream, &window, Stage::Project))?;
        self.attention.stage((stream, &window, Stage::Prepare))?;
        let params = MtpKeepParams {
            from: streams.offset((rows - 1) * STREAM_BYTES).0,
            to: state.last.ptr().0,
        };
        Ok(stream.launch((&self.keep, dims(1), &params))?)
    }

    /// The parameters of the expert block.
    fn expert_params(
        (context, weights, workspace): (&Context, &MtpWeights, &MtpWorkspace),
    ) -> Result<MoeParams> {
        let tier = MoeTier {
            slots: &weights.slots,
            residency: &weights.table,
            window: &workspace.words,
            mailboxes: context.device_pointer(workspace.misses.view())?,
            layout: MailboxLayout::new(1),
            timeout_ns: MISS_LIMIT_NS,
        };
        let window = MoeWindow {
            x: workspace.mixed.ptr(),
            y: workspace.output.ptr(),
            report: DevicePtr::NULL,
            partial: DevicePtr::NULL,
            rows: 1,
        };
        MoeKernels::params((&weights.experts, &workspace.experts, &tier, &window))
    }

    /// Queues one step: the layer, its mixer and the head. Nothing in it changes from chain to chain but device memory, so it
    /// can be captured.
    ///
    /// # Errors
    ///
    /// Fails if the step's number is too high or the driver refuses.
    pub fn step(&self, (context, stream, step): (&Context, &Stream, &Step<'_>)) -> Result<()> {
        let Step {
            weights,
            state,
            workspace,
            embedding,
            head,
            token,
            index,
        } = *step;
        if index >= MAX_STEPS {
            return Err(invalid(format!("step {index} of at most {MAX_STEPS}")));
        }

        let streams = match index {
            0 => state.last.ptr(),
            _ => workspace.streams.ptr(),
        };
        let input = Input {
            embedding,
            streams,
            ids: token,
            images: &[],
            rows: 1,
        };
        self.fuse((stream, (weights, workspace), input))?;
        self.read((stream, (weights, workspace), (0, 1)))?;
        let window = Self::window((weights, state, workspace), (STEP_WORD + index, 1));
        self.attention
            .rotations_at((stream, &window, workspace.step_places(index)))?;
        self.attention.forward((stream, &window))?;
        self.read((stream, (weights, workspace), (1, 1)))?;
        let params = Self::expert_params((context, weights, workspace))?;
        self.moe.forward((stream, &params))?;
        self.read((stream, (weights, workspace), (2, 1)))?;
        let logits = Logits {
            head,
            hidden: workspace.mixed.ptr(),
            logits: workspace.logits.ptr(),
            rows: 1,
        };
        self.head.logits((stream, &logits))
    }
}

/// Refuses rotary positions or rows of images that do not fit the rows followed.
fn check_follow((rows, images, places): (usize, &[InputRows<'_>], &[Place])) -> Result<()> {
    if places.len() != rows + PLACES_BEFORE {
        return Err(invalid(format!(
            "{} rotary positions for {rows} rows, expected {}",
            places.len(),
            rows + PLACES_BEFORE
        )));
    }

    let mut end = 0;
    for image in images {
        let count = image.rows.len() / HIDDEN;
        if image.first < end || count == 0 || image.rows.len() % HIDDEN != 0 {
            return Err(invalid(
                "rows of images overlap, are empty or are not whole".to_owned(),
            ));
        }

        end = image.first + count;
    }

    if end > rows {
        return Err(invalid(format!("rows of images reach row {end} of {rows}")));
    }

    Ok(())
}

/// The rotary positions that a window of `count` cells from cell `first` needs: those of cells `first - 3` to
/// `first + count - 1`, from `place` of a cell. Those before cell 0 are [`NO_PLACE`].
#[must_use]
pub fn places_from((first, count, place): (usize, usize, &dyn Fn(usize) -> Place)) -> Vec<Place> {
    (first..first + count + PLACES_BEFORE)
        .map(|shifted| {
            shifted
                .checked_sub(PLACES_BEFORE)
                .map_or([NO_PLACE; 3], place)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    mod check_follow {
        use super::super::{HIDDEN, InputRows, check_follow};

        #[test]
        fn takes_whole_rows_of_images_in_order_and_within_the_rows() {
            let row = vec![0u16; 2 * HIDDEN];
            let places = vec![[0; 3]; 7];
            let image = |first| InputRows { first, rows: &row };
            assert!(check_follow((4, &[image(0), image(2)], &places)).is_ok());
            assert!(check_follow((4, &[image(3)], &places)).is_err());
            assert!(check_follow((4, &[image(2), image(1)], &places)).is_err());
            assert!(check_follow((4, &[], &places[1..])).is_err());
            let torn = InputRows {
                first: 0,
                rows: &row[1..],
            };
            assert!(check_follow((4, &[torn], &places)).is_err());
        }
    }

    mod places_from {
        use super::super::{NO_PLACE, places_from};

        #[test]
        fn starts_three_cells_early_and_marks_those_before_the_first() {
            let place = |cell: usize| [u32::try_from(cell).unwrap_or(0); 3];
            let at_one = places_from((1, 2, &place));
            assert_eq!(
                at_one,
                [[NO_PLACE; 3], [NO_PLACE; 3], [0; 3], [1; 3], [2; 3]]
            );
            let later = places_from((10, 1, &place));
            assert_eq!(later, [[7; 3], [8; 3], [9; 3], [10; 3]]);
        }
    }

    mod bytes {
        use super::super::{MtpState, MtpWeights, MtpWorkspace, WeightFormat};

        #[test]
        fn are_mostly_the_experts() {
            let experts = 256 * 433 * 4096;
            let bf16 = MtpWeights::bytes(WeightFormat::Bf16);
            assert!(
                (experts + 90_000_000..experts + 130_000_000).contains(&bf16),
                "{bf16}"
            );
            assert!(MtpWeights::bytes(WeightFormat::Int8Rows) < experts + 70_000_000);
        }

        #[test]
        fn of_state_grow_with_the_context() {
            assert!(MtpState::bytes(262_144) > 60 * MtpState::bytes(0));
            assert!(MtpWorkspace::bytes((4096, 256)) < 40 << 20);
        }
    }
}
