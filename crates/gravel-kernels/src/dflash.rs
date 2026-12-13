//! The `DFlash` 2 drafter. See `docs/spec/drafting.md`.
//!
//! - [`DflashKernels::tap`] copies a target layer's attention input into the features of its positions.
//! - [`DflashKernels::append`] makes the cells of committed positions from their features.
//! - [`DflashKernels::propose`] runs a block and leaves the candidates and their scores, from which the host walks a path.
//!
//! Everything that one sequence needs to keep is in a [`DflashState`], so several can share the weights and the
//! workspace. A block changes nothing in the state. What differs between blocks is in the workspace's control words, so
//! a block can be captured as a graph for each state.

use gravel_sys::cuda::{Context, DeviceBuffer, DevicePtr, Dims, Function, Module, Stream};

use crate::dense::{
    Activations, DenseKernels, Linear, LinearShape, Output, Product, RowRange, Uploader,
    WeightFormat,
};
use crate::head::{
    HeadKernels, Logits, Sampling, Selection, SupportLayout, logits_bytes, scratch_bytes,
};
use crate::params::dflash::{
    DflashAttendParams, DflashControl, DflashConvolveParams, DflashEmbedParams, DflashFinishParams,
    DflashGateParams, DflashLatticeParams, DflashRotateParams, DflashTapParams,
};
use crate::{KernelError, Result};

/// The compiled kernels.
const DFLASH_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dflash.cubin"));

/// Values of a row.
const HIDDEN: usize = 2048;
/// Target layers that are tapped.
pub const TAPS: usize = 5;
/// Bytes of one position's features, BF16.
pub const FEATURE_BYTES: usize = TAPS * HIDDEN * 2;
/// Rows of a block: the anchor and the proposals.
pub const BLOCK_ROWS: usize = 8;
/// Tokens a block proposes.
pub const PROPOSALS: usize = BLOCK_ROWS - 1;
/// Candidates of each proposal.
pub const CANDIDATES: usize = 16;
/// Positions that the ring holds, which is all that a block can see.
pub const CELLS: usize = 2048;
/// The token in the rows that propose.
pub const MASK_TOKEN: u32 = 248_077;
/// The most positions [`DflashKernels::append`] takes at once.
pub const MAX_APPEND: usize = 1024;
/// Rank of the selector.
pub const RANK: usize = 256;
/// Bytes of one codebook, BF16 `[248320, 256]`.
pub const CODEBOOK_BYTES: usize = 248_320 * RANK * 2;
/// Offset of the FP32 scores, `[7, 16, 16]`, in the memory that receives a proposal. The ids, `u32 [7, 16]`, are first.
pub const SCORES_AT: usize = PROPOSALS * CANDIDATES * 4;
/// Bytes of the memory that receives a proposal.
pub const PROPOSAL_BYTES: usize = SCORES_AT * (1 + CANDIDATES);

/// Layers.
const LAYERS: usize = 5;
/// Dimensions of a head.
const DIM: usize = 128;
/// Outputs of a layer's convolution projection.
const CORRECTIONS: usize = 2 * 2 * 128;
/// Outputs of a layer's stacked query, key and value projection.
const HEADS_WIDTH: usize = HIDDEN + 512;
/// Outputs of the stacked key and value projections of all layers.
const CELLS_WIDTH: usize = LAYERS * 512;
/// Width of the gated unit.
const FEED: usize = 6144;
/// Values of a base kernel.
const BASE: usize = 2 * 2 * HIDDEN;

/// The name errors carry.
const FAMILY: &str = "dflash";

/// Builds an error of this family.
fn invalid(reason: String) -> KernelError {
    KernelError::Invalid {
        kernel: FAMILY,
        reason,
    }
}

/// A count far below the limit of `u32`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "every count here is below 2^20"
)]
const fn small(value: usize) -> u32 {
    value as u32
}

/// The shape of a linear layer.
const fn shape((rows, cols): (usize, usize)) -> LinearShape {
    LinearShape {
        rows: small(rows),
        cols: small(cols),
    }
}

/// The linear layers of a decoder layer, in the order they are stored: both convolution projections, the stacked query,
/// key and value projection, its output, the stacked gate and up, and down.
const LAYER_SHAPES: [LinearShape; 6] = [
    shape((CORRECTIONS, HIDDEN)),
    shape((CORRECTIONS, HIDDEN)),
    shape((HEADS_WIDTH, HIDDEN)),
    shape((HIDDEN, HIDDEN)),
    shape((2 * FEED, HIDDEN)),
    shape((HIDDEN, FEED)),
];
/// `fc`, the stacked key and value projections of every layer, and the selector's projection.
const SHARED_SHAPES: [LinearShape; 3] = [
    shape((HIDDEN, TAPS * HIDDEN)),
    shape((CELLS_WIDTH, HIDDEN)),
    shape((RANK, HIDDEN)),
];
/// Values of a layer's small tensors: both base kernels, then both norms.
const LAYER_VALUES: usize = 2 * BASE + 2 * HIDDEN;
/// Values of all small tensors: the layers', `hidden_norm`, `norm`, then the query and key norms of each layer.
const SMALL_VALUES: usize = LAYERS * LAYER_VALUES + 2 * HIDDEN + LAYERS * 2 * DIM;

/// Reads a tensor of the checkpoint by its name, as little-endian BF16.
pub type ReadTensor<'a> = dyn Fn(&str) -> std::result::Result<Vec<u8>, String> + 'a;

/// What an upload needs besides the tensors.
#[derive(Clone, Copy, Debug)]
pub struct DflashUpload<'a> {
    /// The card.
    pub context: &'a Context,
    /// A stream for the conversion.
    pub stream: &'a Stream,
    /// The converter.
    pub uploader: &'a Uploader,
    /// The format of every linear layer.
    pub format: WeightFormat,
}

/// The addresses of a layer's small tensors.
#[derive(Clone, Copy, Debug)]
struct Small {
    /// The base kernel around attention.
    attention_base: DevicePtr,
    /// The base kernel around the feed-forward layer.
    feed_base: DevicePtr,
    /// The norm before attention.
    attention_norm: DevicePtr,
    /// The norm before the feed-forward layer.
    feed_norm: DevicePtr,
}

/// The drafter's weights on a card, without the codebooks, the embedding and the head.
#[derive(Debug)]
pub struct DflashWeights {
    /// The linear layers of each layer, as in [`LAYER_SHAPES`].
    layers: Vec<[Linear; 6]>,
    /// As in [`SHARED_SHAPES`].
    shared: [Linear; 3],
    /// Norms and base kernels, BF16.
    small: DeviceBuffer,
    /// FP32 inverse frequencies, `[64]`.
    frequencies: DeviceBuffer,
    /// The memory of the linear layers.
    _memory: DeviceBuffer,
}

/// Takes the next weight of a block of memory.
fn place((next, shape, format): (&mut DevicePtr, LinearShape, WeightFormat)) -> Result<Linear> {
    let linear = Linear::at((*next, shape, format))?;
    *next = next.offset(shape.device_bytes(format).next_multiple_of(128));
    Ok(linear)
}

/// The inverse frequencies `1 / theta^(2i / 128)`, computed as the reference does.
#[expect(clippy::cast_precision_loss, reason = "indices are below 128")]
fn frequencies() -> Vec<f32> {
    (0..DIM / 2)
        .map(|index| 1.0 / 1e7f32.powf((2 * index) as f32 / DIM as f32))
        .collect()
}

impl DflashWeights {
    /// Device bytes of the weights.
    #[must_use]
    pub fn bytes(format: WeightFormat) -> usize {
        let bytes = |shapes: &[LinearShape]| {
            shapes
                .iter()
                .map(|shape| shape.device_bytes(format).next_multiple_of(128))
                .sum::<usize>()
        };
        LAYERS * bytes(&LAYER_SHAPES) + bytes(&SHARED_SHAPES) + SMALL_VALUES * 2 + DIM / 2 * 4
    }

    /// Reads and uploads them.
    ///
    /// # Errors
    ///
    /// Fails if a tensor is missing or has the wrong size, or the card has no room.
    pub fn upload((to, read): (&DflashUpload<'_>, &ReadTensor<'_>)) -> Result<Self> {
        let format = to.format;
        let linear_bytes = Self::bytes(format) - SMALL_VALUES * 2 - DIM / 2 * 4;
        let memory = to.context.alloc(linear_bytes)?;
        let mut next = memory.ptr();
        let mut layers = Vec::with_capacity(LAYERS);
        for _ in 0..LAYERS {
            let mut placed = Vec::with_capacity(LAYER_SHAPES.len());
            for shape in LAYER_SHAPES {
                placed.push(place((&mut next, shape, format))?);
            }

            layers.push(
                placed
                    .try_into()
                    .map_err(|_| invalid("a layer has six linear layers".to_owned()))?,
            );
        }

        let [fc, cells, projection] = SHARED_SHAPES;
        let shared = [
            place((&mut next, fc, format))?,
            place((&mut next, cells, format))?,
            place((&mut next, projection, format))?,
        ];
        let small = to.context.alloc(SMALL_VALUES * 2)?;
        let buffer = to.context.alloc(DIM / 2 * 4)?;
        buffer.write((0, frequencies().as_slice()))?;
        let weights = Self {
            layers,
            shared,
            small,
            frequencies: buffer,
            _memory: memory,
        };
        for index in 0..LAYERS {
            weights.upload_layer((to, read, index))?;
        }

        let [fc, _, projection] = weights.shared;
        store((to, read, &[(fc, 0, "fc.weight")]))?;
        store((
            to,
            read,
            &[(projection, 0, "candidate_selector.hidden_projection.weight")],
        ))?;
        let norms = LAYERS * LAYER_VALUES;
        weights.write((read, norms, HIDDEN, "hidden_norm.weight"))?;
        weights.write((read, norms + HIDDEN, HIDDEN, "norm.weight"))?;
        Ok(weights)
    }

    /// Writes a small tensor at an offset in values.
    fn write(&self, (read, at, length, name): (&ReadTensor<'_>, usize, usize, &str)) -> Result<()> {
        let bytes = read(name).map_err(invalid)?;
        if bytes.len() != length * 2 {
            return Err(invalid(format!(
                "{name} has {} bytes, expected {}",
                bytes.len(),
                length * 2
            )));
        }

        Ok(self.small.write((at * 2, bytes.as_slice()))?)
    }

    /// Uploads one layer, and its part of the stacked key and value projections.
    fn upload_layer(
        &self,
        (to, read, index): (&DflashUpload<'_>, &ReadTensor<'_>, usize),
    ) -> Result<()> {
        let name = |suffix: &str| format!("layers.{index}.{suffix}");
        let [attention, feed, heads, output, gate_up, down] = self.layers[index];
        let cells = self.shared[1];
        let keys = small(index * 512);
        let parts = [
            (attention, 0, "attention_conv.kernel_projection.weight"),
            (feed, 0, "mlp_conv.kernel_projection.weight"),
            (heads, 0, "self_attn.q_proj.weight"),
            (heads, 2048, "self_attn.k_proj.weight"),
            (heads, 2304, "self_attn.v_proj.weight"),
            (cells, keys, "self_attn.k_proj.weight"),
            (cells, keys + 256, "self_attn.v_proj.weight"),
            (output, 0, "self_attn.o_proj.weight"),
            (gate_up, 0, "mlp.gate_proj.weight"),
            (gate_up, small(FEED), "mlp.up_proj.weight"),
            (down, 0, "mlp.down_proj.weight"),
        ];
        for (weight, first_row, suffix) in parts {
            store((to, read, &[(weight, first_row, name(suffix).as_str())]))?;
        }

        let start = index * LAYER_VALUES;
        let norms = LAYERS * LAYER_VALUES + 2 * HIDDEN + index * 2 * DIM;
        let small_parts = [
            (start, BASE, "attention_conv.base_kernel"),
            (start + BASE, BASE, "mlp_conv.base_kernel"),
            (start + 2 * BASE, HIDDEN, "input_layernorm.weight"),
            (
                start + 2 * BASE + HIDDEN,
                HIDDEN,
                "post_attention_layernorm.weight",
            ),
            (norms, DIM, "self_attn.q_norm.weight"),
            (norms + DIM, DIM, "self_attn.k_norm.weight"),
        ];
        small_parts
            .into_iter()
            .try_for_each(|(at, length, suffix)| self.write((read, at, length, &name(suffix))))
    }

    /// A small tensor's address, from its offset in values.
    fn small_at(&self, at: usize) -> DevicePtr {
        self.small.ptr().offset(at * 2)
    }

    /// A layer's small tensors.
    fn layer_small(&self, index: usize) -> Small {
        let start = index * LAYER_VALUES;
        Small {
            attention_base: self.small_at(start),
            feed_base: self.small_at(start + BASE),
            attention_norm: self.small_at(start + 2 * BASE),
            feed_norm: self.small_at(start + 2 * BASE + HIDDEN),
        }
    }

    /// `hidden_norm`.
    fn context_norm(&self) -> DevicePtr {
        self.small_at(LAYERS * LAYER_VALUES)
    }

    /// `norm`.
    fn last_norm(&self) -> DevicePtr {
        self.small_at(LAYERS * LAYER_VALUES + HIDDEN)
    }

    /// The query and key norms of a layer and those after it.
    fn head_norms(&self, index: usize) -> DevicePtr {
        self.small_at(LAYERS * LAYER_VALUES + 2 * HIDDEN + index * 2 * DIM)
    }
}

/// Uploads tensors into rows of weights.
fn store(
    (to, read, parts): (&DflashUpload<'_>, &ReadTensor<'_>, &[(Linear, u32, &str)]),
) -> Result<()> {
    for (weight, first_row, name) in parts {
        let bytes = read(name).map_err(invalid)?;
        let range = RowRange {
            weight: *weight,
            first_row: *first_row,
            bytes: &bytes,
        };
        to.uploader.upload((to.stream, &range))?;
    }

    Ok(())
}

/// The cells of one sequence's last [`CELLS`] committed positions.
#[derive(Debug)]
pub struct DflashState {
    /// BF16 `[5, 2, 2048, 128]`.
    keys: DeviceBuffer,
    /// BF16 `[5, 2, 2048, 128]`.
    values: DeviceBuffer,
}

impl DflashState {
    /// Device bytes of one.
    pub const BYTES: usize = 2 * LAYERS * 2 * CELLS * DIM * 2;

    /// Allocates one. Its cells are whatever the memory holds, so a block's `floor` must keep it from reading them
    /// before they are appended.
    ///
    /// # Errors
    ///
    /// Fails if the card has no room.
    pub fn new(context: &Context) -> Result<Self> {
        Ok(Self {
            keys: context.alloc(Self::BYTES / 2)?,
            values: context.alloc(Self::BYTES / 2)?,
        })
    }

    /// Reads the keys and values of a position, BF16 bits `[5, 2, 128]` each, for checks. The stream must be idle.
    ///
    /// # Errors
    ///
    /// Fails if a copy fails.
    pub fn read(&self, position: usize) -> Result<(Vec<u16>, Vec<u16>)> {
        let cell = |buffer: &DeviceBuffer| {
            let mut out = vec![0u16; LAYERS * 2 * DIM];
            for (index, head) in out.chunks_mut(DIM).enumerate() {
                let at = (index * CELLS + position % CELLS) * DIM * 2;
                buffer.read((at, head))?;
            }

            Ok::<_, KernelError>(out)
        };
        Ok((cell(&self.keys)?, cell(&self.values)?))
    }
}

/// The buffers of a block and of an append. Sequences can share them, as blocks and appends run one after another.
#[derive(Debug)]
pub struct DflashWorkspace {
    /// [`DflashControl`].
    control: DeviceBuffer,
    /// The rows between the sublayers, BF16 `[8, 2048]`.
    residual: DeviceBuffer,
    /// After a norm, BF16 `[8, 2048]`. At the end, the rows that the head reads.
    normed: DeviceBuffer,
    /// The convolutions' corrections, BF16 `[8, 512]`.
    corrections: DeviceBuffer,
    /// A sublayer's input, BF16 `[8, 2048]`.
    inputs: DeviceBuffer,
    /// A sublayer's first projection, BF16 `[8, 12288]`.
    projected: DeviceBuffer,
    /// Queries, BF16 `[8, 16, 128]`.
    queries: DeviceBuffer,
    /// The block's keys, BF16 `[8, 2, 128]`.
    keys: DeviceBuffer,
    /// The block's values, BF16 `[8, 2, 128]`.
    values: DeviceBuffer,
    /// Before a sublayer's last projection, BF16 `[8, 6144]`.
    middle: DeviceBuffer,
    /// A sublayer's output, BF16 `[8, 2048]`.
    outputs: DeviceBuffer,
    /// BF16 `[7, 248320]`.
    logits: DeviceBuffer,
    /// Scratch of the selection.
    select: DeviceBuffer,
    /// The tokens of the selection, which nothing reads.
    tokens: DeviceBuffer,
    /// What the selection reports.
    support: DeviceBuffer,
    /// The selector's projection, BF16 `[7, 256]`.
    selector: DeviceBuffer,
    /// `fc` and its norm, BF16 `[rows, 2, 2048]`: all projections, then all normalized.
    context: DeviceBuffer,
    /// The stacked key and value projections, BF16 `[rows, 2560]`.
    cells: DeviceBuffer,
    /// The most positions appended at once.
    append_rows: usize,
}

impl DflashWorkspace {
    /// Device bytes of one that appends up to `append_rows` positions at once.
    #[must_use]
    pub fn bytes(append_rows: usize) -> usize {
        let proposals = small(PROPOSALS);
        let row = 5 * HIDDEN + CORRECTIONS + 2 * FEED + FEED + 512;
        size_of::<DflashControl>()
            + BLOCK_ROWS * row * 2
            + logits_bytes(proposals)
            + scratch_bytes(proposals)
            + PROPOSALS * (4 + SupportLayout::WORDS * 4 + RANK * 2)
            + append_rows * (2 * HIDDEN + CELLS_WIDTH) * 2
    }

    /// Allocates one.
    ///
    /// # Errors
    ///
    /// Fails if `append_rows` is 0 or above [`MAX_APPEND`], or the card has no room.
    pub fn new((context, append_rows): (&Context, usize)) -> Result<Self> {
        if append_rows == 0 || append_rows > MAX_APPEND {
            return Err(invalid(format!(
                "{append_rows} rows is not 1 to {MAX_APPEND}"
            )));
        }

        let rows = |values: usize| context.alloc(BLOCK_ROWS * values * 2);
        let proposals = small(PROPOSALS);
        Ok(Self {
            control: context.alloc(size_of::<DflashControl>())?,
            residual: rows(HIDDEN)?,
            normed: rows(HIDDEN)?,
            corrections: rows(CORRECTIONS)?,
            inputs: rows(HIDDEN)?,
            projected: rows(2 * FEED)?,
            queries: rows(HIDDEN)?,
            keys: rows(256)?,
            values: rows(256)?,
            middle: rows(FEED)?,
            outputs: rows(HIDDEN)?,
            logits: context.alloc(logits_bytes(proposals))?,
            select: context.alloc(scratch_bytes(proposals))?,
            tokens: context.alloc(PROPOSALS * 4)?,
            support: context.alloc(PROPOSALS * SupportLayout::WORDS * 4)?,
            selector: context.alloc(PROPOSALS * RANK * 2)?,
            context: context.alloc(append_rows * 2 * HIDDEN * 2)?,
            cells: context.alloc(append_rows * CELLS_WIDTH * 2)?,
            append_rows,
        })
    }

    /// Queues what the next block starts from: the committed tokens, the first position whose cells the ring has, and the
    /// anchor.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn begin(&self, (stream, position, floor, anchor): (&Stream, u32, u32, u32)) -> Result<()> {
        let words = DflashControl {
            position,
            floor,
            anchor,
            reserved: 0,
        };
        Ok(stream.write((&self.control, 0, std::slice::from_ref(&words)))?)
    }

    /// Reads the rows that the head read, BF16 bits `[8, 2048]`, for checks. The stream must be idle.
    ///
    /// # Errors
    ///
    /// Fails if the copy fails.
    pub fn read_hidden(&self) -> Result<Vec<u16>> {
        let mut out = vec![0; BLOCK_ROWS * HIDDEN];
        self.normed.read((0, out.as_mut_slice()))?;
        Ok(out)
    }

    /// Reads the logits of the proposals, BF16 bits `[7, 248320]`, for checks. The stream must be idle.
    ///
    /// # Errors
    ///
    /// Fails if the copy fails.
    pub fn read_logits(&self) -> Result<Vec<u16>> {
        let mut out = vec![0; self.logits.len() / 2];
        self.logits.read((0, out.as_mut_slice()))?;
        Ok(out)
    }
}

/// Features of committed positions to make cells of.
#[derive(Clone, Copy, Debug)]
pub struct Append<'a> {
    /// The weights.
    pub weights: &'a DflashWeights,
    /// The sequence.
    pub state: &'a DflashState,
    /// The buffers.
    pub workspace: &'a DflashWorkspace,
    /// BF16 features, `[rows, 10240]`.
    pub features: DevicePtr,
    /// The first row's position.
    pub position: u32,
    /// Rows, at least 1.
    pub rows: usize,
}

/// One block.
#[derive(Clone, Copy, Debug)]
pub struct Block<'a> {
    /// The weights.
    pub weights: &'a DflashWeights,
    /// The sequence.
    pub state: &'a DflashState,
    /// The buffers, with the control words from [`DflashWorkspace::begin`].
    pub workspace: &'a DflashWorkspace,
    /// The target's embedding, BF16 `[248320, 2048]`.
    pub embedding: DevicePtr,
    /// The target's output head.
    pub head: Linear,
    /// `predecessor_codebook` and `successor_codebook`, [`CODEBOOK_BYTES`] each, in device or mapped host memory.
    pub codebooks: [DevicePtr; 2],
    /// Receives [`PROPOSAL_BYTES`]: the candidates' ids, then their scores at [`SCORES_AT`].
    pub proposal: DevicePtr,
}

/// The drafter's kernels, loaded on one context.
#[derive(Clone, Debug)]
pub struct DflashKernels {
    /// The linear layers.
    dense: DenseKernels,
    /// The head and the selection.
    head: HeadKernels,
    /// `dflash_tap`.
    tap: Function,
    /// `dflash_embed`.
    embed: Function,
    /// `dflash_finish`.
    finish: Function,
    /// `dflash_convolve`.
    convolve: Function,
    /// `dflash_block_heads`.
    block_heads: Function,
    /// `dflash_append`.
    append: Function,
    /// `dflash_attend`.
    attend: Function,
    /// `dflash_gate`.
    gate: Function,
    /// `dflash_lattice`.
    lattice: Function,
}

/// Launch dimensions.
fn dims((blocks, threads): (usize, u32)) -> Dims {
    Dims {
        blocks: small(blocks),
        threads,
        shared_bytes: 0,
    }
}

impl DflashKernels {
    /// Loads the kernels, with linear layers and a head already loaded on the same context.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects the image or a kernel is missing.
    pub fn load((context, dense, head): (&Context, &DenseKernels, &HeadKernels)) -> Result<Self> {
        let module = Module::load(context, DFLASH_IMAGE)?;
        Ok(Self {
            dense: dense.clone(),
            head: head.clone(),
            tap: module.function("dflash_tap")?,
            embed: module.function("dflash_embed")?,
            finish: module.function("dflash_finish")?,
            convolve: module.function("dflash_convolve")?,
            block_heads: module.function("dflash_block_heads")?,
            append: module.function("dflash_append")?,
            attend: module.function("dflash_attend")?,
            gate: module.function("dflash_gate")?,
            lattice: module.function("dflash_lattice")?,
        })
    }

    /// Every kernel with the size of its Rust parameter struct, to check against the compiled image.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        vec![
            (&self.tap, size_of::<DflashTapParams>()),
            (&self.embed, size_of::<DflashEmbedParams>()),
            (&self.finish, size_of::<DflashFinishParams>()),
            (&self.convolve, size_of::<DflashConvolveParams>()),
            (&self.block_heads, size_of::<DflashRotateParams>()),
            (&self.append, size_of::<DflashRotateParams>()),
            (&self.attend, size_of::<DflashAttendParams>()),
            (&self.gate, size_of::<DflashGateParams>()),
            (&self.lattice, size_of::<DflashLatticeParams>()),
        ]
    }

    /// Queues a copy of one tapped layer's attention input, BF16 `[rows, 2048]`, into the features of its positions.
    /// `tap` is the layer's place among the tapped ones, 0 to 4.
    ///
    /// # Errors
    ///
    /// Fails if there are no rows or no such tap, or the driver refuses.
    pub fn tap(
        &self,
        (stream, input, features, (tap, rows)): (&Stream, DevicePtr, DevicePtr, (usize, usize)),
    ) -> Result<()> {
        if rows == 0 || tap >= TAPS {
            return Err(invalid(format!("tap {tap} of {rows} rows")));
        }

        let params = DflashTapParams {
            input: input.0,
            features: features.offset(tap * HIDDEN * 2).0,
        };
        Ok(stream.launch((&self.tap, dims((rows, 256)), &params))?)
    }

    /// Queues a product with BF16 on both sides.
    fn product(
        &self,
        (stream, weight, (from, to), rows): (&Stream, Linear, (DevicePtr, DevicePtr), usize),
    ) -> Result<()> {
        let product = Product {
            weight,
            inputs: Activations::Bf16(from),
            output: Output::Bf16(to),
            tokens: small(rows),
        };
        self.dense.product((stream, &product))
    }

    /// Queues the cells of committed positions: four launches.
    ///
    /// # Errors
    ///
    /// Fails if the rows do not fit the workspace or the driver refuses.
    pub fn append(&self, (stream, append): (&Stream, &Append<'_>)) -> Result<()> {
        let Append {
            weights,
            state,
            workspace,
            features,
            position,
            rows,
        } = *append;
        if rows == 0 || rows > workspace.append_rows {
            return Err(invalid(format!(
                "{rows} rows, the workspace takes {}",
                workspace.append_rows
            )));
        }

        let [fc, cells, _] = weights.shared;
        let projected = workspace.context.ptr();
        let normed = projected.offset(workspace.append_rows * HIDDEN * 2);
        self.product((stream, fc, (features, projected), rows))?;
        let params = DflashFinishParams {
            residual: projected.0,
            weight: weights.context_norm().0,
            normed: normed.0,
            ..DflashFinishParams::default()
        };
        stream.launch((&self.finish, dims((rows, 256)), &params))?;
        self.product((stream, cells, (normed, workspace.cells.ptr()), rows))?;
        let params = DflashRotateParams {
            projected: workspace.cells.ptr().0,
            norms: weights.head_norms(0).0,
            frequencies: weights.frequencies.ptr().0,
            control: 0,
            queries: 0,
            keys: state.keys.ptr().0,
            values: state.values.ptr().0,
            position,
            reserved: 0,
        };
        Ok(stream.launch((&self.append, dims((rows * LAYERS * 2, 32)), &params))?)
    }

    /// Queues the end of the sublayer before, if there was one, and the norm of the next.
    fn finish(
        &self,
        (stream, workspace, base, weight): (
            &Stream,
            &DflashWorkspace,
            Option<DevicePtr>,
            DevicePtr,
        ),
    ) -> Result<()> {
        let params = DflashFinishParams {
            outputs: base.map_or(0, |_| workspace.outputs.ptr().0),
            corrections: workspace.corrections.ptr().0,
            base: base.unwrap_or(DevicePtr::NULL).0,
            residual: workspace.residual.ptr().0,
            weight: weight.0,
            normed: workspace.normed.ptr().0,
        };
        Ok(stream.launch((&self.finish, dims((BLOCK_ROWS, 256)), &params))?)
    }

    /// Queues the corrections of a sublayer and the convolution of its input.
    fn convolve(
        &self,
        (stream, workspace, projection, base): (&Stream, &DflashWorkspace, Linear, DevicePtr),
    ) -> Result<()> {
        let normed = workspace.normed.ptr();
        let corrections = workspace.corrections.ptr();
        self.product((stream, projection, (normed, corrections), BLOCK_ROWS))?;
        let params = DflashConvolveParams {
            input: normed.0,
            corrections: corrections.0,
            base: base.0,
            output: workspace.inputs.ptr().0,
        };
        Ok(stream.launch((&self.convolve, dims((BLOCK_ROWS, 256)), &params))?)
    }

    /// Queues the attention of a layer, from the sublayer's input to its output.
    fn attention(&self, (stream, block, index): (&Stream, &Block<'_>, usize)) -> Result<()> {
        let (weights, workspace, state) = (block.weights, block.workspace, block.state);
        let [_, _, heads, output, _, _] = weights.layers[index];
        let projected = workspace.projected.ptr();
        self.product((
            stream,
            heads,
            (workspace.inputs.ptr(), projected),
            BLOCK_ROWS,
        ))?;
        let params = DflashRotateParams {
            projected: projected.0,
            norms: weights.head_norms(index).0,
            frequencies: weights.frequencies.ptr().0,
            control: workspace.control.ptr().0,
            queries: workspace.queries.ptr().0,
            keys: workspace.keys.ptr().0,
            values: workspace.values.ptr().0,
            position: 0,
            reserved: 0,
        };
        stream.launch((&self.block_heads, dims((BLOCK_ROWS * 18, 32)), &params))?;
        let layer = index * 2 * CELLS * DIM * 2;
        let params = DflashAttendParams {
            control: workspace.control.ptr().0,
            queries: workspace.queries.ptr().0,
            block_keys: workspace.keys.ptr().0,
            block_values: workspace.values.ptr().0,
            ring_keys: state.keys.ptr().offset(layer).0,
            ring_values: state.values.ptr().offset(layer).0,
            output: workspace.middle.ptr().0,
        };
        stream.launch((&self.attend, dims((BLOCK_ROWS * 16, 512)), &params))?;
        self.product((
            stream,
            output,
            (workspace.middle.ptr(), workspace.outputs.ptr()),
            BLOCK_ROWS,
        ))
    }

    /// Queues the feed-forward layer, from the sublayer's input to its output.
    fn feed(&self, (stream, block, index): (&Stream, &Block<'_>, usize)) -> Result<()> {
        let workspace = block.workspace;
        let [_, _, _, _, gate_up, down] = block.weights.layers[index];
        let projected = workspace.projected.ptr();
        self.product((
            stream,
            gate_up,
            (workspace.inputs.ptr(), projected),
            BLOCK_ROWS,
        ))?;
        let params = DflashGateParams {
            projected: projected.0,
            output: workspace.middle.ptr().0,
        };
        stream.launch((&self.gate, dims((BLOCK_ROWS * FEED / HIDDEN, 256)), &params))?;
        self.product((
            stream,
            down,
            (workspace.middle.ptr(), workspace.outputs.ptr()),
            BLOCK_ROWS,
        ))
    }

    /// Queues the layers of a block, from the rows in the workspace to the normalized rows. [`Self::propose`] does this
    /// between the embedding and the head.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn backbone(&self, (stream, block): (&Stream, &Block<'_>)) -> Result<()> {
        let (weights, workspace) = (block.weights, block.workspace);
        let mut before = None;
        for index in 0..LAYERS {
            let [attention, feed, ..] = weights.layers[index];
            let small = weights.layer_small(index);
            self.finish((stream, workspace, before, small.attention_norm))?;
            self.convolve((stream, workspace, attention, small.attention_base))?;
            self.attention((stream, block, index))?;
            self.finish((
                stream,
                workspace,
                Some(small.attention_base),
                small.feed_norm,
            ))?;
            self.convolve((stream, workspace, feed, small.feed_base))?;
            self.feed((stream, block, index))?;
            before = Some(small.feed_base);
        }

        self.finish((stream, workspace, before, weights.last_norm()))
    }

    /// Replaces the rows of a block, BF16 bits `[8, 2048]`, for checking [`Self::backbone`] on its own.
    ///
    /// # Errors
    ///
    /// Fails if there are too many values, or the copy fails.
    pub fn set_rows((workspace, rows): (&DflashWorkspace, &[u16])) -> Result<()> {
        Ok(workspace.residual.write((0, rows))?)
    }

    /// Queues a whole block: the embedding, the layers, the head, the candidates and their scores.
    ///
    /// # Errors
    ///
    /// Fails if the head has another shape or the driver refuses.
    pub fn propose(&self, (stream, block): (&Stream, &Block<'_>)) -> Result<()> {
        let workspace = block.workspace;
        let params = DflashEmbedParams {
            table: block.embedding.0,
            control: workspace.control.ptr().0,
            rows: workspace.residual.ptr().0,
            mask: MASK_TOKEN,
            reserved: 0,
        };
        stream.launch((&self.embed, dims((BLOCK_ROWS, 256)), &params))?;
        self.backbone((stream, block))?;
        self.select((stream, block))
    }

    /// Queues the part of a block after the layers.
    fn select(&self, (stream, block): (&Stream, &Block<'_>)) -> Result<()> {
        let workspace = block.workspace;
        // Row 0 is the anchor, which proposes nothing.
        let hidden = workspace.normed.ptr().offset(HIDDEN * 2);
        let logits = Logits {
            head: block.head,
            hidden,
            logits: workspace.logits.ptr(),
            rows: small(PROPOSALS),
        };
        self.head.logits((stream, &logits))?;
        let selection = Selection {
            logits: workspace.logits.ptr(),
            sampling: Sampling::GREEDY,
            uniforms: DevicePtr::NULL,
            tokens: workspace.tokens.ptr(),
            candidates: None,
            scratch: workspace.select.ptr(),
            rows: small(PROPOSALS),
        };
        self.head
            .select_and_report((stream, &selection, workspace.support.ptr()))?;
        let [_, _, projection] = block.weights.shared;
        self.product((
            stream,
            projection,
            (hidden, workspace.selector.ptr()),
            PROPOSALS,
        ))?;
        let [predecessors, successors] = block.codebooks;
        let params = DflashLatticeParams {
            support: workspace.support.ptr().0,
            projected: workspace.selector.ptr().0,
            predecessors: predecessors.0,
            successors: successors.0,
            control: workspace.control.ptr().0,
            ids: block.proposal.0,
            scores: block.proposal.offset(SCORES_AT).0,
        };
        Ok(stream.launch((&self.lattice, dims((PROPOSALS, 256)), &params))?)
    }
}

#[cfg(test)]
mod tests {
    mod bytes {
        use super::super::{DflashState, DflashWeights, DflashWorkspace, WeightFormat};

        #[test]
        fn are_those_of_the_checkpoint_without_the_codebooks() {
            // 395,158,784 parameters, less two codebooks of 248,320 * 256, plus the second copy of the key and value
            // projections.
            let values = 395_158_784 - 2 * 248_320 * 256 + 5 * 512 * 2048;
            let bytes = DflashWeights::bytes(WeightFormat::Bf16);
            assert!(
                (values * 2..values * 2 + 100_000).contains(&bytes),
                "{bytes} for {values} values"
            );
            assert!(DflashWeights::bytes(WeightFormat::Int8Rows) < bytes * 51 / 100);
        }

        #[test]
        fn of_state_and_workspace_are_small() {
            assert_eq!(DflashState::BYTES, 2048 * 5120);
            assert!(DflashWorkspace::bytes(8) < 8 << 20);
        }
    }
}
