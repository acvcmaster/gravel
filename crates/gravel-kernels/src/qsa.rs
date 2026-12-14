//! The kernels of sparse attention. See `docs/spec/decode-contract.md`.
//!
//! A window runs one launch sequence per QSA layer, with no host synchronization. The committed token
//! count lives in one word of device memory, so nothing in a launch changes from window to window except
//! the number of rows and [`Window::bound`].
//!
//! # State
//!
//! The window at committed count `c` writes cells `c..c + T`, the compressed keys of the groups it
//! completes, and the raw indexer keys of its positions in a ring. It changes nothing that a count of
//! `c` reads. So `commit(n)` is adding `n` to the position word, and rejected rows are overwritten later.
//! Truncation is lowering the word; [`State::can_truncate`] says which counts are safe.

use gravel_sys::cuda::{Context, DeviceBuffer, DevicePtr, Dims, Function, Module, Stream};

use crate::dense::{
    Activations, DenseKernels, Linear, LinearShape, Output, Product, RowRange, Uploader,
    WeightFormat,
};
use crate::dense_wide::WideKernels;
use crate::params::batch::BATCH_SEGMENTS;
use crate::params::qsa::{QsaBatchParams, QsaParams, QsaPlaceParams, QsaSlotMemory};
use crate::{KernelError, Result};

/// The kernels that append to the state.
const STATE_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qsa_state.cubin"));
/// The kernels that score and select groups.
const SELECT_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qsa_select.cubin"));
/// The kernels that attend.
const ATTEND_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qsa_attend.cubin"));

/// Hidden width.
const HIDDEN: usize = 2048;
/// Rows of the stacked input projection: `q_proj`, `k_proj`, `v_proj`, `index_qk_proj`.
pub const INPUT_ROWS: usize = 8192 + 512 + 512 + 640;
/// Width of the attention output before `o_proj`.
pub const GATED: usize = 4096;
/// Query heads.
const HEADS: usize = 16;
/// Positions per group.
const GROUP: usize = 4;
/// Groups one row may select.
pub const BUDGET: usize = 512;
/// Groups per tile of compressed keys, and the unit a capacity is rounded up to.
const GROUP_TILE: usize = 16;
/// Bytes of keys, and of values, per cell.
const CELL_BYTES: usize = 2 * 256 * 2;
/// Bytes of one compressed or raw indexer key.
const INDEX_KEY_BYTES: usize = 128 * 2;
/// Positions whose raw indexer keys are kept, `QSA_RAW_RING` in the kernels.
pub const RAW_RING: usize = 2048;
/// Bytes of the raw indexer keys of the largest incomplete group, see [`State::tail`].
pub const TAIL_BYTES: usize = (GROUP - 1) * INDEX_KEY_BYTES;
/// Rows scored and selected in one launch, which bounds the score buffer.
const SELECT_BATCH: usize = 64;
/// Rows attended in one launch, which bounds the attention scratch.
const ATTEND_BATCH: usize = 256;
/// Values of one lane's partial result, `QSA_PARTIAL` in the kernels.
const PARTIAL_VALUES: usize = 2064;
/// Lane warps per KV head times rows that a batch aims for.
const LANE_BUDGET: usize = 256;
/// The most lanes one row and KV head is split into.
const MAX_LANES: usize = 32;
/// Threads of one warp.
const WARP: u32 = 32;
/// Threads of a selection block.
const SELECT_THREADS: u32 = 512;
/// Shared words of a selection block for its sums and candidates.
const SELECT_WORDS: usize = 32 + 2 * 1984;
/// Shared words of its histogram, which the bitmap of selected groups replaces at the end.
const SELECT_BINS: usize = 2048;
/// Groups one scoring warp covers.
const SCORE_CHUNK: usize = 64;
/// Warps per row of `qsa_prepare`.
const PREPARE_UNITS: usize = 25;
/// Rows of rotations for each segment of a mixed window, `QSA_SEGMENT_ROTATIONS` in the kernels.
pub const SEGMENT_ROTATIONS: usize = 11;

/// One layer's weights as the checkpoint stores them, little-endian BF16.
#[derive(Clone, Copy, Debug)]
pub struct Tensors<'a> {
    /// `q_proj`, `[8192, 2048]`.
    pub q_proj: &'a [u8],
    /// `k_proj`, `[512, 2048]`.
    pub k_proj: &'a [u8],
    /// `v_proj`, `[512, 2048]`.
    pub v_proj: &'a [u8],
    /// `indexer.index_qk_proj`, `[640, 2048]`.
    pub index_qk_proj: &'a [u8],
    /// `o_proj`, `[2048, 4096]`.
    pub o_proj: &'a [u8],
    /// `q_norm`, `[256]`.
    pub q_norm: &'a [u8],
    /// `k_norm`, `[256]`.
    pub k_norm: &'a [u8],
    /// `indexer.q_layernorm`, `[128]`.
    pub index_q_norm: &'a [u8],
    /// `indexer.k_layernorm`, `[128]`.
    pub index_k_norm: &'a [u8],
}

/// One layer's weights on a card.
#[derive(Debug)]
pub struct Layer {
    /// The stacked input projection, `[9856, 2048]`.
    input: Linear,
    /// `o_proj`.
    output: Linear,
    /// The memory of `input`.
    _input_bytes: DeviceBuffer,
    /// The memory of `output`.
    _output_bytes: DeviceBuffer,
    /// The four norm weights.
    norms: DeviceBuffer,
}

/// What an upload needs besides the weights.
#[derive(Clone, Copy, Debug)]
pub struct Target<'a> {
    /// The card.
    pub context: &'a Context,
    /// A stream for the conversion.
    pub stream: &'a Stream,
    /// The converter.
    pub uploader: &'a Uploader,
    /// The format of both projections.
    pub format: WeightFormat,
}

/// Checks a tensor's length.
fn expect_len((name, actual, expected): (&str, usize, usize)) -> Result<()> {
    if actual == expected {
        return Ok(());
    }

    Err(KernelError::Invalid {
        kernel: "qsa",
        reason: format!("{name} has {actual} bytes, expected {expected}"),
    })
}

/// Allocates a weight.
fn weight((target, rows, cols): (&Target<'_>, usize, usize)) -> Result<(Linear, DeviceBuffer)> {
    let shape = LinearShape {
        rows: small(rows)?,
        cols: small(cols)?,
    };
    let bytes = target.context.alloc(shape.device_bytes(target.format))?;
    Ok((Linear::at((bytes.ptr(), shape, target.format))?, bytes))
}

impl Layer {
    /// Uploads a layer.
    ///
    /// # Errors
    ///
    /// Fails if a tensor has the wrong size or the card has no room.
    pub fn upload((target, tensors): (&Target<'_>, &Tensors<'_>)) -> Result<Self> {
        let (input, input_bytes) = weight((target, INPUT_ROWS, HIDDEN))?;
        let (output, output_bytes) = weight((target, HIDDEN, GATED))?;
        let matrices = [
            ("q_proj", tensors.q_proj, input, 0, 8192),
            ("k_proj", tensors.k_proj, input, 8192, 512),
            ("v_proj", tensors.v_proj, input, 8704, 512),
            ("index_qk_proj", tensors.index_qk_proj, input, 9216, 640),
            ("o_proj", tensors.o_proj, output, 0, HIDDEN),
        ];
        for (name, bytes, weight, first_row, rows) in matrices {
            expect_len((name, bytes.len(), rows * weight.shape().cols as usize * 2))?;
            let range = RowRange {
                weight,
                first_row,
                bytes,
            };
            target.uploader.upload((target.stream, &range))?;
        }

        let norms = target.context.alloc((2 * 256 + 2 * 128) * 2)?;
        let parts = [
            ("q_norm", tensors.q_norm, 256, 0),
            ("k_norm", tensors.k_norm, 256, 256),
            ("q_layernorm", tensors.index_q_norm, 128, 512),
            ("k_layernorm", tensors.index_k_norm, 128, 640),
        ];
        for (name, values, length, offset) in parts {
            expect_len((name, values.len(), length * 2))?;
            norms.write((offset * 2, values))?;
        }

        Ok(Self {
            input,
            output,
            _input_bytes: input_bytes,
            _output_bytes: output_bytes,
            norms,
        })
    }
}

/// One layer's state for one sequence.
#[derive(Debug)]
pub struct State {
    /// Key cells.
    pub keys: DeviceBuffer,
    /// Value cells.
    pub values: DeviceBuffer,
    /// Compressed indexer keys.
    pub compressed: DeviceBuffer,
    /// Raw indexer keys of recent positions.
    pub raw_keys: DeviceBuffer,
    /// Positions the cells have room for.
    capacity: usize,
}

impl State {
    /// Allocates the state of a sequence of up to `capacity` tokens, rounded up to a multiple of 64.
    ///
    /// # Errors
    ///
    /// Fails if the card has no room.
    pub fn alloc((context, capacity): (&Context, usize)) -> Result<Self> {
        let capacity = capacity.next_multiple_of(GROUP * GROUP_TILE);
        Ok(Self {
            keys: context.alloc(capacity * CELL_BYTES)?,
            values: context.alloc(capacity * CELL_BYTES)?,
            compressed: context.alloc(capacity / GROUP * INDEX_KEY_BYTES)?,
            raw_keys: context.alloc(RAW_RING * INDEX_KEY_BYTES)?,
            capacity,
        })
    }

    /// Positions the state has room for.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Whether the sequence can go back to `count` tokens, when `written` is one past the last position
    /// any window wrote, rejected rows included.
    ///
    /// A multiple of 4 is always safe. Any other count needs the raw indexer keys of its incomplete
    /// group, which later positions overwrite after [`RAW_RING`] tokens.
    #[must_use]
    pub fn can_truncate((count, written): (usize, usize)) -> bool {
        let group = count / GROUP * GROUP;
        count.is_multiple_of(GROUP) || written <= group + RAW_RING
    }

    /// The raw indexer keys that a count needs: the offset in [`Self::raw_keys`] and the bytes, at most
    /// [`TAIL_BYTES`]. If they are put back first, the sequence can go back to any count, whatever
    /// [`Self::can_truncate`] says.
    #[must_use]
    pub fn tail(count: usize) -> (usize, usize) {
        let group = count / GROUP * GROUP;
        (
            group % RAW_RING * INDEX_KEY_BYTES,
            (count - group) * INDEX_KEY_BYTES,
        )
    }

    /// The bytes of keys, values and compressed keys, from the start of each, that windows after `count` tokens no
    /// longer change. For comparing states: it leaves out the incomplete group and the last tile of keys.
    #[must_use]
    pub fn settled(&self, count: usize) -> [(&DeviceBuffer, usize); 3] {
        let cells = count / GROUP * GROUP * CELL_BYTES;
        let tiles = count / GROUP / GROUP_TILE;
        [
            (&self.keys, cells),
            (&self.values, cells),
            (&self.compressed, tiles * GROUP_TILE * INDEX_KEY_BYTES),
        ]
    }
}

/// The state of every slot for one layer, in a device table, for mixed windows.
#[derive(Debug)]
pub struct Slots {
    /// The table.
    states: DeviceBuffer,
}

impl Slots {
    /// Writes the table. The states must outlive every launch that uses it.
    ///
    /// # Errors
    ///
    /// Fails if there are not between 1 and 8 slots, or the driver refuses.
    pub fn new((context, states): (&Context, &[&State])) -> Result<Self> {
        if states.is_empty() || states.len() > BATCH_SEGMENTS {
            return Err(KernelError::Invalid {
                kernel: "qsa",
                reason: format!("{} slots are not 1 to {BATCH_SEGMENTS}", states.len()),
            });
        }

        let entries: Vec<QsaSlotMemory> = states
            .iter()
            .map(|state| QsaSlotMemory {
                keys: state.keys.ptr().0,
                values: state.values.ptr().0,
                compressed: state.compressed.ptr().0,
                raw_keys: state.raw_keys.ptr().0,
            })
            .collect();
        let buffer = context.alloc(entries.len() * size_of::<QsaSlotMemory>())?;
        buffer.write_structs((0, &entries))?;
        Ok(Self { states: buffer })
    }
}

/// What turns a [`Window`] into a mixed one. The position and the state that it names are then not used, apart
/// from the state's capacity, which every slot must have. Its workspace must be one of
/// [`Workspace::alloc_batch`].
#[derive(Clone, Copy, Debug)]
pub struct Batch<'a> {
    /// The slots.
    pub slots: &'a Slots,
    /// The segments, a [`crate::params::batch::BatchWindow`] in device memory.
    pub batch: DevicePtr,
    /// The most segments that the launch has to cover. Fewer may be in `batch`.
    pub segments: usize,
}

/// The largest window and context a [`Workspace`] serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Rows per window, up to 1,024.
    pub rows: usize,
    /// Tokens per sequence.
    pub context: usize,
}

/// Buffers a window needs while it runs. Layers share one, since they run one after another. The public ones
/// are for checking a stage on its own.
#[derive(Debug)]
pub struct Workspace {
    /// What it was sized for.
    limits: Limits,
    /// Inverse frequencies.
    frequencies: DeviceBuffer,
    /// The stacked projection's output.
    pub projected: DeviceBuffer,
    /// Cosines and sines.
    pub rotations: DeviceBuffer,
    /// Queries.
    pub queries: DeviceBuffer,
    /// Indexer queries.
    pub index_queries: DeviceBuffer,
    /// Group scores.
    pub scores: DeviceBuffer,
    /// Selected groups.
    pub selected: DeviceBuffer,
    /// Selected groups per row.
    pub selected_count: DeviceBuffer,
    /// Lane results.
    partial: DeviceBuffer,
    /// Gated attention output.
    pub gated: DeviceBuffer,
}

/// The sizes that mixed windows need larger.
#[derive(Clone, Copy, Debug)]
struct SharedSizes {
    /// Rows of rotations.
    rotations: usize,
    /// Lanes of all rows that attend at once, per KV head.
    lanes: usize,
}

/// Groups between the scores of two rows.
fn score_stride(context: usize) -> usize {
    (context / GROUP).next_multiple_of(SCORE_CHUNK * 4)
}

/// How many lanes share one row and KV head in a batch of this many rows.
fn lanes(rows: usize) -> usize {
    (LANE_BUDGET / rows).clamp(1, MAX_LANES)
}

/// The place of a row before the first token, for [`QsaKernels::rotations_at`].
pub const NO_PLACE: u32 = u32::MAX;

/// The inverse frequencies `1 / theta^(2i / 64)`, computed exactly as the reference does.
#[expect(clippy::cast_precision_loss, reason = "indices are below 64")]
fn frequencies() -> Vec<f32> {
    (0..32)
        .map(|index| 1.0 / 1e7f32.powf((2 * index) as f32 / 64.0))
        .collect()
}

impl Workspace {
    /// Allocates the buffers.
    ///
    /// # Errors
    ///
    /// Fails if `limits.rows` is not between 1 and 1,024, or the card has no room.
    pub fn alloc((context, limits): (&Context, Limits)) -> Result<Self> {
        let sizes = SharedSizes {
            rotations: limits.rows + 3,
            lanes: ATTEND_BATCH.max(LANE_BUDGET),
        };
        Self::with_sizes((context, limits, sizes))
    }

    /// Allocates the buffers for mixed windows of up to `limits.rows` rows, which attend in as many lanes as
    /// the windows of one sequence do.
    ///
    /// # Errors
    ///
    /// As [`Self::alloc`].
    pub fn alloc_batch((context, limits): (&Context, Limits)) -> Result<Self> {
        let sizes = SharedSizes {
            rotations: BATCH_SEGMENTS * SEGMENT_ROTATIONS,
            lanes: limits.rows * MAX_LANES,
        };
        Self::with_sizes((context, limits, sizes))
    }

    /// Allocates the buffers.
    fn with_sizes((context, limits, sizes): (&Context, Limits, SharedSizes)) -> Result<Self> {
        let rows = limits.rows;
        if !(1..=1024).contains(&rows) {
            return Err(KernelError::Invalid {
                kernel: "qsa",
                reason: format!("{rows} rows is not between 1 and 1024"),
            });
        }

        let scored = rows.min(SELECT_BATCH) * score_stride(limits.context);
        let frequencies_buffer = context.alloc(32 * 4)?;
        frequencies_buffer.write((0, &frequencies()))?;
        Ok(Self {
            limits,
            frequencies: frequencies_buffer,
            projected: context.alloc(rows * INPUT_ROWS * 2)?,
            rotations: context.alloc(sizes.rotations * 64 * 2)?,
            queries: context.alloc(rows * HEADS * 256 * 2)?,
            index_queries: context.alloc(rows * 4 * INDEX_KEY_BYTES)?,
            scores: context.alloc(scored * 4)?,
            selected: context.alloc(rows * BUDGET * 4)?,
            selected_count: context.alloc(rows * 4)?,
            partial: context.alloc(sizes.lanes * 2 * PARTIAL_VALUES * 4)?,
            gated: context.alloc(rows * GATED * 2)?,
        })
    }
}

/// One layer over one window.
#[derive(Clone, Copy, Debug)]
pub struct Window<'a> {
    /// The weights.
    pub layer: &'a Layer,
    /// The sequence's state for this layer.
    pub state: &'a State,
    /// The scratch buffers.
    pub workspace: &'a Workspace,
    /// The committed token count, one `u32` the caller keeps on the device.
    pub position: DevicePtr,
    /// Rows, 1 to 1,024.
    pub rows: usize,
    /// An upper bound on the committed count plus `rows`. Scoring covers this many tokens, and is
    /// skipped when no row can have more groups than it may select.
    pub bound: usize,
    /// BF16 input, `[rows, 2048]`.
    pub input: DevicePtr,
    /// BF16 output, `[rows, 2048]`.
    pub output: DevicePtr,
}

/// A part of the forward pass, in order, for measurements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The stacked input projection.
    Project,
    /// Norms, rotary embedding, and the appends to the state.
    Prepare,
    /// Group scores and the selection.
    Select,
    /// Attention and the gate.
    Attend,
    /// The output projection.
    Output,
}

impl Stage {
    /// Every stage, in order.
    pub const ALL: [Self; 5] = [
        Self::Project,
        Self::Prepare,
        Self::Select,
        Self::Attend,
        Self::Output,
    ];
}

/// The kernels of the family, loaded on one context.
#[derive(Clone, Debug)]
pub struct QsaKernels {
    /// The linear layers.
    linear: DenseKernels,
    /// `qsa_rotations`.
    rotations: Function,
    /// `qsa_rotations_at`.
    rotations_at: Function,
    /// `qsa_prepare`.
    prepare: Function,
    /// `qsa_score`.
    score: Function,
    /// `qsa_select`.
    select: Function,
    /// `qsa_flash`.
    flash: Function,
    /// `qsa_merge`.
    merge: Function,
    /// The kernels of mixed windows.
    batch: BatchKernels,
}

/// The kernels of mixed windows.
#[derive(Clone, Debug)]
struct BatchKernels {
    /// `qsa_rotations_batch`.
    rotations: Function,
    /// `qsa_prepare_batch`.
    prepare: Function,
    /// `qsa_score_batch`.
    score: Function,
    /// `qsa_select_batch`.
    select: Function,
    /// `qsa_flash_batch`.
    flash: Function,
    /// `qsa_merge_batch`.
    merge: Function,
}

/// Converts a count to `u32`.
fn small(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| KernelError::Invalid {
        kernel: "qsa",
        reason: format!("{value} does not fit 32 bits"),
    })
}

/// One warp per block.
fn warps(blocks: usize) -> Result<Dims> {
    Ok(Dims {
        blocks: small(blocks)?,
        threads: WARP,
        shared_bytes: 0,
    })
}

/// Splits `rows` into batches of at most `size`: the first row and the count of each.
fn batches((rows, size): (usize, usize)) -> impl Iterator<Item = (usize, usize)> {
    (0..rows)
        .step_by(size)
        .map(move |first| (first, size.min(rows - first)))
}

impl Window<'_> {
    /// Refuses windows the buffers have no room for.
    fn check(&self) -> Result<()> {
        let limits = self.workspace.limits;
        let invalid = |reason| {
            Err(KernelError::Invalid {
                kernel: "qsa",
                reason,
            })
        };
        if self.rows == 0 || self.rows > limits.rows {
            return invalid(format!(
                "{} rows, the workspace takes {}",
                self.rows, limits.rows
            ));
        }

        if self.bound > self.state.capacity || self.bound > limits.context {
            return invalid(format!(
                "{} tokens, the state takes {} and the workspace {}",
                self.bound, self.state.capacity, limits.context
            ));
        }

        Ok(())
    }

    /// The launch that selects for this many rows.
    fn select_dims(&self, rows: usize) -> Result<Dims> {
        let words = (self.bound / GROUP).div_ceil(32);
        Ok(Dims {
            blocks: small(rows)?,
            threads: SELECT_THREADS,
            shared_bytes: small((SELECT_WORDS + words.max(SELECT_BINS)) * 4)?,
        })
    }

    /// The parameters of a mixed window. It attends in as many lanes as a window of one sequence, whatever
    /// its rows, because the number of lanes decides the order of the sums.
    fn batch_params(&self, batch: &Batch<'_>) -> Result<QsaBatchParams> {
        self.check()?;
        let fits = self.rows * MAX_LANES * 2 * PARTIAL_VALUES * 4 <= self.workspace.partial.len()
            && batch.segments * SEGMENT_ROTATIONS * 64 * 2 <= self.workspace.rotations.len();
        if batch.segments == 0 || !fits {
            return Err(KernelError::Invalid {
                kernel: "qsa",
                reason: format!(
                    "a mixed window of {} segments and {} rows does not fit the workspace",
                    batch.segments, self.rows
                ),
            });
        }

        Ok(QsaBatchParams {
            window: self.params((0, self.rows, MAX_LANES))?,
            slots: batch.slots.states.ptr().0,
            batch: batch.batch.0,
            segments: small(batch.segments)?,
            reserved: 0,
        })
    }

    /// The parameters of a batch of rows.
    fn params(&self, (first, count, lanes): (usize, usize, usize)) -> Result<QsaParams> {
        let (state, workspace) = (self.state, self.workspace);
        Ok(QsaParams {
            position: self.position.0,
            frequencies: workspace.frequencies.ptr().0,
            norms: self.layer.norms.ptr().0,
            keys: state.keys.ptr().0,
            values: state.values.ptr().0,
            compressed: state.compressed.ptr().0,
            raw_keys: state.raw_keys.ptr().0,
            projected: workspace.projected.ptr().0,
            rotations: workspace.rotations.ptr().0,
            queries: workspace.queries.ptr().0,
            index_queries: workspace.index_queries.ptr().0,
            scores: workspace.scores.ptr().0,
            selected: workspace.selected.ptr().0,
            selected_count: workspace.selected_count.ptr().0,
            partial: workspace.partial.ptr().0,
            gated: workspace.gated.ptr().0,
            rows: small(self.rows)?,
            first_row: small(first)?,
            batch_rows: small(count)?,
            score_stride: small(score_stride(workspace.limits.context))?,
            lanes: small(lanes)?,
            reserved: 0,
        })
    }
}

impl QsaKernels {
    /// Loads the modules on `context`.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects an image or a kernel is missing.
    pub fn load(context: &Context) -> Result<Self> {
        let state = Module::load(context, STATE_IMAGE)?;
        let select = Module::load(context, SELECT_IMAGE)?;
        let attend = Module::load(context, ATTEND_IMAGE)?;
        Ok(Self {
            linear: DenseKernels::load(context)?,
            rotations: state.function("qsa_rotations")?,
            rotations_at: state.function("qsa_rotations_at")?,
            prepare: state.function("qsa_prepare")?,
            score: select.function("qsa_score")?,
            select: select.function("qsa_select")?,
            flash: attend.function("qsa_flash")?,
            merge: attend.function("qsa_merge")?,
            batch: BatchKernels {
                rotations: state.function("qsa_rotations_batch")?,
                prepare: state.function("qsa_prepare_batch")?,
                score: select.function("qsa_score_batch")?,
                select: select.function("qsa_select_batch")?,
                flash: attend.function("qsa_flash_batch")?,
                merge: attend.function("qsa_merge_batch")?,
            },
        })
    }

    /// Every kernel with the size of its Rust parameter struct, to check against the compiled images.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        let batch = &self.batch;
        let batched = [
            &batch.rotations,
            &batch.prepare,
            &batch.score,
            &batch.select,
            &batch.flash,
            &batch.merge,
        ];
        [
            &self.rotations,
            &self.prepare,
            &self.score,
            &self.select,
            &self.flash,
            &self.merge,
        ]
        .into_iter()
        .map(|function| (function, size_of::<QsaParams>()))
        .chain(std::iter::once((
            &self.rotations_at,
            size_of::<QsaPlaceParams>(),
        )))
        .chain(
            batched
                .into_iter()
                .map(|function| (function, size_of::<QsaBatchParams>())),
        )
        .collect()
    }

    /// Queues the rotations of a window. They depend only on the position, so once serves every QSA
    /// layer that shares the workspace.
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit the buffers or the driver refuses.
    pub fn rotations(&self, (stream, window): (&Stream, &Window<'_>)) -> Result<()> {
        window.check()?;
        let params = window.params((0, window.rows, 1))?;
        Ok(stream.launch((&self.rotations, warps(window.rows + 3)?, &params))?)
    }

    /// Queues the rotations of a window whose rotary positions are given, instead of [`Self::rotations`]. `places` is
    /// `u32 [rows + 3][3]`: time, row and column of the 3 rows before the window and of its own, with [`NO_PLACE`]
    /// before the first token. Where all three are the token's index, the result is the same to the bit.
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit the buffers or the driver refuses.
    pub fn rotations_at(
        &self,
        (stream, window, places): (&Stream, &Window<'_>, DevicePtr),
    ) -> Result<()> {
        window.check()?;
        let params = QsaPlaceParams {
            places: places.0,
            frequencies: window.workspace.frequencies.ptr().0,
            rotations: window.workspace.rotations.ptr().0,
        };
        Ok(stream.launch((&self.rotations_at, warps(window.rows + 3)?, &params))?)
    }

    /// As [`Self::rotations_at`] for a mixed window, instead of [`Self::rotations_batch`]. `places` is `u32 [segments][11][3]`,
    /// with [`NO_PLACE`] also after the last row of a segment.
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit the buffers or the driver refuses.
    pub fn rotations_batch_at(
        &self,
        (stream, window, (batch, places)): (&Stream, &Window<'_>, (&Batch<'_>, DevicePtr)),
    ) -> Result<()> {
        let shared = window.batch_params(batch)?.window;
        let params = QsaPlaceParams {
            places: places.0,
            frequencies: shared.frequencies,
            rotations: shared.rotations,
        };
        let dims = warps(batch.segments * SEGMENT_ROTATIONS)?;
        Ok(stream.launch((&self.rotations_at, dims, &params))?)
    }

    /// Queues the rotations of every segment of a mixed window. Once serves every QSA layer.
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit the buffers or the driver refuses.
    pub fn rotations_batch(
        &self,
        (stream, window, batch): (&Stream, &Window<'_>, &Batch<'_>),
    ) -> Result<()> {
        let params = window.batch_params(batch)?;
        let dims = warps(batch.segments * SEGMENT_ROTATIONS)?;
        Ok(stream.launch((&self.batch.rotations, dims, &params))?)
    }

    /// Queues the whole block for a mixed window, in the launches of [`Self::forward`].
    /// [`Self::rotations_batch`] must have run for these segments.
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit the buffers or the driver refuses.
    pub fn forward_batch(
        &self,
        (stream, window, batch): (&Stream, &Window<'_>, &Batch<'_>),
    ) -> Result<()> {
        let params = window.batch_params(batch)?;
        let kernels = &self.batch;
        let (rows, groups) = (window.rows, window.bound / GROUP);
        self.project((stream, window))?;
        stream.launch((&kernels.prepare, warps(rows * PREPARE_UNITS)?, &params))?;
        if groups > BUDGET {
            let dims = warps(groups.div_ceil(SCORE_CHUNK) * batch.segments)?;
            stream.launch((&kernels.score, dims, &params))?;
        }

        stream.launch((&kernels.select, window.select_dims(rows)?, &params))?;
        stream.launch((&kernels.flash, warps(rows * 2 * MAX_LANES)?, &params))?;
        stream.launch((&kernels.merge, warps(rows * HEADS)?, &params))?;
        self.finish((stream, window))
    }

    /// Queues the whole block. [`Self::rotations`] must have run for this position and window size.
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit the buffers or the driver refuses.
    pub fn forward(&self, (stream, window): (&Stream, &Window<'_>)) -> Result<()> {
        Stage::ALL
            .iter()
            .try_for_each(|stage| self.stage((stream, window, *stage)))
    }

    /// Queues one stage of the block.
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit the buffers or the driver refuses.
    pub fn stage(&self, (stream, window, stage): (&Stream, &Window<'_>, Stage)) -> Result<()> {
        window.check()?;
        match stage {
            Stage::Project => self.project((stream, window)),
            Stage::Prepare => {
                let params = window.params((0, window.rows, 1))?;
                let dims = warps(window.rows * PREPARE_UNITS)?;
                Ok(stream.launch((&self.prepare, dims, &params))?)
            }
            Stage::Select => batches((window.rows, SELECT_BATCH)).try_for_each(|batch| {
                self.score((stream, window, batch))?;
                self.choose((stream, window, batch))
            }),
            Stage::Attend => batches((window.rows, ATTEND_BATCH))
                .try_for_each(|batch| self.attend((stream, window, batch))),
            Stage::Output => self.finish((stream, window)),
        }
    }

    /// Queues the whole block as [`Self::forward`] does, with the wide-tile products of prompt passes. The bits are
    /// the same.
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit the buffers or the driver refuses.
    pub fn forward_wide(
        &self,
        (stream, window, wide): (&Stream, &Window<'_>, &WideKernels),
    ) -> Result<()> {
        window.check()?;
        wide.product((stream, &input_product(window)?))?;
        [Stage::Prepare, Stage::Select, Stage::Attend]
            .iter()
            .try_for_each(|stage| self.stage((stream, window, *stage)))?;
        wide.product((stream, &output_product(window)?))
    }

    /// Queues the stacked input projection.
    fn project(&self, (stream, window): (&Stream, &Window<'_>)) -> Result<()> {
        self.linear.product((stream, &input_product(window)?))
    }

    /// Queues the scores of a batch of rows: the first row and the count.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn score(
        &self,
        (stream, window, (first, count)): (&Stream, &Window<'_>, (usize, usize)),
    ) -> Result<()> {
        let groups = window.bound / GROUP;
        if groups <= BUDGET {
            return Ok(());
        }

        let params = window.params((first, count, 1))?;
        let dims = warps(groups.div_ceil(SCORE_CHUNK) * count.div_ceil(8))?;
        Ok(stream.launch((&self.score, dims, &params))?)
    }

    /// Queues the selection of a batch of rows from their scores.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn choose(
        &self,
        (stream, window, (first, count)): (&Stream, &Window<'_>, (usize, usize)),
    ) -> Result<()> {
        let params = window.params((first, count, 1))?;
        Ok(stream.launch((&self.select, window.select_dims(count)?, &params))?)
    }

    /// Queues attention and the gate of a batch of rows.
    fn attend(
        &self,
        (stream, window, (first, count)): (&Stream, &Window<'_>, (usize, usize)),
    ) -> Result<()> {
        let lanes = lanes(count);
        let params = window.params((first, count, lanes))?;
        stream.launch((&self.flash, warps(count * 2 * lanes)?, &params))?;
        Ok(stream.launch((&self.merge, warps(count * HEADS)?, &params))?)
    }

    /// Queues the output projection.
    fn finish(&self, (stream, window): (&Stream, &Window<'_>)) -> Result<()> {
        self.linear.product((stream, &output_product(window)?))
    }
}

/// The stacked input projection of a window.
fn input_product(window: &Window<'_>) -> Result<Product> {
    Ok(Product {
        weight: window.layer.input,
        inputs: Activations::Bf16(window.input),
        output: Output::Bf16(window.workspace.projected.ptr()),
        tokens: small(window.rows)?,
    })
}

/// The output projection of a window.
fn output_product(window: &Window<'_>) -> Result<Product> {
    Ok(Product {
        weight: window.layer.output,
        inputs: Activations::Bf16(window.workspace.gated.ptr()),
        output: Output::Bf16(window.output),
        tokens: small(window.rows)?,
    })
}

#[cfg(test)]
mod tests {
    use super::{RAW_RING, State, batches, lanes};

    mod can_truncate {
        use super::{RAW_RING, State};

        #[test]
        fn allows_any_whole_group_and_recent_partial_ones() {
            assert!(State::can_truncate((4, 1_000_000)));
            assert!(State::can_truncate((4097, 4096 + RAW_RING)));
            assert!(!State::can_truncate((4097, 4097 + RAW_RING)));
        }
    }

    mod tail {
        use super::{RAW_RING, State};

        #[test]
        fn is_the_incomplete_group_in_the_ring() {
            assert_eq!(State::tail(8), (8 * 256, 0));
            assert_eq!(State::tail(11), (8 * 256, 3 * 256));
            assert_eq!(State::tail(3 * RAW_RING + 5), (4 * 256, 256));
        }
    }

    mod batch_split {
        use super::batches;

        #[test]
        fn covers_every_row_once() {
            let found: Vec<_> = batches((130, 64)).collect();
            assert_eq!(found, vec![(0, 64), (64, 64), (128, 2)]);
        }
    }

    mod lane_count {
        use super::lanes;

        #[test]
        fn falls_with_rows_and_never_reaches_zero() {
            assert_eq!(lanes(1), 32);
            assert_eq!(lanes(8), 32);
            assert_eq!(lanes(64), 4);
            assert_eq!(lanes(1024), 1);
        }
    }
}
