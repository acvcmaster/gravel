//! The kernels of Gated `DeltaNet`. See `docs/spec/decode-contract.md`.
//!
//! A window is [`GdnKernels::forward`]: it reads the committed state, writes `y` and leaves in
//! [`GdnWindow`] what a commit needs. [`GdnKernels::commit`] then applies the first rows to the
//! committed state of every layer of a [`GdnCommitTable`] in one launch.
//!
//! A prompt chunk is always committed whole, so [`GdnKernels::forward_prompt`] writes the state at the chunk's end
//! itself, with the bits that the commit would give, and needs no commit.

use gravel_sys::cuda::{Context, DeviceBuffer, DevicePtr, Dims, Function, Module, Stream};

use crate::dense::{
    Activations, DenseKernels, Linear, LinearShape, Output, Product, RowRange, Uploader,
    WeightFormat,
};
use crate::dense_wide::WideKernels;
use crate::params::batch::BATCH_SEGMENTS;
use crate::params::gdn::{
    GdnBatchCommitParams, GdnBatchParams, GdnCommitParams, GdnDeltaParams, GdnLayerMemory,
    GdnSlotMemory,
};
use crate::{KernelError, Result, width};

/// The kernels of this family.
pub const GDN_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gdn.cubin"));

/// Width of the block's input and output.
pub const HIDDEN: usize = 2048;
/// Value heads, the blocks of one layer's recurrence.
pub const HEADS: usize = 32;
/// Width of a head.
pub const HEAD_DIM: usize = 128;
/// Channels of the convolution: q 2048, k 2048, v 4096.
pub const CHANNELS: usize = 8192;
/// Width of the gated output and of z.
pub const GATED: usize = HEADS * HEAD_DIM;
/// Rows of the stacked input projections: the channels, z, b and a.
pub const PROJECTED: usize = CHANNELS + GATED + 2 * HEADS;
/// Rows of history the convolution needs.
pub const HISTORY_ROWS: usize = 3;
/// Bytes of one layer's `S`.
pub const STATE_BYTES: usize = HEADS * HEAD_DIM * HEAD_DIM * 4;
/// Bytes of one layer's convolution history.
pub const HISTORY_BYTES: usize = HISTORY_ROWS * CHANNELS * 2;

/// Threads per block: one per column of a head.
const THREADS: u32 = width(HEAD_DIM);

/// One layer's checkpoint tensors, as little-endian BF16 bytes.
#[derive(Clone, Copy, Debug)]
pub struct GdnTensors<'a> {
    /// `in_proj_qkv`, `[8192, 2048]`.
    pub in_qkv: &'a [u8],
    /// `in_proj_z`, `[4096, 2048]`.
    pub in_z: &'a [u8],
    /// `in_proj_b`, `[32, 2048]`.
    pub in_b: &'a [u8],
    /// `in_proj_a`, `[32, 2048]`.
    pub in_a: &'a [u8],
    /// `conv1d`, `[8192, 1, 4]`.
    pub conv: &'a [u8],
    /// `A_log`, `[32]`.
    pub a_log: &'a [u8],
    /// `dt_bias`, `[32]`.
    pub dt_bias: &'a [u8],
    /// The weight of the gated norm, `[128]`.
    pub norm: &'a [u8],
    /// `out_proj`, `[2048, 4096]`.
    pub out: &'a [u8],
}

/// Uploads a small tensor, checking its size.
fn upload((context, name, tensor, bytes): (&Context, &str, &[u8], usize)) -> Result<DeviceBuffer> {
    if tensor.len() != bytes {
        return Err(KernelError::Invalid {
            kernel: "gdn",
            reason: format!("{name} has {} B, expected {bytes}", tensor.len()),
        });
    }

    let buffer = context.alloc(bytes)?;
    buffer.write((0, tensor))?;
    Ok(buffer)
}

/// What an upload needs besides the tensors.
#[derive(Clone, Copy, Debug)]
pub struct GdnUpload<'a> {
    /// The card.
    pub context: &'a Context,
    /// Where the weights are packed. Uploads wait for it.
    pub stream: &'a Stream,
    /// Packs the projections.
    pub uploader: &'a Uploader,
    /// How to store the projections.
    pub format: WeightFormat,
}

/// A projection and the memory it lives in.
#[derive(Debug)]
struct Projection {
    /// The weight.
    weight: Linear,
    /// Its memory.
    _memory: DeviceBuffer,
}

impl Projection {
    /// Stacks tensors with the same columns into one weight, in order.
    fn upload((to, shape, parts): (GdnUpload<'_>, LinearShape, &[&[u8]])) -> Result<Self> {
        let row_bytes = shape.cols as usize * 2;
        let found: usize = parts.iter().map(|part| part.len()).sum();
        if found != shape.rows as usize * row_bytes {
            return Err(KernelError::Invalid {
                kernel: "gdn",
                reason: format!(
                    "a projection of [{}, {}] has {found} B",
                    shape.rows, shape.cols
                ),
            });
        }

        let memory = to.context.alloc(shape.device_bytes(to.format))?;
        let weight = Linear::at((memory.ptr(), shape, to.format))?;
        parts.iter().try_fold(0, |first_row, bytes| {
            let range = RowRange {
                weight,
                first_row: width(first_row),
                bytes,
            };
            to.uploader.upload((to.stream, &range))?;
            Ok::<usize, KernelError>(first_row + bytes.len() / row_bytes)
        })?;
        Ok(Self {
            weight,
            _memory: memory,
        })
    }
}

/// One layer's weights on a card.
#[derive(Debug)]
pub struct GdnLayer {
    /// The stacked input projections, `[12352, 2048]`.
    input: Projection,
    /// The convolution.
    conv: DeviceBuffer,
    /// `A_log`.
    a_log: DeviceBuffer,
    /// `dt_bias`.
    dt_bias: DeviceBuffer,
    /// The weight of the gated norm.
    norm: DeviceBuffer,
    /// `out_proj`.
    out: Projection,
}

impl GdnLayer {
    /// Uploads a layer.
    ///
    /// # Errors
    ///
    /// Fails if a tensor has the wrong size or the driver refuses.
    pub fn upload((to, tensors): (GdnUpload<'_>, &GdnTensors<'_>)) -> Result<Self> {
        let input = LinearShape {
            rows: width(PROJECTED),
            cols: width(HIDDEN),
        };
        let out = LinearShape {
            rows: width(HIDDEN),
            cols: width(GATED),
        };
        let parts = [tensors.in_qkv, tensors.in_z, tensors.in_b, tensors.in_a];
        let context = to.context;
        Ok(Self {
            input: Projection::upload((to, input, &parts))?,
            conv: upload((context, "conv1d", tensors.conv, CHANNELS * 4 * 2))?,
            a_log: upload((context, "A_log", tensors.a_log, HEADS * 2))?,
            dt_bias: upload((context, "dt_bias", tensors.dt_bias, HEADS * 2))?,
            norm: upload((context, "norm", tensors.norm, HEAD_DIM * 2))?,
            out: Projection::upload((to, out, &[tensors.out]))?,
        })
    }
}

/// One layer's committed state.
#[derive(Debug)]
pub struct GdnState {
    /// `S`, FP32, `[32, 128, 128]`.
    pub recurrent: DeviceBuffer,
    /// The last 3 projected rows, oldest first, BF16, `[3, 8192]`.
    pub history: DeviceBuffer,
}

impl GdnState {
    /// The state at the start of a sequence.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn new(context: &Context) -> Result<Self> {
        let state = Self {
            recurrent: context.alloc(STATE_BYTES)?,
            history: context.alloc(HISTORY_BYTES)?,
        };
        state.recurrent.write((0, &vec![0u8; STATE_BYTES]))?;
        state.history.write((0, &vec![0u8; HISTORY_BYTES]))?;
        Ok(state)
    }
}

/// What one layer's window leaves for its commit. Kept per layer until then.
#[derive(Debug)]
pub struct GdnWindow {
    /// The rounded projections, BF16, `[capacity, 12352]`.
    pub projected: DeviceBuffer,
    /// The normalized keys, FP32, `[capacity, 16, 128]`.
    keys: DeviceBuffer,
    /// The corrections, FP32, `[capacity, 32, 128]`.
    changes: DeviceBuffer,
    /// The decays, FP32, `[capacity, 32]`.
    pub decays: DeviceBuffer,
    /// The most rows a window may have.
    capacity: usize,
}

impl GdnWindow {
    /// Allocates buffers for windows of up to `capacity` rows.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn new((context, capacity): (&Context, usize)) -> Result<Self> {
        Ok(Self {
            projected: context.alloc(capacity * PROJECTED * 2)?,
            keys: context.alloc(capacity * GATED / 2 * 4)?,
            changes: context.alloc(capacity * GATED * 4)?,
            decays: context.alloc(capacity * HEADS * 4)?,
            capacity,
        })
    }

    /// The addresses the kernels take. Without a state, its addresses are 0.
    fn memory(&self, state: Option<&GdnState>) -> GdnLayerMemory {
        GdnLayerMemory {
            state: state.map_or(0, |state| state.recurrent.ptr().0),
            history: state.map_or(0, |state| state.history.ptr().0),
            projected: self.projected.ptr().0,
            keys: self.keys.ptr().0,
            changes: self.changes.ptr().0,
            decays: self.decays.ptr().0,
        }
    }
}

/// Memory every layer can share, because nothing in it outlives a block.
#[derive(Debug)]
pub struct GdnScratch {
    /// The gated output, BF16, `[capacity, 4096]`.
    pub gated: DeviceBuffer,
    /// The most rows a window may have.
    capacity: usize,
}

impl GdnScratch {
    /// Allocates scratch for windows of up to `capacity` rows.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn new((context, capacity): (&Context, usize)) -> Result<Self> {
        Ok(Self {
            gated: context.alloc(capacity * GATED * 2)?,
            capacity,
        })
    }
}

/// The layers a commit covers, in a device table.
#[derive(Debug)]
pub struct GdnCommitTable {
    /// The table.
    entries: DeviceBuffer,
    /// Layers in it.
    layers: u32,
    /// The most rows every window can have.
    capacity: usize,
}

impl GdnCommitTable {
    /// Writes the table. The buffers must outlive every commit that uses it.
    ///
    /// # Errors
    ///
    /// Fails if there is no layer or the driver refuses.
    pub fn new((context, layers): (&Context, &[(&GdnState, &GdnWindow)])) -> Result<Self> {
        let entries: Vec<GdnLayerMemory> = layers
            .iter()
            .map(|(state, window)| window.memory(Some(state)))
            .collect();
        let count = u32::try_from(layers.len()).unwrap_or(u32::MAX);
        let capacity = layers.iter().map(|(_, window)| window.capacity).min();
        let Some(capacity) = capacity else {
            return Err(KernelError::Invalid {
                kernel: "gdn_commit",
                reason: "no layers".to_owned(),
            });
        };

        let buffer = context.alloc(entries.len() * size_of::<GdnLayerMemory>())?;
        buffer.write_structs((0, &entries))?;
        Ok(Self {
            entries: buffer,
            layers: count,
            capacity,
        })
    }
}

/// The state of every slot for every layer, in device tables, for mixed windows.
#[derive(Debug)]
pub struct GdnSlots {
    /// The states, `[layers, slots]`.
    states: DeviceBuffer,
    /// The layers' windows, for the commit.
    windows: DeviceBuffer,
    /// Layers.
    layers: u32,
    /// Slots.
    slots: u32,
    /// The most rows a window can have.
    capacity: usize,
}

impl GdnSlots {
    /// Writes the tables, from each layer's window and the state of every slot for it. The buffers must outlive
    /// every launch that uses the tables.
    ///
    /// # Errors
    ///
    /// Fails if there is no layer, if a layer has another number of slots than the first, or none, or more
    /// than 8, and if the driver refuses.
    pub fn new((context, layers): (&Context, &[(&GdnWindow, Vec<&GdnState>)])) -> Result<Self> {
        let slots = layers.first().map_or(0, |(_, states)| states.len());
        let same = layers.iter().all(|(_, states)| states.len() == slots);
        if slots == 0 || slots > BATCH_SEGMENTS || !same {
            return Err(KernelError::Invalid {
                kernel: "gdn",
                reason: format!("{} layers with {slots} slots in the first", layers.len()),
            });
        }

        let states: Vec<GdnSlotMemory> = layers
            .iter()
            .flat_map(|(_, states)| states)
            .map(|state| GdnSlotMemory {
                state: state.recurrent.ptr().0,
                history: state.history.ptr().0,
            })
            .collect();
        let windows: Vec<GdnLayerMemory> = layers
            .iter()
            .map(|(window, _)| window.memory(None))
            .collect();
        let state_buffer = context.alloc(states.len() * size_of::<GdnSlotMemory>())?;
        state_buffer.write_structs((0, &states))?;
        let window_buffer = context.alloc(windows.len() * size_of::<GdnLayerMemory>())?;
        window_buffer.write_structs((0, &windows))?;
        Ok(Self {
            states: state_buffer,
            windows: window_buffer,
            layers: width(layers.len()),
            slots: width(slots),
            capacity: layers
                .iter()
                .map(|(window, _)| window.capacity)
                .min()
                .unwrap_or(0),
        })
    }

    /// The slots' states for a layer.
    fn states_of(&self, layer: usize) -> DevicePtr {
        self.states
            .ptr()
            .offset(layer * self.slots as usize * size_of::<GdnSlotMemory>())
    }
}

/// What turns a [`GdnForward`] into one of a mixed window. The state that it names is then not used.
#[derive(Clone, Copy, Debug)]
pub struct GdnBatch<'a> {
    /// The slots.
    pub slots: &'a GdnSlots,
    /// The layer's place in them.
    pub layer: usize,
    /// The segments, a [`crate::params::batch::BatchWindow`] in device memory.
    pub batch: DevicePtr,
    /// The most segments that the launch has to cover. Fewer may be in `batch`.
    pub segments: u32,
}

/// One window of one layer.
#[derive(Clone, Copy, Debug)]
pub struct GdnForward<'a> {
    /// The weights.
    pub layer: &'a GdnLayer,
    /// The committed state, read only, except by [`GdnKernels::forward_prompt`], which commits the window.
    pub state: &'a GdnState,
    /// Receives what the commit needs.
    pub window: &'a GdnWindow,
    /// Shared by all layers.
    pub scratch: &'a GdnScratch,
    /// The BF16 input, `[tokens, 2048]`.
    pub input: DevicePtr,
    /// The BF16 output, `[tokens, 2048]`.
    pub output: DevicePtr,
    /// Rows in the window.
    pub tokens: u32,
}

impl GdnForward<'_> {
    /// The stacked input projections.
    fn input_product(&self) -> Product {
        Product {
            weight: self.layer.input.weight,
            inputs: Activations::Bf16(self.input),
            output: Output::Bf16(self.window.projected.ptr()),
            tokens: self.tokens,
        }
    }

    /// The output projection.
    fn output_product(&self) -> Product {
        Product {
            weight: self.layer.out.weight,
            inputs: Activations::Bf16(self.scratch.gated.ptr()),
            output: Output::Bf16(self.output),
            tokens: self.tokens,
        }
    }

    /// The parameters of the recurrence.
    fn delta(&self) -> GdnDeltaParams {
        GdnDeltaParams {
            memory: self.window.memory(Some(self.state)),
            conv: self.layer.conv.ptr().0,
            a_log: self.layer.a_log.ptr().0,
            dt_bias: self.layer.dt_bias.ptr().0,
            norm: self.layer.norm.ptr().0,
            gated: self.scratch.gated.ptr().0,
            tokens: self.tokens,
            reserved: 0,
        }
    }

    /// Checks that the window fits the buffers.
    fn check(&self) -> Result<()> {
        let capacity = self.window.capacity.min(self.scratch.capacity);
        check_rows(("gdn_delta", self.tokens, capacity))
    }
}

/// Refuses an empty window or one larger than its buffers.
fn check_rows((kernel, rows, capacity): (&'static str, u32, usize)) -> Result<()> {
    if rows == 0 || rows as usize > capacity {
        return Err(KernelError::Invalid {
            kernel,
            reason: format!("{rows} rows, the buffers hold 1 to {capacity}"),
        });
    }

    Ok(())
}

/// The launch of a kernel with a block for each value head of `units` windows or layers.
fn head_dims(units: u32) -> Dims {
    Dims {
        blocks: units * width(HEADS),
        threads: THREADS,
        shared_bytes: 0,
    }
}

/// The kernels of this family, loaded on one context.
#[derive(Clone, Debug)]
pub struct GdnKernels {
    /// `gdn_delta`.
    delta: Function,
    /// `gdn_commit`.
    commit: Function,
    /// `gdn_delta_batch`.
    delta_batch: Function,
    /// `gdn_commit_batch`.
    commit_batch: Function,
    /// `gdn_delta_prompt`.
    delta_prompt: Function,
    /// `gdn_history`.
    history: Function,
    /// The products.
    dense: DenseKernels,
}

impl GdnKernels {
    /// Loads the modules.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects an image or a kernel is missing.
    pub fn load(context: &Context) -> Result<Self> {
        let gdn = Module::load(context, GDN_IMAGE)?;
        Ok(Self {
            delta: gdn.function("gdn_delta")?,
            commit: gdn.function("gdn_commit")?,
            delta_batch: gdn.function("gdn_delta_batch")?,
            commit_batch: gdn.function("gdn_commit_batch")?,
            delta_prompt: gdn.function("gdn_delta_prompt")?,
            history: gdn.function("gdn_history")?,
            dense: DenseKernels::load(context)?,
        })
    }

    /// Returns every kernel with the size of its Rust parameter struct.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        vec![
            (&self.delta, size_of::<GdnDeltaParams>()),
            (&self.commit, size_of::<GdnCommitParams>()),
            (&self.delta_batch, size_of::<GdnBatchParams>()),
            (&self.commit_batch, size_of::<GdnBatchCommitParams>()),
            (&self.delta_prompt, size_of::<GdnDeltaParams>()),
            (&self.history, size_of::<GdnDeltaParams>()),
        ]
    }

    /// Queues the four input projections.
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit its buffers or the driver refuses.
    pub fn project(&self, (stream, forward): (&Stream, &GdnForward<'_>)) -> Result<()> {
        forward.check()?;
        self.dense.product((stream, &forward.input_product()))
    }

    /// Queues the convolution, the recurrence and the gated norm. Follows [`Self::project`].
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit its buffers or the driver refuses.
    pub fn recur(&self, (stream, forward): (&Stream, &GdnForward<'_>)) -> Result<()> {
        forward.check()?;
        Ok(stream.launch((&self.delta, head_dims(1), &forward.delta()))?)
    }

    /// Queues the output projection. Follows [`Self::recur`].
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit its buffers or the driver refuses.
    pub fn project_out(&self, (stream, forward): (&Stream, &GdnForward<'_>)) -> Result<()> {
        forward.check()?;
        self.dense.product((stream, &forward.output_product()))
    }

    /// Queues the whole block, in three launches. The committed state is not changed.
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit its buffers or the driver refuses.
    pub fn forward(&self, (stream, forward): (&Stream, &GdnForward<'_>)) -> Result<()> {
        self.project((stream, forward))?;
        self.recur((stream, forward))?;
        self.project_out((stream, forward))
    }

    /// Queues the convolution, the recurrence and the gated norm of a prompt chunk, and commits all its rows: the
    /// state is written at the chunk's end, then the convolution's history. Follows [`Self::project`]. The state and
    /// every output have the bits of [`Self::recur`] followed by [`Self::commit`] of every row, but the window
    /// buffers keep only the projections.
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit its buffers or the driver refuses.
    pub fn recur_prompt(&self, (stream, forward): (&Stream, &GdnForward<'_>)) -> Result<()> {
        forward.check()?;
        let params = forward.delta();
        stream.launch((&self.delta_prompt, head_dims(1), &params))?;
        Ok(stream.launch((&self.history, head_dims(1), &params))?)
    }

    /// Queues the whole block for a prompt chunk and commits it, in four launches: [`Self::forward`] and the commit
    /// of every row, without replaying the rows.
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit its buffers or the driver refuses.
    pub fn forward_prompt(&self, (stream, forward): (&Stream, &GdnForward<'_>)) -> Result<()> {
        self.project((stream, forward))?;
        self.recur_prompt((stream, forward))?;
        self.project_out((stream, forward))
    }

    /// Queues the whole block for a prompt chunk and commits it as [`Self::forward_prompt`] does, with the wide-tile
    /// products of prompt passes. The bits are the same.
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit its buffers or the driver refuses.
    pub fn forward_prompt_wide(
        &self,
        (stream, forward, wide): (&Stream, &GdnForward<'_>, &WideKernels),
    ) -> Result<()> {
        forward.check()?;
        wide.product((stream, &forward.input_product()))?;
        self.recur_prompt((stream, forward))?;
        wide.product((stream, &forward.output_product()))
    }

    /// Queues the commit of the first `rows` rows of the last window to every layer of the table,
    /// in one launch. Nothing is queued for 0 rows. `rows` must not exceed that window's rows.
    ///
    /// # Errors
    ///
    /// Fails if `rows` exceeds the buffers' capacity or the driver refuses.
    pub fn commit(&self, (stream, table, rows): (&Stream, &GdnCommitTable, u32)) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }

        check_rows(("gdn_commit", rows, table.capacity))?;
        let params = GdnCommitParams {
            layers: table.entries.ptr().0,
            rows,
            reserved: 0,
        };
        Ok(stream.launch((&self.commit, head_dims(table.layers), &params))?)
    }

    /// Queues the whole block for a mixed window, in three launches like [`Self::forward`]. No committed state
    /// is changed.
    ///
    /// # Errors
    ///
    /// Fails if the window does not fit its buffers or the driver refuses.
    pub fn forward_batch(
        &self,
        (stream, forward, batch): (&Stream, &GdnForward<'_>, &GdnBatch<'_>),
    ) -> Result<()> {
        self.project((stream, forward))?;
        let params = GdnBatchParams {
            window: forward.delta(),
            slots: batch.slots.states_of(batch.layer).0,
            batch: batch.batch.0,
        };
        stream.launch((&self.delta_batch, head_dims(batch.segments), &params))?;
        self.project_out((stream, forward))
    }

    /// Queues the commit of a mixed window to every layer, in one launch. `batch` has the segments that keep
    /// rows, `segments` of them, each with the number of rows to keep instead of all its rows, at least 1.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn commit_batch(
        &self,
        (stream, slots, batch, segments): (&Stream, &GdnSlots, DevicePtr, u32),
    ) -> Result<()> {
        if segments == 0 {
            return Ok(());
        }

        check_rows(("gdn_commit_batch", segments, slots.capacity))?;
        let params = GdnBatchCommitParams {
            layers: slots.windows.ptr().0,
            slots: slots.states.ptr().0,
            batch: batch.0,
            layer_count: slots.layers,
            slot_count: slots.slots,
        };
        let dims = head_dims(segments * slots.layers);
        Ok(stream.launch((&self.commit_batch, dims, &params))?)
    }
}

#[cfg(test)]
mod tests {
    use super::check_rows;

    mod check_rows_limits {
        use super::check_rows;

        #[test]
        fn accepts_one_row_to_the_capacity_only() {
            assert!(check_rows(("k", 0, 8)).is_err());
            assert!(check_rows(("k", 1, 8)).is_ok());
            assert!(check_rows(("k", 8, 8)).is_ok());
            assert!(check_rows(("k", 9, 8)).is_err());
        }
    }
}
