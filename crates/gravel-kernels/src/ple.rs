//! The kernels of the n-gram embedding. See `docs/spec/decode-contract.md`.
//!
//! A window runs as `rows`, the key and value projections, `gate` and `conv`, all queued by
//! [`PleKernels::forward`]. The first kernel waits for the host to deliver the rows to a [`RowMailbox`],
//! so the window can be launched, or be a captured graph, before the drive has answered.
//!
//! The embedding is kept without the table's scale, which multiplies the projections' outputs instead.
//! The scale has 5 significant bits and FP8 has 4, so the scaled value needs up to 9 and BF16 has 8. The
//! unscaled one fits exactly, and the reference does not round here either.
//!
//! The BF16 projections start on `gemm_bf16`, loaded from its own module, until the `dense` family
//! offers a linear layer that keeps FP32 outputs.

use std::sync::atomic::Ordering;
use std::time::Duration;

use gravel_sys::cuda::{
    Context, CudaError, DeviceBuffer, DevicePtr, Dims, Function, MappedHost, Module, Pod, Stream,
};

use crate::params::GemmBf16Params;
use crate::params::ple::{PleCommitParams, PleConvParams, PleGateParams, PleRowsParams};
use crate::{DENSE_BF16_IMAGE, KernelError, Result, tile_blocks, tile_dims};

/// The compiled kernels.
const PLE_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ple.cubin"));

/// Values of one stream, and of one token's embedding.
const HIDDEN: usize = 2048;
/// Values of one token's streams.
const WIDTH: usize = 4 * HIDDEN;
/// Positions of history the convolution needs.
pub const HISTORY_ROWS: usize = 9;
/// The longest window the kernels take.
pub const MAX_TOKENS: usize = 1024;
/// Bytes of one token's FP8 rows.
const TOKEN_ROW_BYTES: usize = HIDDEN;
/// Bytes between the two words of a mailbox, so that the two sides do not share a cache line.
const WORD_SPACING: usize = 128;
/// The longest wait the kernel can count, in nanoseconds: its clock count must not overflow.
const MAX_LIMIT_NS: u64 = u64::MAX / 4;
/// The host's word while the rows are on their way.
const PENDING: u32 = 0;
/// The host's word once the rows are there.
const READY: u32 = 1;
/// The host's word when the rows will not come.
const FAILED: u32 = 2;

/// One window's n-gram rows in host memory the GPU reads, with the words that announce them.
///
/// The host calls [`Self::begin`] before it launches a window, then writes the rows and calls
/// [`Self::publish`] or [`Self::fail`]. After the window, [`Self::faulted`] says whether the kernel gave
/// up, in which case the window's outputs are NaN and must be dropped.
#[derive(Debug)]
pub struct RowMailbox {
    /// The rows, then the host's word, then the device's.
    memory: MappedHost,
    /// Tokens it has room for.
    capacity: usize,
}

impl RowMailbox {
    /// Allocates a mailbox for windows of at most `capacity` tokens. `context` is any live context; the
    /// memory is mapped for all of them.
    ///
    /// # Errors
    ///
    /// Fails if the capacity is not between 1 and [`MAX_TOKENS`], or the driver cannot pin the memory.
    pub fn new((context, capacity): (&Context, usize)) -> Result<Self> {
        check_tokens(("a row mailbox", capacity, MAX_TOKENS))?;
        let memory = context.alloc_mapped_host(capacity * TOKEN_ROW_BYTES + 2 * WORD_SPACING)?;
        let mailbox = Self { memory, capacity };
        mailbox.begin();
        Ok(mailbox)
    }

    /// Tokens it has room for.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The offset of the host's word.
    fn ready_offset(&self) -> usize {
        self.capacity * TOKEN_ROW_BYTES
    }

    /// The offset of the device's word.
    fn fault_offset(&self) -> usize {
        self.ready_offset() + WORD_SPACING
    }

    /// Clears both words. No window may be using the mailbox.
    pub fn begin(&self) {
        let view = self.memory.view();
        view.atomic_u32(self.fault_offset())
            .store(0, Ordering::Release);
        view.atomic_u32(self.ready_offset())
            .store(PENDING, Ordering::Release);
    }

    /// Writes FP8 rows at a byte offset of `[tokens, 16, 128]`.
    ///
    /// # Errors
    ///
    /// Fails if the bytes do not fit.
    pub fn write(&self, (offset, rows): (usize, &[u8])) -> std::result::Result<(), CudaError> {
        let capacity = self.ready_offset();
        if offset + rows.len() > capacity {
            return Err(CudaError::OutOfBounds {
                offset,
                bytes: rows.len(),
                capacity,
            });
        }

        self.memory.view().write((offset, rows))
    }

    /// Announces that every row of the window is written.
    pub fn publish(&self) {
        self.ring(READY);
    }

    /// Announces that the rows will not come, which ends the kernel's wait.
    pub fn fail(&self) {
        self.ring(FAILED);
    }

    /// Stores the host's word, after everything written before.
    fn ring(&self, word: u32) {
        self.memory
            .view()
            .atomic_u32(self.ready_offset())
            .store(word, Ordering::Release);
    }

    /// Returns whether the last window's kernel gave up on the rows. Valid once the window has finished.
    #[must_use]
    pub fn faulted(&self) -> bool {
        self.memory
            .view()
            .atomic_u32(self.fault_offset())
            .load(Ordering::Acquire)
            != 0
    }
}

/// The tensors of `model.language_model.layers.1.ple`, as BF16 bits in the checkpoint's order.
#[derive(Clone, Copy, Debug)]
pub struct PleTensors<'a> {
    /// `key_proj.weight`, `[8192, 2048]`.
    pub key_proj: &'a [u16],
    /// `value_proj.weight`, `[2048, 2048]`.
    pub value_proj: &'a [u16],
    /// `norm_key.weight`, `[8192]`.
    pub norm_key: &'a [u16],
    /// `norm_query.weight`, `[8192]`.
    pub norm_query: &'a [u16],
    /// `norm_conv.weight`, `[8192]`.
    pub norm_conv: &'a [u16],
    /// `conv1d.weight`, `[8192, 1, 4]`.
    pub conv: &'a [u16],
    /// The n-gram table's scale.
    pub scale: f32,
}

/// The weights on one card: 42 MB.
#[derive(Debug)]
pub struct PleWeights {
    /// `key_proj`.
    key_proj: DeviceBuffer,
    /// `value_proj`.
    value_proj: DeviceBuffer,
    /// `norm_key`.
    norm_key: DeviceBuffer,
    /// `norm_query`.
    norm_query: DeviceBuffer,
    /// `norm_conv`.
    norm_conv: DeviceBuffer,
    /// `conv1d`.
    conv: DeviceBuffer,
    /// The table's scale.
    scale: f32,
}

/// Uploads one tensor after checking its size.
fn upload<T: Pod>(
    context: &Context,
    (name, values, expected): (&str, &[T], usize),
) -> Result<DeviceBuffer> {
    if values.len() != expected {
        return Err(KernelError::Invalid {
            kernel: "ple",
            reason: format!("{name} has {} values, expected {expected}", values.len()),
        });
    }

    let buffer = context.alloc(size_of_val(values))?;
    buffer.write((0, values))?;
    Ok(buffer)
}

impl PleWeights {
    /// Uploads the weights.
    ///
    /// # Errors
    ///
    /// Fails if a tensor has the wrong size or the card has no room.
    pub fn upload((context, tensors): (&Context, &PleTensors<'_>)) -> Result<Self> {
        let up = |name, values, expected| upload(context, (name, values, expected));
        Ok(Self {
            key_proj: up("key_proj", tensors.key_proj, WIDTH * HIDDEN)?,
            value_proj: up("value_proj", tensors.value_proj, HIDDEN * HIDDEN)?,
            norm_key: up("norm_key", tensors.norm_key, WIDTH)?,
            norm_query: up("norm_query", tensors.norm_query, WIDTH)?,
            norm_conv: up("norm_conv", tensors.norm_conv, WIDTH)?,
            conv: up("conv1d", tensors.conv, WIDTH * 4)?,
            scale: tensors.scale,
        })
    }
}

/// One sequence's committed state: the last 9 rows of normalized `G`, oldest first, 147 KB.
#[derive(Debug)]
pub struct PleState {
    /// BF16 `[9, 8192]`.
    history: DeviceBuffer,
}

impl PleState {
    /// Allocates the state of a sequence's start.
    ///
    /// # Errors
    ///
    /// Fails if the card has no room.
    pub fn new(context: &Context) -> Result<Self> {
        let state = Self {
            history: context.alloc(HISTORY_ROWS * WIDTH * 2)?,
        };
        state.reset()?;
        Ok(state)
    }

    /// Returns to the start of a sequence. No launch may be using the state.
    ///
    /// # Errors
    ///
    /// Fails if the driver reports a copy failure.
    pub fn reset(&self) -> Result<()> {
        Ok(self
            .history
            .write((0, vec![0u16; HISTORY_ROWS * WIDTH].as_slice()))?)
    }

    /// The BF16 history, `[9, 8192]`, for saving and restoring a sequence.
    #[must_use]
    pub fn history(&self) -> &DeviceBuffer {
        &self.history
    }
}

/// What one window computes on the way to its output, and what a commit needs.
#[derive(Debug)]
pub struct PleWindow {
    /// BF16 embedding without its scale, `[capacity, 2048]`.
    embedding: DeviceBuffer,
    /// FP32 keys, `[capacity, 8192]`.
    keys: DeviceBuffer,
    /// FP32 values, `[capacity, 2048]`.
    values: DeviceBuffer,
    /// BF16 gated values, `[capacity, 8192]`.
    gated: DeviceBuffer,
    /// BF16 normalized gated values, `[capacity, 8192]`.
    normed: DeviceBuffer,
    /// Tokens it has room for.
    capacity: usize,
}

impl PleWindow {
    /// Allocates buffers for windows of at most `capacity` tokens, 76 KB each.
    ///
    /// # Errors
    ///
    /// Fails if the capacity is not between 1 and [`MAX_TOKENS`], or the card has no room.
    pub fn new((context, capacity): (&Context, usize)) -> Result<Self> {
        check_tokens(("a PLE window", capacity, MAX_TOKENS))?;
        Ok(Self {
            embedding: context.alloc(capacity * HIDDEN * 2)?,
            keys: context.alloc(capacity * WIDTH * 4)?,
            values: context.alloc(capacity * HIDDEN * 4)?,
            gated: context.alloc(capacity * WIDTH * 2)?,
            normed: context.alloc(capacity * WIDTH * 2)?,
            capacity,
        })
    }

    /// The BF16 normalized gated values, `[tokens, 8192]`: what a commit appends to the history.
    #[must_use]
    pub fn normed(&self) -> &DeviceBuffer {
        &self.normed
    }

    /// The FP32 key and value projections, `[tokens, 8192]` and `[tokens, 2048]`, without the table's
    /// scale. For checking each stage on its own.
    #[must_use]
    pub fn projections(&self) -> (&DeviceBuffer, &DeviceBuffer) {
        (&self.keys, &self.values)
    }
}

/// One window's run.
#[derive(Clone, Copy, Debug)]
pub struct PleForward<'a> {
    /// The weights.
    pub weights: &'a PleWeights,
    /// The committed state, which is only read.
    pub state: &'a PleState,
    /// The window's buffers.
    pub window: &'a PleWindow,
    /// Where the host delivers the rows.
    pub mailbox: &'a RowMailbox,
    /// How long the first kernel waits for them.
    pub limit: Duration,
    /// BF16 streams, `[tokens, 4, 2048]`.
    pub streams: DevicePtr,
    /// BF16 output of the same shape; may be `streams`.
    pub output: DevicePtr,
    /// Tokens in the window.
    pub tokens: usize,
}

/// One window's commit.
#[derive(Clone, Copy, Debug)]
pub struct PleCommit<'a> {
    /// The committed state to advance.
    pub state: &'a PleState,
    /// The window's buffers, as [`PleKernels::forward`] left them.
    pub window: &'a PleWindow,
    /// The window's accepted rows, from 0 to its tokens.
    pub rows: usize,
}

/// The kernels of the n-gram embedding, loaded on one context.
#[derive(Clone, Debug)]
pub struct PleKernels {
    /// Where they run.
    context: Context,
    /// `ple_rows`.
    rows: Function,
    /// `gemm_bf16`.
    gemm: Function,
    /// `ple_gate`.
    gate: Function,
    /// `ple_conv`.
    conv: Function,
    /// `ple_commit`.
    commit: Function,
}

/// Checks a number of tokens, and converts it for a launch.
fn check_tokens((what, tokens, limit): (&'static str, usize, usize)) -> Result<u32> {
    u32::try_from(tokens)
        .ok()
        .filter(|_| (1..=limit).contains(&tokens))
        .ok_or_else(|| KernelError::Invalid {
            kernel: "ple",
            reason: format!("{what} of {tokens} tokens, outside 1 to {limit}"),
        })
}

/// Launch dimensions without dynamic shared memory.
fn dims((blocks, threads): (u32, u32)) -> Dims {
    Dims {
        blocks,
        threads,
        shared_bytes: 0,
    }
}

impl PleKernels {
    /// Loads the kernels on `context`.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects an image or a kernel is missing.
    pub fn load(context: &Context) -> Result<Self> {
        let ple = Module::load(context, PLE_IMAGE)?;
        Ok(Self {
            context: context.clone(),
            rows: ple.function("ple_rows")?,
            gemm: Module::load(context, DENSE_BF16_IMAGE)?.function("gemm_bf16")?,
            gate: ple.function("ple_gate")?,
            conv: ple.function("ple_conv")?,
            commit: ple.function("ple_commit")?,
        })
    }

    /// Returns every kernel with the size of its Rust parameter struct, to check against the sizes the
    /// driver reads from the compiled images.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        vec![
            (&self.rows, size_of::<PleRowsParams>()),
            (&self.gemm, size_of::<GemmBf16Params>()),
            (&self.gate, size_of::<PleGateParams>()),
            (&self.conv, size_of::<PleConvParams>()),
            (&self.commit, size_of::<PleCommitParams>()),
        ]
    }

    /// Queues the whole block for a window: `output = streams + PLE(streams, rows)`.
    ///
    /// # Errors
    ///
    /// Fails if the tokens do not fit the window or the mailbox, or the driver refuses a launch.
    pub fn forward(&self, (stream, run): (&Stream, &PleForward<'_>)) -> Result<()> {
        let limit = run.window.capacity.min(run.mailbox.capacity);
        let tokens = check_tokens(("a window", run.tokens, limit))?;
        self.queue_rows((stream, run, tokens))?;
        let window = run.window;
        let gemm = |weights: &DeviceBuffer, output: &DeviceBuffer, rows: u32| {
            let params = GemmBf16Params {
                weights: weights.ptr().0,
                inputs: window.embedding.ptr().0,
                output: output.ptr().0,
                rows,
                cols: crate::width(HIDDEN),
                tokens,
                reserved: 0,
            };
            stream.launch((&self.gemm, tile_dims(tile_blocks((rows, tokens))), &params))
        };
        gemm(&run.weights.key_proj, &window.keys, crate::width(WIDTH))?;
        gemm(
            &run.weights.value_proj,
            &window.values,
            crate::width(HIDDEN),
        )?;

        let gate = PleGateParams {
            streams: run.streams.0,
            keys: window.keys.ptr().0,
            values: window.values.ptr().0,
            norm_key: run.weights.norm_key.ptr().0,
            norm_query: run.weights.norm_query.ptr().0,
            norm_conv: run.weights.norm_conv.ptr().0,
            gated: window.gated.ptr().0,
            normed: window.normed.ptr().0,
            scale: run.weights.scale,
            reserved: 0,
        };
        stream.launch((&self.gate, dims((4 * tokens, 256)), &gate))?;

        let conv = PleConvParams {
            streams: run.streams.0,
            output: run.output.0,
            gated: window.gated.ptr().0,
            normed: window.normed.ptr().0,
            history: run.state.history.ptr().0,
            weights: run.weights.conv.ptr().0,
        };
        Ok(stream.launch((&self.conv, dims((32 * tokens, 256)), &conv))?)
    }

    /// Queues the kernel that waits for the rows and decodes them.
    fn queue_rows(&self, (stream, run, tokens): (&Stream, &PleForward<'_>, u32)) -> Result<()> {
        let mailbox = run.mailbox;
        let base = self.context.device_pointer(mailbox.memory.view())?;
        let params = PleRowsParams {
            rows: base.0,
            ready: base.offset(mailbox.ready_offset()).0,
            fault: base.offset(mailbox.fault_offset()).0,
            embedding: run.window.embedding.ptr().0,
            limit_ns: u64::try_from(run.limit.as_nanos())
                .map_or(MAX_LIMIT_NS, |nanos| nanos.min(MAX_LIMIT_NS)),
            tokens,
            reserved: 0,
        };
        Ok(stream.launch((&self.rows, dims((tokens, 128)), &params))?)
    }

    /// Queues the commit of a window's first rows: afterwards the state is what that many single steps
    /// would have left. Zero rows queue nothing.
    ///
    /// # Errors
    ///
    /// Fails if the rows do not fit the window, or the driver refuses the launch.
    pub fn commit(&self, (stream, commit): (&Stream, &PleCommit<'_>)) -> Result<()> {
        if commit.rows == 0 {
            return Ok(());
        }

        let params = PleCommitParams {
            normed: commit.window.normed.ptr().0,
            history: commit.state.history.ptr().0,
            rows: check_tokens(("a commit", commit.rows, commit.window.capacity))?,
            reserved: 0,
        };
        Ok(stream.launch((&self.commit, dims((32, 256)), &params))?)
    }
}
