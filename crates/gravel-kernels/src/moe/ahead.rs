//! The router ahead: the next layer's router on this layer's expert input, so that the host can copy in the experts that
//! the next layer is likely to take before it plans. See `docs/spec/expert-prediction.md`.
//!
//! One launch per layer below the last, `moe_ahead`, beside the expert block. Its blocks compute the logits as `moe_logits`
//! does, but keep them FP32; the last block to finish ranks them, merges the rows and writes the layer's [`AheadRecords`]
//! entry in mapped host memory.
//!
//! # A record
//!
//! | Offset | Content |
//! |---|---|
//! | 0 | `u32` the window number, written last with release order; the record is complete once it matches |
//! | 4 | `u32` how many experts follow |
//! | 16 | the experts as bytes, each once, best first: by their best rank in any row of the window, then by index |
//!
//! A row lists its `best` experts by logit, ties to the lower index. The logits are not rounded to BF16 as the router's
//! are, so the order may differ from the router's at near ties; for a guess that does not matter.

use super::{EXPERTS, MAX_ROWS, MoeLayer};
use crate::params::moe::MoeAheadParams;
use crate::params::{AHEAD_IDS_AT, AHEAD_MOST, AHEAD_RECORD_BYTES};
use crate::{KernelError, Result};
use gravel_sys::cuda::{
    Context, DeviceBuffer, DevicePtr, Dims, Function, HostView, Module, Stream,
};
use std::sync::atomic::Ordering;

/// The kernel.
const AHEAD_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe_ahead.cubin"));
/// Blocks that cover the logits of all experts for some rows.
const EXPERT_BLOCKS: u32 = 16;
/// Rows that one block computes the logits of.
const BLOCK_ROWS: u32 = 8;

/// The most experts of each row that a record can list.
pub const MOST: usize = AHEAD_MOST;

/// The records of every layer below the last, in mapped host memory, as the host reads them.
#[derive(Clone, Copy, Debug)]
pub struct AheadRecords<'a> {
    /// The memory, at least [`Self::bytes`] for the layers.
    pub view: &'a HostView,
}

impl AheadRecords<'_> {
    /// Bytes of the records of `layers` layers.
    #[must_use]
    pub const fn bytes(layers: usize) -> usize {
        layers * AHEAD_RECORD_BYTES
    }

    /// Where the record of a layer starts.
    #[must_use]
    pub const fn offset(layer: usize) -> usize {
        layer * AHEAD_RECORD_BYTES
    }

    /// Reads the experts of a layer's record into `out` and returns true, if its window number is `window`. Returns false
    /// and leaves `out` alone if the record is not there yet.
    ///
    /// # Errors
    ///
    /// Fails if the layer has no record in the memory, or the record is malformed.
    pub fn read(&self, (layer, window, out): (usize, u32, &mut Vec<u8>)) -> Result<bool> {
        let at = Self::offset(layer);
        if at + AHEAD_RECORD_BYTES > self.view.len() {
            return Err(KernelError::Invalid {
                kernel: "moe_ahead",
                reason: format!("no record for layer {layer}"),
            });
        }

        if self.view.atomic_u32(at).load(Ordering::Acquire) != window {
            return Ok(false);
        }

        let count = self.view.atomic_u32(at + 4).load(Ordering::Relaxed) as usize;
        if count > EXPERTS {
            return Err(KernelError::Invalid {
                kernel: "moe_ahead",
                reason: format!("layer {layer} lists {count} experts"),
            });
        }

        out.resize(count, 0);
        self.view.read((at + AHEAD_IDS_AT, out.as_mut_slice()))?;
        Ok(true)
    }
}

/// The device memory of the kernel: the logits of the longest window, and the count of blocks done.
#[derive(Debug)]
pub struct AheadScratch {
    /// The logits, FP32 `[rows, 256]`, then the count.
    buffer: DeviceBuffer,
    /// Rows it has room for.
    rows: usize,
}

impl AheadScratch {
    /// Allocates the scratch for windows of up to `rows` rows, with the count at 0.
    ///
    /// # Errors
    ///
    /// Fails if `rows` is 0 or above [`MAX_ROWS`], or the card has no room.
    pub fn new((context, rows): (&Context, usize)) -> Result<Self> {
        if rows == 0 || rows > MAX_ROWS {
            return Err(KernelError::Invalid {
                kernel: "moe_ahead",
                reason: format!("{rows} rows is not between 1 and {MAX_ROWS}"),
            });
        }

        let buffer = context.alloc(Self::count_at(rows) + 4)?;
        buffer.write((Self::count_at(rows), &[0u32]))?;
        Ok(Self { buffer, rows })
    }

    /// Where the count is.
    const fn count_at(rows: usize) -> usize {
        rows * EXPERTS * 4
    }
}

/// What one launch works on.
#[derive(Clone, Copy, Debug)]
pub struct AheadWindow {
    /// This layer's expert input, BF16 `[rows, 2048]`.
    pub x: DevicePtr,
    /// The window number, one `u32`.
    pub window: DevicePtr,
    /// The device's address of this layer's record.
    pub record: DevicePtr,
    /// Rows, at least 1.
    pub rows: u32,
    /// Experts of each row to list, 1 to [`MOST`].
    pub best: u32,
    /// The layer whose input this is.
    pub layer: u32,
}

/// The kernel, loaded on one context.
#[derive(Clone, Debug)]
pub struct AheadKernels {
    /// `moe_ahead`.
    ahead: Function,
}

impl AheadKernels {
    /// Loads the kernel.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects the image.
    pub fn load(context: &Context) -> Result<Self> {
        let module = Module::load(context, AHEAD_IMAGE)?;
        Ok(Self {
            ahead: module.function("moe_ahead")?,
        })
    }

    /// Returns the kernel with the size of its Rust parameter struct.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        vec![(&self.ahead, size_of::<MoeAheadParams>())]
    }

    /// Builds the parameters of one layer for windows of one size, with the router of the layer after it. They stay valid
    /// for as long as the buffers do.
    ///
    /// # Errors
    ///
    /// Fails if the window has no rows or more than the scratch has room for, or `best` is not between 1 and [`MOST`].
    pub fn params(
        (next, scratch, window): (&MoeLayer, &AheadScratch, &AheadWindow),
    ) -> Result<MoeAheadParams> {
        if window.rows == 0 || window.rows as usize > scratch.rows {
            return Err(KernelError::Invalid {
                kernel: "moe_ahead",
                reason: format!("{} rows is not between 1 and {}", window.rows, scratch.rows),
            });
        }

        if window.best == 0 || window.best as usize > MOST {
            return Err(KernelError::Invalid {
                kernel: "moe_ahead",
                reason: format!(
                    "{} experts per row is not between 1 and {MOST}",
                    window.best
                ),
            });
        }

        Ok(MoeAheadParams {
            x: window.x.0,
            router: next.buffer.ptr().0,
            logits: scratch.buffer.ptr().0,
            arrived: scratch
                .buffer
                .ptr()
                .offset(AheadScratch::count_at(scratch.rows))
                .0,
            window: window.window.0,
            record: window.record.0,
            rows: window.rows,
            best: window.best,
            layer: window.layer,
            reserved: 0,
        })
    }

    /// Queues the kernel.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn launch(&self, (stream, params): (&Stream, &MoeAheadParams)) -> Result<()> {
        let dims = Dims {
            blocks: EXPERT_BLOCKS * params.rows.div_ceil(BLOCK_ROWS),
            threads: 256,
            shared_bytes: 0,
        };
        Ok(stream.launch((&self.ahead, dims, params))?)
    }
}
