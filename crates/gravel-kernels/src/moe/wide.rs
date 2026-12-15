//! The routed experts of a prompt pass in wide tiles. See `kernels/nvidia/common/moe_wide.cu` and `docs/spec/prompt-path.md`.
//!
//! [`WideKernels::forward`] runs a layer's expert block over all rows of a pass at once, up to [`MAX_PASS_ROWS`]: the
//! router, the shared expert and the combine of [`MoeKernels`], and for the routed experts four kernels of their own.
//! These group the rows by expert on the card and run each expert in tasks of up to 64 rows, so an expert's weights
//! are read once per 64 of its rows instead of once per 8. The host never waits for the card.
//!
//! The arithmetic is that of [`MoeKernels::forward`] operation for operation, so a row's output has the same bits
//! as when the block runs on any other set of rows: a pass gives the bits of the same pass in 8-row jobs.
//!
//! Rows whose experts lack a slot are not run here: the combine waits for the host and records a fault, as in a
//! window. A pass brings in every expert of its layer, so that is a bug.

use super::mailbox::MailboxLayout;
use super::{MoeFp4Scratch, MoeKernels, MoeLayer, MoeScratch, MoeTier, MoeWindow, Stage};
use crate::params::moe::MoeWideParams;
use crate::{KernelError, Result};
use gravel_sys::cuda::{Context, DeviceBuffer, DevicePtr, Dims, Function, Stream};

/// The kernels.
static WIDE_IMAGE: &crate::arch::KernelImage = &crate::arch::MOE_WIDE;
/// The most rows of a pass.
pub const MAX_PASS_ROWS: usize = 16_384;
/// Routed experts in a layer: one block each in the grouping kernels.
const EXPERTS: u32 = 256;
/// Threads of every kernel of the family.
const THREADS: u32 = 256;
/// Blocks of a product kernel per SM: what fits at 44 KiB of shared memory and 256 threads each.
const BLOCKS_PER_SM: u32 = 2;
/// Bytes of the counts: one word per expert and the number of tasks, rounded up.
const COUNTS_BYTES: usize = 2048;

/// The device memory of a pass's expert blocks: that of [`MoeScratch`] for all of its rows, and the counts.
#[derive(Debug)]
pub struct WideScratch {
    /// The block's arrays.
    block: MoeScratch,
    /// Each expert's runs, then the tasks.
    counts: DeviceBuffer,
    /// Each run's input and hidden values rounded to NVFP4, for the FP4 kernels.
    fp4: Option<MoeFp4Scratch>,
}

impl WideScratch {
    /// Bytes of the scratch for passes of up to `rows` rows, with or without FP4: about 82 KiB a row, 327 MiB for
    /// 4,096, and 11.5 KiB a row more with FP4.
    #[must_use]
    pub fn bytes((rows, fp4): (usize, bool)) -> usize {
        let rounded = if fp4 { MoeFp4Scratch::bytes(rows) } else { 0 };
        MoeScratch::bytes(rows) + COUNTS_BYTES + rounded
    }

    /// Allocates scratch for passes of up to `rows` rows, and with `fp4` for the FP4 kernels.
    ///
    /// # Errors
    ///
    /// Fails if `rows` is 0 or above [`MAX_PASS_ROWS`], or the card has no room.
    pub fn new(context: &Context, (rows, fp4): (usize, bool)) -> Result<Self> {
        if rows == 0 || rows > MAX_PASS_ROWS {
            return Err(KernelError::Invalid {
                kernel: "moe_wide",
                reason: format!("{rows} rows is not between 1 and {MAX_PASS_ROWS}"),
            });
        }

        Ok(Self {
            block: MoeScratch {
                buffer: context.alloc(MoeScratch::bytes(rows))?,
                rows,
            },
            counts: context.alloc(COUNTS_BYTES)?,
            fp4: fp4
                .then(|| -> Result<MoeFp4Scratch> {
                    Ok(MoeFp4Scratch {
                        buffer: context.alloc(MoeFp4Scratch::bytes(rows))?,
                        rows,
                    })
                })
                .transpose()?,
        })
    }

    /// The FP4 arrays, for checks.
    #[must_use]
    pub fn fp4(&self) -> Option<&MoeFp4Scratch> {
        self.fp4.as_ref()
    }

    /// The block's arrays, for checks.
    #[must_use]
    pub fn block(&self) -> &MoeScratch {
        &self.block
    }
}

/// What a pass passes through the block.
#[derive(Clone, Copy, Debug)]
pub struct WideWindow {
    /// Block input, BF16 `[rows, 2048]`.
    pub x: DevicePtr,
    /// Block output, BF16 `[rows, 2048]`.
    pub y: DevicePtr,
    /// Mapped host memory for the chosen experts of the reported rows, `u16 [report_rows, 8]`, or null.
    pub report: DevicePtr,
    /// The first reported row.
    pub report_first: u32,
    /// Rows reported.
    pub report_rows: u32,
    /// Rows, at least 1.
    pub rows: u32,
}

/// The kernels of the wide path, loaded on one context.
#[derive(Clone, Debug)]
pub struct WideKernels {
    /// `moe_wide_count`.
    count: Function,
    /// `moe_wide_group`.
    group: Function,
    /// `moe_wide_gate_up`.
    gate_up: Function,
    /// `moe_wide_down`.
    down: Function,
    /// `moe_wide_quantize`.
    quantize: Function,
    /// `moe_wide_gate_up_fp4`.
    gate_up_fp4: Function,
    /// `moe_wide_down_fp4`.
    down_fp4: Function,
    /// Blocks of a product kernel.
    blocks: u32,
}

impl WideKernels {
    /// Loads the kernels.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects the image.
    pub fn load(context: &Context) -> Result<Self> {
        let module = WIDE_IMAGE.load(context)?;
        Ok(Self {
            count: module.function("moe_wide_count")?,
            group: module.function("moe_wide_group")?,
            gate_up: module.function("moe_wide_gate_up")?,
            down: module.function("moe_wide_down")?,
            quantize: module.function("moe_wide_quantize")?,
            gate_up_fp4: module.function("moe_wide_gate_up_fp4")?,
            down_fp4: module.function("moe_wide_down_fp4")?,
            blocks: context.device().sm_count()?.max(1) * BLOCKS_PER_SM,
        })
    }

    /// Returns every kernel with the size of its Rust parameter struct.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        let size = size_of::<MoeWideParams>();
        vec![
            (&self.count, size),
            (&self.group, size),
            (&self.gate_up, size),
            (&self.down, size),
            (&self.quantize, size),
            (&self.gate_up_fp4, size),
            (&self.down_fp4, size),
        ]
    }

    /// Builds the parameters of one layer for passes of one size. The tier's mailbox layout may be for fewer rows,
    /// as nothing is posted to it; only its fault line is used.
    ///
    /// # Errors
    ///
    /// Fails if the pass has no rows or more than the scratch has room for, or the reported rows are not in it.
    pub fn params(
        (layer, scratch, tier, window): (&MoeLayer, &WideScratch, &MoeTier<'_>, &WideWindow),
    ) -> Result<MoeWideParams> {
        let reported = u64::from(window.report_first) + u64::from(window.report_rows);
        if window.report != DevicePtr::NULL && reported > u64::from(window.rows) {
            return Err(KernelError::Invalid {
                kernel: "moe_wide",
                reason: format!(
                    "reported rows end at {reported}, after {} rows",
                    window.rows
                ),
            });
        }

        let roomy = MoeTier {
            layout: MailboxLayout::new(scratch.block.rows),
            ..*tier
        };
        let block_window = MoeWindow {
            x: window.x,
            y: window.y,
            report: DevicePtr::NULL,
            partial: DevicePtr::NULL,
            rows: window.rows,
        };
        let mut block = MoeKernels::params((layer, &scratch.block, &roomy, &block_window))?;
        if let Some(fp4) = &scratch.fp4 {
            fp4.attach(&mut block)?;
        }

        block.mailbox = tier
            .layout
            .addresses((tier.mailboxes, layer.layer as usize));
        Ok(MoeWideParams {
            block,
            counts: scratch.counts.ptr().0,
            report: window.report.0,
            report_first: window.report_first,
            report_rows: window.report_rows,
        })
    }

    /// Queues the whole block: logits, route, the grouping, the shared expert, the routed experts in wide tiles,
    /// and the combine. With an FP4 scratch the routed experts run on the FP4 tensor core (W4A4) as in
    /// [`MoeKernels::forward_fp4`], which needs every expert's gate and up to share their `input_scale`.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses a launch. A missing expert is not an error here: see
    /// [`super::mailbox::Mailbox::fault`].
    pub fn forward(
        &self,
        (stream, moe, params): (&Stream, &MoeKernels, &MoeWideParams),
    ) -> Result<()> {
        WideStage::ALL
            .into_iter()
            .try_for_each(|stage| self.stage((stream, moe, params, stage)))
    }

    /// Queues one stage of the block, for measuring them apart.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses a launch.
    pub fn stage(
        &self,
        (stream, moe, params, stage): (&Stream, &MoeKernels, &MoeWideParams, WideStage),
    ) -> Result<()> {
        let block = &params.block;
        let fp4 = block.fp4_inputs != 0;
        if fp4 {
            moe.check_fp4(block)?;
        }

        let dims = |blocks| Dims {
            blocks,
            threads: THREADS,
            shared_bytes: 0,
        };
        match stage {
            WideStage::Route => {
                moe.stage((stream, block, Stage::Logits))?;
                moe.stage((stream, block, Stage::Route))
            }
            WideStage::Count => Ok(stream.launch((&self.count, dims(EXPERTS), params))?),
            WideStage::Group => Ok(stream.launch((&self.group, dims(EXPERTS), params))?),
            // The grouping left the plan without jobs, so these run the shared expert alone.
            WideStage::Shared => {
                moe.stage((stream, block, Stage::GateUp))?;
                moe.stage((stream, block, Stage::Down))
            }
            WideStage::Quantize if fp4 => {
                let dims = Dims {
                    blocks: self.blocks * 4,
                    threads: 128,
                    shared_bytes: 0,
                };
                Ok(stream.launch((&self.quantize, dims, params))?)
            }
            WideStage::Quantize => Ok(()),
            WideStage::GateUp => {
                let function = if fp4 {
                    &self.gate_up_fp4
                } else {
                    &self.gate_up
                };
                Ok(stream.launch((function, dims(self.blocks), params))?)
            }
            WideStage::Down => {
                let function = if fp4 { &self.down_fp4 } else { &self.down };
                Ok(stream.launch((function, dims(self.blocks), params))?)
            }
            WideStage::Combine => moe.stage((stream, block, Stage::Combine)),
        }
    }
}

/// The launches of the block, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WideStage {
    /// The router's logits and each row's experts.
    Route,
    /// Each expert's rows, and each row's resident bits.
    Count,
    /// The runs in order and their tasks.
    Group,
    /// The shared expert, in 8-row jobs.
    Shared,
    /// With FP4, the rounding of each run's input to NVFP4.
    Quantize,
    /// Gate, up and the gated unit of the routed experts, in wide tiles.
    GateUp,
    /// Down of the routed experts, in wide tiles.
    Down,
    /// The sum of everything.
    Combine,
}

impl WideStage {
    /// Every stage, in order.
    pub const ALL: [Self; 8] = [
        Self::Route,
        Self::Count,
        Self::Group,
        Self::Shared,
        Self::Quantize,
        Self::GateUp,
        Self::Down,
        Self::Combine,
    ];
}
