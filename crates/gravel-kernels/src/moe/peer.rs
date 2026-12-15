//! The exchange with a second card that runs some of the routed experts. See `docs/spec/peer-mode.md`.
//!
//! The main card attaches a [`PeerLink`] to its parameters, and its plan and combine then use the peer. The peer runs
//! [`PeerKernels::forward`] for every layer of the same window: it waits for the layer's doorbell, runs the experts
//! with the main card's kernels, and replies. Both sides fit into a captured graph.
//!
//! # Memory
//!
//! Two regions of host memory, mapped for both cards. The **fallback** region has one ordinary miss mailbox per layer
//! ([`super::mailbox`]). The main card fills in its entries and inputs for every layer with work for the peer, which
//! reads its inputs there. Only if the peer is late does it write the request word, and the host answers as it answers
//! any miss. The **exchange** region has for each layer, at the offsets of [`PeerLayout`]:
//!
//! | Offset | Writer | Content |
//! |---|---|---|
//! | 0 | main card | `u64` doorbell: window, then 16 bits of runs and 16 bits of jobs |
//! | 64 | peer | `u32` reply window, `u32` status, always 0 |
//! | 128 | both | `u64 [5]` times in ns: doorbell, wait begun, wait over (main card), doorbell seen, reply (peer) |
//! | 192 | main card | jobs, `[8 * rows]` of 16 B |
//! | next | main card | runs, `[8 * rows]` of 16 B |
//! | next | peer | sums, FP32 `[rows, 2048]`, or outputs, FP32 `[rows, 8, 2048]` |
//!
//! # Rules
//!
//! - The doorbell rings for every layer, also with counts of 0. The peer does not reply to those.
//! - Doorbell and reply are written last with release order and read with acquire order, as in a mailbox.
//! - The two cards' clocks have nothing to do with each other, so only times of one card are subtracted.
//! - The next window may start on the peer only after the last one has finished there.

use super::mailbox::MailboxLayout;
use super::{EXPERTS, MoeKernels, MoeScratch, PER_ROW};
use crate::params::EXPERT_INPUT;
use crate::params::moe::{MoeJob, MoeParams, MoeRun, PeerAddresses};
use crate::{KernelError, Result};
use gravel_sys::cuda::{
    Context, CudaError, DeviceBuffer, DevicePtr, Dims, Function, HostView, Module, Stream,
};
use std::sync::atomic::Ordering;
use std::time::Duration;

/// The peer's own kernels.
const PEER_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/peer.cubin"));
/// Offset of the reply line.
const REPLY: usize = 64;
/// Offset of the times.
const TIMES: usize = 128;
/// Offset of the jobs.
const JOBS: usize = 192;
/// Alignment of the arrays.
const ALIGN: usize = 64;
/// Blocks that answer for one row, as in `kernels/nvidia/sm_120/peer.cu`.
const REPLY_PARTS: u32 = 4;

/// What the peer sends back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReplyForm {
    /// One sum per row. The order of adding then differs from that of one card, and so may the last bit.
    #[default]
    Sums,
    /// Every expert's output, which the main card adds as if it had run the expert itself. The bits are those of one card
    /// with the experts of both, for up to 8 times the traffic. This is for checking.
    Outputs,
}

/// Offsets of the exchange region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerLayout {
    /// Window rows it has room for.
    rows: usize,
    /// What comes back.
    form: ReplyForm,
}

impl PeerLayout {
    /// The layout for windows of up to `rows` rows.
    #[must_use]
    pub const fn new((rows, form): (usize, ReplyForm)) -> Self {
        Self { rows, form }
    }

    /// What comes back.
    #[must_use]
    pub const fn form(self) -> ReplyForm {
        self.form
    }

    /// The layout of the fallback region.
    #[must_use]
    pub const fn fallback(self) -> MailboxLayout {
        MailboxLayout::new(self.rows)
    }

    /// The offset of the runs.
    const fn runs(self) -> usize {
        (JOBS + self.rows * PER_ROW * size_of::<MoeJob>()).next_multiple_of(ALIGN)
    }

    /// The offset of what the peer computed.
    #[must_use]
    pub const fn partial(self) -> usize {
        (self.runs() + self.rows * PER_ROW * size_of::<MoeRun>()).next_multiple_of(ALIGN)
    }

    /// The distance between two layers.
    #[must_use]
    pub const fn stride(self) -> usize {
        let per_row = match self.form {
            ReplyForm::Sums => 1,
            ReplyForm::Outputs => PER_ROW,
        };
        (self.partial() + self.rows * per_row * EXPERT_INPUT * 4).next_multiple_of(4096)
    }

    /// One card's addresses of a layer, given its addresses of the regions. The rest is for the caller to set.
    fn addresses(self, (regions, layer): (PeerRegions, usize)) -> PeerAddresses {
        let base = regions.exchange.offset(layer * self.stride());
        PeerAddresses {
            residency: 0,
            doorbell: base.0,
            reply: base.offset(REPLY).0,
            times: base.offset(TIMES).0,
            jobs: base.offset(JOBS).0,
            runs: base.offset(self.runs()).0,
            partial: base.offset(self.partial()).0,
            late: 0,
            deadline_ns: 0,
            outputs: u32::from(self.form == ReplyForm::Outputs),
            reserved: 0,
            fallback: self.fallback().addresses((regions.fallback, layer)),
        }
    }
}

/// One card's addresses of the two regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerRegions {
    /// The exchange region.
    pub exchange: DevicePtr,
    /// The fallback mailboxes.
    pub fallback: DevicePtr,
}

/// What the main card needs to use a peer. Every address must stay valid for as long as the parameters are used.
#[derive(Clone, Copy, Debug)]
pub struct PeerLink {
    /// The peer's residency table in the main card's memory, `u32 [layers, 256]`.
    pub residency: DevicePtr,
    /// One zeroed `u32` in the main card's memory.
    pub late: DevicePtr,
    /// The main card's addresses of the regions.
    pub regions: PeerRegions,
    /// Their layout.
    pub layout: PeerLayout,
    /// How long to wait for the peer before the host is asked.
    pub deadline: Duration,
}

impl PeerLink {
    /// Makes a layer of the main card use the peer.
    ///
    /// # Errors
    ///
    /// Fails if the window has more rows than the regions have room for.
    pub fn attach(&self, params: &mut MoeParams) -> Result<()> {
        let layer = params.layer as usize;
        self.attach_in((params, layer))
    }

    /// Makes a layer of the main card use the peer through the given layer's part of the regions. A prompt pass has one
    /// part for all of its layers, as its exchanges follow each other.
    ///
    /// # Errors
    ///
    /// Fails if the window has more rows than the regions have room for.
    pub fn attach_in(&self, (params, part): (&mut MoeParams, usize)) -> Result<()> {
        check_rows((params.rows, self.layout.rows))?;
        let layer = params.layer as usize;
        params.peer = PeerAddresses {
            residency: self.residency.offset(layer * EXPERTS * 4).0,
            late: self.late.0,
            deadline_ns: u64::try_from(self.deadline.as_nanos()).unwrap_or(u64::MAX),
            ..self.layout.addresses((self.regions, part))
        };
        Ok(())
    }
}

/// Refuses a window without rows or with more than there is room for.
fn check_rows((rows, capacity): (u32, usize)) -> Result<()> {
    if rows != 0 && rows as usize <= capacity {
        return Ok(());
    }

    Err(KernelError::Invalid {
        kernel: "peer",
        reason: format!("{rows} rows is not between 1 and {capacity}"),
    })
}

/// One layer of a window on the peer. All of it but the regions lies in the peer's memory.
#[derive(Clone, Copy, Debug)]
pub struct PeerWork<'a> {
    /// The expert slots.
    pub slots: &'a DeviceBuffer,
    /// Scratch for the window's rows.
    pub scratch: &'a MoeScratch,
    /// Room for the inputs, BF16 `[rows, 2048]`.
    pub inputs: DevicePtr,
    /// The window number, one `u32`, never 0.
    pub window: DevicePtr,
    /// One zeroed `u32`.
    pub late: DevicePtr,
    /// The peer's addresses of the regions.
    pub regions: PeerRegions,
    /// Their layout.
    pub layout: PeerLayout,
    /// How long to wait for the main card.
    pub limit: Duration,
    /// The layer.
    pub layer: u32,
    /// Rows of the window.
    pub rows: u32,
}

/// The kernels of a peer, loaded on its context.
#[derive(Clone, Debug)]
pub struct PeerKernels {
    /// The main card's kernels, of which two run here.
    moe: MoeKernels,
    /// `peer_fetch`.
    fetch: Function,
    /// `peer_reply`.
    reply: Function,
}

impl PeerKernels {
    /// Loads the kernels.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects an image.
    pub fn load(context: &Context) -> Result<Self> {
        let peer = Module::load(context, PEER_IMAGE)?;
        Ok(Self {
            moe: MoeKernels::load(context)?,
            fetch: peer.function("peer_fetch")?,
            reply: peer.function("peer_reply")?,
        })
    }

    /// Returns every kernel of its own with the size of its Rust parameter struct.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        let block = size_of::<MoeParams>();
        vec![(&self.fetch, block), (&self.reply, block)]
    }

    /// Builds the parameters of one layer for windows of one size.
    ///
    /// # Errors
    ///
    /// Fails if the window has no rows or more than the scratch or the regions have room for.
    pub fn params(work: &PeerWork<'_>) -> Result<MoeParams> {
        check_rows((work.rows, work.scratch.rows.min(work.layout.rows)))?;
        let slots = work.slots.len() / super::SLOT_STRIDE;
        let [_, _, resident, plan, jobs, runs, hidden, outputs, ..] = work.scratch.addresses();
        Ok(MoeParams {
            x: work.inputs.0,
            slots: work.slots.ptr().0,
            window: work.window.0,
            resident,
            plan,
            jobs,
            runs,
            hidden,
            outputs,
            peer: PeerAddresses {
                late: work.late.0,
                ..work.layout.addresses((work.regions, work.layer as usize))
            },
            timeout_ns: u64::try_from(work.limit.as_nanos()).unwrap_or(u64::MAX),
            rows: work.rows,
            layer: work.layer,
            slot_count: u32::try_from(slots).map_err(|_| CudaError::TooLarge(slots))?,
            ..MoeParams::default()
        })
    }

    /// Queues one layer: the wait for its doorbell, gate+up, down, and the reply.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses a launch. A main card that does not ring is not an error here: the stream goes on
    /// after the limit.
    pub fn forward(&self, (stream, params): (&Stream, &MoeParams)) -> Result<()> {
        self.exchange((stream, params, false))
    }

    /// Queues one exchange: the wait for its doorbell, the experts as [`MoeKernels::experts`] runs them, with `fp4` on
    /// the FP4 tensor core, and the reply. [`Self::forward`] is the exchange of a decode window.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses a launch, or `fp4` is asked for without an FP4 scratch attached.
    pub fn exchange(&self, (stream, params, fp4): (&Stream, &MoeParams, bool)) -> Result<()> {
        let dims = |blocks, threads| Dims {
            blocks,
            threads,
            shared_bytes: 0,
        };
        stream.launch((&self.fetch, dims(1, 256), params))?;
        self.moe.experts((stream, params, fp4))?;
        Ok(stream.launch((&self.reply, dims(params.rows * REPLY_PARTS, 128), params))?)
    }
}

/// What a layer's exchange did in one window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExchangeRecord {
    /// Evaluations that the main card gave to the peer.
    pub evaluations: u32,
    /// Whether the peer replied, in time or not.
    pub replied: bool,
    /// From the doorbell until the main card saw the reply or gave up.
    pub round_trip: Duration,
    /// The part of it that the main card spent waiting, after its own experts.
    pub waited: Duration,
    /// On the peer, from seeing the doorbell to the reply. Zero if it did not reply.
    pub peer: Duration,
}

/// The host's side of one layer's exchange.
#[derive(Clone, Copy, Debug)]
pub struct Exchange<'a> {
    /// The exchange region.
    view: &'a HostView,
    /// Where this layer starts.
    base: usize,
}

impl<'a> Exchange<'a> {
    /// Opens a layer of the exchange region.
    #[must_use]
    pub fn new((view, layout, layer): (&'a HostView, PeerLayout, usize)) -> Self {
        Self {
            view,
            base: layer * layout.stride(),
        }
    }

    /// Rings the doorbell in place of the main card, without work, so that the peer goes on at once.
    pub fn ring_empty(&self, window: u32) {
        let word = |offset: usize| self.view.atomic_u32(self.base + offset);
        word(4).store(0, Ordering::Relaxed);
        word(0).store(window, Ordering::Release);
    }

    /// What happened in a window, or `None` if the layer had no work for the peer. Both cards' streams must be idle.
    ///
    /// # Errors
    ///
    /// Fails if the region is too small for the layout.
    pub fn record(&self, window: u32) -> std::result::Result<Option<ExchangeRecord>, CudaError> {
        let word = |offset: usize| self.view.atomic_u32(self.base + offset);
        let evaluations = word(4).load(Ordering::Relaxed) & 0xffff;
        if word(0).load(Ordering::Acquire) != window || evaluations == 0 {
            return Ok(None);
        }

        let replied = word(REPLY).load(Ordering::Acquire) == window;
        let mut times = [0u64; 5];
        self.view.read((self.base + TIMES, &mut times))?;
        let [rung, waiting, over, seen, answered] = times;
        let between = |from: u64, to: u64| Duration::from_nanos(to.saturating_sub(from));
        Ok(Some(ExchangeRecord {
            evaluations,
            replied,
            round_trip: between(rung, over),
            waited: between(waiting, over),
            peer: if replied {
                between(seen, answered)
            } else {
                Duration::ZERO
            },
        }))
    }
}

#[cfg(test)]
mod tests {
    mod layout {
        use super::super::{DevicePtr, PeerLayout, PeerRegions, ReplyForm};

        #[test]
        fn places_every_part_aligned_and_without_overlap() {
            for (rows, form, values) in [
                (1, ReplyForm::Sums, 2048),
                (8, ReplyForm::Outputs, 8 * 2048),
                (1024, ReplyForm::Sums, 2048),
            ] {
                let layout = PeerLayout::new((rows, form));
                let regions = PeerRegions {
                    exchange: DevicePtr(0),
                    fallback: DevicePtr(1 << 40),
                };
                let at = layout.addresses((regions, 1));
                let base = layout.stride() as u64;
                assert_eq!((at.doorbell, at.reply), (base, base + 64));
                assert!(at.times + 40 <= at.jobs);
                assert!(at.jobs + rows as u64 * 128 <= at.runs);
                assert!(at.runs + rows as u64 * 128 <= at.partial);
                assert!(at.partial + (rows * values * 4) as u64 <= 2 * base);
                assert!([at.jobs, at.runs, at.partial].iter().all(|at| at % 64 == 0));
                assert_eq!(
                    at.fallback,
                    layout.fallback().addresses((regions.fallback, 1))
                );
            }
        }
    }
}
