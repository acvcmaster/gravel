//! One card's share of the experts: its slots in VRAM, its table, and its swaps.
//!
//! The engine brackets each window with [`CardTier::begin_window`] and [`CardTier::end_window`] on the thread
//! that launches windows. Both only exchange messages with the card's swap thread, which plans the swaps and
//! queues the copies on their own stream. All that is left at a boundary is to upload a finished table.

use super::ExpertId;
use super::counters::CardCounters;
use super::policy::{Heat, Policy};
use super::predict::RouterAhead;
use super::residency::{Residency, SlotCountError};
use super::store::{HostStore, StoreError};
use super::swapper::{AheadPrediction, Finished, Message, Prediction, SwapSetup, Swapper};
use gravel_cpu::{Topology, TopologyError};
use gravel_kernels::KernelError;
use gravel_kernels::moe::ahead::AheadRecords;
use gravel_kernels::moe::{NOT_RESIDENT, SLOT_STRIDE};
use gravel_model::geometry::{EXPERTS_PER_LAYER, EXPERTS_PER_TOKEN, EXPERTS_TOTAL, LAYERS};
use gravel_sys::cuda::{Context, CudaError, DeviceBuffer, HostView, MappedHost, Stream};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The copies of the initial placement that time the link well enough. With fewer, a copy is assumed to take
/// [`SLOW_COPY`].
const TIMED_COPIES: usize = 64;
/// What a copy is assumed to take when the link was not timed: about the 5060 Ti's, the slower of the two cards.
const SLOW_COPY: Duration = Duration::from_micros(250);

/// A failure of a card's expert tier.
#[derive(Debug, thiserror::Error)]
pub enum CardError {
    /// The driver failed.
    #[error(transparent)]
    Cuda(#[from] CudaError),
    /// The slots cannot work.
    #[error(transparent)]
    Slots(#[from] SlotCountError),
    /// A route names an expert that does not exist.
    #[error("layer {layer} row {row} routes to expert {expert}")]
    Route {
        /// The layer.
        layer: usize,
        /// The window row.
        row: usize,
        /// The bad index.
        expert: u16,
    },
    /// The routes have another length than the window's rows need.
    #[error("{actual} route entries for a window of {rows} rows")]
    RouteLength {
        /// Entries given.
        actual: usize,
        /// Rows of the window.
        rows: usize,
    },
    /// There is no CPU for the swap thread.
    #[error(transparent)]
    Topology(#[from] TopologyError),
    /// The swap thread could not start.
    #[error("cannot start the swap thread: {0}")]
    Thread(std::io::Error),
    /// The swap thread stopped after a failure that was already reported.
    #[error("the swap thread has stopped after a failure")]
    Stopped,
    /// A record of the router ahead is malformed.
    #[error(transparent)]
    Ahead(#[from] KernelError),
    /// An expert could not be read or staged.
    #[error(transparent)]
    Store(#[from] Box<StoreError>),
}

impl From<StoreError> for CardError {
    fn from(error: StoreError) -> Self {
        Self::Store(Box::new(error))
    }
}

/// How a card holds experts.
pub struct CardSetup<'a> {
    /// The card.
    pub context: &'a Context,
    /// Where the experts come from.
    pub store: &'a Arc<HostStore>,
    /// Slots in VRAM, spares included.
    pub slots: usize,
    /// More slots after those, which the tier allocates and never uses itself. See [`super::ring`].
    pub ring: usize,
    /// Copies started per window at most. Twice as many slots stay spare, because a swap keeps one busy
    /// for about two windows. More than the link moves in a window only takes slots away: by replay, 32 is right
    /// for the 5060 Ti, whose link lands 31 in 8 ms. The 5070 could land 114. There, 64 is within 7% of the best
    /// limit and leaves half of the link to the mailboxes.
    pub copies_per_window: usize,
    /// How experts are ranked.
    pub policy: Policy,
    /// The initial placement, most wanted first.
    pub order: &'a [ExpertId],
}

/// The experts that the router chose, as the device reports them in mapped host memory: for each layer,
/// `u16 [rows][8]` in ascending expert order, with layers spaced for the longest window.
#[derive(Debug)]
pub struct RouteReport {
    /// The most rows of a window.
    max_rows: usize,
    /// The last window's routes without the spacing, `[40][rows][8]`.
    routes: Vec<u16>,
}

impl RouteReport {
    /// A report for windows of up to `max_rows` rows.
    #[must_use]
    pub fn new(max_rows: usize) -> Self {
        Self {
            max_rows,
            routes: Vec::with_capacity(LAYERS * max_rows * EXPERTS_PER_TOKEN),
        }
    }

    /// Bytes between two layers.
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.max_rows * EXPERTS_PER_TOKEN * size_of::<u16>()
    }

    /// Bytes of the mapped memory.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        LAYERS * self.stride()
    }

    /// Reads the routes of a window of `rows` rows, in the form [`CardTier::end_window`] takes. The
    /// window's stream must be idle, because nothing else orders these words.
    ///
    /// # Errors
    ///
    /// Fails if `rows` is more than this report has room for, or `view` is too small.
    pub fn read(&mut self, (view, rows): (&HostView, usize)) -> Result<&[u16], CudaError> {
        let stride = self.stride();
        let per_layer = rows * EXPERTS_PER_TOKEN;
        if rows > self.max_rows {
            return Err(CudaError::OutOfBounds {
                offset: 0,
                bytes: per_layer * size_of::<u16>(),
                capacity: stride,
            });
        }

        self.routes.resize(LAYERS * per_layer, 0);
        if rows == 0 {
            return Ok(&self.routes);
        }

        self.routes
            .chunks_exact_mut(per_layer)
            .enumerate()
            .try_for_each(|(layer, routes)| view.read((layer * stride, routes)))?;
        Ok(&self.routes)
    }
}

/// Which experts a table names, by index.
fn named(table: &[u32]) -> Vec<bool> {
    table.iter().map(|slot| *slot != NOT_RESIDENT).collect()
}

/// One card's expert slots.
pub struct CardTier {
    /// The thread that plans and copies. Dropped first: it ends the copies into the slots.
    swapper: Swapper,
    /// The slots.
    slots: Arc<DeviceBuffer>,
    /// The table. The swap thread writes entries of predicted copies into it.
    table: Arc<DeviceBuffer>,
    /// The table as the next window will see it.
    published: Vec<u32>,
    /// How often the table has changed.
    version: u64,
    /// What to tell the swap thread about the card above, with the next finished window.
    above: Option<Vec<bool>>,
    /// Windows launched.
    launched: u64,
    /// What happened so far, without the swap thread's share.
    counters: CardCounters,
    /// How long one copy took while the initial placement was copied in.
    copy: Duration,
    /// Whether windows were ever predicted, so that the swap thread learns from their tokens.
    is_predicting: bool,
    /// Slots for experts, spares included.
    slot_count: usize,
    /// Copies started per window at most, which keep twice as many slots spare.
    copies_per_window: usize,
    /// The records of the router ahead, which the window's kernels write and the swap thread reads.
    ahead: Arc<MappedHost>,
}

impl CardTier {
    /// Allocates the slots, copies the initial placement in and uploads the table. Waits for all of it. The
    /// card's swap thread runs where [`Topology::engine`] puts it.
    ///
    /// # Errors
    ///
    /// Fails if the slot count cannot work, the card has too little memory, a copy fails, or the CPU layout has no
    /// place for the swap thread.
    pub fn new(setup: &CardSetup<'_>) -> Result<Self, CardError> {
        let ordinal = setup.context.device().ordinal() as usize;
        let cpu = Topology::detect()?.engine().swap_cpu(ordinal);
        Self::with_swap_cpu((setup, cpu))
    }

    /// As [`Self::new`], with the swap thread on a given CPU, or on any if it is `None`.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn with_swap_cpu((setup, cpu): (&CardSetup<'_>, Option<usize>)) -> Result<Self, CardError> {
        Self::build((setup, cpu, None))
    }

    /// As [`Self::with_swap_cpu`], for a card below another one, whose table is given. It starts with the most wanted experts
    /// that the card above does not hold. [`Self::set_above`] keeps it informed.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn below(
        (setup, above, cpu): (&CardSetup<'_>, &[u32], Option<usize>),
    ) -> Result<Self, CardError> {
        Self::build((setup, cpu, Some(above)))
    }

    /// Makes a card's tier, below another one if its table is given.
    fn build(
        (setup, cpu, above): (&CardSetup<'_>, Option<usize>, Option<&[u32]>),
    ) -> Result<Self, CardError> {
        let mut residency = Residency::new((setup.slots, 2 * setup.copies_per_window))?;
        let mut heat = Heat::new(setup.policy).with_order(setup.order);
        if let Some(table) = above {
            heat.set_above(named(table));
        }

        let slots = Arc::new(
            setup
                .context
                .alloc((setup.slots + setup.ring) * SLOT_STRIDE)?,
        );
        let table = Arc::new(setup.context.alloc(EXPERTS_TOTAL * size_of::<u32>())?);
        let ahead_bytes = AheadRecords::bytes(LAYERS - 1);
        let ahead = Arc::new(setup.context.alloc_mapped_host(ahead_bytes)?);
        ahead.view().write((0, vec![0u8; ahead_bytes].as_slice()))?;
        let swaps = setup.context.stream()?;
        let capacity = residency.capacity();
        let mut stager = setup.store.stager(setup.context)?;
        let timed = Instant::now();
        let mut copies = 0usize;
        for expert in setup
            .order
            .iter()
            .filter(|id| setup.store.holds(**id) && !heat.is_above(**id))
            .take(capacity)
        {
            let Some(load) = residency.start_load(*expert) else {
                continue;
            };
            let target = (&swaps, &*slots, load.slot as usize * SLOT_STRIDE);
            setup.store.copy_to(((*expert, stager.as_mut()), target))?;
            residency.finish_load(load);
            copies += 1;
        }

        swaps.sync()?;
        let copy = match u32::try_from(copies) {
            Ok(count) if copies >= TIMED_COPIES => timed.elapsed() / count,
            _ => SLOW_COPY,
        };
        residency.begin_window(&heat);
        residency.end_window();
        table.write((0, residency.table()))?;
        let published = residency.table().to_vec();
        let counters = CardCounters {
            resident: residency.resident() as u64,
            capacity: residency.capacity() as u64,
            ..CardCounters::default()
        };
        // The swap thread counts windows from here, as this value does.
        let swapper = Swapper::start(SwapSetup {
            context: setup.context.clone(),
            store: Arc::clone(setup.store),
            slots: Arc::clone(&slots),
            stream: swaps,
            residency,
            heat,
            copies_per_window: setup.copies_per_window,
            cpu,
            table: Arc::clone(&table),
            ahead: Arc::clone(&ahead),
            stager,
        })?;
        Ok(Self {
            swapper,
            slots,
            table,
            published,
            version: 1,
            above: None,
            launched: 1,
            counters,
            copy,
            is_predicting: false,
            slot_count: setup.slots,
            copies_per_window: setup.copies_per_window,
            ahead,
        })
    }

    /// Predicts from now on which experts each window will use, from its tokens, and copies in those with at least the
    /// chance `least` that can land before their layer needs them, the time of a window divided evenly over its `layers`.
    /// `None` stops the copies, but the swap thread keeps learning from the windows. They come out of the spare slots, so with no copies per window nothing is predicted either. See
    /// [`Self::begin_tokens`].
    ///
    /// # Errors
    ///
    /// Fails if the swap thread is gone.
    pub fn predict(&mut self, prediction: Option<(f64, usize)>) -> Result<(), CardError> {
        self.is_predicting |= prediction.is_some();
        self.swapper
            .send(Message::Predict(prediction.map(|(least, layers)| {
                Prediction {
                    least,
                    copy: self.copy,
                    layers: layers.max(1),
                }
            })))
    }

    /// Copies in, while a window runs, the experts of the next layer that the router ahead lists in the records of
    /// [`Self::ahead_records`] and that can land `margin` before their layer plans, `layers` being the layers that a window
    /// runs. It keeps `spares` more slots free for them, out of those for experts. `None` stops it and gives the slots back.
    /// The copies come out of the spare slots, so with no copies per window and no spares of its own nothing is copied. See
    /// [`Self::begin_tokens`].
    ///
    /// # Errors
    ///
    /// Fails if no slot would be left for an expert, or the swap thread is gone.
    pub fn predict_ahead(&mut self, ahead: Option<(RouterAhead, usize)>) -> Result<(), CardError> {
        let spares = 2 * self.copies_per_window + ahead.map_or(0, |(router, _)| router.spares);
        if spares >= self.slot_count {
            return Err(CardError::Slots(SlotCountError {
                slots: self.slot_count,
                spares,
            }));
        }

        self.is_predicting |= ahead.is_some();
        self.swapper
            .send(Message::Ahead(ahead.map(|(router, layers)| {
                AheadPrediction {
                    copy: self.copy,
                    margin: router.margin,
                    layers: layers.max(1),
                    spares: router.spares,
                    cold_prefetch: router.cold_prefetch,
                }
            })))
    }

    /// The records of the router ahead in mapped memory, `gravel_kernels::moe::ahead::AheadRecords` for every layer but the
    /// last, at a fixed address.
    #[must_use]
    pub fn ahead_records(&self) -> &HostView {
        self.ahead.view()
    }

    /// How long one copy took while the initial placement was copied in, or an assumed time if it was small.
    #[must_use]
    pub fn copy_time(&self) -> Duration {
        self.copy
    }

    /// Tells the swap thread the tokens of the window that begins, one per row, and its number, if windows were ever
    /// predicted. Call it after [`Self::begin_window`]. An entry that the swap thread writes before the table of that
    /// boundary reaches the card is overwritten by it, which only loses the copy's use in this window.
    ///
    /// # Errors
    ///
    /// Fails if the swap thread is gone.
    pub fn begin_tokens(&mut self, (tokens, window): (&[u32], u32)) -> Result<(), CardError> {
        if !self.is_predicting {
            return Ok(());
        }

        self.swapper.send(Message::Begin {
            tokens: tokens.to_vec(),
            window,
        })
    }

    /// The slots, for `gravel_kernels::moe::MoeTier`. Its address is fixed for the life of this value, so
    /// a graph can hold it.
    #[must_use]
    pub fn slots(&self) -> &DeviceBuffer {
        &self.slots
    }

    /// The residency table, `u32 [40][256]`, with a fixed address too.
    #[must_use]
    pub fn table(&self) -> &DeviceBuffer {
        &self.table
    }

    /// The table as the next window will see it, `[40][256]`.
    #[must_use]
    pub fn published(&self) -> &[u32] {
        &self.published
    }

    /// A number that changes whenever [`Self::published`] does.
    #[must_use]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Tells a tier made with [`Self::below`] the table of the card above. Its swap thread learns it with the next
    /// finished window.
    pub fn set_above(&mut self, table: &[u32]) {
        self.above = Some(named(table));
    }

    /// What happened so far.
    #[must_use]
    pub fn counters(&self) -> CardCounters {
        let (started, landed, repeated) = self.swapper.copies();
        let (predicted, predicted_used) = self.swapper.predicted();
        let [ahead_records, ahead_wanted, ahead_late, ahead_no_slot] = self.swapper.ahead();
        CardCounters {
            ahead_records,
            ahead_wanted,
            ahead_late,
            ahead_no_slot,
            copies_started: started,
            copies_repeated: repeated,
            copies_predicted: predicted,
            copies_predicted_used: predicted_used,
            copies_landed: landed,
            copied_bytes: landed * SLOT_STRIDE as u64,
            ..self.counters
        }
    }

    /// The boundary before a window is launched on `window_stream`. If the swap thread has a new table ready,
    /// its upload is queued on that stream, so it is ordered after the windows already launched and before
    /// the next one. Call it outside a capture, once for every window, on the thread that launches them.
    ///
    /// # Errors
    ///
    /// Reports a failed upload, or a failure of the swap thread. The tier is then unusable.
    pub fn begin_window(&mut self, window_stream: &Stream) -> Result<(), CardError> {
        self.swapper.check()?;
        if let Some(proposal) = self.swapper.adopt(self.launched) {
            window_stream.write((&self.table, 0, proposal.table.as_slice()))?;
            self.published = proposal.table;
            self.version += 1;
            self.counters.resident = proposal.resident as u64;
        }

        self.launched += 1;
        Ok(())
    }

    /// The end of the oldest running window, with its routes `[40][rows][8]` of expert indexes. Hands them to
    /// the swap thread, which frees slots and starts copies of the missed experts that are worth one.
    ///
    /// # Errors
    ///
    /// Fails on malformed routes, and reports a failure of the swap thread.
    pub fn end_window(&mut self, (routes, rows): (&[u16], usize)) -> Result<(), CardError> {
        self.swapper.check()?;
        let per_layer = rows * EXPERTS_PER_TOKEN;
        if rows == 0 || routes.len() != LAYERS * per_layer {
            return Err(CardError::RouteLength {
                actual: routes.len(),
                rows,
            });
        }

        let bad = routes
            .iter()
            .position(|expert| usize::from(*expert) >= EXPERTS_PER_LAYER);
        if let Some(position) = bad {
            return Err(CardError::Route {
                layer: position / per_layer,
                row: position % per_layer / EXPERTS_PER_TOKEN,
                expert: routes[position],
            });
        }

        self.counters.windows += 1;
        self.counters.rows += rows as u64;
        self.counters.evaluations += routes.len() as u64;
        self.swapper.finish(Finished {
            routes: routes.to_vec(),
            rows,
            above: self.above.take(),
        })
    }

    /// Reads the table as the card has it now, to check it. Not for the decode path.
    ///
    /// # Errors
    ///
    /// Reports a copy failure.
    pub fn read_table(&self) -> Result<Vec<u32>, CardError> {
        let mut table = vec![0u32; EXPERTS_TOTAL];
        self.table.read((0, table.as_mut_slice()))?;
        Ok(table)
    }

    /// Reads the start of a slot as the card has it now, to check it. Not for the decode path.
    ///
    /// # Errors
    ///
    /// Fails if the slot does not exist or the copy fails.
    pub fn read_slot(&self, (slot, out): (usize, &mut [u8])) -> Result<(), CardError> {
        self.slots.read((slot * SLOT_STRIDE, out))?;
        Ok(())
    }
}
