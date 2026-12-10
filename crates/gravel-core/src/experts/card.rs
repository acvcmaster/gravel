//! One card's share of the experts: its slots in VRAM, its table, and its swaps.
//!
//! The engine brackets each window with [`CardTier::begin_window`], which may queue a table upload on the
//! window's own stream, and [`CardTier::end_window`], which learns from the window's routes and starts
//! copies on a separate stream. Both are cheap and never wait for the card.

use super::ExpertId;
use super::counters::CardCounters;
use super::policy::{Heat, Policy};
use super::residency::{Load, Residency, SlotCountError};
use super::store::HostStore;
use gravel_kernels::moe::SLOT_STRIDE;
use gravel_model::geometry::{EXPERTS_PER_TOKEN, EXPERTS_TOTAL, LAYERS};
use gravel_sys::cuda::{Context, CudaError, DeviceBuffer, DevicePtr, Event, HostView, Stream};
use std::collections::VecDeque;
use std::sync::Arc;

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
}

/// How a card holds experts.
pub struct CardSetup<'a> {
    /// The card.
    pub context: &'a Context,
    /// Where the experts come from.
    pub store: &'a Arc<HostStore>,
    /// Slots in VRAM, spares included.
    pub slots: usize,
    /// Copies started per window at most. Twice as many slots stay spare, because a swap keeps one busy
    /// for about two windows.
    pub copies_per_window: usize,
    /// How experts are ranked.
    pub policy: Policy,
    /// The initial placement, most wanted first.
    pub order: &'a [ExpertId],
}

/// What the expert kernels need to find the weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotAddresses {
    /// The first slot.
    pub base: DevicePtr,
    /// Bytes between slots.
    pub stride: usize,
    /// The residency table, `u32 [40][256]`.
    pub table: DevicePtr,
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

/// The copies that one window started, on the swap stream.
struct Batch {
    /// What they copy.
    loads: Vec<Load>,
    /// Passed once all of them are complete.
    event: Event,
}

/// One card's expert slots.
pub struct CardTier {
    /// The card.
    context: Context,
    /// The source of every copy.
    store: Arc<HostStore>,
    /// The slots.
    slots: DeviceBuffer,
    /// The table.
    table: DeviceBuffer,
    /// The stream that copies run on, apart from the windows'.
    swaps: Stream,
    /// Which expert is where.
    residency: Residency,
    /// Which experts are wanted.
    heat: Heat,
    /// Copies started per window at most.
    copies_per_window: usize,
    /// Copies in flight, in order.
    in_flight: VecDeque<Batch>,
    /// Events to reuse.
    idle_events: Vec<Event>,
    /// The missed experts of a window, reused.
    missed: Vec<ExpertId>,
    /// What happened so far.
    counters: CardCounters,
}

impl CardTier {
    /// Allocates the slots, copies the initial placement in and uploads the table. Waits for all of it.
    ///
    /// # Errors
    ///
    /// Fails if the slot count cannot work, the card has too little memory, or a copy fails.
    pub fn new(setup: &CardSetup<'_>) -> Result<Self, CardError> {
        let mut residency = Residency::new((setup.slots, 2 * setup.copies_per_window))?;
        let heat = Heat::new(setup.policy);
        let slots = setup.context.alloc(setup.slots * SLOT_STRIDE)?;
        let table = setup.context.alloc(EXPERTS_TOTAL * size_of::<u32>())?;
        let swaps = setup.context.stream()?;
        let capacity = residency.capacity();
        for expert in setup
            .order
            .iter()
            .filter(|id| setup.store.holds(**id))
            .take(capacity)
        {
            let Some(load) = residency.start_load(*expert) else {
                continue;
            };
            let Some(source) = setup.store.slot(*expert) else {
                continue;
            };
            swaps.copy_frozen((&slots, load.slot as usize * SLOT_STRIDE, &source))?;
            residency.finish_load(load);
        }

        swaps.sync()?;
        residency.begin_window(&heat);
        residency.end_window();
        table.write((0, residency.table()))?;
        let mut tier = Self {
            context: setup.context.clone(),
            store: Arc::clone(setup.store),
            slots,
            table,
            swaps,
            residency,
            heat,
            copies_per_window: setup.copies_per_window,
            in_flight: VecDeque::new(),
            idle_events: Vec::new(),
            missed: Vec::new(),
            counters: CardCounters::default(),
        };
        tier.count_residents();
        Ok(tier)
    }

    /// Where the kernels find the weights. Fixed for the life of this value, so a graph can hold them.
    #[must_use]
    pub fn addresses(&self) -> SlotAddresses {
        SlotAddresses {
            base: self.slots.ptr(),
            stride: SLOT_STRIDE,
            table: self.table.ptr(),
        }
    }

    /// Which expert is where.
    #[must_use]
    pub fn residency(&self) -> &Residency {
        &self.residency
    }

    /// What happened so far.
    #[must_use]
    pub fn counters(&self) -> CardCounters {
        self.counters
    }

    /// The boundary before a window is launched on `window_stream`. Experts whose copies have landed
    /// enter the table here, and a changed table is queued on that stream, so it is ordered after the
    /// windows already launched and before the next one. Call it outside a capture.
    ///
    /// # Errors
    ///
    /// Reports a failed copy or upload. The card's table is then unknown and the tier unusable.
    pub fn begin_window(&mut self, window_stream: &Stream) -> Result<(), CardError> {
        while let Some(batch) = self.in_flight.front() {
            if !batch.event.is_done()? {
                break;
            }

            if let Some(batch) = self.in_flight.pop_front() {
                self.counters.copies_landed += batch.loads.len() as u64;
                self.counters.copied_bytes += (batch.loads.len() * SLOT_STRIDE) as u64;
                self.idle_events.push(batch.event);
                for load in batch.loads {
                    self.residency.finish_load(load);
                }
            }
        }

        if self.residency.begin_window(&self.heat) > 0 {
            window_stream.write((&self.table, 0, self.residency.table()))?;
            self.count_residents();
        }

        Ok(())
    }

    /// The end of the oldest running window, with its routes `[40][rows][8]` of expert indexes. Frees
    /// slots that only finished windows could read and starts copies of the missed experts worth one.
    ///
    /// # Errors
    ///
    /// Fails on malformed routes, and reports a failed copy.
    pub fn end_window(&mut self, (routes, rows): (&[u16], usize)) -> Result<(), CardError> {
        let per_layer = rows * EXPERTS_PER_TOKEN;
        if rows == 0 || routes.len() != LAYERS * per_layer {
            return Err(CardError::RouteLength {
                actual: routes.len(),
                rows,
            });
        }

        self.residency.end_window();
        self.heat.advance(rows);
        self.missed.clear();
        for (layer, picks) in routes.chunks_exact(per_layer).enumerate() {
            for (position, expert) in picks.iter().enumerate() {
                let id = ExpertId::new((layer, usize::from(*expert))).ok_or(CardError::Route {
                    layer,
                    row: position / EXPERTS_PER_TOKEN,
                    expert: *expert,
                })?;
                self.heat.touch(id);
                if !self.residency.is_resident(id) && self.store.holds(id) {
                    self.missed.push(id);
                }
            }
        }

        self.counters.windows += 1;
        self.counters.rows += rows as u64;
        self.counters.evaluations += routes.len() as u64;
        let loads = self
            .residency
            .plan((&self.heat, &self.missed, self.copies_per_window));
        self.start_copies(loads)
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

    /// Queues copies on the swap stream.
    fn start_copies(&mut self, loads: Vec<Load>) -> Result<(), CardError> {
        if loads.is_empty() {
            return Ok(());
        }

        for load in &loads {
            // `end_window` only wants experts that the store holds.
            if let Some(source) = self.store.slot(load.expert) {
                let offset = load.slot as usize * SLOT_STRIDE;
                self.swaps.copy_frozen((&self.slots, offset, &source))?;
            }
        }

        let event = match self.idle_events.pop() {
            Some(event) => event,
            None => self.context.event()?,
        };
        event.record(&self.swaps)?;
        self.counters.copies_started += loads.len() as u64;
        self.in_flight.push_back(Batch { loads, event });
        Ok(())
    }

    /// Updates the gauges.
    fn count_residents(&mut self) {
        self.counters.resident = self.residency.resident() as u64;
        self.counters.capacity = self.residency.capacity() as u64;
    }
}
