//! A second card that only runs experts. See `docs/spec/peer-mode.md`.
//!
//! It is a [`CardTier`] with the launches that answer the main card. A failure of this card never ends a window: the
//! main card asks the CPU for what does not arrive, and a card that cannot be trusted any more is **lost**. The main
//! card's copy of its table is then emptied, so that its experts become ordinary misses.

use super::card::{CardError, CardSetup, CardTier};
use super::counters::PeerCounters;
use super::peer_pass::{PassLink, PassNumbers, PassSetup, PassShape, PassSide};
use super::placement::{Room, Shares};
use gravel_kernels::KernelError;
use gravel_kernels::moe::mailbox::Mailbox;
use gravel_kernels::moe::peer::{
    Exchange, PeerKernels, PeerLayout, PeerLink, PeerRegions, PeerWork, ReplyForm,
};
use gravel_kernels::moe::{MoeScratch, NOT_RESIDENT, SLOT_STRIDE};
use gravel_kernels::params::moe::MoeParams;
use gravel_metrics::units;
use gravel_metrics::{Align, Table};
use gravel_model::geometry::{EXPERTS_TOTAL, HIDDEN, LAYERS};
use gravel_sys::cuda::{Context, CudaError, DeviceBuffer, GraphExec, HostView, MappedHost, Stream};
use std::time::{Duration, Instant};

/// Most round trips kept for whoever takes them, one per window.
const MAX_SAMPLES: usize = 1 << 18;

/// A failure while the peer is set up. Later ones only lose the peer.
#[derive(Debug, thiserror::Error)]
pub enum PeerError {
    /// The driver failed.
    #[error(transparent)]
    Cuda(#[from] CudaError),
    /// A kernel refused its parameters.
    #[error(transparent)]
    Kernel(#[from] KernelError),
    /// The tier of either card failed.
    #[error(transparent)]
    Card(#[from] CardError),
}

/// How to use a second card.
#[derive(Clone, Debug)]
pub struct PeerConfig {
    /// The card.
    pub context: Context,
    /// How the experts are split. Without it the main card fills first, then the peer.
    pub shares: Option<Shares>,
    /// Bytes of the card to leave free.
    pub reserve: usize,
    /// How long the main card waits for a layer before it asks the CPU.
    pub deadline: Duration,
    /// What the peer sends back.
    pub form: ReplyForm,
    /// Prompt passes of at most this many tokens give the peer the rows of its experts. Longer ones copy those experts
    /// into the main card's ring, as passes without a peer do. 0 keeps the peer out of passes.
    pub pass_tokens: usize,
}

/// The rows that the peer's buffers are for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerRows {
    /// Of a decode window.
    pub window: usize,
    /// The prompt passes that it takes part in, if any.
    pub passes: Option<PassShape>,
}

impl PeerConfig {
    /// The default of [`Self::pass_tokens`]. Measured with a 5070 and a 5060 Ti on a link of `PCIe` 4 x4, in chunks of
    /// 512: with the peer, passes of 512 and 1,024 tokens took 0.4 and 0.75 times as long, and those of 1,536 and 2,048
    /// 1.05 and 1.2 times, as its exchanges cost about 0.07 ms a token while the ring's copies hide behind longer passes. See
    /// "Prompts" in `docs/spec/peer-mode.md`.
    pub const PASS_TOKENS: usize = 1024;

    /// The defaults. The reserve and the deadline are starting points that were not tuned. A round trip takes well under
    /// a millisecond, so only a peer in trouble misses this deadline.
    #[must_use]
    pub fn new(context: Context) -> Self {
        Self {
            context,
            shares: None,
            reserve: 512 << 20,
            deadline: Duration::from_millis(20),
            form: ReplyForm::Sums,
            pass_tokens: Self::PASS_TOKENS,
        }
    }

    /// The passes that the peer takes part in, given those of the main card, if any.
    #[must_use]
    pub fn passes(&self, shape: Option<PassShape>) -> Option<PassShape> {
        shape.filter(|_| self.pass_tokens > 0)
    }

    /// What the card has room for, given its free bytes, the rows of its buffers and the spare slots.
    #[must_use]
    pub fn room(&self, (free, rows, spares): (usize, PeerRows, usize)) -> Room {
        let other = buffer_bytes(rows) + self.reserve + spares * SLOT_STRIDE;
        Room {
            free,
            other,
            experts: free.saturating_sub(other) / SLOT_STRIDE,
        }
    }

    /// What the card's memory holds once it has `slots` expert slots, spares included, given its free bytes and the rows
    /// of its buffers.
    #[must_use]
    pub fn memory(&self, (free, rows, slots): (usize, PeerRows, usize)) -> PeerMemory {
        PeerMemory {
            free,
            buffers: buffer_bytes(PeerRows {
                passes: None,
                ..rows
            }),
            passes: rows.passes.map_or(0, PassShape::bytes),
            reserve: self.reserve,
            slots,
        }
    }
}

/// Bytes of the peer's buffers: for a window, the scratch of the experts, the rows and its table, and those of passes.
fn buffer_bytes(rows: PeerRows) -> usize {
    let window = rows.window;
    MoeScratch::bytes(window)
        + window * HIDDEN * 2
        + EXPERTS_TOTAL * 4
        + rows.passes.map_or(0, PassShape::bytes)
}

/// What goes where in a second card's memory, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerMemory {
    /// Bytes free before loading.
    pub free: usize,
    /// The buffers of a window.
    pub buffers: usize,
    /// The buffers of prompt passes, or 0 if the peer takes no part in them.
    pub passes: usize,
    /// Left free.
    pub reserve: usize,
    /// Expert slots, spares included.
    pub slots: usize,
}

impl PeerMemory {
    /// Bytes nothing is planned for.
    #[must_use]
    pub fn unused(&self) -> usize {
        self.free
            .saturating_sub(self.buffers + self.passes + self.reserve + self.slots * SLOT_STRIDE)
    }

    /// The plan as a table in MiB, in the form of the main card's. `card` names the card in the heading.
    #[must_use]
    pub fn table(&self, card: &str) -> Table {
        let mib = |bytes: usize| units::mib(bytes as u64);
        let mut table = Table::new((
            format!("VRAM of {card}: {} free", mib(self.free)),
            &[Align::Left, Align::Right, Align::Left],
        ));
        table.row(["window buffers".to_owned(), mib(self.buffers)]);
        if self.passes > 0 {
            table.row(["prompt buffers".to_owned(), mib(self.passes)]);
        }

        table.row(["reserve".to_owned(), mib(self.reserve)]);
        table.row([
            "expert slots".to_owned(),
            mib(self.slots * SLOT_STRIDE),
            format!("{} slots", units::count(self.slots as u64)),
        ]);
        table.row(["unused".to_owned(), mib(self.unused())]);
        table
    }
}

/// What a [`PeerCard`] is made from.
pub struct PeerSetup<'a> {
    /// How to use the card.
    pub config: &'a PeerConfig,
    /// The card's own tier. Its context is the peer's.
    pub tier: CardSetup<'a>,
    /// The main card.
    pub main: &'a Context,
    /// Where its swap thread runs, or `None` for wherever the system puts it.
    pub swap_cpu: Option<usize>,
    /// The most rows of a window.
    pub rows: usize,
    /// Layers that run, from the first.
    pub layers: usize,
    /// How long the peer waits for a doorbell. After a window, the host waits twice as long for the peer.
    pub limit: Duration,
}

/// What lies in the main card's memory.
struct MainSide {
    /// The peer's table as the main card sees it, `[40][256]`.
    table: DeviceBuffer,
    /// The last window in which the peer was late.
    late: DeviceBuffer,
    /// The version of the peer's table that is in `table`.
    version: u64,
    /// The version of the main card's own table that the peer was told last.
    told: u64,
    /// Its addresses of the two regions.
    regions: PeerRegions,
}

/// The second card.
pub struct PeerCard {
    /// The card.
    context: Context,
    /// Its slots and swaps.
    tier: CardTier,
    /// Its windows.
    stream: Stream,
    /// Its kernels.
    kernels: PeerKernels,
    /// Scratch of the kernels.
    _scratch: MoeScratch,
    /// The inputs, BF16 `[rows, 2048]`.
    _inputs: DeviceBuffer,
    /// `u32`: the window number, and the last window in which the main card was late.
    words: DeviceBuffer,
    /// What it has in the main card's memory.
    main: MainSide,
    /// The exchange region.
    exchange: MappedHost,
    /// The fallback mailboxes.
    fallback: MappedHost,
    /// The layout of both.
    layout: PeerLayout,
    /// The kernels' parameters, `[rows - 1][layer]`.
    params: Vec<Vec<MoeParams>>,
    /// A captured window for each number of rows, or empty.
    graphs: Vec<GraphExec>,
    /// How long the main card waits for a layer.
    deadline: Duration,
    /// How long to wait for the stream.
    limit: Duration,
    /// The window that was launched last and not settled.
    open: Option<u32>,
    /// Whether the card is not used any more.
    is_lost: bool,
    /// What happened so far, without the tier's share.
    counters: PeerCounters,
    /// The mean round trip of each window since they were last taken.
    samples: Vec<Duration>,
    /// Its buffers for prompt passes, if it takes part in them.
    pass: Option<PassSide>,
    /// The pass that was launched last and not ended.
    pass_open: Option<PassNumbers>,
    /// Passes of at most this many tokens give it their rows. 0 once it was late in one.
    pass_tokens: usize,
}

/// Zeroed memory on a card.
fn zeroed((context, bytes): (&Context, usize)) -> Result<DeviceBuffer, CudaError> {
    let buffer = context.alloc(bytes)?;
    buffer.write((0, vec![0u8; bytes].as_slice()))?;
    Ok(buffer)
}

/// Zeroed host memory, mapped for both cards.
fn mapped((context, bytes): (&Context, usize)) -> Result<MappedHost, CudaError> {
    let memory = context.alloc_mapped_host(bytes)?;
    memory.view().write((0, vec![0u8; bytes].as_slice()))?;
    Ok(memory)
}

impl PeerCard {
    /// Allocates the buffers and copies the experts in that `main` does not hold, the most wanted first.
    ///
    /// # Errors
    ///
    /// Fails if a card has too little memory or the driver refuses.
    pub fn new((setup, main): (&PeerSetup<'_>, &CardTier)) -> Result<Self, PeerError> {
        let PeerSetup {
            config,
            rows,
            layers,
            limit,
            ..
        } = *setup;
        let context = &config.context;
        let layout = PeerLayout::new((rows, config.form));
        let tier = CardTier::below((&setup.tier, main.published(), setup.swap_cpu))?;
        let exchange = mapped((context, LAYERS * layout.stride()))?;
        let fallback = mapped((context, LAYERS * layout.fallback().stride()))?;
        let regions_of = |card: &Context| -> Result<PeerRegions, CudaError> {
            Ok(PeerRegions {
                exchange: card.device_pointer(exchange.view())?,
                fallback: card.device_pointer(fallback.view())?,
            })
        };
        let table = setup.main.alloc(EXPERTS_TOTAL * size_of::<u32>())?;
        table.write((0, tier.published()))?;
        let main_side = MainSide {
            table,
            late: zeroed((setup.main, 4))?,
            version: tier.version(),
            told: main.version(),
            regions: regions_of(setup.main)?,
        };
        let scratch = MoeScratch::new(context, rows)?;
        let inputs = context.alloc(rows * HIDDEN * 2)?;
        let words = zeroed((context, 8))?;
        let regions = regions_of(context)?;
        let small = |value: usize| u32::try_from(value).map_err(|_| CudaError::TooLarge(value));
        let params = (1..=rows)
            .map(|rows| {
                (0..layers)
                    .map(|layer| {
                        Ok(PeerKernels::params(&PeerWork {
                            slots: tier.slots(),
                            scratch: &scratch,
                            inputs: inputs.ptr(),
                            window: words.ptr(),
                            late: words.ptr().offset(4),
                            regions,
                            layout,
                            limit,
                            layer: small(layer)?,
                            rows: small(rows)?,
                        })?)
                    })
                    .collect::<Result<Vec<_>, PeerError>>()
            })
            .collect::<Result<Vec<_>, PeerError>>()?;
        Ok(Self {
            context: context.clone(),
            stream: context.stream()?,
            kernels: PeerKernels::load(context)?,
            tier,
            _scratch: scratch,
            _inputs: inputs,
            words,
            main: main_side,
            exchange,
            fallback,
            layout,
            params,
            graphs: Vec::new(),
            deadline: config.deadline,
            limit: limit * 2,
            open: None,
            is_lost: false,
            counters: PeerCounters::default(),
            samples: Vec::new(),
            pass: None,
            pass_open: None,
            pass_tokens: config.pass_tokens,
        })
    }

    /// Makes the card take part in prompt passes of this shape. `main` is the main card.
    ///
    /// # Errors
    ///
    /// Fails if a card has too little memory or the driver refuses.
    pub fn prepare_passes(
        &mut self,
        (main, shape): (&Context, PassShape),
    ) -> Result<(), PeerError> {
        self.pass = Some(PassSide::new(&PassSetup {
            context: &self.context,
            main,
            shape,
            form: self.layout.form(),
            residency: self.main.table.ptr(),
            deadline: self.deadline,
            limit: self.limit / 2,
        })?);
        Ok(())
    }

    /// The table that a pass of `tokens` tokens should leave to this card, or `None` if the pass does not use it. It is
    /// the table that the main card's kernels see after [`Self::begin_window`].
    #[must_use]
    pub fn pass_table(&self, tokens: usize) -> Option<&[u32]> {
        let takes_part = self.pass.is_some() && !self.is_lost && tokens <= self.pass_tokens;
        takes_part.then(|| self.tier.published())
    }

    /// Starts a pass of `exchanges` exchanges that uses this card, after [`Self::pass_table`] said that it does. Returns
    /// what the main card's kernels need, or `None` if the card was lost meanwhile.
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card only.
    pub fn begin_pass(
        &mut self,
        (main, exchanges): (&Stream, usize),
    ) -> Result<Option<(PassLink, PassNumbers)>, CudaError> {
        let Some(pass) = self.pass.as_mut().filter(|_| !self.is_lost) else {
            return Ok(None);
        };
        match pass.begin((main, &self.stream, exchanges)) {
            Ok(numbers) => {
                self.pass_open = Some(numbers);
                Ok(Some((pass.link(), numbers)))
            }
            Err(error) => self.lose((main, &error)).map(|()| None),
        }
    }

    /// Queues the card's side of exchange `exchange` of the open pass: the experts of a chunk of `rows` rows of a layer.
    /// Call it before the main card's launches of that chunk's experts.
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card only.
    pub fn queue_exchange(
        &mut self,
        (main, exchange, rows, layer): (&Stream, usize, usize, usize),
    ) -> Result<(), CudaError> {
        let Some(pass) = self.pass.as_ref().filter(|_| !self.is_lost) else {
            return Ok(());
        };
        let work = (self.tier.slots(), exchange, rows, layer);
        match pass.queue((&self.stream, &self.kernels, work)) {
            Ok(()) => Ok(()),
            Err(error) => self.lose((main, &error)),
        }
    }

    /// Ends the open pass once the main card's stream is idle: waits for this card's, and returns how many of the pass's
    /// exchanges the main card gave up on. If there were any, the pass is wrong, and passes do not use this card any more.
    /// Without an open pass it returns 0.
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card only.
    pub fn end_pass(&mut self, main: &Stream) -> Result<usize, CudaError> {
        let Some(numbers) = self.pass_open.take() else {
            return Ok(0);
        };
        if self.is_lost {
            return Ok(0);
        }

        let start = Instant::now();
        loop {
            match self.stream.is_idle() {
                Ok(true) => break,
                Ok(false) if start.elapsed() < self.limit => std::hint::spin_loop(),
                Ok(false) => {
                    let reason = format!("it did not finish a prompt pass within {:?}", self.limit);
                    return self.lose((main, &reason)).map(|()| 0);
                }
                Err(error) => return self.lose((main, &error)).map(|()| 0),
            }
        }

        let late = self.pass.as_ref().map_or(0, |pass| pass.late(numbers));
        self.counters.passes += 1;
        self.counters.pass_exchanges += numbers.count as u64;
        self.counters.pass_misses += late as u64;
        if late > 0 && self.pass_tokens > 0 {
            self.pass_tokens = 0;
            tracing::warn!(
                "the second card missed the deadline in {late} exchanges of a prompt pass, so passes run without it from now on"
            );
        }

        Ok(late)
    }

    /// Captures a window of every size, so that each is one launch.
    ///
    /// # Errors
    ///
    /// Reports a driver failure.
    pub fn capture(&mut self) -> Result<(), PeerError> {
        self.graphs = self
            .params
            .iter()
            .map(|layers| {
                let capture = self.stream.begin_capture()?;
                for params in layers {
                    self.kernels.forward((&self.stream, params))?;
                }

                Ok(capture.end()?.instantiate()?)
            })
            .collect::<Result<_, PeerError>>()?;
        Ok(())
    }

    /// Drops the graphs, so that windows are launched one launch at a time.
    pub fn discard_graphs(&mut self) {
        self.graphs.clear();
    }

    /// What the main card's kernels need. The addresses are fixed for the life of this value.
    #[must_use]
    pub fn link(&self) -> PeerLink {
        PeerLink {
            residency: self.main.table.ptr(),
            late: self.main.late.ptr(),
            regions: self.main.regions,
            layout: self.layout,
            deadline: self.deadline,
        }
    }

    /// The mailboxes through which the main card asks the host for the peer's share.
    #[must_use]
    pub fn fallback(&self) -> &HostView {
        self.fallback.view()
    }

    /// The card's slots and table.
    #[must_use]
    pub fn tier(&self) -> &CardTier {
        &self.tier
    }

    /// What happened so far.
    #[must_use]
    pub fn counters(&self) -> PeerCounters {
        PeerCounters {
            card: self.tier.counters(),
            is_lost: self.is_lost,
            ..self.counters
        }
    }

    /// Takes the mean round trip of each window since the last call.
    pub fn take_round_trips(&mut self) -> Vec<Duration> {
        std::mem::take(&mut self.samples)
    }

    /// Stops using the card. The main card sees an empty table from its next window on.
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card's stream, without which the engine cannot go on.
    pub fn lose(
        &mut self,
        (main, reason): (&Stream, &dyn std::fmt::Display),
    ) -> Result<(), CudaError> {
        if self.is_lost {
            return Ok(());
        }

        self.is_lost = true;
        tracing::error!(
            "the second card is not used any more, and the CPU runs its experts from now on: {reason}"
        );
        let empty = vec![NOT_RESIDENT; EXPERTS_TOTAL];
        main.write((&self.main.table, 0, empty.as_slice()))
    }

    /// The boundary before a window, after that of the main card's own tier. Both cards' views of the peer's table change
    /// here, each on the stream of its windows.
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card only.
    pub fn begin_window(&mut self, (main, stream): (&CardTier, &Stream)) -> Result<(), CudaError> {
        if self.is_lost {
            return Ok(());
        }

        if main.version() != self.main.told {
            self.main.told = main.version();
            self.tier.set_above(main.published());
        }

        if let Err(error) = self.tier.begin_window(&self.stream) {
            return self.lose((stream, &error));
        }

        if self.tier.version() == self.main.version {
            return Ok(());
        }

        self.main.version = self.tier.version();
        stream.write((&self.main.table, 0, self.tier.published()))
    }

    /// Queues the peer's part of a window, or of one of its layers. Call it before the main card's launch.
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card only.
    pub fn launch(
        &mut self,
        (main, window, rows, layer): (&Stream, u32, usize, Option<usize>),
    ) -> Result<(), CudaError> {
        if self.is_lost {
            return Ok(());
        }

        self.open = Some(window);
        match self.queue((window, rows, layer)) {
            Ok(()) => Ok(()),
            Err(error) => self.lose((main, &error)),
        }
    }

    /// [`Self::launch`], up to the first failure.
    fn queue(&self, (window, rows, layer): (u32, usize, Option<usize>)) -> Result<(), PeerError> {
        self.stream.write((&self.words, 0, &[window]))?;
        if let (Some(graph), None) = (self.graphs.get(rows - 1), layer) {
            return Ok(self.stream.launch_graph(graph)?);
        }

        let layers = &self.params[rows - 1];
        let layers = layer.map_or(&layers[..], |layer| &layers[layer..=layer]);
        for params in layers {
            self.kernels.forward((&self.stream, params))?;
        }

        Ok(())
    }

    /// Waits for the peer's stream after the main card's part is over, and takes in what happened.
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card only.
    pub fn settle(&mut self, main: &Stream) -> Result<(), CudaError> {
        let Some(window) = self.open.filter(|_| !self.is_lost) else {
            return Ok(());
        };
        let start = Instant::now();
        loop {
            match self.stream.is_idle() {
                Ok(true) => break,
                Ok(false) if start.elapsed() < self.limit => std::hint::spin_loop(),
                Ok(false) => {
                    let reason = format!("it did not finish a window within {:?}", self.limit);
                    return self.lose((main, &reason));
                }
                Err(error) => return self.lose((main, &error)),
            }
        }

        self.open = None;
        self.count(window)
    }

    /// Adds a finished window to the counters.
    fn count(&mut self, window: u32) -> Result<(), CudaError> {
        let (mut exchanges, mut total) = (0u32, Duration::ZERO);
        for layer in 0..LAYERS {
            let exchange = Exchange::new((self.exchange.view(), self.layout, layer));
            let Some(record) = exchange.record(window)? else {
                continue;
            };
            let fallback = Mailbox::new((self.fallback.view(), self.layout.fallback(), layer));
            let counters = &mut self.counters;
            counters.exchanges += 1;
            if fallback.request(window).is_some() {
                counters.deadline_misses += 1;
                counters.late_evaluations += u64::from(record.evaluations);
                continue;
            }

            exchanges += 1;
            total += record.round_trip;
            counters.evaluations += u64::from(record.evaluations);
            counters.round_trips += record.round_trip;
            counters.slowest = counters.slowest.max(record.round_trip);
            counters.waited += record.waited;
            counters.busy += record.peer;
        }

        if exchanges > 0 && self.samples.len() < MAX_SAMPLES {
            self.samples.push(total / exchanges);
        }

        Ok(())
    }

    /// The end of a window or of a pass of the prompt path, with its routes, as [`CardTier::end_window`] takes them.
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card only.
    pub fn end_window(
        &mut self,
        (main, routes, rows): (&Stream, &[u16], usize),
    ) -> Result<(), CudaError> {
        if self.is_lost {
            return Ok(());
        }

        match self.tier.end_window((routes, rows)) {
            Ok(()) => Ok(()),
            Err(error) => self.lose((main, &error)),
        }
    }

    /// Reads what came back for a layer, FP32 from `offset` values on, to check it. Both streams must be idle.
    ///
    /// # Errors
    ///
    /// Fails if it runs past the region.
    pub fn read_reply(
        &self,
        (layer, offset, out): (usize, usize, &mut [f32]),
    ) -> Result<(), CudaError> {
        let base = layer * self.layout.stride() + self.layout.partial();
        self.exchange.view().read((base + offset * 4, out))
    }
}

impl Drop for PeerCard {
    fn drop(&mut self) {
        // The main card is done by now. If it never rang, the peer must not wait for it.
        if let Some(window) = self.open {
            for layer in 0..LAYERS {
                Exchange::new((self.exchange.view(), self.layout, layer)).ring_empty(window);
            }
        }

        let _ = self.stream.sync();
    }
}

#[cfg(test)]
mod tests {
    mod table {
        use crate::experts::peer::PeerMemory;
        use gravel_kernels::moe::SLOT_STRIDE;

        #[test]
        fn has_the_rows_of_the_main_cards_table_that_apply() {
            let (buffers, reserve, slots) = (22 << 20, 512 << 20, 6538);
            let memory = PeerMemory {
                free: buffers + reserve + slots * SLOT_STRIDE + (3 << 20),
                buffers,
                passes: 0,
                reserve,
                slots,
            };
            let table = memory.table("card 1, NVIDIA GeForce RTX 5060 Ti");
            println!("{table}");
            assert_eq!(
                table.lines(),
                [
                    "VRAM of card 1, NVIDIA GeForce RTX 5060 Ti: 11,595.4 MiB free",
                    "  window buffers      22.0 MiB",
                    "  reserve            512.0 MiB",
                    "  expert slots    11,058.4 MiB  6,538 slots",
                    "  unused               3.0 MiB",
                ]
            );
        }
    }
}
