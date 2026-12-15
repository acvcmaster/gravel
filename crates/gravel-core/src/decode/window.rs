//! One card's side of a window: its weights, state and buffers, and the order of the launches.
//!
//! ```text
//! embed
//! per layer:  [layer 1: residual, n-gram block]
//!             read (applies the residual before it), attention
//!             read (applies attention's residual),   experts
//! read of the mixer (applies the last residual)
//! head, selection
//! ```
//!
//! Everything up to the mixer depends only on the number of rows, so it is captured as one graph for
//! each. What changes between windows is in `ControlWords`, written to the card before the launch. The head
//! and the selection are launched one by one, because their rows and sampling settings change.

use gravel_kernels::dense::DenseKernels;
use gravel_kernels::dense_wide::WideKernels;
use gravel_kernels::gdn::{
    GdnCommitTable, GdnForward, GdnKernels, GdnScratch, GdnState, GdnWindow,
};
use gravel_kernels::head::{
    Choices, HeadKernels, Logits, Lookup, Sampling, Selection, SupportLayout, VOCAB, logits_bytes,
    scratch_bytes as head_scratch,
};
use gravel_kernels::hyper::{HyperKernels, Read, Residual, scratch_bytes as hyper_scratch};
use gravel_kernels::moe::ahead::{AheadKernels, AheadRecords, AheadScratch, AheadWindow};
use gravel_kernels::moe::mailbox::MailboxLayout;
use gravel_kernels::moe::peer::PeerLink;
use gravel_kernels::moe::{MoeKernels, MoeScratch, MoeTier, MoeWindow};
use gravel_kernels::params::batch::BatchWindow;
use gravel_kernels::params::moe::{MoeAheadParams, MoeParams};
use gravel_kernels::ple::{
    PleBatchCommit, PleCommit, PleForward, PleKernels, PleWindow, RowMailbox,
};
use gravel_kernels::qsa::{self, QsaKernels};
use gravel_model::geometry::{HIDDEN, LAYERS, PLE_LAYER, STREAM_WIDTH};
use gravel_sys::cuda::{
    Context, DeviceBuffer, DevicePtr, Event, GraphExec, HostView, MappedHost, Stream,
};
use std::time::{Duration, Instant};

use super::WINDOW_ROWS;
use super::error::{DecodeError, Result};
use super::mixed::{self, Mixed, MixedWords};
use super::plan::window_rows;
pub(super) use super::sequence::AttentionMemory;
use super::sequence::SequenceState;
use super::weights::{Attention, DenseWeights, Hyper};
use crate::draft::Taps;
use crate::experts::card::{CardTier, RouteReport};

/// How often [`CardWindow::wait_idle`] looks at the stream.
const IDLE_POLL: Duration = Duration::from_micros(100);

/// The kernels of every family.
pub(super) struct Families {
    /// Hyper-connections.
    pub hyper: HyperKernels,
    /// Embedding, head and selection.
    pub head: HeadKernels,
    /// Gated `DeltaNet`.
    pub gdn: GdnKernels,
    /// Qwen Sparse Attention.
    pub qsa: QsaKernels,
    /// Experts.
    pub moe: MoeKernels,
    /// The n-gram block.
    pub ple: PleKernels,
    /// Linear layers, for uploads.
    pub dense: DenseKernels,
    /// The wide-tile products of prompt passes.
    pub wide: WideKernels,
    /// The router ahead.
    pub ahead: AheadKernels,
}

impl Families {
    /// Loads all of them.
    pub fn load(context: &Context) -> Result<Self> {
        let dense = DenseKernels::load(context)?;
        Ok(Self {
            hyper: HyperKernels::load(context)?,
            head: HeadKernels::load((context, &dense))?,
            gdn: GdnKernels::load(context)?,
            qsa: QsaKernels::load(context)?,
            moe: MoeKernels::load(context)?,
            ple: PleKernels::load(context)?,
            dense,
            wide: WideKernels::load(context)?,
            ahead: AheadKernels::load(context)?,
        })
    }
}

/// The words that change from window to window, as they lie in device memory.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct ControlWords {
    /// The window number, never 0. First, because the expert block takes the buffer's start.
    pub window: u32,
    /// Committed tokens.
    pub position: u32,
    /// The token ids.
    pub tokens: [u32; WINDOW_ROWS],
    /// A random number in `[0, 1)` for each chosen row.
    pub uniforms: [f32; WINDOW_ROWS],
    /// The rotary positions of the rows, after those of the [`PLACES_BEFORE`] tokens before them.
    pub places: [[u32; 3]; PLACES_BEFORE + WINDOW_ROWS],
}

impl ControlWords {
    /// The words of a window: its number and the committed tokens, then its tokens and the rotary positions of those and of
    /// the [`PLACES_BEFORE`] tokens before them. The random numbers are 0.
    pub fn new((window, position, tokens, places): (u32, u32, &[u32], &[[u32; 3]])) -> Self {
        let mut words = Self {
            window,
            position,
            tokens: [0; WINDOW_ROWS],
            uniforms: [0.0; WINDOW_ROWS],
            places: [[qsa::NO_PLACE; 3]; PLACES_BEFORE + WINDOW_ROWS],
        };
        words.tokens[..tokens.len()].copy_from_slice(tokens);
        words.places[..places.len()].copy_from_slice(places);
        words
    }
}

/// Consecutive rows of an image in a window or a pass.
#[derive(Clone, Copy, Debug)]
pub(super) struct ImageRun<'a> {
    /// The first row of the window or the pass.
    pub first: usize,
    /// The rows, BF16 `[rows, 2048]`.
    pub rows: &'a [u16],
}

/// Rows of an image that are copied to the streams at a time.
const IMAGE_STEP: usize = 256;

/// Queues the rows of images over the embeddings of their tokens, to all four streams of each like an embedding.
pub(super) fn place_images(
    (stream, streams, images): (&Stream, &DeviceBuffer, &[ImageRun<'_>]),
) -> Result<()> {
    for run in images {
        for (index, rows) in run.rows.chunks(IMAGE_STEP * HIDDEN).enumerate() {
            let values: Vec<u16> = rows
                .chunks(HIDDEN)
                .flat_map(|row| row.iter().cycle().take(STREAM_WIDTH))
                .copied()
                .collect();
            let first = run.first + index * IMAGE_STEP;
            stream.write((streams, first * STREAM_WIDTH * 2, values.as_slice()))?;
        }
    }

    Ok(())
}

/// Tokens before a window whose rotary positions it needs: an indexer group that it completes is rotated by the position of
/// its first token.
pub(super) const PLACES_BEFORE: usize = 3;

/// Offset of [`ControlWords::position`].
const POSITION_AT: usize = std::mem::offset_of!(ControlWords, position);
/// Offset of [`ControlWords::tokens`].
const TOKENS_AT: usize = std::mem::offset_of!(ControlWords, tokens);
/// Offset of [`ControlWords::uniforms`].
const UNIFORMS_AT: usize = std::mem::offset_of!(ControlWords, uniforms);
/// Offset of [`ControlWords::places`].
const PLACES_AT: usize = std::mem::offset_of!(ControlWords, places);

/// Buffers that the blocks of a window share. `rows` is the most rows of a window.
struct Buffers {
    /// [`ControlWords`], or [`MixedWords`] with several sequences.
    control: DeviceBuffer,
    /// BF16 `[rows, 4, 2048]`.
    streams: DeviceBuffer,
    /// A block's input, or the mixer's output, BF16 `[rows, 2048]`.
    mixed: DeviceBuffer,
    /// A block's injection weights, BF16 `[rows, 4]`.
    injection: DeviceBuffer,
    /// A block's output, BF16 `[rows, 2048]`.
    output: DeviceBuffer,
    /// BF16 `[rows, 248320]`.
    logits: DeviceBuffer,
    /// Scratch of the hyper-connections.
    hyper: DeviceBuffer,
    /// Scratch of the selection.
    select: DeviceBuffer,
    /// The chosen tokens, `u32 [rows]`.
    chosen: MappedHost,
    /// The miss mailboxes of every layer.
    mailboxes: MappedHost,
    /// The route report of every layer.
    routes: MappedHost,
}

impl Buffers {
    /// Allocates them.
    fn new((context, layout, route_bytes): (&Context, MailboxLayout, usize)) -> Result<Self> {
        let rows = layout.rows();
        let count = small(rows);
        let zeroed = |bytes: usize| -> Result<MappedHost> {
            let memory = context.alloc_mapped_host(bytes)?;
            memory.view().write((0, vec![0u8; bytes].as_slice()))?;
            Ok(memory)
        };
        Ok(Self {
            control: context.alloc(size_of::<ControlWords>().max(size_of::<MixedWords>()))?,
            streams: context.alloc(rows * STREAM_WIDTH * 2)?,
            mixed: context.alloc(rows * HIDDEN * 2)?,
            injection: context.alloc(rows * 8)?,
            output: context.alloc(rows * HIDDEN * 2)?,
            logits: context.alloc(logits_bytes(count))?,
            hyper: context.alloc(hyper_scratch(count))?,
            select: context.alloc(head_scratch(count))?,
            chosen: zeroed(rows * 4)?,
            mailboxes: zeroed(LAYERS * layout.stride())?,
            routes: zeroed(route_bytes)?,
        })
    }
}

/// What the device side needs from the rest of the engine.
pub(super) struct WindowSetup<'a> {
    /// The card.
    pub context: &'a Context,
    /// Its experts.
    pub card: &'a CardTier,
    /// The second card, if there is one.
    pub peer: Option<PeerLink>,
    /// The layout of the miss mailboxes.
    pub layout: MailboxLayout,
    /// Where routes are reported.
    pub report: &'a RouteReport,
    /// The embedding table in mapped memory.
    pub embedding: &'a HostView,
    /// How long a kernel waits for the host.
    pub limit: Duration,
    /// Tokens of context.
    pub capacity: usize,
    /// Sequences that can run at once.
    pub sequences: usize,
}

/// Rows of logits to compute and choose tokens from.
#[derive(Clone, Copy, Debug)]
pub(super) struct HeadRows {
    /// The first window row.
    pub first: usize,
    /// How many.
    pub count: usize,
    /// How to choose.
    pub sampling: Sampling,
}

/// Everything of a window that lives on the card.
pub(super) struct CardWindow {
    /// The launches, in order.
    pub stream: Stream,
    /// The card.
    context: Context,
    /// The kernels.
    pub kernels: Families,
    /// The weights.
    pub weights: DenseWeights,
    /// The embedding's device address.
    pub embedding: DevicePtr,
    /// Shared buffers.
    buffers: Buffers,
    /// The device's address of the chosen tokens.
    chosen_at: DevicePtr,
    /// The state of each sequence.
    sequences: Vec<SequenceState>,
    /// The sequence that everything for a single one works on.
    current: usize,
    /// What windows of several sequences need, if there is more than one. Every window is then such a one.
    mixed: Option<Mixed>,
    /// What each GDN layer's window leaves for the commit, and nothing for a QSA layer.
    gdn_windows: Vec<Option<GdnWindow>>,
    /// Scratch of the QSA layers.
    qsa_workspace: qsa::Workspace,
    /// Tokens of context, also the bound the QSA kernels are launched with, so that graphs fit every
    /// position.
    pub capacity: usize,
    /// Scratch of the GDN layers.
    gdn_scratch: GdnScratch,
    /// Every GDN layer, for the commit.
    gdn_commit: GdnCommitTable,
    /// The n-gram block's window.
    ple_window: PleWindow,
    /// Where the host delivers n-gram rows.
    pub rows: RowMailbox,
    /// Scratch of the expert blocks, whose parameters hold its addresses.
    _moe_scratch: MoeScratch,
    /// The expert blocks' parameters, `[rows - 1][layer]`.
    moe: Vec<Vec<MoeParams>>,
    /// How long a kernel waits for the host.
    pub limit: Duration,
    /// What a drafter reads of the hidden states, if there is one.
    pub taps: Option<Taps>,
    /// What each chosen row is sampled from, `u32 [8, 196]`, if a drafter verifies against it.
    support: Option<MappedHost>,
    /// The captured body for each number of rows, or empty before [`Self::capture`].
    graphs: Vec<GraphExec>,
    /// The router ahead, which every layer but the last runs beside its experts while it is on.
    ahead: Ahead,
}

/// What the router ahead needs on the card. See `gravel_kernels::moe::ahead`.
struct Ahead {
    /// The stream beside the window's, which the graph forks to and joins from.
    stream: Stream,
    /// Recorded on the window's stream once a layer's expert input is formed.
    fork: Event,
    /// Recorded on the side stream after the kernel.
    join: Event,
    /// Its scratch, whose parameters hold its addresses.
    scratch: AheadScratch,
    /// The device's address of the records of every layer but the last.
    records: DevicePtr,
    /// The parameters, `[rows - 1][layer]` for every layer but the last, or empty while it is off.
    params: Vec<Vec<MoeAheadParams>>,
}

impl Ahead {
    /// Allocates what it needs for windows of up to `rows` rows, off.
    fn new((context, rows, records): (&Context, usize, &HostView)) -> Result<Self> {
        Ok(Self {
            stream: context.stream()?,
            fork: context.event()?,
            join: context.event()?,
            scratch: AheadScratch::new((context, rows))?,
            records: context.device_pointer(records)?,
            params: Vec::new(),
        })
    }
}

/// A count far below the limit of `u32`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "windows have at most 16 rows"
)]
const fn small(value: usize) -> u32 {
    value as u32
}

/// A card window reads as the state of its current sequence, which is all that the prompt path needs of it beside the
/// weights.
impl std::ops::Deref for CardWindow {
    type Target = SequenceState;

    fn deref(&self) -> &SequenceState {
        &self.sequences[self.current]
    }
}

impl CardWindow {
    /// Allocates the state and the buffers, and takes over the kernels and the weights.
    pub fn new(
        (setup, stream, kernels, weights): (&WindowSetup<'_>, Stream, Families, DenseWeights),
    ) -> Result<Self> {
        let context = setup.context;
        let buffers = Buffers::new((context, setup.layout, setup.report.bytes()))?;
        let most = window_rows(setup.sequences);
        let sequences = (0..setup.sequences.max(1))
            .map(|_| SequenceState::new((context, &weights.layers, setup.capacity)))
            .collect::<Result<Vec<_>>>()?;
        let gdn_windows = weights
            .layers
            .iter()
            .map(|layer| match layer.attention {
                Attention::Gdn(_) => GdnWindow::new((context, most)).map(Some),
                Attention::Qsa(_) => Ok(None),
            })
            .collect::<gravel_kernels::Result<Vec<_>>>()?;
        let table: Vec<(&GdnState, &GdnWindow)> = sequences[0]
            .attention
            .iter()
            .zip(&gdn_windows)
            .filter_map(|(memory, window)| match (memory, window) {
                (AttentionMemory::Gdn(memory), Some(window)) => Some((&memory.state, window)),
                _ => None,
            })
            .collect();
        let gdn_commit = GdnCommitTable::new((context, &table))?;
        let moe_scratch = MoeScratch::new(context, most)?;
        let tier = MoeTier {
            slots: setup.card.slots(),
            residency: setup.card.table(),
            window: &buffers.control,
            mailboxes: context.device_pointer(buffers.mailboxes.view())?,
            layout: setup.layout,
            timeout_ns: u64::try_from(setup.limit.as_nanos()).unwrap_or(u64::MAX),
        };
        let routes = context.device_pointer(buffers.routes.view())?;
        let moe = (1..=most)
            .map(|rows| {
                weights
                    .layers
                    .iter()
                    .enumerate()
                    .map(|(index, layer)| {
                        let window = MoeWindow {
                            x: buffers.mixed.ptr(),
                            y: buffers.output.ptr(),
                            report: routes.offset(index * setup.report.stride()),
                            partial: DevicePtr::NULL,
                            rows: small(rows),
                        };
                        let mut params =
                            MoeKernels::params((&layer.experts, &moe_scratch, &tier, &window))?;
                        if let Some(peer) = &setup.peer {
                            peer.attach(&mut params)?;
                        }

                        Ok(params)
                    })
                    .collect::<gravel_kernels::Result<Vec<_>>>()
            })
            .collect::<gravel_kernels::Result<Vec<_>>>()?;
        let mixed = (sequences.len() > 1)
            .then(|| Mixed::new((context, &sequences, &gdn_windows)))
            .transpose()?;
        let limits = qsa::Limits {
            rows: most,
            context: setup.capacity,
        };
        let qsa_workspace = match &mixed {
            Some(_) => qsa::Workspace::alloc_batch((context, limits))?,
            None => qsa::Workspace::alloc((context, limits))?,
        };
        let ahead = Ahead::new((context, most, setup.card.ahead_records()))?;
        Ok(Self {
            context: context.clone(),
            stream,
            kernels,
            weights,
            embedding: context.device_pointer(setup.embedding)?,
            chosen_at: context.device_pointer(buffers.chosen.view())?,
            buffers,
            sequences,
            current: 0,
            mixed,
            gdn_windows,
            qsa_workspace,
            capacity: setup.capacity,
            gdn_scratch: GdnScratch::new((context, most))?,
            gdn_commit,
            ple_window: PleWindow::new((context, most))?,
            rows: RowMailbox::new((context, most))?,
            _moe_scratch: moe_scratch,
            moe,
            limit: setup.limit,
            taps: None,
            support: None,
            graphs: Vec::new(),
            ahead,
        })
    }

    /// Runs the router ahead in every later window with the `best` experts of each row, or not at all with `None`. Captures
    /// the graphs again if there are any.
    pub fn set_ahead(&mut self, best: Option<u32>) -> Result<()> {
        self.ahead.params = match best {
            None => Vec::new(),
            Some(best) => (1..=self.most_rows())
                .map(|rows| {
                    let layers = &self.weights.layers;
                    (0..layers.len().saturating_sub(1))
                        .map(|layer| {
                            let window = AheadWindow {
                                x: self.buffers.mixed.ptr(),
                                window: self.buffers.control.ptr(),
                                record: self.ahead.records.offset(AheadRecords::offset(layer)),
                                rows: small(rows),
                                best,
                                layer: small(layer),
                            };
                            AheadKernels::params((
                                &layers[layer + 1].experts,
                                &self.ahead.scratch,
                                &window,
                            ))
                        })
                        .collect::<gravel_kernels::Result<Vec<_>>>()
                })
                .collect::<gravel_kernels::Result<Vec<_>>>()?,
        };
        if self.graphs.is_empty() {
            return Ok(());
        }

        self.capture()
    }

    /// Queues the router ahead of a layer on the side stream, after what the window's stream has queued so far, if it is
    /// on and the layer is not the last. Returns whether it did, and then the window's stream has to [`Self::join_ahead`]
    /// before the layer's expert input is overwritten.
    fn fork_ahead(&self, (index, rows): (usize, usize)) -> Result<bool> {
        let Some(params) = self
            .ahead
            .params
            .get(rows - 1)
            .and_then(|layers| layers.get(index))
        else {
            return Ok(false);
        };
        self.ahead.fork.record(&self.stream)?;
        self.ahead.stream.wait_event(&self.ahead.fork)?;
        self.kernels.ahead.launch((&self.ahead.stream, params))?;
        self.ahead.join.record(&self.ahead.stream)?;
        Ok(true)
    }

    /// Makes the window's stream wait for the router ahead queued last.
    fn join_ahead(&self) -> Result<()> {
        Ok(self.stream.wait_event(&self.ahead.join)?)
    }

    /// The card.
    pub fn context(&self) -> &Context {
        &self.context
    }

    /// Makes every later window copy what a drafter reads, and report what its tokens are sampled from.
    pub fn observe(&mut self, taps: Option<Taps>) -> Result<()> {
        let bytes = WINDOW_ROWS * SupportLayout::WORDS * 4;
        let support = self.context.alloc_mapped_host(bytes)?;
        support.view().write((0, vec![0u8; bytes].as_slice()))?;
        self.support = Some(support);
        self.taps = taps;
        Ok(())
    }

    /// Reads what a chosen row of the last window is sampled from. The stream must be idle.
    pub fn support(&self, (row, words): (usize, &mut [u32; SupportLayout::WORDS])) -> Result<()> {
        let support = self.support.as_ref().ok_or(DecodeError::Misuse(
            "windows report no distributions without a drafter",
        ))?;
        Ok(support
            .view()
            .read((row * size_of_val(words), words.as_mut_slice()))?)
    }

    /// Where a window leaves the streams of its rows, BF16 `[8, 4, 2048]`.
    pub fn streams_at(&self) -> DevicePtr {
        self.buffers.streams.ptr()
    }

    /// The most rows of a window.
    pub fn most_rows(&self) -> usize {
        self.moe.len()
    }

    /// Whether windows are mixed ones, which take [`MixedWords`].
    pub fn is_mixed(&self) -> bool {
        self.mixed.is_some()
    }

    /// Makes a sequence the current one.
    pub fn select(&mut self, sequence: usize) {
        self.current = sequence;
    }

    /// Where the head reads its input, BF16 `[rows, 2048]`.
    pub fn mixed(&self) -> DevicePtr {
        self.buffers.mixed.ptr()
    }

    /// Layers loaded.
    pub fn layers(&self) -> usize {
        self.weights.layers.len()
    }

    /// Waits until the stream is idle, at most this long, without keeping a core busy. Returns whether it is.
    pub fn wait_idle(&self, limit: Duration) -> Result<bool> {
        let start = Instant::now();
        while !self.stream.is_idle()? {
            if start.elapsed() > limit {
                return Ok(false);
            }

            std::thread::sleep(IDLE_POLL);
        }

        Ok(true)
    }

    /// The miss mailboxes, seen from the host.
    pub fn mailboxes(&self) -> &HostView {
        self.buffers.mailboxes.view()
    }

    /// The route reports, seen from the host.
    pub fn routes(&self) -> &HostView {
        self.buffers.routes.view()
    }

    /// Returns the current sequence to its start. The stream must be idle.
    pub fn reset(&self) -> Result<()> {
        self.sequences[self.current].reset()
    }

    /// Queues the control words.
    pub fn write_control(&self, words: &ControlWords) -> Result<()> {
        Ok(self
            .stream
            .write((&self.buffers.control, 0, std::slice::from_ref(words)))?)
    }

    /// Queues the control words of a mixed window.
    pub fn write_mixed(&self, words: &MixedWords) -> Result<()> {
        Ok(self
            .stream
            .write((&self.buffers.control, 0, std::slice::from_ref(words)))?)
    }

    /// Queues a read of the streams into a block's input, applying the residual of the block before it
    /// first if there is one.
    fn read(&self, (hyper, rows, pending): (&Hyper, usize, bool)) -> Result<()> {
        let read = Read {
            weights: hyper.weights,
            streams: self.buffers.streams.ptr(),
            pending: pending.then(|| self.residual()),
            mixed: self.buffers.mixed.ptr(),
            injection: self.buffers.injection.ptr(),
            scratch: self.buffers.hyper.ptr(),
            tokens: small(rows),
        };
        Ok(self.kernels.hyper.read((&self.stream, &read))?)
    }

    /// The residual of the last block that ran.
    fn residual(&self) -> Residual {
        Residual {
            output: self.buffers.output.ptr(),
            injection: self.buffers.injection.ptr(),
        }
    }

    /// Queues the residual of the last block on its own.
    pub fn inject(&self, rows: usize) -> Result<()> {
        let request = (
            &self.stream,
            self.buffers.streams.ptr(),
            &self.residual(),
            small(rows),
        );
        Ok(self.kernels.hyper.inject(request)?)
    }

    /// A QSA layer's window.
    fn sparse<'a>(
        &'a self,
        (layer, state, rows): (&'a qsa::Layer, &'a qsa::State, usize),
    ) -> qsa::Window<'a> {
        qsa::Window {
            layer,
            state,
            workspace: &self.qsa_workspace,
            position: self.buffers.control.ptr().offset(POSITION_AT),
            rows,
            bound: self.capacity,
            input: self.buffers.mixed.ptr(),
            output: self.buffers.output.ptr(),
        }
    }

    /// Queues the embedding, and the rotations that every QSA layer of the window uses.
    pub fn embed(&self, rows: usize) -> Result<()> {
        let control = self.buffers.control.ptr();
        let mut layers = self.weights.layers.iter().zip(&self.attention).enumerate();
        let first = layers.find_map(
            |(index, (layer, memory))| match (&layer.attention, memory) {
                (Attention::Qsa(weights), AttentionMemory::Qsa(state)) => {
                    Some((index, weights, state))
                }
                _ => None,
            },
        );
        if let Some((index, weights, state)) = first {
            let window = self.sparse((weights, state, rows));
            let qsa = &self.kernels.qsa;
            match &self.mixed {
                None => qsa.rotations_at((&self.stream, &window, control.offset(PLACES_AT)))?,
                Some(mixed) => {
                    let batch = mixed.qsa_batch((control, index, rows))?;
                    let places = control.offset(mixed::PLACES_AT);
                    qsa.rotations_batch_at((&self.stream, &window, (&batch, places)))?;
                }
            }
        }

        let tokens_at = match &self.mixed {
            None => TOKENS_AT,
            Some(_) => mixed::TOKENS_AT,
        };

        let lookup = Lookup {
            table: self.embedding,
            ids: control.offset(tokens_at),
            streams: self.buffers.streams.ptr(),
            tokens: small(rows),
        };
        Ok(self.kernels.head.embed((&self.stream, &lookup))?)
    }

    /// Queues a layer. `pending` says whether the block before it left a residual. Its own last
    /// residual is always left for what follows.
    pub fn layer(&self, (index, rows, mut pending): (usize, usize, bool)) -> Result<()> {
        let layer = &self.weights.layers[index];
        let control = self.buffers.control.ptr();
        if index == PLE_LAYER {
            if pending {
                self.inject(rows)?;
                pending = false;
            }

            let forward = PleForward {
                weights: &self.weights.ple,
                state: &self.ple_state,
                window: &self.ple_window,
                mailbox: &self.rows,
                limit: self.limit,
                streams: self.buffers.streams.ptr(),
                output: self.buffers.streams.ptr(),
                tokens: rows,
            };
            match &self.mixed {
                None => self.kernels.ple.forward((&self.stream, &forward))?,
                Some(mixed) => {
                    let batch = mixed.ple_batch(Mixed::table(control));
                    let request = (&self.stream, &forward, &batch);
                    self.kernels.ple.forward_batch(request)?;
                }
            }
        }

        self.read((&layer.attention_mix, rows, pending))?;
        if let Some(taps) = &self.taps {
            taps.window((&self.stream, index, (self.buffers.mixed.ptr(), rows)))?;
        }

        match (&layer.attention, &self.attention[index]) {
            (Attention::Gdn(weights), AttentionMemory::Gdn(memory)) => {
                let Some(window) = &self.gdn_windows[index] else {
                    return Err(DecodeError::Misuse("a GDN layer has no window"));
                };
                let forward = GdnForward {
                    layer: weights,
                    state: &memory.state,
                    window,
                    scratch: &self.gdn_scratch,
                    input: self.buffers.mixed.ptr(),
                    output: self.buffers.output.ptr(),
                    tokens: small(rows),
                };
                match &self.mixed {
                    None => self.kernels.gdn.forward((&self.stream, &forward))?,
                    Some(mixed) => {
                        let batch = mixed.gdn_batch((control, index, rows))?;
                        let request = (&self.stream, &forward, &batch);
                        self.kernels.gdn.forward_batch(request)?;
                    }
                }
            }
            (Attention::Qsa(weights), AttentionMemory::Qsa(state)) => {
                let window = self.sparse((weights, state, rows));
                match &self.mixed {
                    None => self.kernels.qsa.forward((&self.stream, &window))?,
                    Some(mixed) => {
                        let batch = mixed.qsa_batch((control, index, rows))?;
                        let request = (&self.stream, &window, &batch);
                        self.kernels.qsa.forward_batch(request)?;
                    }
                }
            }
            _ => return Err(DecodeError::Misuse("a layer has the other kind's state")),
        }

        self.read((&layer.expert_mix, rows, true))?;
        let is_ahead = self.fork_ahead((index, rows))?;
        self.kernels
            .moe
            .forward((&self.stream, &self.moe[rows - 1][index]))?;
        if is_ahead {
            self.join_ahead()?;
        }

        Ok(())
    }

    /// Queues the final mixer.
    pub fn mix(&self, (rows, pending): (usize, bool)) -> Result<()> {
        self.read((&self.weights.mixer, rows, pending))
    }

    /// Queues the rows of images over the embeddings of a window.
    pub fn place_images(&self, images: &[ImageRun<'_>]) -> Result<()> {
        place_images((&self.stream, &self.buffers.streams, images))
    }

    /// Queues everything from the embedding to the mixer, launch by launch.
    fn body(&self, (rows, images): (usize, &[ImageRun<'_>])) -> Result<()> {
        self.embed(rows)?;
        self.place_images(images)?;
        (0..self.layers()).try_for_each(|index| self.layer((index, rows, index > 0)))?;
        self.mix((rows, true))
    }

    /// Captures the body for every number of rows.
    pub fn capture(&mut self) -> Result<()> {
        self.graphs = (1..=self.most_rows())
            .map(|rows| {
                let capture = self.stream.begin_capture()?;
                self.body((rows, &[]))?;
                Ok(capture.end()?.instantiate()?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(())
    }

    /// Drops the graphs, so that windows are launched one launch at a time.
    pub fn discard_graphs(&mut self) {
        self.graphs.clear();
    }

    /// Queues the body, as a graph if there is one. A window with rows of an image runs launch by launch, because they
    /// have to come between the embedding and the first layer.
    pub fn launch(&self, (rows, images): (usize, &[ImageRun<'_>])) -> Result<()> {
        match self.graphs.get(rows - 1).filter(|_| images.is_empty()) {
            Some(graph) => Ok(self.stream.launch_graph(graph)?),
            None => self.body((rows, images)),
        }
    }

    /// Queues the head and the selection for some of the window's rows.
    pub fn choose(&self, rows: HeadRows) -> Result<()> {
        let count = small(rows.count);
        let logits = Logits {
            head: self.weights.head,
            hidden: self.buffers.mixed.ptr().offset(rows.first * HIDDEN * 2),
            logits: self.buffers.logits.ptr(),
            rows: count,
        };
        self.kernels.head.logits((&self.stream, &logits))?;
        let selection = Selection {
            logits: self.buffers.logits.ptr(),
            sampling: rows.sampling,
            uniforms: self.buffers.control.ptr().offset(UNIFORMS_AT),
            tokens: self.chosen_at,
            candidates: None,
            scratch: self.buffers.select.ptr(),
            rows: count,
        };
        let support = match &self.support {
            Some(support) => self.context.device_pointer(support.view())?,
            None => DevicePtr::NULL,
        };
        Ok(self
            .kernels
            .head
            .select_and_report((&self.stream, &selection, support))?)
    }

    /// Queues the head and the selection for the first `count` chosen rows of the [`MixedWords`].
    pub fn choose_mixed(&self, count: usize) -> Result<()> {
        let Some(mixed) = &self.mixed else {
            return Err(DecodeError::Misuse("the engine has a single sequence"));
        };
        let control = self.buffers.control.ptr();
        let rows = small(count);
        let table = control.offset(mixed::CHOICES_AT);
        let choices = Choices {
            table,
            hidden: self.buffers.mixed.ptr(),
            gathered: mixed.gathered.ptr(),
            rows,
        };
        let logits = Logits {
            head: self.weights.head,
            hidden: mixed.gathered.ptr(),
            logits: self.buffers.logits.ptr(),
            rows,
        };
        let selection = Selection {
            logits: self.buffers.logits.ptr(),
            sampling: Sampling::GREEDY,
            uniforms: control.offset(mixed::UNIFORMS_AT),
            tokens: self.chosen_at,
            candidates: None,
            scratch: self.buffers.select.ptr(),
            rows,
        };
        let head = &self.kernels.head;
        head.gather((&self.stream, &choices))?;
        head.logits((&self.stream, &logits))?;
        Ok(head.select_batch((&self.stream, &selection, table))?)
    }

    /// Queues the commit of a mixed window, with the rows that each segment keeps.
    pub fn commit_mixed(&self, kept: &BatchWindow) -> Result<()> {
        let Some(mixed) = &self.mixed else {
            return Err(DecodeError::Misuse("the engine has a single sequence"));
        };
        let table = mixed.commit.ptr();
        self.stream
            .write((&mixed.commit, 0, std::slice::from_ref(kept)))?;
        self.kernels
            .gdn
            .commit_batch((&self.stream, &mixed.gdn, table, kept.count))?;
        let commit = PleBatchCommit {
            batch: mixed.ple_batch(table),
            window: &self.ple_window,
            segments: kept.count,
        };
        Ok(self.kernels.ple.commit_batch((&self.stream, &commit))?)
    }

    /// Reads the chosen tokens. The stream must be idle.
    pub fn chosen(&self, count: usize) -> Result<Vec<u32>> {
        let mut tokens = vec![0; count];
        self.buffers
            .chosen
            .view()
            .read((0, tokens.as_mut_slice()))?;
        Ok(tokens)
    }

    /// Reads a row of the logits last computed, as BF16 bits. The stream must be idle.
    pub fn logits(&self, row: usize) -> Result<Vec<u16>> {
        let mut logits = vec![0; VOCAB as usize];
        let offset = row * logits.len() * 2;
        self.buffers.logits.read((offset, logits.as_mut_slice()))?;
        Ok(logits)
    }

    /// Reads the input of the experts of the last layer that ran, BF16 bits `[rows, 2048]`. The stream must be idle.
    pub fn expert_input(&self, rows: usize) -> Result<Vec<u16>> {
        let mut input = vec![0; rows * HIDDEN];
        self.buffers.mixed.read((0, input.as_mut_slice()))?;
        Ok(input)
    }

    /// Reads the streams, BF16 bits `[rows, 8192]`. The stream must be idle.
    pub fn streams(&self, rows: usize) -> Result<Vec<u16>> {
        let mut streams = vec![0; rows * STREAM_WIDTH];
        self.buffers.streams.read((0, streams.as_mut_slice()))?;
        Ok(streams)
    }

    /// Overwrites the streams, BF16 bits `[rows, 8192]`. The stream must be idle.
    pub fn set_streams(&self, streams: &[u16]) -> Result<()> {
        Ok(self.buffers.streams.write((0, streams))?)
    }

    /// Queues the commit of the last window's first rows to every layer with recurrent state.
    pub fn commit(&self, rows: usize) -> Result<()> {
        self.kernels
            .gdn
            .commit((&self.stream, &self.gdn_commit, small(rows)))?;
        let commit = PleCommit {
            state: &self.ple_state,
            window: &self.ple_window,
            rows,
        };
        Ok(self.kernels.ple.commit((&self.stream, &commit))?)
    }
}
