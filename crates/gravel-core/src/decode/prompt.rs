//! Takes many tokens of a prompt through the model layer by layer. See `docs/spec/prompt-path.md`.
//!
//! A pass runs all of its tokens through one layer, in chunks, before the next layer starts. Every expert that the
//! card lacks is therefore copied in once per pass. The copies of a layer run on their own stream beside the
//! layers before it, and events keep the two in order, so the host queues a whole pass without waiting for the
//! card.
//!
//! With a second card that takes part in the pass, the experts that it holds and the main card lacks are not copied: the
//! peer runs them on the rows of each chunk routed to them, while the main card runs its own (`experts::peer_pass`).
//!
//! The pass works on the decode path's weights and state, and has buffers of its own for everything else.

use gravel_kernels::gdn::{GdnForward, GdnScratch, GdnWindow};
use gravel_kernels::head::Lookup;
use gravel_kernels::hyper::{Read, Residual, scratch_bytes as hyper_scratch};
use gravel_kernels::moe::mailbox::{Fault, Mailbox, MailboxLayout};
use gravel_kernels::moe::wide::{WideKernels, WideScratch, WideStage, WideWindow};
use gravel_kernels::moe::{MoeKernels, MoeTier, MoeWindow, SLOT_STRIDE};
use gravel_kernels::params::EXPERT_HIDDEN;
use gravel_kernels::params::moe::MoeParams;
use gravel_kernels::ple::{PleCommit, PleForward, PleWindow, RowMailbox};
use gravel_kernels::qsa;
use gravel_model::geometry::{EXPERTS_TOTAL, HIDDEN, LAYERS, PLE_LAYER, STREAM_WIDTH};
use gravel_sys::cuda::{Context, DeviceBuffer, DevicePtr, Event, MappedHost, Stream};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use super::error::{DecodeError, Result};
use super::weights::{Attention, Hyper};
use super::window::{AttentionMemory, CardWindow, ImageRun, PLACES_BEFORE, place_images};
use crate::draft::PassRows;
use crate::experts::ExpertId;
use crate::experts::card::{CardTier, RouteReport};
use crate::experts::peer::PeerCard;
use crate::experts::peer_pass::{PassLink, PassNumbers};
use crate::experts::ring::{MIN_RING, Ring, RingPlan};
use crate::experts::store::{HostStore, Stager};
use crate::ngram::{NgramContext, NgramStore, NgramWindow};

/// The most rows that the kernels take at once.
pub const MAX_CHUNK: usize = 1024;
/// The most rows whose routed experts run together, in wide tiles. A pass's experts run once per this many rows,
/// rounded down to whole chunks, and its expert blocks need about 92 KiB of card memory per row. 2,048 rows cost the
/// 5070 82 expert slots and gave prompts of 4,096 to 16,384 tokens 11 to 12%; 4,096 rows cost 188 slots, about 3% of
/// decode speed, for 14 to 16% (`docs/spec/prompt-path.md`).
pub const EXPERT_ROWS: usize = 2048;
/// How long the card waits for a miss to be answered. Nobody answers: a miss in a pass is a bug.
const MISS_LIMIT: Duration = Duration::from_millis(1);

/// An exchange with the peer: what the main card's kernels need, and the exchange's index in the pass.
type Exchange = Option<(PassLink, usize)>;

/// The link and the numbers of the peer's part of a pass, if it takes part.
type Shared = Option<(PassLink, PassNumbers)>;

/// The sizes of the prompt path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptSize {
    /// Rows that run at once, 1 to [`MAX_CHUNK`].
    pub chunk: usize,
    /// Tokens that go through a layer before the next one, a multiple of the chunk.
    pub pass: usize,
    /// Slots for the experts that the card lacks, at least [`MIN_RING`].
    pub ring: usize,
    /// The fewest tokens worth a pass. [`super::Generation`] sends fewer through decode windows.
    pub shortest: usize,
    /// Whether the routed experts of passes run on the FP4 tensor core, with their inputs rounded to NVFP4 (W4A4). Decode
    /// windows never do. See `docs/spec/prompt-fp4.md`.
    pub fp4: bool,
}

impl PromptSize {
    /// Refuses sizes that cannot work.
    ///
    /// # Errors
    ///
    /// Fails on a size outside what its field documents.
    pub fn check(&self) -> Result<()> {
        if self.chunk == 0 || self.chunk > MAX_CHUNK {
            return Err(DecodeError::Misuse("a prompt chunk has 1 to 1,024 rows"));
        }

        if self.pass == 0 || !self.pass.is_multiple_of(self.chunk) {
            return Err(DecodeError::Misuse(
                "a prompt pass is a multiple of its chunk",
            ));
        }

        if self.ring < MIN_RING {
            return Err(DecodeError::Misuse(
                "the prompt ring needs a slot for every expert of a layer",
            ));
        }

        Ok(())
    }

    /// The rows whose routed experts run together: the pass, but at most [`EXPERT_ROWS`] rounded
    /// down to whole chunks, and at least one chunk.
    #[must_use]
    pub fn expert_rows(&self) -> usize {
        let most = (EXPERT_ROWS / self.chunk * self.chunk).max(self.chunk);
        self.pass.min(most)
    }
}

/// Some tokens of a prompt to run.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pass<'a> {
    /// The tokens, 1 to [`PromptSize::pass`].
    pub tokens: &'a [u32],
    /// Committed tokens before them.
    pub position: usize,
    /// The window number, never 0.
    pub window: u32,
    /// The committed tokens before them, for the n-gram hash.
    pub context: NgramContext,
    /// The rotary positions of the tokens, after those of the [`PLACES_BEFORE`] before them.
    pub places: &'a [[u32; 3]],
    /// The rows that images have in place of embeddings.
    pub images: &'a [ImageRun<'a>],
}

/// Rows of a pass that run together.
#[derive(Clone, Copy, Debug)]
struct Chunk {
    /// Its number.
    index: usize,
    /// The first row.
    first: usize,
    /// How many.
    rows: usize,
    /// Committed tokens after it.
    end: usize,
    /// Rows of the whole pass.
    all: usize,
}

/// Rows of a pass whose routed experts run together: whole chunks.
#[derive(Clone, Copy, Debug)]
struct Group {
    /// The first row.
    first: usize,
    /// How many.
    rows: usize,
}

/// The groups of `size` rows that cover `tokens` rows, the last one perhaps shorter.
fn groups((tokens, size): (usize, usize)) -> impl Iterator<Item = Group> {
    (0..tokens).step_by(size).map(move |first| Group {
        first,
        rows: size.min(tokens - first),
    })
}

impl Group {
    /// Whether a chunk is in it.
    fn holds(self, chunk: Chunk) -> bool {
        (self.first..self.first + self.rows).contains(&chunk.first)
    }
}

/// The buffers of the routed experts in wide tiles: what the expert block of a chunk has, for a whole group.
struct WidePass {
    /// The kernels.
    kernels: WideKernels,
    /// Their scratch.
    scratch: WideScratch,
    /// The blocks' input, BF16 `[rows, 2048]`.
    mixed: DeviceBuffer,
    /// Their injection weights, BF16 `[rows, 4]`.
    injection: DeviceBuffer,
    /// Their output, BF16 `[rows, 2048]`.
    output: DeviceBuffer,
}

impl WidePass {
    /// Allocates the buffers for groups of up to `rows` rows, with `fp4` for the FP4 kernels.
    fn new((context, rows, fp4): (&Context, usize, bool)) -> Result<Self> {
        Ok(Self {
            kernels: WideKernels::load(context)?,
            scratch: WideScratch::new(context, (rows, fp4))?,
            mixed: context.alloc(rows * HIDDEN * 2)?,
            injection: context.alloc(rows * 8)?,
            output: context.alloc(rows * HIDDEN * 2)?,
        })
    }

    /// Where the input and the injection weights of a row of a group go.
    fn read_target(&self, row: usize) -> (DevicePtr, DevicePtr) {
        (
            self.mixed.ptr().offset(row * HIDDEN * 2),
            self.injection.ptr().offset(row * 8),
        )
    }

    /// The residual of a row of a group and those after it.
    fn residual(&self, row: usize) -> Residual {
        Residual {
            output: self.output.ptr().offset(row * HIDDEN * 2),
            injection: self.injection.ptr().offset(row * 8),
        }
    }
}

/// What a pass needs from the rest of the engine.
pub(super) struct PassParts<'a> {
    /// The card's weights, state and kernels.
    pub card: &'a CardWindow,
    /// The card's experts.
    pub experts: &'a CardTier,
    /// The second card, if there is one. A pass gives it the rows of its experts if it takes part.
    pub peer: Option<&'a mut PeerCard>,
    /// Every expert, in RAM or on the SSD.
    pub store: &'a HostStore,
    /// The n-gram rows.
    pub ngram: &'a mut NgramStore,
}

/// What a stretch of a pass between two timing marks ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    /// A GDN layer's attention.
    Gdn,
    /// A QSA layer's attention.
    Qsa,
    /// An expert block.
    Experts,
    /// Anything else.
    Other,
}

/// Milliseconds of the card in each kind of work of prompt passes, summed over the passes since timing was turned on
/// with [`super::Engine::time_prompts`]. Each part runs between two events on the window stream, so the parts add up
/// to the card's time of the passes, less the head.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PassTimes {
    /// GDN layers: their projections, convolution, rule, output and commit.
    pub gdn: f64,
    /// QSA layers: their projections, indexer, rotations and attention.
    pub qsa: f64,
    /// Expert blocks: router, routed and shared experts and combine, and any wait for the ring's copies.
    pub experts: f64,
    /// Everything else: the embedding, the n-gram block, and the reads and injections of the hyper-connections.
    pub other: f64,
    /// Passes counted.
    pub passes: usize,
}

/// The timing marks of a pass.
struct Marks {
    /// Makes events.
    context: Context,
    /// Events and what ran since the one before, reused from pass to pass.
    events: Vec<(Event, Family)>,
    /// Events recorded in this pass.
    used: usize,
    /// The sums so far.
    times: PassTimes,
}

/// Events of a pass, one per layer.
struct LayerEvents {
    /// The layer's experts are in the ring.
    copied: Event,
    /// The layer has run.
    done: Event,
}

/// The buffers and the order of a pass. It runs for the current sequence of the card and touches no other.
pub(super) struct PromptPath {
    /// The sizes.
    size: PromptSize,
    /// Where the ring's slots are.
    ring: Ring,
    /// Copies experts into the ring.
    copies: Stream,
    /// For the two streams.
    events: Vec<LayerEvents>,
    /// `u32`: the window number, then the position before each chunk.
    words: DeviceBuffer,
    /// The token ids.
    ids: DeviceBuffer,
    /// The rotary positions, `u32 [3 + pass][3]`.
    places: DeviceBuffer,
    /// The streams of the whole pass, BF16 `[pass, 4, 2048]`.
    streams: DeviceBuffer,
    /// A block's input, BF16 `[chunk, 2048]`.
    mixed: DeviceBuffer,
    /// Its injection weights, BF16 `[chunk, 4]`.
    injection: DeviceBuffer,
    /// Its output, BF16 `[chunk, 2048]`.
    output: DeviceBuffer,
    /// Scratch of the hyper-connections.
    hyper: DeviceBuffer,
    /// The projections of a GDN layer's chunk, which commits itself, so one is enough.
    gdn_window: GdnWindow,
    /// Scratch of the GDN layers.
    gdn_scratch: GdnScratch,
    /// Scratch of the QSA layers.
    qsa_workspace: qsa::Workspace,
    /// The n-gram block's window.
    ple_window: PleWindow,
    /// Where the host delivers each chunk's n-gram rows.
    rows: Vec<RowMailbox>,
    /// The routed experts in wide tiles, once per group of rows. When they run chunk by chunk, its scratch, which has
    /// room for at least a chunk, serves them too.
    wide: WidePass,
    /// Whether the routed experts run per chunk in 8-row jobs instead, as before the wide kernels. For checks and
    /// measurements.
    jobs: bool,
    /// The residency table of the pass.
    table: DeviceBuffer,
    /// Where misses would go, with room for a group's rows. All layers share it, as there are none.
    misses: MappedHost,
    /// Its layout.
    layout: MailboxLayout,
    /// Where the last chunk's routes are reported.
    routes: MappedHost,
    /// How they are read.
    report: RouteReport,
    /// Timing marks, when the passes are timed.
    marks: Mutex<Option<Marks>>,
    /// The card, for the stager.
    context: Context,
    /// Pinned memory for copies of experts that are not pinned, made at the first pass that needs it.
    stager: Mutex<Option<Stager>>,
}

/// A count far below the limit of `u32`.
fn small(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

impl PromptPath {
    /// Allocates the buffers. The ring's slots are those of the tier after the first `slots`.
    pub fn new(
        (context, card, size, slots): (&Context, &CardWindow, PromptSize, usize),
    ) -> Result<Self> {
        size.check()?;
        let chunk = size.chunk;
        let chunks = size.pass / chunk;
        let gdn_window = GdnWindow::new((context, chunk))?;
        // The wide kernels refuse a mailbox with room for fewer rows than a group.
        let layout = MailboxLayout::new(size.expert_rows());
        let report = RouteReport::new(chunk);
        let zeroed = |bytes: usize| -> Result<MappedHost> {
            let memory = context.alloc_mapped_host(bytes)?;
            memory.view().write((0, vec![0u8; bytes].as_slice()))?;
            Ok(memory)
        };
        let events = (0..card.layers())
            .map(|_| {
                Ok(LayerEvents {
                    copied: context.event()?,
                    done: context.event()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            size,
            ring: Ring {
                first: small(slots),
                slots: small(size.ring),
            },
            copies: context.stream()?,
            events,
            words: context.alloc((1 + chunks) * 4)?,
            ids: context.alloc(size.pass * 4)?,
            places: context.alloc((PLACES_BEFORE + size.pass) * size_of::<[u32; 3]>())?,
            streams: context.alloc(size.pass * STREAM_WIDTH * 2)?,
            mixed: context.alloc(chunk * HIDDEN * 2)?,
            injection: context.alloc(chunk * 8)?,
            output: context.alloc(chunk * HIDDEN * 2)?,
            hyper: context.alloc(hyper_scratch(small(chunk)))?,
            gdn_window,
            gdn_scratch: GdnScratch::new((context, chunk))?,
            qsa_workspace: qsa::Workspace::alloc((
                context,
                qsa::Limits {
                    rows: chunk,
                    context: card.capacity,
                },
            ))?,
            ple_window: PleWindow::new((context, chunk))?,
            rows: (0..chunks)
                .map(|_| RowMailbox::new((context, chunk)))
                .collect::<gravel_kernels::Result<Vec<_>>>()?,
            wide: WidePass::new((context, size.expert_rows(), size.fp4))?,
            jobs: false,
            table: context.alloc(EXPERTS_TOTAL * 4)?,
            misses: zeroed(layout.stride())?,
            layout,
            routes: zeroed(report.bytes())?,
            report,
            marks: Mutex::new(None),
            context: context.clone(),
            stager: Mutex::new(None),
        })
    }

    /// The sizes.
    pub fn size(&self) -> PromptSize {
        self.size
    }

    /// Starts timing the passes from zero, or stops it.
    pub fn time(&self, context: Option<&Context>) {
        let mut marks = self.marks.lock().unwrap_or_else(PoisonError::into_inner);
        *marks = context.map(|context| Marks {
            context: context.clone(),
            events: Vec::new(),
            used: 0,
            times: PassTimes::default(),
        });
    }

    /// Makes the passes run the routed experts per chunk in 8-row jobs, as before the wide kernels, or in wide tiles
    /// again. For checks and measurements.
    pub fn experts_in_jobs(&mut self, on: bool) {
        self.jobs = on;
    }

    /// The times so far, if the passes are timed.
    pub fn times(&self) -> Option<PassTimes> {
        let marks = self.marks.lock().unwrap_or_else(PoisonError::into_inner);
        marks.as_ref().map(|marks| marks.times)
    }

    /// Records a timing mark after what ran since the last one, if the passes are timed.
    fn mark(&self, (stream, family): (&Stream, Family)) -> Result<()> {
        let mut guard = self.marks.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(marks) = guard.as_mut() else {
            return Ok(());
        };
        if marks.used == marks.events.len() {
            let event = marks.context.event()?;
            marks.events.push((event, family));
        }

        let (event, kind) = &mut marks.events[marks.used];
        *kind = family;
        event.record(stream)?;
        marks.used += 1;
        Ok(())
    }

    /// Adds the times of the pass that ran last to the sums. The window stream must be idle.
    pub fn count_times(&self) -> Result<()> {
        let mut guard = self.marks.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(marks) = guard.as_mut() else {
            return Ok(());
        };
        for pair in marks.events[..marks.used].windows(2) {
            let milliseconds = f64::from(pair[1].0.elapsed_ms_since(&pair[0].0)?);
            let sum = match pair[1].1 {
                Family::Gdn => &mut marks.times.gdn,
                Family::Qsa => &mut marks.times.qsa,
                Family::Experts => &mut marks.times.experts,
                Family::Other => &mut marks.times.other,
            };
            *sum += milliseconds;
        }

        marks.used = 0;
        marks.times.passes += 1;
        Ok(())
    }

    /// The chunks of a pass.
    fn chunks<'a>(&self, pass: &'a Pass<'_>) -> impl Iterator<Item = Chunk> + use<'a> {
        let chunk = self.size.chunk;
        let (tokens, position) = (pass.tokens.len(), pass.position);
        (0..tokens)
            .step_by(chunk)
            .enumerate()
            .map(move |(index, first)| {
                let rows = chunk.min(tokens - first);
                Chunk {
                    index,
                    first,
                    rows,
                    end: position + first + rows,
                    all: tokens,
                }
            })
    }

    /// The streams of a row and those after it.
    pub fn streams_at(&self, row: usize) -> DevicePtr {
        self.streams.ptr().offset(row * STREAM_WIDTH * 2)
    }

    /// Where a read of a chunk puts the block input and the injection weights.
    fn chunk_target(&self) -> (DevicePtr, DevicePtr) {
        (self.mixed.ptr(), self.injection.ptr())
    }

    /// The groups of rows of a pass whose routed experts run together.
    fn groups(&self, pass: &Pass<'_>) -> impl Iterator<Item = Group> + use<> {
        groups((pass.tokens.len(), self.size.expert_rows()))
    }

    /// Queues one layer of a pass on the 16-bit path: for each group of rows, the attention of its chunks, then its
    /// routed experts at once, then their residuals. A layer's experts do not feed the attention of its later rows,
    /// so this computes what chunk after chunk would; see `docs/spec/prompt-path.md`.
    fn run_layer_wide(
        &self,
        (parts, pass, wide, layer): (&PassParts<'_>, &Pass<'_>, &WidePass, usize),
    ) -> Result<()> {
        let card = parts.card;
        let weights = &card.weights.layers[layer];
        for (index, group) in self.groups(pass).enumerate() {
            for chunk in self.chunks(pass).filter(|chunk| group.holds(*chunk)) {
                self.attend((card, layer, chunk))?;
                let target = wide.read_target(chunk.first - group.first);
                let pending = Some(self.residual());
                self.read((card, &weights.expert_mix, chunk, pending, target))?;
                self.mark((&card.stream, Family::Other))?;
            }

            if index == 0 {
                card.stream.wait_event(&self.events[layer].copied)?;
            }

            self.run_group((parts, pass, wide, (layer, group)))?;
            for chunk in self.chunks(pass).filter(|chunk| group.holds(*chunk)) {
                let residual = wide.residual(chunk.first - group.first);
                let request = (
                    &card.stream,
                    self.streams_at(chunk.first),
                    &residual,
                    small(chunk.rows),
                );
                card.kernels.hyper.inject(request)?;
            }

            self.mark((&card.stream, Family::Other))?;
        }

        Ok(())
    }

    /// Queues the expert block of a group of rows, with its routed experts in wide tiles. The group with the last
    /// chunk reports that chunk's routes.
    fn run_group(
        &self,
        (parts, pass, wide, (index, group)): (&PassParts<'_>, &Pass<'_>, &WidePass, (usize, Group)),
    ) -> Result<()> {
        let card = parts.card;
        let context = card.context();
        let mailboxes = context.device_pointer(self.misses.view())?;
        let tier = MoeTier {
            slots: parts.experts.slots(),
            residency: &self.table,
            window: &self.words,
            mailboxes,
            layout: self.layout,
            timeout_ns: u64::try_from(MISS_LIMIT.as_nanos()).unwrap_or(u64::MAX),
        };
        let tokens = pass.tokens.len();
        let last = (tokens - 1) / self.size.chunk * self.size.chunk;
        let (report, report_first, report_rows) = if group.first + group.rows == tokens {
            let at = context
                .device_pointer(self.routes.view())?
                .offset(index * self.report.stride());
            (at, small(last - group.first), small(tokens - last))
        } else {
            (DevicePtr::NULL, 0, 0)
        };
        let window = WideWindow {
            x: wide.mixed.ptr(),
            y: wide.output.ptr(),
            report,
            report_first,
            report_rows,
            rows: small(group.rows),
        };
        let layer = &card.weights.layers[index].experts;
        let mut params = WideKernels::params((layer, &wide.scratch, &tier, &window))?;
        params.block.mailbox = self.layout.addresses((mailboxes, 0));
        // The shared expert runs on the wide dense tiles chunk by chunk, as in `run_experts`, so its bits do not depend
        // on the group; the combine reads its output whoever wrote it.
        for stage in WideStage::ALL {
            if stage != WideStage::Shared {
                wide.kernels
                    .stage((&card.stream, &card.kernels.moe, &params, stage))?;
                continue;
            }

            for chunk in self.chunks(pass).filter(|chunk| group.holds(*chunk)) {
                let row = (chunk.first - group.first) as u64;
                let block = MoeParams {
                    x: params.block.x + row * HIDDEN as u64 * 2,
                    shared_hidden: params.block.shared_hidden + row * EXPERT_HIDDEN as u64 * 2,
                    shared_output: params.block.shared_output + row * HIDDEN as u64 * 4,
                    rows: small(chunk.rows),
                    ..params.block
                };
                card.kernels.wide.shared_expert((&card.stream, &block))?;
            }
        }

        self.mark((&card.stream, Family::Experts))
    }

    /// The residual of the block that ran last.
    fn residual(&self) -> Residual {
        Residual {
            output: self.output.ptr(),
            injection: self.injection.ptr(),
        }
    }

    /// Queues a whole pass. Its state is committed as it goes, so there is no window to commit. Everything
    /// queued is finished only once the window stream is idle. Returns the numbers of the exchanges with the peer, if the
    /// pass gives it work: they are the windows of its expert blocks, and the peer's pass has to be ended.
    ///
    /// If this fails, some layers are ahead of others and the sequence is lost. The caller then has to wait for
    /// both streams before anything else.
    pub fn launch(
        &self,
        (parts, pass): (&mut PassParts<'_>, &Pass<'_>),
    ) -> Result<Option<PassNumbers>> {
        let layers = parts.card.layers();
        let entries = layers * EXPERTS_TOTAL / LAYERS;
        let chunks = pass.tokens.len().div_ceil(self.size.chunk);
        let shared = Self::share((parts, (pass.tokens.len(), layers * chunks)))?;
        let peer_table = shared
            .and(parts.peer.as_deref())
            .and_then(|peer| peer.pass_table(pass.tokens.len()))
            .map(|table| &table[..entries]);
        let plan = RingPlan::beside((&parts.experts.published()[..entries], peer_table, self.ring));
        let stream = &parts.card.stream;
        let words: Vec<u32> = std::iter::once(pass.window)
            .chain(
                self.chunks(pass)
                    .map(|chunk| small(pass.position + chunk.first)),
            )
            .collect();
        stream.write((&self.words, 0, words.as_slice()))?;
        stream.write((&self.ids, 0, pass.tokens))?;
        stream.write((&self.places, 0, pass.places))?;
        stream.write((&self.table, 0, plan.table.as_slice()))?;
        self.start_rows((parts, pass))?;
        self.mark((stream, Family::Other))?;
        for chunk in self.chunks(pass) {
            let lookup = Lookup {
                table: parts.card.embedding,
                ids: self.ids.ptr().offset(chunk.first * 4),
                streams: self.streams_at(chunk.first),
                tokens: small(chunk.rows),
            };
            parts.card.kernels.head.embed((stream, &lookup))?;
        }

        place_images((stream, &self.streams, pass.images))?;
        self.read_ahead((parts, &plan, layers))?;
        let launched = self.launch_layers(((parts, pass, &plan), shared));
        self.end_reads();
        launched?;
        Ok(shared.map(|(_, numbers)| numbers))
    }

    /// Queues the layers of a pass, after its embedding.
    fn launch_layers(
        &self,
        ((parts, pass, plan), shared): ((&mut PassParts<'_>, &Pass<'_>, &RingPlan), Shared),
    ) -> Result<()> {
        let layers = parts.card.layers();
        let chunks = pass.tokens.len().div_ceil(self.size.chunk);
        let stream = &parts.card.stream;
        for layer in 0..layers {
            self.copy_experts((parts, plan, layer))?;
            if layer == PLE_LAYER {
                self.deliver_rows((parts, pass))?;
            }

            // A pass that the peer takes part in exchanges each chunk's experts with it, so they run chunk by chunk.
            match (!self.jobs && shared.is_none()).then_some(&self.wide) {
                Some(wide) => self.run_layer_wide((parts, pass, wide, layer))?,
                None => {
                    for chunk in self.chunks(pass) {
                        self.attend((parts.card, layer, chunk))?;
                        if chunk.index == 0 {
                            stream.wait_event(&self.events[layer].copied)?;
                        }

                        let exchange = shared.map(|(link, _)| (link, layer * chunks + chunk.index));
                        if let (Some((_, index)), Some(peer)) =
                            (exchange, parts.peer.as_deref_mut())
                        {
                            peer.queue_exchange((stream, index, chunk.rows, layer))?;
                        }

                        let is_last = chunk.first + chunk.rows == pass.tokens.len();
                        self.run_experts((parts, (layer, chunk, is_last, exchange)))?;
                    }
                }
            }

            self.events[layer].done.record(stream)?;
        }

        Ok(())
    }

    /// Starts reading the experts of the whole pass that are not in RAM on the readers of the cache, in the order of the
    /// copies, so that layer N+1's are read while layer N runs. Nothing happens when all experts are pinned.
    fn read_ahead(&self, (parts, plan, layers): (&PassParts<'_>, &RingPlan, usize)) -> Result<()> {
        if parts.store.is_pinned() {
            return Ok(());
        }

        let mut stager = self.stager.lock().unwrap_or_else(PoisonError::into_inner);
        if stager.is_none() {
            *stager = parts.store.stager(&self.context)?;
        }

        if let Some(stager) = stager.as_mut() {
            let ids: Vec<ExpertId> = plan
                .layers
                .iter()
                .take(layers)
                .flatten()
                .map(|copy| copy.expert)
                .collect();
            parts.store.read_ahead((stager, &ids));
        }

        Ok(())
    }

    /// Ends the reads ahead of the pass.
    fn end_reads(&self) {
        if let Some(stager) = self
            .stager
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_mut()
        {
            stager.end_reads();
        }
    }

    /// Starts the peer's part of a pass of `tokens` tokens and `exchanges` exchanges, if it takes part, and returns what
    /// the main card's kernels need.
    fn share(
        (parts, (tokens, exchanges)): (&mut PassParts<'_>, (usize, usize)),
    ) -> Result<Option<(PassLink, PassNumbers)>> {
        let Some(peer) = parts.peer.as_deref_mut() else {
            return Ok(None);
        };
        if peer.pass_table(tokens).is_none() {
            return Ok(None);
        }

        Ok(peer.begin_pass((&parts.card.stream, exchanges))?)
    }

    /// The memory of the ring: the buffer, the first byte and the bytes. It is free between passes.
    pub fn ring_region<'a>(&self, experts: &'a CardTier) -> (&'a DeviceBuffer, usize, usize) {
        (
            experts.slots(),
            self.ring.first as usize * SLOT_STRIDE,
            self.ring.slots as usize * SLOT_STRIDE,
        )
    }

    /// Queues the copies of a layer's missing experts, each after the last use of its slot.
    fn copy_experts(&self, (parts, plan, layer): (&PassParts<'_>, &RingPlan, usize)) -> Result<()> {
        let mut waited = None;
        let mut stager = self.stager.lock().unwrap_or_else(PoisonError::into_inner);
        if stager.is_none() && !parts.store.is_pinned() {
            *stager = parts.store.stager(&self.context)?;
        }

        for copy in &plan.layers[layer] {
            if copy.after > waited {
                waited = copy.after;
                if let Some(user) = waited {
                    self.copies.wait_event(&self.events[user].done)?;
                }
            }

            // Experts that are not pinned go through the stager. Those not in RAM were read ahead by the cache's readers,
            // past the cache: a pass reads every expert that the card lacks, which would only push the hot ones out.
            let offset = copy.slot as usize * SLOT_STRIDE;
            let target = (&self.copies, parts.experts.slots(), offset);
            parts
                .store
                .copy_to(((copy.expert, stager.as_mut()), target))?;
        }

        Ok(self.events[layer].copied.record(&self.copies)?)
    }

    /// The n-gram window of each chunk.
    fn gram_windows<'a>(
        &self,
        pass: &'a Pass<'_>,
    ) -> impl Iterator<Item = (usize, NgramWindow<'a>)> + use<'a> {
        let mut context = pass.context;
        let size = self.size.chunk;
        pass.tokens
            .chunks(size)
            .enumerate()
            .map(move |(index, tokens)| {
                let window = NgramWindow { context, tokens };
                context = tokens
                    .iter()
                    .fold(context, |so_far, token| so_far.then(*token));
                (index, window)
            })
    }

    /// Starts reading the first n-gram rows, as many as the queue takes.
    fn start_rows(&self, (parts, pass): (&mut PassParts<'_>, &Pass<'_>)) -> Result<()> {
        if let Some((_, window)) = self.gram_windows(pass).next() {
            parts.ngram.request(window)?;
        }

        Ok(())
    }

    /// Waits for the n-gram rows of every chunk, so that no kernel has to.
    fn deliver_rows(&self, (parts, pass): (&mut PassParts<'_>, &Pass<'_>)) -> Result<()> {
        for (index, window) in self.gram_windows(pass) {
            self.rows[index].begin();
            parts.ngram.collect((window, &self.rows[index]))?;
        }

        Ok(())
    }

    /// Queues a read of a chunk's streams into a block's input and injection weights.
    fn read(
        &self,
        (card, hyper, chunk, pending, (mixed, injection)): (
            &CardWindow,
            &Hyper,
            Chunk,
            Option<Residual>,
            (DevicePtr, DevicePtr),
        ),
    ) -> Result<()> {
        let read = Read {
            weights: hyper.weights,
            streams: self.streams_at(chunk.first),
            pending,
            mixed,
            injection,
            scratch: self.hyper.ptr(),
            tokens: small(chunk.rows),
        };
        // `HyperKernels::read_wide` gives the same bits, but was 1 to 4% slower over whole prompts on the 5070
        // (`docs/spec/prompt-path.md`, "Wide-tile dense products").
        Ok(card.kernels.hyper.read((&card.stream, &read))?)
    }

    /// Queues a chunk's n-gram block, if this layer has it, and its attention, and commits their state.
    fn attend(&self, (card, index, chunk): (&CardWindow, usize, Chunk)) -> Result<()> {
        let (stream, kernels) = (&card.stream, &card.kernels);
        let layer = &card.weights.layers[index];
        if index == PLE_LAYER {
            let forward = PleForward {
                weights: &card.weights.ple,
                state: &card.ple_state,
                window: &self.ple_window,
                mailbox: &self.rows[chunk.index],
                limit: card.limit,
                streams: self.streams_at(chunk.first),
                output: self.streams_at(chunk.first),
                tokens: chunk.rows,
            };
            kernels.ple.forward((stream, &forward))?;
            let commit = PleCommit {
                state: &card.ple_state,
                window: &self.ple_window,
                rows: chunk.rows,
            };
            kernels.ple.commit((stream, &commit))?;
        }

        self.read((card, &layer.attention_mix, chunk, None, self.chunk_target()))?;
        self.mark((stream, Family::Other))?;
        if let Some(taps) = &card.taps {
            let part = PassRows {
                first: chunk.first,
                rows: chunk.rows,
                all: chunk.all,
            };
            taps.pass((stream, index, (self.mixed.ptr(), part)))?;
        }

        match (&layer.attention, &card.attention[index]) {
            (Attention::Gdn(weights), AttentionMemory::Gdn(memory)) => {
                let forward = GdnForward {
                    layer: weights,
                    state: &memory.state,
                    window: &self.gdn_window,
                    scratch: &self.gdn_scratch,
                    input: self.mixed.ptr(),
                    output: self.output.ptr(),
                    tokens: small(chunk.rows),
                };
                kernels
                    .gdn
                    .forward_prompt_wide((stream, &forward, &kernels.wide))?;
                self.mark((stream, Family::Gdn))?;
            }
            (Attention::Qsa(weights), AttentionMemory::Qsa(state)) => {
                let window = qsa::Window {
                    layer: weights,
                    state,
                    workspace: &self.qsa_workspace,
                    position: self.words.ptr().offset((1 + chunk.index) * 4),
                    rows: chunk.rows,
                    bound: chunk.end,
                    input: self.mixed.ptr(),
                    output: self.output.ptr(),
                };
                let places = self
                    .places
                    .ptr()
                    .offset(chunk.first * size_of::<[u32; 3]>());
                kernels.qsa.rotations_at((stream, &window, places))?;
                kernels.qsa.forward_wide((stream, &window, &kernels.wide))?;
                self.mark((stream, Family::Qsa))?;
            }
            _ => return Err(DecodeError::Misuse("a layer has the other kind's state")),
        }

        Ok(())
    }

    /// Queues a chunk's experts and adds their residual to the streams, as the next chunk needs the buffers. With an
    /// exchange, the peer runs its share of them.
    fn run_experts(
        &self,
        (parts, (index, chunk, is_last, exchange)): (
            &PassParts<'_>,
            (usize, Chunk, bool, Exchange),
        ),
    ) -> Result<()> {
        let card = parts.card;
        let layer = &card.weights.layers[index];
        let pending = Some(self.residual());
        self.read((card, &layer.expert_mix, chunk, pending, self.chunk_target()))?;
        self.mark((&card.stream, Family::Other))?;
        let context = card.context();
        let mailboxes = context.device_pointer(self.misses.view())?;
        let tier = MoeTier {
            slots: parts.experts.slots(),
            residency: &self.table,
            window: &self.words,
            mailboxes,
            layout: self.layout,
            timeout_ns: u64::try_from(MISS_LIMIT.as_nanos()).unwrap_or(u64::MAX),
        };
        let report = if is_last {
            context
                .device_pointer(self.routes.view())?
                .offset(index * self.report.stride())
        } else {
            DevicePtr::NULL
        };
        let window = MoeWindow {
            x: self.mixed.ptr(),
            y: self.output.ptr(),
            report,
            partial: DevicePtr::NULL,
            rows: small(chunk.rows),
        };
        let scratch = &self.wide.scratch;
        let mut params = MoeKernels::params((&layer.experts, scratch.block(), &tier, &window))?;
        params.mailbox = self.layout.addresses((mailboxes, 0));
        // The shared expert runs on the wide tiles, so the expert kernels skip it as they do on a peer. Only the
        // number of shared jobs reads these weights; the combine reads the shared output, whoever wrote it.
        card.kernels.wide.shared_expert((&card.stream, &params))?;
        params.shared_gate_weights = 0;
        params.shared_up_weights = 0;
        params.shared_down_weights = 0;
        if let Some((link, exchange)) = exchange {
            link.attach((&mut params, exchange))?;
        }

        match scratch.fp4() {
            Some(fp4) => {
                fp4.attach(&mut params)?;
                card.kernels.moe.forward_fp4((&card.stream, &params))?;
            }
            None => card.kernels.moe.forward((&card.stream, &params))?,
        }

        self.mark((&card.stream, Family::Experts))?;

        let residual = self.residual();
        let request = (
            &card.stream,
            self.streams_at(chunk.first),
            &residual,
            small(chunk.rows),
        );
        card.kernels.hyper.inject(request)?;
        self.mark((&card.stream, Family::Other))
    }

    /// Queues the final mixer for the last row of a pass, into the first row that the head reads.
    pub fn mix_last(&self, (card, rows): (&CardWindow, usize)) -> Result<()> {
        let read = Read {
            weights: card.weights.mixer.weights,
            streams: self.streams_at(rows - 1),
            pending: None,
            mixed: card.mixed(),
            injection: self.injection.ptr(),
            scratch: self.hyper.ptr(),
            tokens: 1,
        };
        Ok(card.kernels.hyper.read((&card.stream, &read))?)
    }

    /// Waits for everything queued, after a failure.
    pub fn drain(&self, card: &CardWindow) -> Result<()> {
        self.copies.sync()?;
        Ok(card.stream.sync()?)
    }

    /// Whether an expert was missing after all, which makes the pass's results wrong. The expert blocks of a pass that
    /// the peer takes part in have the numbers of its exchanges as their windows.
    pub fn fault(&self, (window, numbers): (u32, Option<PassNumbers>)) -> Option<Fault> {
        let mailbox = Mailbox::new((self.misses.view(), self.layout, 0));
        let mut windows =
            std::iter::once(window).chain(numbers.into_iter().flat_map(PassNumbers::each));
        windows.find_map(|window| mailbox.fault(window))
    }

    /// Whether a kernel gave up on n-gram rows.
    pub fn is_missing_rows(&self, tokens: usize) -> bool {
        let chunks = tokens.div_ceil(self.size.chunk);
        self.rows[..chunks].iter().any(RowMailbox::faulted)
    }

    /// The routes of the last chunk, with its rows. The streams must be idle.
    pub fn routes(&mut self, tokens: usize) -> Result<(&[u16], usize)> {
        let rows = (tokens - 1) % self.size.chunk + 1;
        Ok((self.report.read((self.routes.view(), rows))?, rows))
    }

    /// The streams that the last pass left, BF16 bits `[rows, 8192]`. The streams must be idle.
    pub fn read_streams(&self, rows: usize) -> Result<Vec<u16>> {
        let mut streams = vec![0; rows * STREAM_WIDTH];
        self.streams.read((0, streams.as_mut_slice()))?;
        Ok(streams)
    }
}

/// Refuses `--prompt-fp4` if an expert of the loaded layers has different `input_scale`s for gate and up: the FP4
/// kernels round a run's input once, for both.
///
/// # Errors
///
/// [`DecodeError::Fp4Scales`] with the first such expert.
pub(super) fn check_fp4_scales((store, layers): (&HostStore, usize)) -> Result<()> {
    let differing = ExpertId::all()
        .take(layers * EXPERTS_TOTAL / LAYERS)
        .filter_map(|id| Some((id, store.scalars(id)?)))
        .find(|(_, scalars)| scalars[1].to_bits() != scalars[3].to_bits());
    match differing {
        Some((id, scalars)) => Err(DecodeError::Fp4Scales {
            layer: id.layer(),
            expert: id.expert(),
            gate: scalars[1],
            up: scalars[3],
        }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    mod check {
        use super::super::PromptSize;

        #[test]
        fn refuses_sizes_that_cannot_work() {
            let good = PromptSize {
                chunk: 512,
                pass: 4096,
                ring: 256,
                shortest: 1,
                fp4: false,
            };
            assert!(good.check().is_ok());
            for bad in [
                PromptSize { chunk: 0, ..good },
                PromptSize {
                    chunk: 2048,
                    ..good
                },
                PromptSize { pass: 4000, ..good },
                PromptSize { pass: 0, ..good },
                PromptSize { ring: 255, ..good },
            ] {
                assert!(bad.check().is_err(), "{bad:?}");
            }
        }
    }

    mod expert_rows {
        use super::super::{EXPERT_ROWS, PromptSize};

        /// A size of this chunk and pass.
        fn size((chunk, pass): (usize, usize)) -> PromptSize {
            PromptSize {
                chunk,
                pass,
                ring: 256,
                shortest: 1,
                fp4: false,
            }
        }

        #[test]
        fn takes_the_pass_up_to_the_limit_in_whole_chunks_and_at_least_one_chunk() {
            assert_eq!(size((512, 1024)).expert_rows(), 1024);
            assert_eq!(size((512, 8192)).expert_rows(), EXPERT_ROWS);
            // 2,048 is not a multiple of 768: two chunks fit.
            assert_eq!(size((768, 7680)).expert_rows(), 1536);
            assert_eq!(size((1024, 8192)).expert_rows(), 2048);
            // A chunk above the limit is one group of its own.
            assert_eq!(size((3072, 6144)).expert_rows(), 3072);
        }
    }

    mod holds {
        use super::super::{Chunk, Group};

        /// A chunk that begins at `first`.
        fn chunk(first: usize) -> Chunk {
            Chunk {
                index: 0,
                first,
                rows: 512,
                end: first + 512,
                all: 8192,
            }
        }

        #[test]
        fn holds_the_chunks_that_begin_in_it() {
            let group = Group {
                first: 2048,
                rows: 2048,
            };
            assert!(!group.holds(chunk(1536)));
            assert!(group.holds(chunk(2048)));
            assert!(group.holds(chunk(3584)));
            assert!(!group.holds(chunk(4096)));
        }
    }

    mod groups {
        use super::super::groups;

        #[test]
        fn covers_every_row_once_with_a_shorter_last_group() {
            let found: Vec<(usize, usize)> = groups((5888, 2048))
                .map(|group| (group.first, group.rows))
                .collect();
            assert_eq!(found, [(0, 2048), (2048, 2048), (4096, 1792)]);
            assert_eq!(groups((2048, 2048)).count(), 1);
            assert_eq!(groups((0, 2048)).count(), 0);
        }
    }
}
