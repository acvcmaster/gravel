//! One card running one or several sequences, with the host's part of every window.

mod batch;
mod images;

use gravel_cpu::{CpuChoice, EngineCpus, PartialExecutor, WorkerPool};
use gravel_kernels::arch::Variant;
use gravel_kernels::dense::{Uploader, WeightFormat};
use gravel_kernels::head::{INVALID_TOKEN, Sampling};
use gravel_kernels::moe::SLOT_STRIDE;
use gravel_kernels::moe::ahead::MOST as AHEAD_MOST;
use gravel_kernels::moe::mailbox::Mailbox;
use gravel_kernels::params::batch::{BATCH_ROWS, BATCH_SEGMENTS};
use gravel_model::geometry::{EXPERTS_PER_LAYER, LAYERS, STREAM_WIDTH, VOCAB};
use gravel_model::pack::Pack;
use gravel_sys::cuda::{Context, Device, init};
use gravel_sys::nvml::Nvml;
use gravel_sys::pinned::{PinPool, PinnedRegion};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::WINDOW_ROWS;
use super::drafting::{self, Drafting};
use super::error::{DecodeError, Result};
use super::mixed::MixedWords;
use super::plan::{MemoryPlan, PlanError, PlanRequest, window_rows};
use super::prefix::{History, Start};
use super::prompt::{Pass, PassParts, PassTimes, PromptPath, PromptSize};
use super::sequence::Sequence;
use super::snapshots::{Snapshots, read_state};
use super::weights::{DenseWeights, EMBEDDING_BYTES, STAGING_BYTES, Target, load_embedding};
use super::window::{CardWindow, ControlWords, Families, HeadRows, WindowSetup};
use crate::draft::DraftConfig;
use crate::experts::ExpertId;
use crate::experts::cache::PASS_RAM;
use crate::experts::card::{CardSetup, CardTier, RouteReport};
use crate::experts::counters::ExpertSnapshot;
use crate::experts::peer::{PeerCard, PeerConfig, PeerMemory, PeerRows, PeerSetup};
use crate::experts::peer_pass::PassShape;
use crate::experts::placement::{Placement, Room};
use crate::experts::policy::Policy;
use crate::experts::predict::ExpertPrediction;
use crate::experts::service::{MissService, decode_pool};
use crate::experts::store::{
    CachedRequest, ExpertShare, HostStore, LoadRequest, StoreError, available_bytes, stager_bytes,
};
use crate::experts::tiers::Tiers;
use crate::experts::trace::{Ended, PassKind, WindowRecord};
pub use batch::{BatchOutput, Segment};
use images::{Placed, SequenceImages, image_runs};

use crate::ngram::{NgramConfig, NgramContext, NgramCounters, NgramStore, NgramWindow};
use crate::vision::{CardVision, PromptImages};

/// How much longer than the SSD's own limit a kernel waits for the host, so that a slow drive is reported
/// as such and not as a kernel's timeout.
const HOST_MARGIN: Duration = Duration::from_secs(5);
/// Pinned memory is accounted in steps of this.
const PIN_STEP: usize = 2 << 20;
/// Stagers that the engine may make when not all experts are pinned: the swaps and the prompt passes of the main card, and
/// the swaps of a second card.
const STAGERS: usize = 3;

/// What stays in RAM: every routed expert, and the embedding table. Any number of cards can share it.
pub struct HostWeights {
    /// The experts.
    store: Arc<HostStore>,
    /// The embedding, BF16 `[248320, 2048]`, mapped for every card.
    embedding: PinnedRegion,
    /// What may be pinned: the two above, and the snapshots of the engines.
    pool: PinPool,
}

/// How to fill [`HostWeights`].
#[derive(Clone, Copy, Debug)]
pub struct HostRequest<'a> {
    /// The pack.
    pub pack: &'a Pack,
    /// Any live context.
    pub context: &'a Context,
    /// Bytes of RAM that must stay available.
    pub keep_free: u64,
    /// Threads reading the pack.
    pub threads: usize,
    /// Layers whose experts to load, from the first. All 40, except in tests.
    pub layers: usize,
    /// Snapshots to leave room for, of every sequence of all engines together. See [`EngineConfig::snapshots`].
    pub snapshots: usize,
}

/// Refuses weights and snapshots that would leave too little RAM.
fn check_ram((weights, snapshots, keep_free, available): (usize, usize, u64, u64)) -> Result<()> {
    let needed = (weights as u64)
        .saturating_add(snapshots as u64)
        .saturating_add(keep_free);
    if needed > available {
        return Err(DecodeError::NotEnoughRam {
            weights,
            snapshots,
            keep_free,
            available,
        });
    }

    Ok(())
}

impl HostWeights {
    /// Bytes it pins, for a number of layers.
    #[must_use]
    pub const fn bytes(layers: usize) -> usize {
        HostStore::bytes(layers).next_multiple_of(PIN_STEP)
            + EMBEDDING_BYTES.next_multiple_of(PIN_STEP)
    }

    /// Bytes that `snapshots` snapshots of a number of layers pin, beside [`Self::bytes`].
    #[must_use]
    pub fn snapshot_bytes((snapshots, layers): (usize, usize)) -> usize {
        Snapshots::bytes((snapshots, layers))
    }

    /// Bytes it takes of the RAM with a share of the experts, for a number of layers, pinned or not. With all of them, the
    /// same as [`Self::bytes`]; with a cache, the cache, the embedding, the stagers and the buffers of a prompt pass's reads.
    #[must_use]
    pub const fn bytes_with((share, layers): (ExpertShare, usize)) -> usize {
        match share {
            ExpertShare::All => Self::bytes(layers),
            ExpertShare::Cached(_) => {
                share.bytes(layers)
                    + EMBEDDING_BYTES.next_multiple_of(PIN_STEP)
                    + STAGERS * stager_bytes()
                    + PASS_RAM
            }
        }
    }

    /// Pins and fills the memory: 18.1 GB for the whole model.
    ///
    /// # Errors
    ///
    /// Fails if the RAM does not suffice, with the numbers and before anything is pinned, or the pack cannot be
    /// read.
    pub fn load(request: &HostRequest<'_>) -> Result<Self> {
        Self::load_with((request, ExpertShare::All))
    }

    /// As [`Self::load`], with only a share of the experts in RAM. With [`ExpertShare::Cached`] the hottest experts are
    /// kept in a cache, which is filled in the interleaved order at first, and the others are read from the pack, which
    /// therefore has to be on an SSD.
    ///
    /// # Errors
    ///
    /// As [`Self::load`], and fails if the pack is on a rotational disk while not all experts are in RAM.
    pub fn load_with((request, share): (&HostRequest<'_>, ExpertShare)) -> Result<Self> {
        let ExpertShare::Cached(places) = share else {
            return Self::load_pinned(request);
        };
        let pinned = EMBEDDING_BYTES.next_multiple_of(PIN_STEP) + STAGERS * stager_bytes();
        let snapshots = request.snapshots * Self::snapshot_bytes((1, request.layers));
        let available = available_bytes().ok_or(StoreError::UnknownRam)?;
        let weights = Self::bytes_with((share, request.layers));
        check_ram((weights, snapshots, request.keep_free, available))?;
        let pool = PinPool::new(pinned + snapshots);
        let embedding = pool.pin((request.context, EMBEDDING_BYTES))?;
        load_embedding((request.pack, embedding.view()))?;
        let order = ExpertId::interleaved();
        let load = LoadRequest {
            pack: request.pack,
            context: request.context,
            pool: &pool,
            layers: request.layers,
            keep_free: request.keep_free + snapshots as u64,
            threads: request.threads,
        };
        let store = HostStore::load_cached((
            &load,
            &CachedRequest {
                places,
                order: &order,
            },
        ))?;
        Ok(Self {
            store: Arc::new(store),
            embedding,
            pool,
        })
    }

    /// [`Self::load`] with every expert pinned, as before there was a choice.
    fn load_pinned(request: &HostRequest<'_>) -> Result<Self> {
        let weights = Self::bytes(request.layers);
        // Each is rounded up by itself, so that the sequences and engines can share them out in any way.
        let snapshots = request.snapshots * Self::snapshot_bytes((1, request.layers));
        let available = available_bytes().ok_or(StoreError::UnknownRam)?;
        check_ram((weights, snapshots, request.keep_free, available))?;
        let pool = PinPool::new(weights + snapshots);
        let embedding = pool.pin((request.context, EMBEDDING_BYTES))?;
        load_embedding((request.pack, embedding.view()))?;
        let store = HostStore::load(&LoadRequest {
            pack: request.pack,
            context: request.context,
            pool: &pool,
            layers: request.layers,
            keep_free: request.keep_free + snapshots as u64,
            threads: request.threads,
        })?;
        Ok(Self {
            store: Arc::new(store),
            embedding,
            pool,
        })
    }

    /// The experts.
    #[must_use]
    pub fn store(&self) -> &Arc<HostStore> {
        &self.store
    }
}

/// How windows and passes are divided. The kernels set the upper limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowLimits {
    /// Tokens of a prompt in a window of one sequence, 1 to [`WINDOW_ROWS`].
    pub window: usize,
    /// Rows of a window of several sequences, at least one for each of them and at most 16.
    pub batch: usize,
    /// Tokens of a slice of a pass while others wait for the card, a multiple of the chunk. See "Scheduling" in
    /// `docs/spec/batching.md`.
    pub slice: usize,
}

impl RowLimits {
    /// The most that the kernels take, and slices of 1,024 tokens, which was reasoned and not measured.
    pub const DEFAULT: Self = Self {
        window: WINDOW_ROWS,
        batch: BATCH_ROWS,
        slice: 1024,
    };

    /// Refuses limits that the kernels or this number of sequences rule out.
    fn check(&self, sequences: usize) -> Result<()> {
        let window = (1..=WINDOW_ROWS).contains(&self.window);
        let batch = (sequences..=BATCH_ROWS).contains(&self.batch);
        if window && batch && self.slice > 0 {
            return Ok(());
        }

        Err(DecodeError::Misuse(
            "a window has 1 to 8 rows, and one of several sequences up to 16 and at least one for each",
        ))
    }
}

/// How to run a card.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// How dense weights are stored. Routers, norms and convolutions are BF16 either way.
    pub format: WeightFormat,
    /// Tokens of context of each sequence.
    pub context: usize,
    /// Sequences that can run at once, 1 to 8. Each takes the memory of a whole context.
    pub sequences: usize,
    /// Bytes of the card to leave free.
    pub reserve: usize,
    /// Expert slots. `None` takes what is left.
    pub slots: Option<usize>,
    /// Experts copied into the card per window at most.
    pub copies_per_window: usize,
    /// How experts are ranked.
    pub policy: Policy,
    /// How n-gram rows are read.
    pub ngram: NgramConfig,
    /// Whether windows run as captured graphs.
    pub graphs: bool,
    /// Layers to run, from the first. All 40, except in tests.
    pub layers: usize,
    /// The prompt path, which takes memory from the expert slots. Without it, prompts go through windows.
    pub prompt: Option<PromptSize>,
    /// Whether prompts may have images. The vision tower borrows the ring of the prompt path, so it needs one, and its kernels
    /// come out of the reserve: no expert slot is lost to it.
    pub vision: bool,
    /// How to draft, which takes memory from the expert slots. Without it, every window decodes one token. Only an engine
    /// for one sequence drafts.
    pub drafter: Option<DraftConfig>,
    /// Snapshots of each sequence's state to keep in RAM, so that a [`super::Generation`] can start from the tokens it has in
    /// common with the last one. They are pinned when the engine loads, out of [`HostRequest::snapshots`]. 0 turns
    /// prefix reuse off, and every generation starts cold.
    pub snapshots: usize,
    /// A second card for experts. Its windows are captured, and its experts swapped, as the main card's are.
    pub peer: Option<PeerConfig>,
    /// How windows and passes are divided.
    pub rows: RowLimits,
    /// The CPUs of the threads that matter for speed.
    pub cpus: CpuChoice,
    /// The longest a pass of the prompt path may take. The slowest are seconds, over a slow link.
    pub pass_limit: Duration,
    /// The longest the vision tower may take for the images of a window or a pass. The largest image took 25 s on the 5070.
    pub image_limit: Duration,
    /// Whether and how the main card copies in the experts that each window is likely to use before it needs them. `None`
    /// leaves placement to the swaps after each window. See `docs/spec/expert-prediction.md`.
    pub prediction: Option<ExpertPrediction>,
}

impl EngineConfig {
    /// The defaults for a context of this many tokens. The reserve and the copies per window are starting
    /// points that were not tuned.
    #[must_use]
    pub fn new(context: usize) -> Self {
        Self {
            format: WeightFormat::Bf16,
            context,
            sequences: 1,
            reserve: 512 << 20,
            slots: None,
            copies_per_window: 32,
            policy: Policy::DEFAULT,
            ngram: NgramConfig::default(),
            graphs: true,
            layers: LAYERS,
            prompt: None,
            vision: false,
            drafter: None,
            snapshots: 0,
            peer: None,
            rows: RowLimits::DEFAULT,
            cpus: CpuChoice::default(),
            pass_limit: Duration::from_secs(120),
            image_limit: Duration::from_secs(300),
            prediction: None,
        }
    }
}

impl EngineConfig {
    /// Refuses what no machine can run. [`Engine::load`] does it too.
    ///
    /// # Errors
    ///
    /// Fails with the reason.
    pub fn check(&self) -> Result<()> {
        self.check_drafter()?;
        ahead_best(self.prediction)?;
        self.rows.check(self.sequences)?;
        if self.vision && self.prompt.is_none() {
            return Err(DecodeError::Misuse("images need the prompt path"));
        }

        self.prompt.as_ref().map_or(Ok(()), PromptSize::check)
    }
}

/// What can be reused of a sequence.
struct Prefix {
    /// The committed tokens, and where snapshots of them are.
    history: History,
    /// The snapshots.
    snapshots: Snapshots,
}

/// Which rows of a window get a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choose {
    /// None: the window only feeds the prompt.
    None,
    /// The last one.
    Last,
    /// Every one, as verifying drafts needs.
    All,
}

impl Choose {
    /// The first chosen row and how many there are, of a window of `rows`.
    fn range(self, rows: usize) -> Option<(usize, usize)> {
        match self {
            Self::None => None,
            Self::Last => Some((rows - 1, 1)),
            Self::All => Some((0, rows)),
        }
    }
}

/// One window.
#[derive(Clone, Copy, Debug)]
pub struct WindowRequest<'a> {
    /// Its tokens, 1 to [`WINDOW_ROWS`], which follow the committed ones.
    pub tokens: &'a [u32],
    /// Which rows get a token.
    pub choose: Choose,
    /// How to choose.
    pub sampling: Sampling,
    /// A random number in `[0, 1)` for each chosen row. Not read at temperature 0.
    pub uniforms: &'a [f32],
}

/// Tokens of a prompt for [`Engine::prompt`].
#[derive(Clone, Copy, Debug)]
pub struct PromptRequest<'a> {
    /// The tokens, which follow the committed ones. At most [`PromptSize::pass`].
    pub tokens: &'a [u32],
    /// How to choose the token after the last one, with a random number in `[0, 1)`, or `None` if more of the
    /// prompt follows.
    pub choose: Option<(Sampling, f32)>,
}

/// Where a window's time went, as the host saw it. The parts follow each other and add up to the total.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WindowTiming {
    /// Starting the SSD reads, waking the workers and the swap boundary.
    pub prepare: Duration,
    /// Queuing the launches.
    pub launch: Duration,
    /// Waiting for the SSD, with the card already running.
    pub ngram: Duration,
    /// Waiting for the card and running its missing experts.
    pub serve: Duration,
    /// The part of `serve` spent running experts, from seeing a request to its reply.
    pub experts: Duration,
    /// Checking the window, reading its routes and starting swaps.
    pub finish: Duration,
}

impl WindowTiming {
    /// The whole window.
    #[must_use]
    pub fn total(&self) -> Duration {
        self.prepare + self.launch + self.ngram + self.serve + self.finish
    }
}

/// What a window gave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowOutput {
    /// The token of each chosen row: the one that follows that row's token.
    pub tokens: Vec<u32>,
    /// Where the time went.
    pub timing: WindowTiming,
}

/// What can still be done with an engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Health {
    /// Everything, with the sequences that are not lost.
    Ready,
    /// Nothing.
    Broken,
}

/// The control words of a window and the rows that get a token.
enum Words {
    /// Of one sequence.
    One(Box<ControlWords>, Option<HeadRows>),
    /// Of several, with the number of chosen rows.
    Mixed(Box<MixedWords>, usize),
}

impl Words {
    /// The window's number.
    fn window(&self) -> u32 {
        match self {
            Self::One(words, _) => words.window,
            Self::Mixed(words, _) => words.window,
        }
    }

    /// Gives them another number.
    fn renumber(&mut self, window: u32) {
        match self {
            Self::One(words, _) => words.window = window,
            Self::Mixed(words, _) => words.window = window,
        }
    }

    /// Queues them.
    fn write(&self, card: &CardWindow) -> Result<()> {
        match self {
            Self::One(words, _) => card.write_control(words),
            Self::Mixed(words, _) => card.write_mixed(words),
        }
    }

    /// Queues the head and the selection, if any row gets a token.
    fn choose(&self, card: &CardWindow) -> Result<()> {
        match self {
            Self::One(_, None) | Self::Mixed(_, 0) => Ok(()),
            Self::One(_, Some(rows)) => card.choose(*rows),
            Self::Mixed(_, count) => card.choose_mixed(*count),
        }
    }
}

/// A checked window, ready to run.
struct Rows<'a> {
    /// The tokens of each sequence, for their n-grams.
    grams: Vec<NgramWindow<'a>>,
    /// Where the rows of each sequence are, for its images.
    placed: Vec<Placed>,
    /// Rows of all of them.
    count: usize,
    /// What the card is told.
    words: Words,
}

/// The rows of a sequence in a window that is not committed yet.
struct OpenSegment {
    /// The sequence.
    slot: usize,
    /// Its tokens.
    tokens: Vec<u32>,
}

/// Refuses the tokens of broken logits. Each comes with its row, and `position` is that of the first row.
fn valid_tokens((tokens, position): (&[(u32, usize)], usize)) -> Result<Vec<u32>> {
    let broken = tokens.iter().find(|(token, _)| *token == INVALID_TOKEN);
    match broken {
        None => Ok(tokens.iter().map(|(token, _)| *token).collect()),
        Some((_, row)) => Err(DecodeError::NotFinite {
            row: *row,
            position: position + row,
        }),
    }
}

/// One card running one sequence, or several.
pub struct Engine {
    /// The memory plan it was loaded with.
    plan: MemoryPlan,
    /// The second card's memory plan, if there is one.
    peer_memory: Option<PeerMemory>,
    /// The card's side of a window.
    pub(super) card: CardWindow,
    /// The experts on the cards.
    experts: Tiers,
    /// The drafter, if one is configured.
    pub(super) drafting: Option<Drafting>,
    /// The prompt path, if it is configured.
    pub(super) prompt: Option<PromptPath>,
    /// Runs the experts the card lacks.
    service: MissService,
    /// Reads the routes.
    report: RouteReport,
    /// Reads n-gram rows.
    ngram: NgramStore,
    /// Limits the wait for a window.
    limit: Duration,
    /// Limits the wait for a pass.
    pass_limit: Duration,
    /// Limits the wait for the vision tower.
    image_limit: Duration,
    /// How windows and passes are divided.
    row_limits: RowLimits,
    /// What is left to do.
    health: Health,
    /// The sequence in each slot.
    sequences: Vec<Sequence>,
    /// The slot of the current one.
    pub(super) slot: usize,
    /// Sequences begun so far.
    begun: u64,
    /// The last window's number, never 0 once one ran.
    pub(super) window: u32,
    /// A window that is not committed yet.
    open: Option<Vec<OpenSegment>>,
    /// The vision tower, if it is configured.
    vision: Option<CardVision>,
    /// The images of the sequence in each slot.
    pub(super) images: Vec<SequenceImages>,
    /// What can be reused in each slot, or nothing if prefix reuse is not configured.
    prefixes: Vec<Prefix>,
    /// RAM the kernels read. Last, so that it outlives everything that reads it.
    host: Arc<HostWeights>,
}

/// The experts of each row that the router ahead lists, if a prediction uses it.
///
/// # Errors
///
/// Fails if the number is not one that the kernel can list.
fn ahead_best(prediction: Option<ExpertPrediction>) -> Result<Option<u32>> {
    let Some(ExpertPrediction::Router(ahead)) = prediction else {
        return Ok(None);
    };
    match u32::try_from(ahead.best) {
        Ok(best) if (1..=AHEAD_MOST).contains(&ahead.best) => Ok(Some(best)),
        _ => Err(DecodeError::Misuse(
            "the router ahead lists 1 to 32 experts of each row",
        )),
    }
}

/// Creates the context of a card, and refuses a card that no kernel variant of this build runs on.
///
/// # Errors
///
/// Fails if the card does not exist, the driver refuses, or the card's compute capability has no kernels, which the
/// error gives with the variants of this build.
pub fn open_card(ordinal: u32) -> Result<Context> {
    init()?;
    let context = Context::new(&Device::get(ordinal)?)?;
    Variant::for_context(&context)?;
    gravel_kernels::arch::check_card(&context)?;
    Ok(context)
}

/// Bytes free on a card: from NVML on NVIDIA's, from HIP on AMD's, which have no NVML.
fn free_bytes(context: &Context) -> Result<usize> {
    if context.vendor() == gravel_sys::cuda::Vendor::Amd {
        return Ok(context.memory_info()?.0);
    }

    let nvml = Nvml::init()?;
    let sample = nvml.gpu(&context.device().pci_bus_id()?)?.sample()?;
    let free = sample.memory_total.saturating_sub(sample.memory_used);
    Ok(usize::try_from(free).unwrap_or(usize::MAX))
}

/// Loads the kernels onto a card and returns the bytes that are then free, which is what [`plan_card`] starts from.
///
/// # Errors
///
/// Reports any failure of the driver.
pub fn probe_card(context: &Context) -> Result<usize> {
    let _families = Families::load(context)?;
    free_bytes(context)
}

/// What the plan of the main card's memory depends on, from the bytes that are free with the kernels loaded.
fn plan_request((free, config): (usize, &EngineConfig)) -> PlanRequest {
    PlanRequest {
        free,
        format: config.format,
        context: config.context,
        sequences: config.sequences,
        reserve: config.reserve,
        slots: config.slots,
        spares: 2 * config.copies_per_window,
        layers: config.layers,
        prompt: config.prompt,
        drafter: drafting::bytes(config).card,
    }
}

/// Plans a card's memory as [`Engine::load`] does for one card, from the bytes that are free with the kernels loaded.
///
/// # Errors
///
/// Fails with the numbers if the configuration does not fit.
pub fn plan_card(
    (free, config): (usize, &EngineConfig),
) -> std::result::Result<MemoryPlan, PlanError> {
    MemoryPlan::new(&plan_request((free, config)))
}

/// Plans the memory of the cards as [`Engine::load`] does, without loading anything but the kernels. What is pinned later
/// takes a little of a card as well, so a plan at the very limit can still fail when the engine loads.
///
/// # Errors
///
/// Fails with the numbers if the configuration does not fit, and reports any failure of the driver.
pub fn plan_cards(
    (context, config): (&Context, &EngineConfig),
) -> Result<(MemoryPlan, Option<Placement>)> {
    config.check()?;
    let request = plan_request((probe_card(context)?, config));
    let (plan, peer) = split(&request, config.peer.as_ref())?;
    Ok((plan, peer.map(|(placement, _)| placement)))
}

/// Plans the main card's memory, and with a second card how many experts each of them holds and its memory.
fn split(
    request: &PlanRequest,
    peer: Option<&PeerConfig>,
) -> Result<(MemoryPlan, Option<(Placement, PeerMemory)>)> {
    let plan = MemoryPlan::new(request)?;
    let Some(peer) = peer else {
        return Ok((plan, None));
    };
    let total = request.layers * EXPERTS_PER_LAYER;
    let fits = plan.slots - request.spares;
    let main = Room {
        free: plan.free,
        other: plan.free - plan.unused() - fits * SLOT_STRIDE,
        experts: fits,
    };
    let rows = PeerRows {
        window: window_rows(request.sequences),
        passes: peer.passes(pass_shape((request.prompt, request.layers))),
    };
    let free = free_bytes(&peer.context)?;
    let room = peer.room((free, rows, request.spares));
    let placement = Placement::new((total, peer.shares, [main, room]))?;
    let plan = MemoryPlan::new(&PlanRequest {
        slots: Some(placement.main + request.spares),
        ..*request
    })?;
    let memory = peer.memory((free, rows, placement.peer + request.spares));
    Ok((plan, Some((placement, memory))))
}

/// The shape of the prompt passes that a second card would take part in, if there is a prompt path.
fn pass_shape((prompt, layers): (Option<PromptSize>, usize)) -> Option<PassShape> {
    prompt.map(|size| PassShape {
        chunk: size.chunk,
        exchanges: size.pass / size.chunk * layers,
        fp4: size.fp4,
    })
}

/// What [`load_tiers`] divides: the main card's plan, the experts of two cards, and the CPUs.
type Shares<'a> = (&'a MemoryPlan, Option<Placement>, &'a EngineCpus);

/// Fills the slots of the main card, and of the second one if the experts are split over two. That card waits for
/// the main one longer than the main one waits for the host.
fn load_tiers(
    (context, store, config, plan): (&Context, &Arc<HostStore>, &EngineConfig, Shares<'_>),
) -> Result<Tiers> {
    let (plan, placement, cpus) = plan;
    let swap_cpu = |context: &Context| cpus.swap_cpu(context.device().ordinal() as usize);
    let order = ExpertId::interleaved();
    let setup = CardSetup {
        context,
        store,
        slots: plan.slots,
        ring: config.prompt.map_or(0, |size| size.ring),
        copies_per_window: config.copies_per_window,
        policy: config.policy,
        order: &order,
    };
    let mut main = CardTier::with_swap_cpu((&setup, swap_cpu(context)))?;
    match config.prediction {
        None => {}
        Some(ExpertPrediction::TokenIds { least }) => {
            main.predict(Some((least, config.layers)))?;
        }
        Some(ExpertPrediction::Router(ahead)) => {
            main.predict_ahead(Some((ahead, config.layers)))?;
        }
    }

    demote_resident((store, main.published()));
    let (Some(peer), Some(placement)) = (&config.peer, placement) else {
        return Ok(Tiers::new((main, None)));
    };
    let setup = PeerSetup {
        config: peer,
        tier: CardSetup {
            context: &peer.context,
            slots: placement.peer + 2 * config.copies_per_window,
            ring: 0,
            ..setup
        },
        main: context,
        swap_cpu: swap_cpu(&peer.context),
        rows: window_rows(config.sequences),
        layers: config.layers,
        limit: (config.ngram.timeout + HOST_MARGIN) * 2,
    };
    let passes = peer.passes(pass_shape((config.prompt, config.layers)));
    let mut peer = PeerCard::new((&setup, &main))?;
    if let Some(shape) = passes {
        peer.prepare_passes((context, shape))?;
    }

    if config.graphs {
        peer.capture()?;
    }

    let tiers = Tiers::new((main, Some(peer)));
    if let Some(peer) = tiers.peer() {
        demote_resident((store, peer.tier().published()));
    }

    Ok(tiers)
}

/// Lets the experts that a card holds be the first to leave a cache of experts in RAM: the CPU does not run them.
fn demote_resident((store, table): (&HostStore, &[u32])) {
    let resident: Vec<ExpertId> = ExpertId::all()
        .zip(table)
        .filter(|(_, slot)| **slot != gravel_kernels::moe::NOT_RESIDENT)
        .map(|(id, _)| id)
        .collect();
    store.demote(&resident);
}

/// The snapshots for prefix reuse: one set for each sequence, or none if the configuration keeps no snapshots.
fn prefixes(
    (host, context, config): (&Arc<HostWeights>, &Context, &EngineConfig),
) -> Result<Vec<Prefix>> {
    let slots = if config.snapshots > 0 {
        config.sequences
    } else {
        0
    };
    (0..slots)
        .map(|_| {
            let size = (config.snapshots, config.layers);
            Ok(Prefix {
                history: History::new((config.snapshots, config.context)),
                snapshots: Snapshots::new((&host.pool, context, size))?,
            })
        })
        .collect()
}

impl Engine {
    /// Loads the dense weights onto a card, fills the rest of it with experts and captures the graphs.
    /// This pins the calling thread to a core: see the module's documentation.
    ///
    /// # Errors
    ///
    /// Fails with the numbers if the configuration does not fit the card, and reports any failure of the
    /// pack, the drive or the driver.
    pub fn load(
        (context, pack, host, config): (&Context, &Pack, &Arc<HostWeights>, &EngineConfig),
    ) -> Result<Self> {
        if config.layers == 0 || config.layers > LAYERS {
            return Err(DecodeError::Misuse("the model has 1 to 40 layers"));
        }

        if config.sequences == 0 || config.sequences > BATCH_SEGMENTS {
            return Err(DecodeError::Misuse("an engine runs 1 to 8 sequences"));
        }

        config.check()?;
        let cpus = config.cpus.resolve()?;
        let families = Families::load(context)?;
        let request = plan_request((free_bytes(context)?, config));
        let (plan, peer) = split(&request, config.peer.as_ref())?;
        let (placement, peer_memory) = peer.unzip();
        let stream = context.stream()?;
        let weights = {
            let uploader = Uploader::new((context, &families.dense, STAGING_BYTES))?;
            let target = Target {
                pack,
                context,
                stream: &stream,
                uploader: &uploader,
                format: config.format,
            };
            DenseWeights::load((&target, config.layers))?
        };
        let limit = config.ngram.timeout + HOST_MARGIN;
        let experts = load_tiers((context, &host.store, config, (&plan, placement, &cpus)))?;
        let pool = WorkerPool::new(&decode_pool(&cpus))?;
        let rows = window_rows(config.sequences);
        let executor = PartialExecutor::detect((pool, rows))?;
        let service = MissService::new((Arc::clone(&host.store), executor, rows));
        let report = RouteReport::new(rows);
        let setup = WindowSetup {
            context,
            card: experts.main(),
            peer: experts.link(),
            layout: service.layout(),
            report: &report,
            embedding: host.embedding.view(),
            limit,
            capacity: config.context,
            sequences: config.sequences,
        };
        let mut card = CardWindow::new((&setup, stream, families, weights))?;
        card.set_ahead(ahead_best(config.prediction)?)?;
        let drafting = Drafting::load((pack, &mut card, config))?;
        if config.graphs {
            card.capture()?;
        }

        if config.prompt.is_some_and(|size| size.fp4) {
            gravel_kernels::arch::require_fp4(context)?;
            if let Some(peer) = &config.peer {
                gravel_kernels::arch::require_fp4(&peer.context)?;
            }

            super::prompt::check_fp4_scales((&host.store, config.layers))?;
        }

        let prompt = config
            .prompt
            .map(|size| PromptPath::new((context, &card, size, plan.slots)))
            .transpose()?;

        let vision = match (config.vision, &prompt) {
            (false, _) => None,
            (true, Some(_)) => Some(CardVision::new((context, pack))?),
            (true, None) => {
                return Err(DecodeError::Misuse("images need the prompt path"));
            }
        };
        let prefixes = prefixes((host, context, config))?;
        Ok(Self {
            plan,
            peer_memory,
            card,
            drafting,
            experts,
            prompt,
            service,
            report,
            ngram: NgramStore::open((pack, config.ngram))?,
            limit: limit * 2,
            pass_limit: config.pass_limit,
            image_limit: config.image_limit,
            row_limits: config.rows,
            health: Health::Ready,
            sequences: vec![Sequence::start(0); config.sequences],
            slot: 0,
            begun: 0,
            window: 0,
            open: None,
            vision,
            images: (0..config.sequences)
                .map(|_| SequenceImages::default())
                .collect(),
            prefixes,
            host: Arc::clone(host),
        })
    }

    /// What went where in the card's memory.
    #[must_use]
    pub fn plan(&self) -> &MemoryPlan {
        &self.plan
    }

    /// What went where in the second card's memory, if there is one.
    #[must_use]
    pub fn peer_memory(&self) -> Option<&PeerMemory> {
        self.peer_memory.as_ref()
    }

    /// How windows and passes are divided.
    #[must_use]
    pub fn row_limits(&self) -> RowLimits {
        self.row_limits
    }

    /// Tokens of context the engine has room for.
    #[must_use]
    pub fn context_limit(&self) -> usize {
        self.plan.context
    }

    /// The current sequence.
    fn current(&self) -> &Sequence {
        &self.sequences[self.slot]
    }

    /// Committed tokens of the current sequence.
    #[must_use]
    pub fn position(&self) -> usize {
        self.current().position
    }

    /// Starts, changes or stops predicting the experts of each window, as [`EngineConfig::prediction`] does at load. The
    /// prediction from token ids, once started, goes on learning while it is stopped. For comparing them in one engine.
    /// The router ahead captures the window's graphs again when it starts, changes its experts per row or stops.
    ///
    /// # Errors
    ///
    /// Fails if the router ahead is asked for a number of experts per row that it cannot list, a capture fails, or the main
    /// card's swap thread is gone.
    pub fn set_prediction(&mut self, prediction: Option<ExpertPrediction>) -> Result<()> {
        let layers = self.card.layers();
        let (least, ahead) = match prediction {
            None => (None, None),
            Some(ExpertPrediction::TokenIds { least }) => (Some((least, layers)), None),
            Some(ExpertPrediction::Router(ahead)) => (None, Some((ahead, layers))),
        };
        self.card.stream.sync()?;
        self.card.set_ahead(ahead_best(prediction)?)?;
        self.experts.predict(least)?;
        Ok(self.experts.predict_ahead(ahead)?)
    }

    /// Records the routes of every window and the last chunk of every pass from now on, for replaying placement
    /// offline. Costs a copy of each window's routes.
    pub fn record_routes(&mut self) {
        self.experts.record_routes();
    }

    /// Takes the windows recorded since the last call. Empty unless [`Self::record_routes`] was called.
    pub fn take_routes(&mut self) -> Vec<WindowRecord> {
        self.experts.take_trace()
    }

    /// What happened to the experts so far.
    #[must_use]
    pub fn expert_counters(&self) -> ExpertSnapshot {
        ExpertSnapshot {
            card: self.experts.main().counters(),
            host: self.service.counters(),
            peer: self.experts.peer_counters(),
            ram: self.host.store.cache_counters(),
        }
    }

    /// Bytes of the expert slots on the second card, if there is one.
    #[must_use]
    pub fn peer_bytes(&self) -> Option<usize> {
        self.experts.peer().map(|peer| peer.tier().slots().len())
    }

    /// Takes the mean round trip to the second card of each window since the last call.
    pub fn take_round_trips(&mut self) -> Vec<Duration> {
        self.experts.take_round_trips()
    }

    /// Stops using the second card, as the engine does by itself when that card fails. The CPU then runs its experts.
    ///
    /// # Errors
    ///
    /// Fails if the main card does, which breaks the engine.
    pub fn disconnect_peer(&mut self) -> Result<()> {
        let result = self
            .experts
            .disconnect_peer(&self.card.stream)
            .map_err(DecodeError::from);
        self.note_failure(result.as_ref().err());
        result
    }

    /// What happened to the n-gram rows, readable from any thread.
    #[must_use]
    pub fn ngram_counters(&self) -> Arc<NgramCounters> {
        self.ngram.counters()
    }

    /// The RAM this engine reads.
    #[must_use]
    pub fn host(&self) -> &Arc<HostWeights> {
        &self.host
    }

    /// Runs windows launch by launch from now on, which can be timed and compared with the graphs.
    pub fn discard_graphs(&mut self) {
        self.card.discard_graphs();
        self.experts.discard_graphs();
    }

    /// Drops the current sequence and starts an empty one in its slot. Returns its number, which later calls can be checked
    /// against.
    ///
    /// # Errors
    ///
    /// Fails if the engine is broken or the driver refuses.
    pub fn begin_sequence(&mut self) -> Result<u64> {
        if self.health == Health::Broken {
            return Err(DecodeError::Broken);
        }

        self.health = Health::Broken;
        self.card.stream.sync()?;
        self.card.reset()?;
        self.health = Health::Ready;
        self.begun += 1;
        self.sequences[self.slot] = Sequence::start(self.begun);
        self.open = None;
        self.images[self.slot] = SequenceImages::default();
        if let Some(prefix) = self.prefixes.get_mut(self.slot) {
            prefix.history.clear();
        }

        if let Some(drafting) = &mut self.drafting {
            drafting.forget();
        }

        Ok(self.begun)
    }

    /// Starts a sequence with as many tokens of a prompt as can be reused from the last one, and returns how many
    /// that is. At least one is always left to run. Without prefix reuse, after a lost sequence, and if nothing
    /// fits, it is [`Self::begin_sequence`].
    ///
    /// Tokens of images are only in common if the images are the same. The sequence has the new prompt's images from then on, and
    /// the rotary positions follow from them. For the tokens that are kept, they are those that the tokens ran with.
    ///
    /// # Errors
    ///
    /// Fails if the engine is broken or the driver refuses, and on images if they are not configured.
    pub fn resume(&mut self, (prompt, images): (&[u32], &Arc<PromptImages>)) -> Result<usize> {
        self.check_images(images)?;
        let slot = self.slot;
        let start = self.start((slot, prompt, images));
        let position = match (start, self.prefixes.get_mut(slot)) {
            (Start::Live, Some(_)) => self.sequences[slot].position,
            (Start::Point(point), Some(prefix)) => {
                // Until everything is back in place, the state belongs to no sequence.
                self.health = Health::Broken;
                self.card.stream.sync()?;
                prefix.snapshots.restore((&self.card, point))?;
                prefix.history.rewind(point);
                self.health = Health::Ready;
                point.position
            }
            _ => {
                self.begin_sequence()?;
                self.images[slot] = SequenceImages::new(Arc::clone(images));
                return Ok(0);
            }
        };
        // A window that was never committed changed nothing.
        self.open = None;
        self.images[slot] = SequenceImages::new(Arc::clone(images));
        self.begun += 1;
        self.sequences[slot] = Sequence {
            number: self.begun,
            position,
            context: NgramContext::after(&prompt[..position]),
            is_lost: false,
        };
        Ok(position)
    }

    /// Where a prompt would start in a slot.
    fn start(&self, (slot, prompt, images): (usize, &[u32], &PromptImages)) -> Start {
        if self.check_health(slot).is_err() {
            return Start::Cold;
        }

        self.prefixes.get(slot).map_or(Start::Cold, |prefix| {
            let images = (self.images[slot].images(), images);
            prefix.history.start((prompt, images))
        })
    }

    /// How many tokens of a prompt with these images [`Self::resume`] would reuse if this were the current slot.
    #[must_use]
    pub fn reusable(&self, start: (usize, &[u32], &PromptImages)) -> usize {
        let slot = start.0;
        match self.start(start) {
            Start::Cold => 0,
            Start::Live => self.sequences[slot].position,
            Start::Point(point) => point.position,
        }
    }

    /// Whether prefix reuse is configured.
    #[must_use]
    pub fn reuses_prefixes(&self) -> bool {
        !self.prefixes.is_empty()
    }

    /// Keeps a snapshot of the committed tokens, unless there is one or prefix reuse is off. If no slot is free, the
    /// least useful snapshot makes room for it.
    ///
    /// # Errors
    ///
    /// Fails if the sequence is lost, and if the driver refuses, which breaks the engine.
    pub fn take_snapshot(&mut self) -> Result<()> {
        self.check_health(self.slot)?;
        let Some(prefix) = self.prefixes.get_mut(self.slot) else {
            return Ok(());
        };
        if !prefix.history.is_new_point() {
            return Ok(());
        }

        self.health = Health::Broken;
        self.card.stream.sync()?;
        let point = prefix.history.add_point();
        prefix.snapshots.save((&self.card, point))?;
        self.health = Health::Ready;
        Ok(())
    }

    /// The bytes of the committed state, apart from a few cells of incomplete groups. For comparing two ways to the
    /// same position.
    ///
    /// # Errors
    ///
    /// Fails if a copy does.
    pub fn committed_state(&self) -> Result<Vec<u8>> {
        self.card.stream.sync()?;
        read_state((&self.card, self.position()))
    }

    /// Takes over tokens that were committed to a slot's sequence.
    fn advance(&mut self, (slot, tokens): (usize, &[u32])) {
        self.sequences[slot].advance(tokens);
        if let Some(prefix) = self.prefixes.get_mut(slot) {
            prefix.history.commit(tokens);
        }
    }

    /// The number of the current sequence.
    #[must_use]
    pub fn sequence(&self) -> u64 {
        self.current().number
    }

    /// Starts reading the n-gram rows of tokens that may follow the committed ones, such as drafts. They
    /// may turn out wrong: that costs only the reads.
    ///
    /// # Errors
    ///
    /// Fails if a token is outside the vocabulary or the reader fails.
    pub fn prefetch(&mut self, tokens: &[u32]) -> Result<()> {
        let context = self.current().context;
        self.ngram.request(NgramWindow { context, tokens })?;
        Ok(())
    }

    /// Checks that a window may run now.
    fn check(&self, tokens: &[u32]) -> Result<()> {
        self.check_tokens((self.slot, tokens, WINDOW_ROWS))
    }

    /// Checks that a slot's sequence is intact.
    fn check_health(&self, slot: usize) -> Result<()> {
        if self.health == Health::Broken {
            return Err(DecodeError::Broken);
        }

        if self.sequences[slot].is_lost {
            return Err(DecodeError::Misuse(
                "the sequence was lost to a failure: begin a new one",
            ));
        }

        Ok(())
    }

    /// Checks that at most `limit` tokens of a slot's sequence may run now.
    fn check_tokens(&self, (slot, tokens, limit): (usize, &[u32], usize)) -> Result<()> {
        self.check_health(slot)?;
        if self.open.is_some() {
            return Err(DecodeError::Misuse("the last window is not committed"));
        }

        let rows = tokens.len();
        if rows == 0 || rows > limit {
            return Err(DecodeError::WindowSize { rows, limit });
        }

        if let Some(token) = tokens.iter().find(|token| **token as usize >= VOCAB) {
            return Err(DecodeError::Token(*token));
        }

        // The kernels do not check this, and would write cells out of bounds. It counts every row, drafts
        // included, because they write cells before they are accepted or not.
        let needed = self.sequences[slot].position + rows;
        if needed > self.plan.context {
            return Err(DecodeError::ContextFull {
                needed,
                context: self.plan.context,
            });
        }

        Ok(())
    }

    /// Runs a window after the committed tokens. Nothing is committed until [`Self::commit`], which must
    /// follow before the next window.
    ///
    /// # Errors
    ///
    /// Fails on a window that cannot run, which changes nothing. Any later failure loses the sequence,
    /// and one of the driver breaks the engine.
    pub fn window(&mut self, request: &WindowRequest<'_>) -> Result<WindowOutput> {
        self.check(request.tokens)?;
        request.sampling.check()?;
        let chosen = request.choose.range(request.tokens.len());
        let sampled = request.sampling.temperature > 0.0;
        if sampled && chosen.is_some_and(|(_, count)| count != request.uniforms.len()) {
            return Err(DecodeError::Misuse(
                "a sampled window needs a random number per chosen row",
            ));
        }

        if self.card.is_mixed() {
            return self.single(request);
        }

        let result = self.run((request, chosen));
        self.note_failure(result.as_ref().err());
        let output = result?;
        self.open(request.tokens);
        Ok(output)
    }

    /// Notes that a window of the current sequence has to be committed.
    fn open(&mut self, tokens: &[u32]) {
        self.open = Some(vec![OpenSegment {
            slot: self.slot,
            tokens: tokens.to_vec(),
        }]);
    }

    /// Records what a failure leaves usable.
    pub(super) fn note_failure(&mut self, error: Option<&DecodeError>) {
        match error {
            None => {}
            Some(error) if error.spares_the_engine() => self.sequences[self.slot].is_lost = true,
            Some(_) => self.health = Health::Broken,
        }
    }

    /// The next window number.
    fn next_window(&mut self) -> u32 {
        self.window = self.window.wrapping_add(1).max(1);
        self.window
    }

    /// The control words of a window of one sequence.
    fn control(&mut self, request: &WindowRequest<'_>) -> Result<ControlWords> {
        let position = self.position();
        let places = self.images[self.slot].places(&(position..position + request.tokens.len()));
        let committed = u32::try_from(position).map_err(|_| DecodeError::ContextFull {
            needed: position,
            context: self.plan.context,
        })?;
        let mut words = ControlWords::new((self.next_window(), committed, request.tokens, &places));
        for (word, uniform) in words.uniforms.iter_mut().zip(request.uniforms) {
            *word = *uniform;
        }

        Ok(words)
    }

    /// The n-grams of tokens of the current sequence.
    fn grams<'a>(&self, tokens: &'a [u32]) -> NgramWindow<'a> {
        NgramWindow {
            context: self.current().context,
            tokens,
        }
    }

    /// The next `rows` rows of the current sequence, as the only ones of a window or a pass.
    fn placed(&self, rows: usize) -> Placed {
        let position = self.position();
        Placed {
            slot: self.slot,
            range: position..position + rows,
            first: 0,
        }
    }

    /// Runs a checked window of one sequence.
    fn run(
        &mut self,
        (request, chosen): (&WindowRequest<'_>, Option<(usize, usize)>),
    ) -> Result<WindowOutput> {
        let head = chosen.map(|(first, count)| HeadRows {
            first,
            count,
            sampling: request.sampling,
        });
        let rows = Rows {
            grams: vec![self.grams(request.tokens)],
            placed: vec![self.placed(request.tokens.len())],
            count: request.tokens.len(),
            words: Words::One(Box::new(self.control(request)?), head),
        };
        let timing = self.run_rows(&rows)?;
        let tokens = match chosen {
            Some((first, count)) => self.read_tokens((first, count))?,
            None => Vec::new(),
        };
        Ok(WindowOutput { tokens, timing })
    }

    /// Runs a checked window up to its last launch, and checks that everything it waited for came.
    fn run_rows(&mut self, rows: &Rows<'_>) -> Result<WindowTiming> {
        for placed in &rows.placed {
            self.encode_images(placed)?;
        }

        let start = Instant::now();
        for grams in &rows.grams {
            self.ngram.request(*grams)?;
        }

        self.card.rows.begin();
        self.service.warm_up();
        self.experts.begin_window(&self.card.stream)?;
        let tokens: Vec<u32> = rows
            .grams
            .iter()
            .flat_map(|grams| grams.tokens)
            .copied()
            .collect();
        let window = rows.words.window();
        self.experts.begin_tokens((&tokens, window))?;
        let prepared = Instant::now();
        rows.words.write(&self.card)?;
        self.experts
            .launch_peer((&self.card.stream, window, rows.count, None))?;
        let images = image_runs((&self.images, &rows.placed));
        self.card.launch((rows.count, &images))?;
        rows.words.choose(&self.card)?;
        let launched = Instant::now();
        // A failure is reported to the card as well, which then finishes the window with NaN.
        let delivered = self.ngram.collect_batch((&rows.grams, &self.card.rows));
        let collected = Instant::now();
        let busy = self.service.counters().busy;
        let failure = self.serve(window)?;
        let served = Instant::now();
        let experts = self.service.counters().busy.saturating_sub(busy);
        let routes = self.report.read((self.card.routes(), rows.count))?;
        self.experts.record(&Ended {
            kind: PassKind::Decode,
            tokens: &tokens,
            routes,
            rows: rows.count,
        });
        self.experts
            .end_window((&self.card.stream, routes, rows.count))?;
        delivered?;
        self.check_faults((window, failure))?;
        Ok(WindowTiming {
            prepare: prepared - start,
            launch: launched - prepared,
            ngram: collected - launched,
            serve: served - collected,
            experts,
            finish: served.elapsed(),
        })
    }

    /// The sizes of the prompt path, if there is one.
    #[must_use]
    pub fn prompt_size(&self) -> Option<PromptSize> {
        self.prompt.as_ref().map(PromptPath::size)
    }

    /// Runs tokens of a prompt through the prompt path and commits them all. Returns the token after the last
    /// one if the request asks for it.
    ///
    /// Only the last chunk's routes reach the expert tier, as if it had been a window.
    ///
    /// # Errors
    ///
    /// Fails on a request that cannot run, which changes nothing. Any later failure loses the sequence, and
    /// one of the driver breaks the engine.
    pub fn prompt(&mut self, request: &PromptRequest<'_>) -> Result<Option<u32>> {
        let Some(size) = self.prompt_size() else {
            return Err(DecodeError::Misuse("the prompt path is not configured"));
        };
        self.check_tokens((self.slot, request.tokens, size.pass))?;
        if let Some((sampling, _)) = &request.choose {
            sampling.check()?;
        }

        let result = self.run_prompt(request);
        if result.is_err() {
            // Layers may be at different positions, and copies may still be under way.
            let drained = self
                .prompt
                .as_ref()
                .is_none_or(|prompt| prompt.drain(&self.card).is_ok())
                && self.experts.end_pass(&self.card.stream).is_ok();
            self.note_failure(result.as_ref().err());
            if !drained {
                self.health = Health::Broken;
            }
        }

        let token = result?;
        self.advance((self.slot, request.tokens));
        Ok(token)
    }

    /// Runs a checked pass.
    fn run_prompt(&mut self, request: &PromptRequest<'_>) -> Result<Option<u32>> {
        let rows = request.tokens.len();
        let here = self.placed(rows);
        self.encode_images(&here)?;
        self.experts.begin_window(&self.card.stream)?;
        let words = self.pass_words(request)?;
        let window = words.window();
        words.write(&self.card)?;
        let places = self.images[self.slot].places(&here.range);
        let runs = image_runs((&self.images, &[here]));
        let pass = Pass {
            places: &places,
            images: &runs,
            tokens: request.tokens,
            position: self.sequences[self.slot].position,
            window,
            context: self.sequences[self.slot].context,
        };
        let Some(prompt) = &mut self.prompt else {
            return Err(DecodeError::Misuse("the prompt path is not configured"));
        };
        let (experts, peer) = self.experts.for_pass();
        let mut parts = PassParts {
            card: &self.card,
            experts,
            peer,
            store: &self.host.store,
            ngram: &mut self.ngram,
        };
        let shared = prompt.launch((&mut parts, &pass))?;
        if request.choose.is_some() {
            prompt.mix_last((&self.card, rows))?;
            words.choose(&self.card)?;
        }

        if !self.card.wait_idle(self.pass_limit)? {
            return Err(DecodeError::Stuck(self.pass_limit));
        }

        prompt.count_times()?;
        let late = self.experts.end_pass(&self.card.stream)?;
        if late > 0 {
            return Err(DecodeError::PeerLate(late));
        }

        if prompt.is_missing_rows(rows) {
            return Err(DecodeError::NgramFault);
        }

        if prompt.fault((window, shared)).is_some() {
            return Err(DecodeError::Misuse("a prompt pass missed an expert"));
        }

        let (routes, chunk) = prompt.routes(rows)?;
        self.experts.record(&Ended {
            kind: PassKind::Prompt,
            tokens: &request.tokens[rows - chunk..],
            routes,
            rows: chunk,
        });
        self.experts
            .end_window((&self.card.stream, routes, chunk))?;
        let Some(_) = request.choose else {
            return Ok(None);
        };
        Ok(self.read_tokens((0, 1))?.first().copied())
    }

    /// The control words of a pass. Only what chooses the token after it is read.
    fn pass_words(&mut self, request: &PromptRequest<'_>) -> Result<Words> {
        let (sampling, uniform) = request.choose.unwrap_or((Sampling::GREEDY, 0.0));
        if self.card.is_mixed() {
            let mut words = MixedWords::new((self.next_window(), &[]))?;
            words.choose((0, 0, sampling, uniform))?;
            let count = usize::from(request.choose.is_some());
            return Ok(Words::Mixed(Box::new(words), count));
        }

        let words = self.control(&WindowRequest {
            tokens: &request.tokens[..1],
            choose: Choose::None,
            sampling,
            uniforms: &[uniform],
        })?;
        let head = request.choose.map(|_| HeadRows {
            first: 0,
            count: 1,
            sampling,
        });
        Ok(Words::One(Box::new(words), head))
    }

    /// The streams that the last pass left behind the last layer, as BF16 bits `[rows, 8192]`. For comparing
    /// it with [`Self::traced_window`].
    ///
    /// # Errors
    ///
    /// Fails without a prompt path, or if the copy fails.
    pub fn prompt_streams(&self, rows: usize) -> Result<Vec<u16>> {
        self.prompt
            .as_ref()
            .ok_or(DecodeError::Misuse("the prompt path is not configured"))?
            .read_streams(rows)
    }

    /// Answers the card's misses until its stream is idle. Returns the first that failed.
    fn serve(&mut self, window: u32) -> Result<Option<DecodeError>> {
        let deadline = Instant::now() + self.limit;
        let mut late = false;
        let Self {
            card,
            service,
            experts,
            ..
        } = self;
        let views: Vec<_> = experts.mailboxes(card.mailboxes()).collect();
        let mut done = || {
            if card.stream.is_idle()? {
                return Ok(true);
            }

            late = Instant::now() > deadline;
            Ok(late)
        };
        let served = service.serve_all((&views, window, &mut done))?;
        if late {
            return Err(DecodeError::Stuck(self.limit));
        }

        experts.settle(&card.stream)?;
        Ok(served
            .failure
            .map(|(layer, status)| DecodeError::Experts { layer, status }))
    }

    /// Reports what the card or the host gave up on in a window whose stream is idle.
    fn check_faults(&self, (window, failure): (u32, Option<DecodeError>)) -> Result<()> {
        if self.card.rows.faulted() {
            return Err(DecodeError::NgramFault);
        }

        if let Some(error) = failure {
            return Err(error);
        }

        let layout = self.service.layout();
        let mut views = self.experts.mailboxes(self.card.mailboxes());
        let fault = views.find_map(|view| {
            (0..LAYERS).find_map(|layer| {
                let fault = Mailbox::new((view, layout, layer)).fault(window)?;
                Some(DecodeError::Mailbox { layer, fault })
            })
        });
        fault.map_or(Ok(()), Err)
    }

    /// Reads the chosen tokens and refuses those of broken logits.
    fn read_tokens(&self, (first, count): (usize, usize)) -> Result<Vec<u32>> {
        let tokens: Vec<(u32, usize)> = self.card.chosen(count)?.into_iter().zip(first..).collect();
        valid_tokens((&tokens, self.position()))
    }

    /// Keeps the first `rows` tokens of the last window, and forgets the others as if they had never been
    /// run. 0 forgets all of them.
    ///
    /// # Errors
    ///
    /// Fails if there is no window to commit or it had fewer rows, and if the driver refuses.
    pub fn commit(&mut self, rows: usize) -> Result<()> {
        if self.card.is_mixed() {
            return self.commit_batch(&[rows]);
        }

        if self.health == Health::Broken {
            return Err(DecodeError::Broken);
        }

        let fits = self
            .open
            .as_ref()
            .and_then(|open| open.first())
            .is_some_and(|open| rows <= open.tokens.len());
        if !fits {
            return Err(DecodeError::Misuse(
                "a commit needs a window with at least as many rows",
            ));
        }

        let committed = self.card.commit(rows);
        self.note_failure(committed.as_ref().err());
        committed?;
        for open in self.open.take().unwrap_or_default() {
            self.advance((open.slot, &open.tokens[..rows]));
        }

        Ok(())
    }

    /// The experts that the last window's rows chose, `[40][rows][8]` in ascending order within a row.
    ///
    /// # Errors
    ///
    /// Fails if `rows` is more than a window has.
    pub fn routes(&mut self, rows: usize) -> Result<&[u16]> {
        Ok(self.report.read((self.card.routes(), rows))?)
    }

    /// The logits of a chosen row of the last window, as BF16 bits. The first chosen row is 0.
    ///
    /// # Errors
    ///
    /// Fails if the row is outside the window, or the copy fails.
    pub fn logits(&self, row: usize) -> Result<Vec<u16>> {
        let limit = self.card.most_rows();
        if row >= limit {
            return Err(DecodeError::WindowSize {
                rows: row + 1,
                limit,
            });
        }

        self.card.logits(row)
    }

    /// Starts timing the kinds of work of prompt passes from zero, or stops it. Timing adds events between the
    /// launches, so a timed pass is not one to measure the speed of. It does nothing without the prompt path.
    pub fn time_prompts(&self, on: bool) {
        if let Some(prompt) = &self.prompt {
            prompt.time(on.then(|| self.card.context()));
        }
    }

    /// Makes the prompt passes run their routed experts per chunk in 8-row jobs, as before the wide kernels, or in wide
    /// tiles again. For checks and measurements.
    ///
    /// # Errors
    ///
    /// Fails without the prompt path.
    pub fn prompt_experts_in_jobs(&mut self, on: bool) -> Result<()> {
        self.prompt
            .as_mut()
            .ok_or(DecodeError::Misuse("the prompt path is not configured"))?
            .experts_in_jobs(on);
        Ok(())
    }

    /// What the prompt passes since [`Self::time_prompts`] spent in each kind of work, if they are timed.
    #[must_use]
    pub fn prompt_times(&self) -> Option<PassTimes> {
        self.prompt.as_ref().and_then(PromptPath::times)
    }

    /// Runs a window one layer at a time and returns the streams after the embedding and after each layer,
    /// as BF16 bits `[rows, 8192]`. This is for comparing the model with another one, not for speed. It
    /// must be committed like any other window.
    ///
    /// With `inputs`, every layer reads the streams given for it instead of what the layer before it left,
    /// so that its output shows only its own error. They have the same form as the result, without
    /// the last one.
    ///
    /// # Errors
    ///
    /// As [`Self::window`], but every failure after the first checks breaks the engine. Fails if `inputs` has
    /// another form.
    pub fn traced_window(
        &mut self,
        (tokens, inputs): (&[u32], Option<&[Vec<u16>]>),
    ) -> Result<Vec<Vec<u16>>> {
        self.check(tokens)?;
        let width = tokens.len() * STREAM_WIDTH;
        let fits = inputs.is_none_or(|inputs| {
            inputs.len() == self.card.layers() && inputs.iter().all(|layer| layer.len() == width)
        });
        if !fits {
            return Err(DecodeError::Misuse(
                "the given inputs do not fit the window and the layers",
            ));
        }

        // A trace that stops halfway never ends its window for the expert tier, whose counts are then wrong.
        let healthy = std::mem::replace(&mut self.health, Health::Broken);
        let rows = self.traced_rows(tokens)?;
        let streams = self.trace((rows, inputs))?;
        self.health = healthy;
        self.open(tokens);
        Ok(streams)
    }

    /// The rows of a trace of the current sequence.
    fn traced_rows<'a>(&mut self, tokens: &'a [u32]) -> Result<Rows<'a>> {
        if self.card.is_mixed() {
            return self.single_rows(tokens);
        }

        let words = self.control(&WindowRequest {
            tokens,
            choose: Choose::None,
            sampling: Sampling::GREEDY,
            uniforms: &[],
        })?;
        Ok(Rows {
            grams: vec![self.grams(tokens)],
            placed: vec![self.placed(tokens.len())],
            count: tokens.len(),
            words: Words::One(Box::new(words), None),
        })
    }

    /// Runs a checked window layer by layer, with a window number for each, so that no layer sees
    /// another's requests.
    fn trace(
        &mut self,
        (mut rows, inputs): (Rows<'_>, Option<&[Vec<u16>]>),
    ) -> Result<Vec<Vec<u16>>> {
        let count = rows.count;
        for placed in &rows.placed {
            self.encode_images(placed)?;
        }

        self.card.rows.begin();
        self.ngram.collect_batch((&rows.grams, &self.card.rows))?;
        self.experts.begin_window(&self.card.stream)?;
        rows.words.write(&self.card)?;
        self.card.embed(count)?;
        self.card
            .place_images(&image_runs((&self.images, &rows.placed)))?;
        self.card.stream.sync()?;
        let mut streams = vec![self.card.streams(count)?];
        for layer in 0..self.card.layers() {
            if let Some(inputs) = inputs {
                self.card.set_streams(&inputs[layer])?;
            }

            let window = self.next_window();
            rows.words.renumber(window);
            rows.words.write(&self.card)?;
            self.service.warm_up();
            self.experts
                .launch_peer((&self.card.stream, window, count, Some(layer)))?;
            self.card.layer((layer, count, false))?;
            self.card.inject(count)?;
            let failure = self.serve(window)?;
            self.check_faults((window, failure))?;
            streams.push(self.card.streams(count)?);
            if self.experts.is_recording() {
                self.experts.record_input(self.card.expert_input(count)?);
            }
        }

        self.card.mix((count, false))?;
        self.card.stream.sync()?;
        let routes = self.report.read((self.card.routes(), count))?;
        let tokens: Vec<u32> = rows
            .grams
            .iter()
            .flat_map(|grams| grams.tokens)
            .copied()
            .collect();
        self.experts.record(&Ended {
            kind: PassKind::Traced,
            tokens: &tokens,
            routes,
            rows: count,
        });
        self.experts
            .end_window((&self.card.stream, routes, count))?;
        Ok(streams)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Kernels may still be reading memory that the fields free. Their waits are bounded.
        let _ = self.card.stream.sync();
    }
}

#[cfg(test)]
mod tests {
    mod snapshot_bytes {
        use super::super::HostWeights;

        #[test]
        fn leave_room_for_any_split_between_sequences() {
            for layers in [4, 5, 40] {
                let one = HostWeights::snapshot_bytes((1, layers));
                for (sequences, each) in [(1, 4), (2, 2), (4, 2), (8, 2), (3, 5)] {
                    let pinned = sequences * HostWeights::snapshot_bytes((each, layers));
                    assert!(pinned <= sequences * each * one, "{sequences} x {each}");
                }
            }

            // What one slot with 4 snapshots pins is what it was.
            let four = HostWeights::snapshot_bytes((4, 40));
            assert_eq!(4 * HostWeights::snapshot_bytes((1, 40)), four);
        }
    }

    mod check_ram {
        use super::super::{DecodeError, check_ram};

        #[test]
        fn counts_the_weights_the_snapshots_and_what_stays_free() {
            assert!(check_ram((100, 20, 5, 125)).is_ok());
            let error = check_ram((100, 20, 5, 124)).unwrap_err();
            for number in ["100 B", "20 B", "5 B", "124 B"] {
                assert!(error.to_string().contains(number), "{error}");
            }

            assert!(matches!(error, DecodeError::NotEnoughRam { .. }));
            assert!(check_ram((100, 20, u64::MAX, 125)).is_err());
        }
    }
}
