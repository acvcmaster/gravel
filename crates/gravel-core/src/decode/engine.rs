//! One card running one sequence, with the host's part of every window.

use gravel_cpu::{PartialExecutor, Topology, WorkerPool};
use gravel_kernels::dense::{Uploader, WeightFormat};
use gravel_kernels::head::{INVALID_TOKEN, Sampling};
use gravel_kernels::moe::SLOT_STRIDE;
use gravel_kernels::moe::mailbox::Mailbox;
use gravel_kernels::qsa::NO_PLACE;
use gravel_model::geometry::{EXPERTS_PER_LAYER, HIDDEN, LAYERS, STREAM_WIDTH, VOCAB};
use gravel_model::pack::Pack;
use gravel_sys::cuda::{Context, Device, init};
use gravel_sys::nvml::Nvml;
use gravel_sys::pinned::{PinPool, PinnedRegion};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::WINDOW_ROWS;
use super::error::{DecodeError, Result};
use super::plan::{MemoryPlan, PlanError, PlanRequest};
use super::prefix::{History, Start};
use super::prompt::{Pass, PassParts, PromptPath, PromptSize};
use super::snapshots::{Snapshots, read_state};
use super::weights::{DenseWeights, EMBEDDING_BYTES, STAGING_BYTES, Target, load_embedding};
use super::window::{
    CardWindow, ControlWords, Families, HeadRows, ImageRun, PLACES_BEFORE, WindowSetup,
};
use crate::experts::ExpertId;
use crate::experts::card::{CardSetup, CardTier, RouteReport};
use crate::experts::counters::ExpertSnapshot;
use crate::experts::peer::{PeerCard, PeerConfig, PeerSetup};
use crate::experts::placement::{Placement, Room};
use crate::experts::policy::Policy;
use crate::experts::service::{MissService, decode_pool};
use crate::experts::store::{HostStore, LoadRequest, StoreError, available_bytes};
use crate::experts::tiers::Tiers;
use crate::ngram::{NgramConfig, NgramContext, NgramCounters, NgramStore, NgramWindow};
use crate::vision::{CardVision, PreparedImage, PromptImages, Region, TowerError};

/// How much longer than the SSD's own limit a kernel waits for the host, so that a slow drive is reported
/// as such and not as a kernel's timeout.
const HOST_MARGIN: Duration = Duration::from_secs(5);
/// The longest a pass of the prompt path may take. The slowest are seconds, over a slow link.
const PASS_LIMIT: Duration = Duration::from_secs(120);
/// The longest the vision tower may take for the images of a pass. The largest image took 25 s on the 5070.
const TOWER_LIMIT: Duration = Duration::from_secs(300);
/// Pinned memory is accounted in steps of this.
const PIN_STEP: usize = 2 << 20;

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
    /// Snapshots to leave room for, of all engines together. See [`EngineConfig::snapshots`].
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

    /// Pins and fills the memory: 18.1 GB for the whole model.
    ///
    /// # Errors
    ///
    /// Fails if the RAM does not suffice, with the numbers and before anything is pinned, or the pack cannot be
    /// read.
    pub fn load(request: &HostRequest<'_>) -> Result<Self> {
        let weights = Self::bytes(request.layers);
        let snapshots = Self::snapshot_bytes((request.snapshots, request.layers));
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

/// How to run a card.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// How dense weights are stored. Routers, norms and convolutions are BF16 either way.
    pub format: WeightFormat,
    /// Tokens of context.
    pub context: usize,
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
    /// Snapshots of the state to keep in RAM, so that a [`super::Generation`] can start from the tokens it has in
    /// common with the last one. They are pinned when the engine loads, out of [`HostRequest::snapshots`]. 0 turns
    /// prefix reuse off, and every generation starts cold.
    pub snapshots: usize,
    /// A second card for experts. Its windows are captured, and its experts swapped, as the main card's are.
    pub peer: Option<PeerConfig>,
}

impl EngineConfig {
    /// The defaults for a context of this many tokens. The reserve and the copies per window are starting
    /// points that were not tuned.
    #[must_use]
    pub fn new(context: usize) -> Self {
        Self {
            format: WeightFormat::Bf16,
            context,
            reserve: 512 << 20,
            slots: None,
            copies_per_window: 32,
            policy: Policy::DEFAULT,
            ngram: NgramConfig::default(),
            graphs: true,
            layers: LAYERS,
            prompt: None,
            vision: false,
            snapshots: 0,
            peer: None,
        }
    }
}

/// What can be reused of the sequence.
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
    /// Everything.
    Ready,
    /// Only starting a new sequence.
    SequenceLost,
    /// Nothing.
    Broken,
}

/// One card running one sequence.
pub struct Engine {
    /// The memory plan it was loaded with.
    plan: MemoryPlan,
    /// The card's side of a window.
    card: CardWindow,
    /// The experts on the cards.
    experts: Tiers,
    /// The prompt path, if it is configured.
    prompt: Option<PromptPath>,
    /// Runs the experts the card lacks.
    service: MissService,
    /// Reads the routes.
    report: RouteReport,
    /// Reads n-gram rows.
    ngram: NgramStore,
    /// Limits the wait for a window.
    limit: Duration,
    /// What is left to do.
    health: Health,
    /// The number of the sequence.
    sequence: u64,
    /// The last window's number, never 0 once one ran.
    window: u32,
    /// Committed tokens.
    position: usize,
    /// The last committed tokens, for the n-gram hash.
    context: NgramContext,
    /// The tokens of a window that is not committed yet.
    open: Option<Vec<u32>>,
    /// The vision tower, if it is configured.
    vision: Option<CardVision>,
    /// The images of the sequence.
    images: Arc<PromptImages>,
    /// The rows of images whose tokens have not all run, by their index.
    encoded: BTreeMap<usize, Vec<u16>>,
    /// Prefix reuse, if it is configured.
    prefix: Option<Prefix>,
    /// RAM the kernels read. Last, so that it outlives everything that reads it.
    host: Arc<HostWeights>,
}

/// Creates the context of a card.
///
/// # Errors
///
/// Fails if the card does not exist or the driver refuses.
pub fn open_card(ordinal: u32) -> Result<Context> {
    init()?;
    Ok(Context::new(&Device::get(ordinal)?)?)
}

/// The rows that images have in place of embeddings in this range of tokens.
fn image_runs<'a>(
    (images, encoded, range): (&PromptImages, &'a BTreeMap<usize, Vec<u16>>, &Range<usize>),
) -> Vec<ImageRun<'a>> {
    encoded
        .iter()
        .filter_map(|(index, rows)| {
            let span = images.images().get(*index)?.span;
            let (first, end) = (span.first.max(range.start), span.end().min(range.end));
            let rows = rows.get(
                first.checked_sub(span.first)? * HIDDEN..end.checked_sub(span.first)? * HIDDEN,
            )?;
            (!rows.is_empty()).then_some(ImageRun {
                first: first - range.start,
                rows,
            })
        })
        .collect()
}

/// Bytes free on a card.
fn free_bytes(context: &Context) -> Result<usize> {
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
        reserve: config.reserve,
        slots: config.slots,
        spares: 2 * config.copies_per_window,
        layers: config.layers,
        prompt: config.prompt,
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

/// Plans the main card's memory, and with a second card how many experts each of them holds.
fn split(
    request: &PlanRequest,
    peer: Option<&PeerConfig>,
) -> Result<(MemoryPlan, Option<Placement>)> {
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
    let room = peer.room((free_bytes(&peer.context)?, WINDOW_ROWS, request.spares));
    let placement = Placement::new((total, peer.shares, [main, room]))?;
    let plan = MemoryPlan::new(&PlanRequest {
        slots: Some(placement.main + request.spares),
        ..*request
    })?;
    Ok((plan, Some(placement)))
}

/// Fills the slots of the main card, and of the second one if the experts are split over two. That card waits for
/// the main one longer than the main one waits for the host.
fn load_tiers(
    (context, store, config, plan): (
        &Context,
        &Arc<HostStore>,
        &EngineConfig,
        (&MemoryPlan, Option<Placement>),
    ),
) -> Result<Tiers> {
    let (plan, placement) = plan;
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
    let main = CardTier::new(&setup)?;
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
        rows: WINDOW_ROWS,
        layers: config.layers,
        limit: (config.ngram.timeout + HOST_MARGIN) * 2,
    };
    let mut peer = PeerCard::new((&setup, &main))?;
    if config.graphs {
        peer.capture()?;
    }

    Ok(Tiers::new((main, Some(peer))))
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

        config.prompt.as_ref().map_or(Ok(()), PromptSize::check)?;
        let families = Families::load(context)?;
        let request = plan_request((free_bytes(context)?, config));
        let (plan, placement) = split(&request, config.peer.as_ref())?;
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
        let experts = load_tiers((context, &host.store, config, (&plan, placement)))?;
        let pool = WorkerPool::new(&decode_pool(&Topology::detect()?))?;
        let executor = PartialExecutor::detect((pool, WINDOW_ROWS))?;
        let service = MissService::new((Arc::clone(&host.store), executor, WINDOW_ROWS));
        let report = RouteReport::new(WINDOW_ROWS);
        let setup = WindowSetup {
            context,
            card: experts.main(),
            peer: experts.link(),
            layout: service.layout(),
            report: &report,
            embedding: host.embedding.view(),
            limit,
            capacity: config.context,
        };
        let mut card = CardWindow::new((&setup, stream, families, weights))?;
        if config.graphs {
            card.capture()?;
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

        let prefix = (config.snapshots > 0)
            .then(|| -> Result<Prefix> {
                let size = (config.snapshots, config.layers);
                Ok(Prefix {
                    history: History::new((config.snapshots, config.context)),
                    snapshots: Snapshots::new((&host.pool, context, size))?,
                })
            })
            .transpose()?;

        Ok(Self {
            vision,
            images: Arc::default(),
            encoded: BTreeMap::new(),
            plan,
            card,
            experts,
            prompt,
            service,
            report,
            ngram: NgramStore::open((pack, config.ngram))?,
            limit: limit * 2,
            health: Health::Ready,
            sequence: 0,
            window: 0,
            position: 0,
            context: NgramContext::START,
            open: None,
            prefix,
            host: Arc::clone(host),
        })
    }

    /// What went where in the card's memory.
    #[must_use]
    pub fn plan(&self) -> &MemoryPlan {
        &self.plan
    }

    /// Tokens of context the engine has room for.
    #[must_use]
    pub fn context_limit(&self) -> usize {
        self.plan.context
    }

    /// Committed tokens of the sequence.
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    /// What happened to the experts so far.
    #[must_use]
    pub fn expert_counters(&self) -> ExpertSnapshot {
        ExpertSnapshot {
            card: self.experts.main().counters(),
            host: self.service.counters(),
            peer: self.experts.peer_counters(),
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

    /// Drops the sequence and starts an empty one. Returns its number, which later calls can be checked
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
        self.sequence += 1;
        self.position = 0;
        self.context = NgramContext::START;
        self.open = None;
        self.images = Arc::default();
        self.encoded.clear();
        if let Some(prefix) = &mut self.prefix {
            prefix.history.clear();
        }

        Ok(self.sequence)
    }

    /// Gives the sequence the images of its prompt. Starting a sequence forgets them.
    ///
    /// This has to come before any token, reused ones included. The same tokens with other images are another prompt, so whatever
    /// decides what can be reused has to see the images too, as [`Self::resume`] does.
    ///
    /// # Errors
    ///
    /// Fails if the sequence has tokens already, or there are images and they are not configured.
    pub fn set_images(&mut self, images: Arc<PromptImages>) -> Result<()> {
        if self.open.is_some() || self.position > 0 {
            return Err(DecodeError::Misuse(
                "the images of a prompt come before its first token",
            ));
        }

        self.check_images(&images)?;
        self.images = images;
        self.encoded.clear();
        Ok(())
    }

    /// Refuses images that nothing could encode.
    fn check_images(&self, images: &PromptImages) -> Result<()> {
        if self.vision.is_none() && !images.is_empty() {
            return Err(DecodeError::Misuse("images are not configured"));
        }

        Ok(())
    }

    /// The rotary positions of the next `rows` tokens, after those of the tokens before them.
    fn places(&self, rows: usize) -> Vec<[u32; 3]> {
        (self.position..self.position + rows + PLACES_BEFORE)
            .map(|shifted| match shifted.checked_sub(PLACES_BEFORE) {
                None => [NO_PLACE; 3],
                Some(index) => self
                    .images
                    .positions()
                    .at(index)
                    .map(|place| u32::try_from(place).unwrap_or(NO_PLACE)),
            })
            .collect()
    }

    /// Runs the images that have tokens in this range and are not encoded yet through the vision tower. It works in the
    /// ring, so no pass may be under way.
    fn encode_images(&mut self, range: &Range<usize>) -> Result<()> {
        self.encoded
            .retain(|index, _| self.images.images()[*index].span.end() > range.start);
        let images = Arc::clone(&self.images);
        let mut waiting: Vec<(usize, &PreparedImage)> = images
            .images()
            .iter()
            .enumerate()
            .filter(|(_, placed)| placed.span.first < range.end && placed.span.end() > range.start)
            .filter(|(index, _)| !self.encoded.contains_key(index))
            .map(|(index, placed)| (index, &*placed.image))
            .collect();
        while !waiting.is_empty() {
            let (Some(vision), Some(prompt)) = (&self.vision, &self.prompt) else {
                return Err(DecodeError::Misuse("images are not configured"));
            };
            let (buffer, offset, bytes) = prompt.ring_region(self.experts.main());
            let region = Region {
                buffer,
                offset,
                bytes,
            };
            let all: Vec<&PreparedImage> = waiting.iter().map(|(_, image)| *image).collect();
            let count = CardVision::batch((&all, bytes))?;
            let rows = vision
                .encode((region, &self.card.stream, (&all[..count], TOWER_LIMIT)))?
                .ok_or(DecodeError::Stuck(TOWER_LIMIT))?;
            let indexes = waiting.drain(..count).map(|(index, _)| index);
            self.encoded.extend(indexes.zip(rows));
        }

        Ok(())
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
        let usable = self
            .prefix
            .as_ref()
            .filter(|_| self.health == Health::Ready);
        let start = usable.map_or(Start::Cold, |prefix| {
            prefix.history.start((prompt, (&self.images, images)))
        });
        match (start, &mut self.prefix) {
            (Start::Live, Some(_)) => {}
            (Start::Point(point), Some(prefix)) => {
                // Until everything is back in place, the state belongs to no sequence.
                self.health = Health::Broken;
                self.card.stream.sync()?;
                prefix.snapshots.restore((&self.card, point))?;
                prefix.history.rewind(point);
                self.health = Health::Ready;
                self.position = point.position;
                self.context = NgramContext::after(&prompt[..point.position]);
            }
            _ => {
                self.begin_sequence()?;
                self.images = Arc::clone(images);
                return Ok(0);
            }
        }

        // A window that was never committed changed nothing.
        self.open = None;
        self.images = Arc::clone(images);
        self.encoded.clear();
        self.sequence += 1;
        Ok(self.position)
    }

    /// Whether prefix reuse is configured.
    #[must_use]
    pub fn reuses_prefixes(&self) -> bool {
        self.prefix.is_some()
    }

    /// Keeps a snapshot of the committed tokens, unless there is one or prefix reuse is off. If no slot is free, the
    /// least useful snapshot makes room for it.
    ///
    /// # Errors
    ///
    /// Fails if the sequence is lost, and if the driver refuses, which breaks the engine.
    pub fn take_snapshot(&mut self) -> Result<()> {
        self.check_health()?;
        let Some(prefix) = &mut self.prefix else {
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
        read_state((&self.card, self.position))
    }

    /// Takes over tokens that were committed.
    fn advance(&mut self, tokens: &[u32]) {
        for token in tokens {
            self.context = self.context.then(*token);
        }

        self.position += tokens.len();
        if let Some(prefix) = &mut self.prefix {
            prefix.history.commit(tokens);
        }
    }

    /// The number of the current sequence.
    #[must_use]
    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Starts reading the n-gram rows of tokens that may follow the committed ones, such as drafts. They
    /// may turn out wrong: that costs only the reads.
    ///
    /// # Errors
    ///
    /// Fails if a token is outside the vocabulary or the reader fails.
    pub fn prefetch(&mut self, tokens: &[u32]) -> Result<()> {
        let context = self.context;
        self.ngram.request(NgramWindow { context, tokens })?;
        Ok(())
    }

    /// Checks that a window may run now.
    fn check(&self, tokens: &[u32]) -> Result<()> {
        self.check_tokens((tokens, WINDOW_ROWS))
    }

    /// Checks that the sequence is intact.
    fn check_health(&self) -> Result<()> {
        match self.health {
            Health::Ready => Ok(()),
            Health::SequenceLost => Err(DecodeError::Misuse(
                "the sequence was lost to a failure: begin a new one",
            )),
            Health::Broken => Err(DecodeError::Broken),
        }
    }

    /// Checks that at most `limit` tokens may run now.
    fn check_tokens(&self, (tokens, limit): (&[u32], usize)) -> Result<()> {
        self.check_health()?;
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
        let needed = self.position + rows;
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

        let result = self.run((request, chosen));
        self.note_failure(result.as_ref().err());
        let output = result?;
        self.open = Some(request.tokens.to_vec());
        Ok(output)
    }

    /// Records what a failure leaves usable.
    fn note_failure(&mut self, error: Option<&DecodeError>) {
        self.health = match error {
            None => return,
            Some(
                DecodeError::Ngram(_)
                | DecodeError::NgramFault
                | DecodeError::Experts { .. }
                | DecodeError::Mailbox { .. }
                | DecodeError::NotFinite { .. }
                | DecodeError::Vision(
                    TowerError::Read(_) | TowerError::Tensor(..) | TowerError::Room(..),
                ),
            ) => Health::SequenceLost,
            Some(_) => Health::Broken,
        };
    }

    /// The next window number.
    fn next_window(&mut self) -> u32 {
        self.window = self.window.wrapping_add(1).max(1);
        self.window
    }

    /// The control words of a window.
    fn control(&self, request: &WindowRequest<'_>) -> Result<ControlWords> {
        let mut words = ControlWords {
            window: self.window,
            position: u32::try_from(self.position).map_err(|_| DecodeError::ContextFull {
                needed: self.position,
                context: self.plan.context,
            })?,
            tokens: [0; WINDOW_ROWS],
            uniforms: [0.0; WINDOW_ROWS],
            places: [[NO_PLACE; 3]; PLACES_BEFORE + WINDOW_ROWS],
        };
        words.tokens[..request.tokens.len()].copy_from_slice(request.tokens);
        for (word, place) in words
            .places
            .iter_mut()
            .zip(self.places(request.tokens.len()))
        {
            *word = place;
        }

        for (word, uniform) in words.uniforms.iter_mut().zip(request.uniforms) {
            *word = *uniform;
        }

        Ok(words)
    }

    /// Runs a checked window.
    fn run(
        &mut self,
        (request, chosen): (&WindowRequest<'_>, Option<(usize, usize)>),
    ) -> Result<WindowOutput> {
        let rows = request.tokens.len();
        let grams = NgramWindow {
            context: self.context,
            tokens: request.tokens,
        };
        let range = self.position..self.position + rows;
        self.encode_images(&range)?;
        let start = Instant::now();
        self.ngram.request(grams)?;
        self.card.rows.begin();
        self.service.warm_up();
        self.experts.begin_window(&self.card.stream)?;
        let prepared = Instant::now();
        let window = self.next_window();
        self.card.write_control(&self.control(request)?)?;
        self.experts
            .launch_peer((&self.card.stream, window, rows, None))?;
        let images = image_runs((&self.images, &self.encoded, &range));
        self.card.launch((rows, &images))?;
        if let Some((first, count)) = chosen {
            self.card.choose(HeadRows {
                first,
                count,
                sampling: request.sampling,
            })?;
        }

        let launched = Instant::now();
        // A failure is reported to the card as well, which then finishes the window with NaN.
        let delivered = self.ngram.collect((grams, &self.card.rows));
        let collected = Instant::now();
        let busy = self.service.counters().busy;
        let failure = self.serve(window)?;
        let served = Instant::now();
        let experts = self.service.counters().busy.saturating_sub(busy);
        let routes = self.report.read((self.card.routes(), rows))?;
        self.experts.end_window((&self.card.stream, routes, rows))?;
        delivered?;
        self.check_faults((window, failure))?;
        let tokens = match chosen {
            Some((first, count)) => self.read_tokens((first, count))?,
            None => Vec::new(),
        };
        let timing = WindowTiming {
            prepare: prepared - start,
            launch: launched - prepared,
            ngram: collected - launched,
            serve: served - collected,
            experts,
            finish: served.elapsed(),
        };
        Ok(WindowOutput { tokens, timing })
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
        self.check_tokens((request.tokens, size.pass))?;
        if let Some((sampling, _)) = &request.choose {
            sampling.check()?;
        }

        let result = self.run_prompt(request);
        if result.is_err() {
            // Layers may be at different positions, and copies may still be under way.
            if let Some(prompt) = &self.prompt {
                self.health = match prompt.drain(&self.card) {
                    Ok(()) => Health::SequenceLost,
                    Err(_) => Health::Broken,
                };
            }
        }

        if self.health == Health::SequenceLost {
            self.note_failure(result.as_ref().err());
        }

        let token = result?;
        self.advance(request.tokens);
        Ok(token)
    }

    /// Runs a checked pass.
    fn run_prompt(&mut self, request: &PromptRequest<'_>) -> Result<Option<u32>> {
        let rows = request.tokens.len();
        let range = self.position..self.position + rows;
        self.encode_images(&range)?;
        self.experts.begin_window(&self.card.stream)?;
        let window = self.next_window();
        let uniform = request.choose.map_or(0.0, |(_, uniform)| uniform);
        self.card.write_control(&self.control(&WindowRequest {
            tokens: &request.tokens[..1],
            choose: Choose::None,
            sampling: Sampling::GREEDY,
            uniforms: &[uniform],
        })?)?;
        let places = self.places(rows);
        let runs = image_runs((&self.images, &self.encoded, &range));
        let pass = Pass {
            places: &places,
            images: &runs,
            tokens: request.tokens,
            position: self.position,
            window,
            context: self.context,
        };
        let Some(prompt) = &mut self.prompt else {
            return Err(DecodeError::Misuse("the prompt path is not configured"));
        };
        let mut parts = PassParts {
            card: &self.card,
            experts: self.experts.main(),
            store: &self.host.store,
            ngram: &mut self.ngram,
        };
        prompt.launch((&mut parts, &pass))?;
        if let Some((sampling, _)) = request.choose {
            prompt.mix_last((&self.card, rows))?;
            self.card.choose(HeadRows {
                first: 0,
                count: 1,
                sampling,
            })?;
        }

        if !self.card.wait_idle(PASS_LIMIT)? {
            return Err(DecodeError::Stuck(PASS_LIMIT));
        }

        if prompt.is_missing_rows(rows) {
            return Err(DecodeError::NgramFault);
        }

        if prompt.fault(window).is_some() {
            return Err(DecodeError::Misuse("a prompt pass missed an expert"));
        }

        let (routes, rows) = prompt.routes(rows)?;
        self.experts.end_window((&self.card.stream, routes, rows))?;
        let Some(_) = request.choose else {
            return Ok(None);
        };
        Ok(self.read_tokens((0, 1))?.first().copied())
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
        let tokens = self.card.chosen(count)?;
        match tokens.iter().position(|token| *token == INVALID_TOKEN) {
            None => Ok(tokens),
            Some(index) => Err(DecodeError::NotFinite {
                row: first + index,
                position: self.position + first + index,
            }),
        }
    }

    /// Keeps the first `rows` tokens of the last window, and forgets the others as if they had never been
    /// run. 0 forgets all of them.
    ///
    /// # Errors
    ///
    /// Fails if there is no window to commit or it had fewer rows, and if the driver refuses.
    pub fn commit(&mut self, rows: usize) -> Result<()> {
        if self.health == Health::Broken {
            return Err(DecodeError::Broken);
        }

        let fits = self.open.as_ref().is_some_and(|open| rows <= open.len());
        if !fits {
            return Err(DecodeError::Misuse(
                "a commit needs a window with at least as many rows",
            ));
        }

        let committed = self.card.commit(rows);
        self.note_failure(committed.as_ref().err());
        committed?;
        let open = self.open.take().unwrap_or_default();
        self.advance(&open[..rows]);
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
        if row >= WINDOW_ROWS {
            return Err(DecodeError::WindowSize {
                rows: row + 1,
                limit: WINDOW_ROWS,
            });
        }

        self.card.logits(row)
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
        let streams = self.trace((tokens, inputs))?;
        self.health = healthy;
        self.open = Some(tokens.to_vec());
        Ok(streams)
    }

    /// Runs a checked window layer by layer, with a window number for each, so that no layer sees
    /// another's requests.
    fn trace(&mut self, (tokens, inputs): (&[u32], Option<&[Vec<u16>]>)) -> Result<Vec<Vec<u16>>> {
        let rows = tokens.len();
        let request = WindowRequest {
            tokens,
            choose: Choose::None,
            sampling: Sampling::GREEDY,
            uniforms: &[],
        };
        let grams = NgramWindow {
            context: self.context,
            tokens,
        };
        let range = self.position..self.position + rows;
        self.encode_images(&range)?;
        self.card.rows.begin();
        self.ngram.collect((grams, &self.card.rows))?;
        self.experts.begin_window(&self.card.stream)?;
        self.next_window();
        self.card.write_control(&self.control(&request)?)?;
        self.card.embed(rows)?;
        self.card
            .place_images(&image_runs((&self.images, &self.encoded, &range)))?;
        self.card.stream.sync()?;
        let mut streams = vec![self.card.streams(rows)?];
        for layer in 0..self.card.layers() {
            if let Some(inputs) = inputs {
                self.card.set_streams(&inputs[layer])?;
            }

            let window = self.next_window();
            self.card.write_control(&self.control(&request)?)?;
            self.service.warm_up();
            self.experts
                .launch_peer((&self.card.stream, window, rows, Some(layer)))?;
            self.card.layer((layer, rows, false))?;
            self.card.inject(rows)?;
            let failure = self.serve(window)?;
            self.check_faults((window, failure))?;
            streams.push(self.card.streams(rows)?);
        }

        self.card.mix((rows, false))?;
        self.card.stream.sync()?;
        let routes = self.report.read((self.card.routes(), rows))?;
        self.experts.end_window((&self.card.stream, routes, rows))?;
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
