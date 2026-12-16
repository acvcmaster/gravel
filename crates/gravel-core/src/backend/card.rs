//! The engine on its thread: loading, and the [`Runner`] over it.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use gravel_cpu::{ExpertError, KernelVariant};
use gravel_kernels::moe::SLOT_STRIDE;
use gravel_kernels::moe::peer::ReplyForm;
use gravel_metrics::{
    CacheResult, DraftPosition, Drafter, GpuId, HistogramSnapshot, NgramPlace, Registry, Table,
    Tier, TierPlacement, VramPurpose, format_placement, units,
};
use gravel_model::geometry::EXPERTS_TOTAL;
use gravel_model::pack::Pack;
use gravel_model::recipe::Runtime;
use gravel_sys::direct_io::{DirectIoError, ensure_not_rotational};

use super::RequestSettings;
use super::worker::Runner;
use crate::decode::{
    DecodeError, Engine, EngineConfig, Finish, Generation, GenerationOptions, HostRequest,
    HostWeights, Step, open_card, plan_cards,
};
use crate::draft::{DraftCounters, DrafterKind};
use crate::experts::counters::ExpertSnapshot;
use crate::experts::peer::PeerConfig;
use crate::experts::placement::Shares;
use crate::experts::store::ExpertShare;
use crate::ngram::{LATENCY_BOUNDS, LatencySnapshot, NgramSnapshot, NgramStore, TablePlace};
use crate::ram::{ExpertRam, RamPlan, RamRequest};
use crate::vision::PromptImages;

/// What the weights of the vision tower take in the pack, for a warning.
const VISION_GIB: f64 = 0.83;

/// How to run the model in this process. `gravel-settings` makes it of the settings, and has all of their defaults.
#[derive(Clone, Debug)]
pub struct CardOptions {
    /// The pack.
    pub pack: PathBuf,
    /// The CUDA ordinal of the card, or `None` to run on the CPU alone: see [`crate::cpu`].
    pub card: Option<u32>,
    /// A second card for experts.
    pub peer: Option<PeerOptions>,
    /// How to run the card, without its peer, which is the field above.
    pub engine: EngineConfig,
    /// RAM that must stay available when everything is loaded. The n-gram cache is taken out of it, up to its default size.
    pub keep_free: u64,
    /// How much RAM the routed experts may take; the rest are read from the SSD.
    pub expert_ram: ExpertRam,
    /// Threads that read the pack.
    pub readers: usize,
    /// How requests are treated.
    pub requests: RequestSettings,
}

/// How to use a second card. See [`PeerConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerOptions {
    /// The CUDA ordinal of the card.
    pub card: u32,
    /// The share of the experts on each card. Without it the main card is filled first, then this one.
    pub shares: Option<Shares>,
    /// Bytes of the card to leave free.
    pub reserve: usize,
    /// How long the main card waits for a layer before it asks the CPU.
    pub deadline: Duration,
    /// What the card sends back.
    pub form: ReplyForm,
}

/// Why peer mode is refused with an AMD card on either side (`docs/spec/amd.md`).
const AMD_PEER: &str = "peer mode (--peer) is not available with AMD cards: across vendors the cards share no memory, and two AMD \
     cards have not been run together";

impl PeerOptions {
    /// Creates the context of the card, for the engine.
    ///
    /// # Errors
    ///
    /// Fails if the card does not exist or the driver refuses.
    pub fn open(&self) -> Result<PeerConfig, DecodeError> {
        let context = open_card(self.card)?;
        if context.vendor() == gravel_sys::cuda::Vendor::Amd {
            return Err(DecodeError::Misuse(AMD_PEER));
        }

        Ok(PeerConfig {
            context,
            shares: self.shares,
            reserve: self.reserve,
            deadline: self.deadline,
            form: self.form,
            pass_tokens: PeerConfig::PASS_TOKENS,
        })
    }
}

impl CardOptions {
    /// What all of it takes of the RAM.
    #[must_use]
    pub fn ram(&self) -> RamRequest {
        let engine = &self.engine;
        let images = self.requests.images.filter(|_| engine.vision);
        RamRequest {
            experts: self.expert_ram,
            layers: engine.layers,
            snapshots: engine.snapshots * engine.sequences,
            ngram: engine.ngram,
            drafter: engine.drafter_bytes().host as u64,
            images: images.map_or(0, |limits| limits.ram_bytes()),
            keep_free: self.keep_free,
        }
    }
}

/// What to warn about if the pack is on a rotational disk, or on one that cannot be identified. While the model runs, only
/// n-gram rows and the weights for images are read from it. The n-gram store refuses such a disk for itself.
fn disk_warning((checked, engine): (Result<(), DirectIoError>, &EngineConfig)) -> Option<String> {
    let error = checked.err()?;
    if engine.ngram.table == TablePlace::Ssd {
        return None;
    }

    let images = if engine.vision {
        format!(
            ", and so is every request with new images: each reads {VISION_GIB} GiB of weights from it, which takes seconds \
             unless they are in the page cache, and everybody else waits"
        )
    } else {
        String::new()
    };
    Some(format!(
        "{error}. The table is in RAM, so the pack may be there, but the start is slow{images}"
    ))
}

/// Logs each line of a table as a record of its own, so that every row has the log's prefix.
fn log_table(table: &Table) {
    for line in table.lines() {
        tracing::info!("{line}");
    }
}

/// Bytes for a sentence, in which none are "nothing".
fn amount(bytes: u64) -> String {
    match bytes {
        0 => "nothing".to_owned(),
        _ => units::bytes(bytes),
    }
}

/// The line that says what the RAM plan pins, given the snapshots of prefix reuse it is for.
fn pinned_line((ram, snapshots): (&RamPlan, usize)) -> String {
    let reuse = match snapshots {
        0 => "prefix reuse".to_owned(),
        1 => "1 snapshot of prefix reuse".to_owned(),
        many => format!("{} snapshots of prefix reuse", units::count(many as u64)),
    };
    let weights = match ram.share {
        ExpertShare::All => "the experts and the embedding",
        ExpertShare::Cached(_) => "the embedding and the staging of experts",
    };
    format!(
        "RAM pinned: {} for {weights}, {} for {reuse}, {} for the drafter",
        amount(ram.pinned() - ram.snapshots - ram.drafter),
        amount(ram.snapshots),
        amount(ram.drafter)
    )
}

/// The line that says how many experts the RAM holds, and where the others are.
#[expect(clippy::cast_precision_loss, reason = "a share for display")]
fn experts_line(ram: &RamPlan) -> String {
    match ram.share {
        ExpertShare::All => format!(
            "experts in RAM: all {}, {}, pinned",
            units::count(ram.experts as u64),
            units::bytes(ExpertShare::All.bytes(ram.experts / 256) as u64)
        ),
        ExpertShare::Cached(places) => format!(
            "experts in RAM: {} of {} ({:.1}%), {}, not pinned, the hottest by a decayed count; the other {} are read from \
             the SSD when needed (--expert-ram {})",
            units::count(places as u64),
            units::count(ram.experts as u64),
            places as f64 * 100.0 / ram.experts as f64,
            units::bytes(ExpertShare::Cached(places).bytes(0) as u64),
            units::count((ram.experts - places) as u64),
            match ram.asked {
                ExpertRam::Auto => "auto".to_owned(),
                ExpertRam::All => "all".to_owned(),
                ExpertRam::Bytes(bytes) => units::bytes(bytes),
            }
        ),
    }
}

/// The line that says where the n-gram table is read from, given the cache of the SSD and the RAM plan.
fn ngram_line((table, cache, ram): (TablePlace, usize, &RamPlan)) -> String {
    match table {
        TablePlace::Ssd => format!(
            "n-gram table: read from the SSD, with {} of cache",
            units::bytes(cache as u64)
        ),
        TablePlace::Ram => format!(
            "n-gram table: in RAM, {}, not pinned",
            units::bytes(ram.table)
        ),
    }
}

/// The name of a tier in the placement table, with the CUDA ordinals of the main card and of the peer.
fn tier_name((tier, (card, peer)): (Tier, (u32, Option<u32>))) -> String {
    match (tier, peer) {
        (Tier::Main, _) => format!("card {card} (main)"),
        (Tier::Peer, Some(peer)) => format!("card {peer} (peer)"),
        (Tier::Peer, None) => "peer".to_owned(),
        (Tier::Ram, _) => "RAM".to_owned(),
    }
}

/// The engine and the sequence in each of its slots.
pub struct CardRunner {
    /// The sequences.
    generations: Vec<Option<Generation>>,
    /// The engine.
    engine: Engine,
    /// The card, for its metrics.
    card: u32,
    /// The second card.
    peer: Option<u32>,
    /// The expert counters published last.
    experts: ExpertSnapshot,
    /// The n-gram counters published last.
    ngram: NgramSnapshot,
    /// The draft counters published last.
    drafts: DraftCounters,
    /// RAM that is pinned.
    pinned: usize,
    /// Where the n-gram table is.
    table: TablePlace,
}

/// Converts a size or count for a gauge.
fn gauge(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

/// The reads between two moments, for the exported histogram, whose buckets are the same.
fn reads_since((now, before): (&LatencySnapshot, &LatencySnapshot)) -> HistogramSnapshot {
    let snapshot = |latency: &LatencySnapshot| HistogramSnapshot {
        bounds: &LATENCY_BOUNDS,
        counts: latency.counts.to_vec(),
        sum: latency.sum_nanos,
    };
    snapshot(now).since(&snapshot(before))
}

impl CardRunner {
    /// Loads the model. This pins the calling thread, which then has to run it.
    ///
    /// # Errors
    ///
    /// Fails if the model does not fit or the CPU is unsuitable, with the numbers, and reports any
    /// failure of the pack, the drive or the driver.
    pub fn load((options, pack): (&CardOptions, &Pack)) -> Result<Self, DecodeError> {
        // Everything that can be refused is refused before 18 GB are read. The engine finds out again when it loads.
        if let Some(reason) = pack.recipe().refusal(Runtime::NvidiaCard) {
            return Err(DecodeError::WrongRecipe(reason));
        }

        options.engine.check()?;
        let cpus = options.engine.cpus.resolve()?;
        if !KernelVariant::BASELINE.is_supported() {
            return Err(ExpertError::Unsupported(KernelVariant::BASELINE).into());
        }

        let request = options.ram();
        let ram = RamPlan::resolve(&request)?;
        NgramStore::probe((pack, options.engine.ngram))?;
        if ram.share != ExpertShare::All {
            // The experts that are not in RAM are read from the pack while the model runs.
            ensure_not_rotational(pack.path()).map_err(|error| {
                DecodeError::Store(crate::experts::cache::CacheError::Disk(error).into())
            })?;
        }

        let card = options
            .card
            .ok_or(DecodeError::Misuse("the CPU mode has no card"))?;
        let context = open_card(card).map_err(|error| match error {
            DecodeError::Cuda(source) => DecodeError::NoCard { card, source },
            other => other,
        })?;
        if options.peer.is_some() && context.vendor() == gravel_sys::cuda::Vendor::Amd {
            return Err(DecodeError::Misuse(AMD_PEER));
        }

        let peer = options.peer.as_ref().map(PeerOptions::open).transpose()?;
        let config = EngineConfig {
            peer,
            ..options.engine.clone()
        };
        plan_cards((&context, &config))?;

        let main_card = format!("card {card}, {}", context.device().name()?);
        tracing::info!("loading the model on {main_card}");
        let peer_card = match &config.peer {
            Some(peer) => Some(format!(
                "card {}, {}",
                peer.context.device().ordinal(),
                peer.context.device().name()?
            )),
            None => None,
        };
        if let Some(peer_card) = &peer_card {
            tracing::info!("running experts on {peer_card} too");
        }

        tracing::info!(
            "windows and missed experts run on CPUs {}, swaps on {}",
            units::cpus(&cpus.pool),
            units::cpus(&cpus.swap)
        );

        let checked = ensure_not_rotational(pack.path());
        if let Some(warning) = disk_warning((checked, &config)) {
            tracing::warn!("{warning}");
        }

        tracing::info!("{}", experts_line(&ram));
        let host = Arc::new(HostWeights::load_with((
            &HostRequest {
                pack,
                context: &context,
                keep_free: ram.needed() - ram.weights - ram.snapshots,
                threads: options.readers,
                layers: config.layers,
                snapshots: request.snapshots,
            },
            ram.share,
        ))?);
        let engine = Engine::load((&context, pack, &host, &config))?;
        log_table(&engine.plan().table(&main_card));
        if let (Some(memory), Some(peer_card)) = (engine.peer_memory(), &peer_card) {
            log_table(&memory.table(peer_card));
        }

        tracing::info!("{}", pinned_line((&ram, request.snapshots)));
        tracing::info!(
            "{}",
            ngram_line((config.ngram.table, config.ngram.cache_bytes, &ram))
        );

        let pinned = ram.pinned();
        Ok(Self {
            generations: (0..engine.slots()).map(|_| None).collect(),
            experts: engine.expert_counters(),
            ngram: engine.ngram_counters().snapshot(),
            drafts: engine.draft_counters(),
            pinned: usize::try_from(pinned).unwrap_or(usize::MAX),
            table: config.ngram.table,
            engine,
            card,
            peer: options.peer.map(|peer| peer.card),
        })
    }

    /// Tokens of context.
    #[must_use]
    pub fn context(&self) -> usize {
        self.engine.context_limit()
    }

    /// Publishes what stays the same: the placement and the memory plan.
    #[expect(clippy::cast_precision_loss, reason = "a share for display")]
    pub fn publish_plan(&self, metrics: &Registry) {
        let plan = self.engine.plan();
        let counters = self.engine.expert_counters();
        let count = |capacity: u64| usize::try_from(capacity).unwrap_or(usize::MAX);
        let main = count(counters.card.capacity);
        let peer = counters.peer.map(|peer| count(peer.card.capacity));
        let on_cards = main.saturating_add(peer.unwrap_or(0));
        let tiers: Vec<TierPlacement> = [
            Some((Tier::Main, main)),
            peer.map(|peer| (Tier::Peer, peer)),
            Some((Tier::Ram, EXPERTS_TOTAL.saturating_sub(on_cards))),
        ]
        .into_iter()
        .flatten()
        .map(|(tier, experts)| TierPlacement {
            tier,
            percent: experts as f64 * 100.0 / EXPERTS_TOTAL as f64,
            experts: gauge(experts),
            bytes: gauge(experts.saturating_mul(SLOT_STRIDE)),
        })
        .collect();
        for tier in &tiers {
            metrics.record_placement(tier);
        }

        let named: Vec<(String, TierPlacement)> = tiers
            .iter()
            .map(|tier| (tier_name((tier.tier, (self.card, self.peer))), *tier))
            .collect();
        log_table(&format_placement(&named));

        let gpu = GpuId::new(usize::try_from(self.card).unwrap_or(usize::MAX));
        for (purpose, bytes) in [
            (VramPurpose::Dense, plan.dense),
            (VramPurpose::Experts, plan.slots * SLOT_STRIDE),
            (VramPurpose::Scratch, plan.state + plan.window + plan.prompt),
            (VramPurpose::Kv, plan.kv),
            (VramPurpose::Drafter, plan.drafter),
        ] {
            metrics.record_vram(((gpu, purpose), gauge(bytes)));
        }

        // Shows the predicted copies at 0 before the first request, as the swaps are.
        metrics.count_predictions((gpu, [0, 0]));

        if let (Some(card), Some(bytes)) = (self.peer, self.engine.peer_bytes()) {
            let gpu = GpuId::new(usize::try_from(card).unwrap_or(usize::MAX));
            metrics.record_vram(((gpu, VramPurpose::Experts), gauge(bytes)));
        }

        metrics.record_ngram_place(match self.table {
            TablePlace::Ssd => NgramPlace::Ssd,
            TablePlace::Ram => NgramPlace::Ram,
        });
        metrics.memory.pinned_ram.set(gauge(self.pinned));
        let in_ram = counters.ram.map_or(EXPERTS_TOTAL, |ram| {
            usize::try_from(ram.places).unwrap_or(usize::MAX)
        });
        metrics.experts.ram_experts.set(gauge(in_ram));
        metrics
            .memory
            .kv_cells_total
            .set(gauge(plan.context * plan.sequences));
        metrics.pipeline.slots_total.set(gauge(plan.sequences));
    }

    /// Publishes what drafts did since the last time.
    fn publish_drafts(&mut self, metrics: &Registry) {
        let label = match self.engine.drafter() {
            None => return,
            Some(DrafterKind::Dflash2) => Drafter::Dflash2,
            Some(DrafterKind::Mtp) => Drafter::Mtp,
        };
        let now = self.engine.draft_counters();
        let before = std::mem::replace(&mut self.drafts, now);
        let drafting = &metrics.drafting;
        for position in 0..now.proposed.len() {
            let at = (label, DraftPosition::new(position));
            let proposed = now.proposed[position] - before.proposed[position];
            drafting.proposed.get(at).add(proposed);
            let kept = now.kept[position] - before.kept[position];
            drafting.accepted.get(at).add(kept);
        }

        drafting
            .windows
            .get(label)
            .add(now.windows - before.windows);
    }

    /// Runs the next part of a slot's prompt, or its next token if there is none, with nothing else in the window.
    fn alone(&mut self, (slot, others_wait): (usize, bool)) -> Result<Step, DecodeError> {
        let Self {
            generations,
            engine,
            ..
        } = self;
        let generation = generations
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or(DecodeError::Misuse("no sequence was started"))?;
        engine.select(slot)?;
        let fed = generation.feed_part((engine, others_wait))?.unwrap_or(0);
        // The last part of a prompt chooses the first token, which then comes without a window.
        let token = match generation.left() {
            0 => generation.next_token(engine)?,
            _ => None,
        };
        // A drafted token may have come with the one before it, without a window.
        let rows = if fed > 0 { fed } else { generation.last_rows() };
        Ok(Step { rows, fed, token })
    }
}

impl Runner for CardRunner {
    fn slots(&self) -> usize {
        self.generations.len()
    }

    fn reusable(&self, start: (usize, &[u32], &PromptImages)) -> usize {
        self.engine.reusable(start)
    }

    fn begin(
        &mut self,
        (slot, prompt, options): (usize, &[u32], GenerationOptions),
    ) -> Result<usize, DecodeError> {
        self.generations[slot] = None;
        self.engine.select(slot)?;
        let generation = Generation::begin((&mut self.engine, prompt, options))?;
        Ok(self.generations[slot].insert(generation).reused())
    }

    fn needs_pass(&self, slot: usize) -> bool {
        self.generations[slot]
            .as_ref()
            .is_some_and(|generation| generation.needs_pass(&self.engine))
    }

    fn pass(&mut self, pass: (usize, bool)) -> Result<Step, DecodeError> {
        self.alone(pass)
    }

    fn step(&mut self, slots: &[usize]) -> Vec<Result<Step, DecodeError>> {
        if self.generations.len() == 1 {
            return slots
                .iter()
                .map(|slot| self.alone((*slot, false)))
                .collect();
        }

        let mut taken: Vec<(usize, Generation)> = slots
            .iter()
            .filter_map(|slot| Some((*slot, self.generations[*slot].take()?)))
            .collect();
        let mut together: Vec<(usize, &mut Generation)> = taken
            .iter_mut()
            .map(|(slot, generation)| (*slot, generation))
            .collect();
        let results = Generation::step_together((&mut self.engine, &mut together));
        for (slot, generation) in taken {
            self.generations[slot] = Some(generation);
        }

        results
    }

    fn force(&mut self, (slot, token): (usize, u32)) {
        if let Some(generation) = &mut self.generations[slot] {
            generation.force(token);
        }
    }

    fn replace(&mut self, (slot, token): (usize, u32)) {
        if let Some(generation) = &mut self.generations[slot] {
            generation.replace(token);
        }
    }

    fn finish(&self, slot: usize) -> Option<Finish> {
        self.generations[slot].as_ref().and_then(Generation::finish)
    }

    fn end(&mut self, slot: usize) {
        self.generations[slot] = None;
        self.engine.release_images(slot);
    }

    fn publish(&mut self, metrics: &Registry) {
        let now = self.engine.expert_counters();
        let before = std::mem::replace(&mut self.experts, now);
        let experts = &metrics.experts;
        let main = now
            .card_evaluations()
            .saturating_sub(before.card_evaluations());
        experts.hits.get(Tier::Main).add(main);
        experts
            .hits
            .get(Tier::Ram)
            .add(now.host.evaluations - before.host.evaluations);
        if let (Some(now), Some(before)) = (now.peer, before.peer) {
            experts
                .hits
                .get(Tier::Peer)
                .add(now.evaluations - before.evaluations);
            experts
                .swaps
                .add(now.card.copies_landed - before.card.copies_landed);
            experts
                .bytes_moved
                .get(Tier::Peer)
                .add(now.card.copied_bytes - before.card.copied_bytes);
            experts
                .deadline_misses
                .add(now.deadline_misses - before.deadline_misses);
            for round_trip in self.engine.take_round_trips() {
                experts.peer_round_trip.observe_duration(round_trip);
            }
        }

        experts
            .swaps
            .add(now.card.copies_landed - before.card.copies_landed);
        experts
            .bytes_moved
            .get(Tier::Main)
            .add(now.card.copied_bytes - before.card.copied_bytes);
        if let (Some(now), Some(before)) = (now.ram, before.ram) {
            experts
                .ram_lookups
                .get(CacheResult::Hit)
                .add(now.hits - before.hits);
            experts
                .ram_lookups
                .get(CacheResult::Miss)
                .add(now.misses - before.misses);
            experts.ssd_reads.add(
                (now.reads + now.direct_reads).saturating_sub(before.reads + before.direct_reads),
            );
            experts.ssd_read_bytes.add(now.bytes - before.bytes);
            experts.prefetches.add(now.prefetched - before.prefetched);
            experts
                .prefetch_hits
                .add(now.prefetch_hits - before.prefetch_hits);
        }

        // Only the main card predicts (docs/spec/expert-prediction.md), so the second card has no such series.
        metrics.count_predictions((
            GpuId::new(usize::try_from(self.card).unwrap_or(usize::MAX)),
            [
                now.card.copies_predicted - before.card.copies_predicted,
                now.card.copies_predicted_used - before.card.copies_predicted_used,
            ],
        ));

        let now = self.engine.ngram_counters().snapshot();
        let before = std::mem::replace(&mut self.ngram, now);
        let ngram = &metrics.ngram;
        ngram.reads.add(now.reads - before.reads);
        ngram
            .queue_depth
            .set(i64::try_from(now.in_flight).unwrap_or(i64::MAX));
        let latency = reads_since((&now.read_latency, &before.read_latency));
        // The test below keeps the bounds the same.
        let _ = ngram.read_latency.absorb(&latency);
        ngram
            .cache_lookups
            .get(CacheResult::Hit)
            .add(now.row_hits - before.row_hits);
        ngram
            .cache_lookups
            .get(CacheResult::Miss)
            .add(now.row_misses - before.row_misses);
        self.publish_drafts(metrics);
        metrics
            .memory
            .kv_cells_used
            .set(gauge(self.engine.committed()));
    }
}

#[cfg(test)]
mod tests {
    mod disk_warning {
        use super::super::{DirectIoError, EngineConfig, TablePlace, disk_warning};

        /// What is said about a rotational disk.
        fn warning((table, vision): (TablePlace, bool)) -> Option<String> {
            let mut config = EngineConfig::new(4096);
            config.ngram.table = table;
            config.vision = vision;
            let rotational = DirectIoError::Rotational {
                path: "p".into(),
                device: "sdx".to_owned(),
            };
            assert_eq!(disk_warning((Ok(()), &config)), None);
            disk_warning((Err(rotational), &config))
        }

        #[test]
        fn says_what_images_cost_if_the_table_is_in_ram() {
            let images = warning((TablePlace::Ram, true)).unwrap();
            assert!(
                images.contains("sdx") && images.contains("0.83 GiB") && images.contains("waits"),
                "{images}"
            );
            let text = warning((TablePlace::Ram, false)).unwrap();
            assert!(!text.contains("images"), "{text}");
            // The n-gram store refuses the disk.
            assert_eq!(warning((TablePlace::Ssd, true)), None);
        }
    }

    mod reads_since {
        use std::time::Duration;

        use gravel_metrics::Registry;

        use super::super::{LATENCY_BOUNDS, reads_since};
        use crate::ngram::LatencySnapshot;

        #[test]
        fn reaches_the_exported_histogram_bucket_for_bucket() {
            let mut before = LatencySnapshot::default();
            before.counts[3] = 2;
            before.sum_nanos = 130_000;
            let mut now = before;
            now.counts[3] += 1;
            now.counts[LATENCY_BOUNDS.len()] += 1;
            now.sum_nanos += 70_000 + 200_000_000;

            let exported = Registry::new().ngram.read_latency;
            assert!(exported.absorb(&reads_since((&now, &before))));
            let observed = Registry::new().ngram.read_latency;
            observed.observe_duration(Duration::from_micros(70));
            observed.observe_duration(Duration::from_millis(200));
            assert_eq!(exported.snapshot(), observed.snapshot());
        }
    }

    /// The RAM plan of a start with two cards and a drafter, from the bytes it logged.
    fn ram() -> crate::ram::RamPlan {
        crate::ram::RamPlan {
            share: crate::experts::store::ExpertShare::All,
            asked: crate::ram::ExpertRam::Auto,
            experts: 10_240,
            weights: 19_178_455_040,
            snapshots: 260_046_848,
            table: 0,
            cache: 0,
            drafter: 0,
            images: 0,
            keep_free: 0,
        }
    }

    mod pinned_line {
        use super::super::pinned_line;
        use super::ram;

        #[test]
        fn says_what_is_pinned_in_binary_units() {
            assert_eq!(
                pinned_line((&ram(), 4)),
                "RAM pinned: 17.9 GiB for the experts and the embedding, 248.0 MiB for 4 snapshots of prefix reuse, \
                 nothing for the drafter"
            );
        }

        #[test]
        fn says_nothing_for_prefix_reuse_without_snapshots() {
            let plan = crate::ram::RamPlan {
                snapshots: 0,
                drafter: 300 << 20,
                ..ram()
            };
            let line = pinned_line((&plan, 0));
            assert!(
                line.ends_with("nothing for prefix reuse, 300.0 MiB for the drafter"),
                "{line}"
            );
            assert!(pinned_line((&ram(), 1)).contains("for 1 snapshot of prefix reuse"));
        }
    }

    mod experts_line {
        use super::super::{ExpertShare, experts_line};
        use super::ram;

        #[test]
        fn says_how_many_experts_are_in_ram_and_where_the_rest_are() {
            assert!(experts_line(&ram()).starts_with("experts in RAM: all 10,240, "));
            let cached = ram().with_share(ExpertShare::Cached(2_560));
            let line = experts_line(&cached);
            assert!(
                line.starts_with("experts in RAM: 2,560 of 10,240 (25.0%), 4.2 GiB, not pinned")
                    && line.contains("the other 7,680 are read from the SSD"),
                "{line}"
            );
            let pinned = super::super::pinned_line((&cached, 4));
            assert!(
                pinned.contains("for the embedding and the staging of experts"),
                "{pinned}"
            );
        }
    }

    mod ngram_line {
        use super::super::{TablePlace, ngram_line};
        use super::ram;

        #[test]
        fn gives_the_cache_on_the_ssd_and_the_size_in_ram() {
            assert_eq!(
                ngram_line((TablePlace::Ssd, 268_435_456, &ram())),
                "n-gram table: read from the SSD, with 256.0 MiB of cache"
            );
            let plan = crate::ram::RamPlan {
                table: 20_500_000_000,
                ..ram()
            };
            assert_eq!(
                ngram_line((TablePlace::Ram, 268_435_456, &plan)),
                "n-gram table: in RAM, 19.1 GiB, not pinned"
            );
        }
    }

    mod tier_name {
        use super::super::{Tier, tier_name};

        #[test]
        fn names_both_cards_alike() {
            let both = (0, Some(1));
            assert_eq!(tier_name((Tier::Main, both)), "card 0 (main)");
            assert_eq!(tier_name((Tier::Peer, both)), "card 1 (peer)");
            assert_eq!(tier_name((Tier::Ram, both)), "RAM");
            assert_eq!(tier_name((Tier::Main, (2, None))), "card 2 (main)");
        }
    }
}
