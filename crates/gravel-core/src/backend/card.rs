//! The engine on its thread: loading, and the [`Runner`] over it.

use std::path::PathBuf;
use std::sync::Arc;

use gravel_cpu::{ExpertError, KernelVariant, Topology};
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::moe::SLOT_STRIDE;
use gravel_metrics::{
    CacheResult, DraftPosition, Drafter, GpuId, HistogramSnapshot, Registry, Tier, TierPlacement,
    VramPurpose, format_placement,
};
use gravel_model::geometry::{EXPERTS_TOTAL, LAYERS};
use gravel_model::pack::Pack;

use super::worker::Runner;
use crate::decode::{
    DecodeError, Engine, EngineConfig, Finish, Generation, GenerationOptions, HostRequest,
    HostWeights, PromptSize, Step, open_card,
};
use crate::draft::{DraftConfig, DraftCounters, DrafterKind};
use crate::experts::counters::ExpertSnapshot;
use crate::experts::peer::PeerConfig;
use crate::experts::placement::Shares;
use crate::ngram::{LATENCY_BOUNDS, LatencySnapshot, NgramSnapshot};
use crate::vision::PromptImages;

/// RAM to leave available when everything is pinned. The n-gram cache, 256 MiB, is taken out of it afterwards, and
/// with 1 GiB here the development machine swapped. Not measured further.
pub(crate) const KEEP_FREE: u64 = 2 << 30;
/// Snapshots for prefix reuse, 64.5 MB each. One is where the last turn began, one where the turn before did, and
/// two are spread over the rest, for a conversation that shares only its start. More would mostly save parts of
/// long prompts that are rarely left in the middle. Reasoned, not measured.
pub(crate) const SNAPSHOTS: usize = 4;
/// Snapshots for each slot if there are several: where the last turn began, and one before it. Fewer, because they are
/// pinned RAM for every slot, 129 MB each. Reasoned, not measured.
const SNAPSHOTS_OF_MANY: usize = 2;
/// Threads that read the pack.
const READERS: usize = 6;

/// Snapshots for each of some slots.
const fn snapshots_of(slots: usize) -> usize {
    if slots > 1 {
        SNAPSHOTS_OF_MANY
    } else {
        SNAPSHOTS
    }
}

/// How long prompts run. Measured on the 5070 with int8 weights (`docs/spec/prompt-path.md`).
const PROMPT: PromptSize = PromptSize {
    chunk: 512,
    pass: 4096,
    ring: 288,
    shortest: 320,
};

/// How to run the model in this process.
#[derive(Clone, Debug)]
pub struct CardOptions {
    /// The pack.
    pub pack: PathBuf,
    /// The CUDA ordinal of the card.
    pub card: u32,
    /// A second card for experts.
    pub peer: Option<PeerOptions>,
    /// Tokens of context of each request.
    pub context: usize,
    /// Requests that can run at once, 1 to 8. Each takes the memory of a whole context.
    pub slots: usize,
    /// How dense weights are stored.
    pub format: WeightFormat,
    /// The drafter, or none.
    pub drafter: Option<DrafterKind>,
}

/// How to use a second card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerOptions {
    /// The CUDA ordinal of the card.
    pub card: u32,
    /// The share of the experts on each card. Without it the main card is filled first, then this one.
    pub shares: Option<Shares>,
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
    /// RAM that the drafter pinned.
    drafter_host: usize,
}

/// How the engine runs with a format, a context and a number of slots. `gravel doctor` plans with it too.
pub(crate) fn engine_config(
    (format, context, slots): (WeightFormat, usize, usize),
) -> EngineConfig {
    EngineConfig {
        format,
        sequences: slots,
        prompt: Some(PROMPT),
        vision: true,
        snapshots: snapshots_of(slots),
        ..EngineConfig::new(context)
    }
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
        // Refuse an unsuitable CPU before 18 GB are read. The engine detects the layout again when it loads.
        Topology::detect()?;
        if !KernelVariant::Avx2.is_supported() {
            return Err(ExpertError::Unsupported(KernelVariant::Avx2).into());
        }

        let context = open_card(options.card)?;
        tracing::info!(
            "loading the model on card {}, {}",
            options.card,
            context.device().name()?
        );
        let peer = options
            .peer
            .map(|peer| -> Result<PeerConfig, DecodeError> {
                let context = open_card(peer.card)?;
                tracing::info!(
                    "running experts on card {} too, {}",
                    peer.card,
                    context.device().name()?
                );
                Ok(PeerConfig {
                    shares: peer.shares,
                    ..PeerConfig::new(context)
                })
            })
            .transpose()?;
        let config = EngineConfig {
            peer,
            drafter: options.drafter.map(DraftConfig::new),
            ..engine_config((options.format, options.context, options.slots))
        };
        // Before 18 GB are read.
        config.check_drafter()?;
        if config.drafter.is_some() {
            tracing::info!(
                "drafting is on, except for requests with an image in their conversation"
            );
        }

        let drafter_host = config.drafter_bytes().host;
        let snapshots = snapshots_of(options.slots);
        let host = Arc::new(HostWeights::load(&HostRequest {
            pack,
            context: &context,
            keep_free: KEEP_FREE + drafter_host as u64,
            threads: READERS,
            layers: LAYERS,
            snapshots: snapshots * options.slots,
        })?);
        let engine = Engine::load((&context, pack, &host, &config))?;
        tracing::info!("{}", engine.plan());
        tracing::info!(
            "{} B of RAM are pinned for the experts and the embedding, and {} B for {} snapshots of prefix reuse",
            HostWeights::bytes(LAYERS),
            options.slots * HostWeights::snapshot_bytes((snapshots, LAYERS)),
            snapshots * options.slots
        );
        Ok(Self {
            generations: (0..engine.slots()).map(|_| None).collect(),
            experts: engine.expert_counters(),
            ngram: engine.ngram_counters().snapshot(),
            drafts: engine.draft_counters(),
            drafter_host,
            engine,
            card: options.card,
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

        tracing::info!("{}", format_placement(&tiers));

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

        if let (Some(card), Some(bytes)) = (self.peer, self.engine.peer_bytes()) {
            let gpu = GpuId::new(usize::try_from(card).unwrap_or(usize::MAX));
            metrics.record_vram(((gpu, VramPurpose::Experts), gauge(bytes)));
        }

        let slots = self.generations.len();
        let snapshots = slots * HostWeights::snapshot_bytes((snapshots_of(slots), LAYERS));
        let pinned = HostWeights::bytes(LAYERS) + snapshots + self.drafter_host;
        metrics.memory.pinned_ram.set(gauge(pinned));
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
        if self.engine.drafter().is_some() && !options.images.is_empty() {
            tracing::info!(
                "this request runs without drafts, because its conversation has images: {}",
                options.images.images().len()
            );
        }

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
}
