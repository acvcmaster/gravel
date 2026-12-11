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
    HostWeights, PromptSize, open_card,
};
use crate::draft::{DraftConfig, DraftCounters, DrafterKind};
use crate::experts::counters::ExpertSnapshot;
use crate::experts::peer::PeerConfig;
use crate::experts::placement::Shares;
use crate::ngram::{LATENCY_BOUNDS, LatencySnapshot, NgramSnapshot};

/// RAM to leave available when everything is pinned. The n-gram cache, 256 MiB, is taken out of it afterwards, and
/// with 1 GiB here the development machine swapped. Not measured further.
pub(crate) const KEEP_FREE: u64 = 2 << 30;
/// Snapshots for prefix reuse, 64.5 MB each. One is where the last turn began, one where the turn before did, and
/// two are spread over the rest, for a conversation that shares only its start. More would mostly save parts of
/// long prompts that are rarely left in the middle. Reasoned, not measured.
pub(crate) const SNAPSHOTS: usize = 4;
/// Threads that read the pack.
const READERS: usize = 6;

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
    /// Tokens of context.
    pub context: usize,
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

/// The engine and its current sequence.
pub struct CardRunner {
    /// The sequence.
    generation: Option<Generation>,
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

/// How the engine runs with these options.
pub(crate) fn engine_config((format, context): (WeightFormat, usize)) -> EngineConfig {
    EngineConfig {
        format,
        prompt: Some(PROMPT),
        snapshots: SNAPSHOTS,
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
            ..engine_config((options.format, options.context))
        };
        let drafter_host = config.drafter_bytes().host;
        let host = Arc::new(HostWeights::load(&HostRequest {
            pack,
            context: &context,
            keep_free: KEEP_FREE + drafter_host as u64,
            threads: READERS,
            layers: LAYERS,
            snapshots: SNAPSHOTS,
        })?);
        let engine = Engine::load((&context, pack, &host, &config))?;
        tracing::info!("{}", engine.plan());
        tracing::info!(
            "{} B of RAM are pinned for the experts and the embedding, and {} B for {SNAPSHOTS} snapshots of prefix reuse",
            HostWeights::bytes(LAYERS),
            HostWeights::snapshot_bytes((SNAPSHOTS, LAYERS))
        );
        Ok(Self {
            generation: None,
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

        let pinned = HostWeights::bytes(LAYERS)
            + HostWeights::snapshot_bytes((SNAPSHOTS, LAYERS))
            + self.drafter_host;
        metrics.memory.pinned_ram.set(gauge(pinned));
        metrics.memory.kv_cells_total.set(gauge(plan.context));
        metrics.pipeline.slots_total.set(1);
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

    /// The current sequence and the engine.
    fn current(&mut self) -> Result<(&mut Generation, &mut Engine), DecodeError> {
        let generation = self
            .generation
            .as_mut()
            .ok_or(DecodeError::Misuse("no sequence was started"))?;
        Ok((generation, &mut self.engine))
    }
}

impl Runner for CardRunner {
    fn begin(
        &mut self,
        (prompt, options): (&[u32], GenerationOptions),
    ) -> Result<usize, DecodeError> {
        self.generation = None;
        let generation = Generation::begin((&mut self.engine, prompt, options))?;
        Ok(self.generation.insert(generation).reused())
    }

    fn feed(&mut self) -> Result<Option<usize>, DecodeError> {
        let (generation, engine) = self.current()?;
        generation.feed(engine)
    }

    fn next_token(&mut self) -> Result<Option<u32>, DecodeError> {
        let (generation, engine) = self.current()?;
        generation.next_token(engine)
    }

    fn force(&mut self, token: u32) {
        if let Some(generation) = &mut self.generation {
            generation.force(token);
        }
    }

    fn replace(&mut self, token: u32) {
        if let Some(generation) = &mut self.generation {
            generation.replace(token);
        }
    }

    fn window_rows(&self) -> usize {
        self.generation.as_ref().map_or(1, Generation::last_rows)
    }

    fn finish(&self) -> Option<Finish> {
        self.generation.as_ref().and_then(Generation::finish)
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
            .set(gauge(self.engine.position()));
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
