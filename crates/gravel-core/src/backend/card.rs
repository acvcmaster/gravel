//! The engine on its thread: loading, and the [`Runner`] over it.

use std::path::PathBuf;
use std::sync::Arc;

use gravel_cpu::{ExpertError, KernelVariant, Topology};
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::moe::SLOT_STRIDE;
use gravel_metrics::{
    CacheResult, GpuId, Registry, Tier, TierPlacement, VramPurpose, format_placement,
};
use gravel_model::geometry::{EXPERTS_TOTAL, LAYERS};
use gravel_model::pack::Pack;

use super::worker::Runner;
use crate::decode::{
    DecodeError, Engine, EngineConfig, Finish, Generation, GenerationOptions, HostRequest,
    HostWeights, PromptSize, open_card,
};
use crate::experts::counters::ExpertSnapshot;
use crate::ngram::NgramSnapshot;

/// RAM to leave available when everything is pinned. The n-gram cache, 256 MiB, is taken out of it afterwards, and
/// with 1 GiB here the development machine swapped. Not measured further.
const KEEP_FREE: u64 = 2 << 30;
/// Snapshots for prefix reuse, 64.5 MB each. One is where the last turn began, one where the turn before did, and
/// two are spread over the rest, for a conversation that shares only its start. More would mostly save parts of
/// long prompts that are rarely left in the middle. Reasoned, not measured.
const SNAPSHOTS: usize = 4;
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
    /// Tokens of context.
    pub context: usize,
    /// How dense weights are stored.
    pub format: WeightFormat,
}

/// The engine and its current sequence.
pub struct CardRunner {
    /// The sequence.
    generation: Option<Generation>,
    /// The engine.
    engine: Engine,
    /// The card, for its metrics.
    card: u32,
    /// The expert counters published last.
    experts: ExpertSnapshot,
    /// The n-gram counters published last.
    ngram: NgramSnapshot,
}

/// Converts a size or count for a gauge.
fn gauge(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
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
        let host = Arc::new(HostWeights::load(&HostRequest {
            pack,
            context: &context,
            keep_free: KEEP_FREE,
            threads: READERS,
            layers: LAYERS,
            snapshots: SNAPSHOTS,
        })?);
        let config = EngineConfig {
            format: options.format,
            prompt: Some(PROMPT),
            snapshots: SNAPSHOTS,
            ..EngineConfig::new(options.context)
        };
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
            engine,
            card: options.card,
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
        let resident =
            usize::try_from(self.engine.expert_counters().card.capacity).unwrap_or(usize::MAX);
        let tiers = [
            (Tier::Main, resident),
            (Tier::Ram, EXPERTS_TOTAL.saturating_sub(resident)),
        ]
        .map(|(tier, experts)| TierPlacement {
            tier,
            percent: experts as f64 * 100.0 / EXPERTS_TOTAL as f64,
            experts: gauge(experts),
            bytes: gauge(experts.saturating_mul(SLOT_STRIDE)),
        });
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
        ] {
            metrics.record_vram(((gpu, purpose), gauge(bytes)));
        }

        let pinned = HostWeights::bytes(LAYERS) + HostWeights::snapshot_bytes((SNAPSHOTS, LAYERS));
        metrics.memory.pinned_ram.set(gauge(pinned));
        metrics.memory.kv_cells_total.set(gauge(plan.context));
        metrics.pipeline.slots_total.set(1);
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
            .cache_lookups
            .get(CacheResult::Hit)
            .add(now.row_hits - before.row_hits);
        ngram
            .cache_lookups
            .get(CacheResult::Miss)
            .add(now.row_misses - before.row_misses);
        metrics
            .memory
            .kv_cells_used
            .set(gauge(self.engine.position()));
    }
}
