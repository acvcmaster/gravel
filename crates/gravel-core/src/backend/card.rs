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
    HostWeights, PromptSize, Step, open_card,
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
    /// Tokens of context of each request.
    pub context: usize,
    /// Requests that can run at once, 1 to 8. Each takes the memory of a whole context.
    pub slots: usize,
    /// How dense weights are stored.
    pub format: WeightFormat,
}

/// The engine and the sequence in each of its slots.
pub struct CardRunner {
    /// The sequences.
    generations: Vec<Option<Generation>>,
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
        let snapshots = snapshots_of(options.slots);
        let host = Arc::new(HostWeights::load(&HostRequest {
            pack,
            context: &context,
            keep_free: KEEP_FREE,
            threads: READERS,
            layers: LAYERS,
            snapshots: snapshots * options.slots,
        })?);
        let config = EngineConfig {
            format: options.format,
            sequences: options.slots,
            // The prompt path runs in the first slot only, so several slots feed their prompts through windows.
            prompt: (options.slots == 1).then_some(PROMPT),
            snapshots,
            ..EngineConfig::new(options.context)
        };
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

        let slots = self.generations.len();
        let snapshots = slots * HostWeights::snapshot_bytes((snapshots_of(slots), LAYERS));
        let pinned = HostWeights::bytes(LAYERS) + snapshots;
        metrics.memory.pinned_ram.set(gauge(pinned));
        metrics
            .memory
            .kv_cells_total
            .set(gauge(plan.context * plan.sequences));
        metrics.pipeline.slots_total.set(gauge(plan.sequences));
    }

    /// Runs the next part of a slot's prompt, or its next token if there is none, with nothing else in the window.
    fn alone(&mut self, slot: usize) -> Result<Step, DecodeError> {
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
        let fed = generation.feed(engine)?.unwrap_or(0);
        // The last part of a prompt chooses the first token, which then comes without a window.
        let token = match generation.left() {
            0 => generation.next_token(engine)?,
            _ => None,
        };
        Ok(Step {
            rows: fed.max(1),
            fed,
            token,
        })
    }
}

impl Runner for CardRunner {
    fn slots(&self) -> usize {
        self.generations.len()
    }

    fn reusable(&self, start: (usize, &[u32])) -> usize {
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
        let left = self.generations[slot].as_ref().map_or(0, Generation::left);
        self.engine
            .prompt_size()
            .is_some_and(|size| left >= size.shortest)
    }

    fn pass(&mut self, (slot, _others_wait): (usize, bool)) -> Result<Step, DecodeError> {
        self.alone(slot)
    }

    fn step(&mut self, slots: &[usize]) -> Vec<Result<Step, DecodeError>> {
        if self.generations.len() == 1 {
            return slots.iter().map(|slot| self.alone(*slot)).collect();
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

    fn finish(&self, slot: usize) -> Option<Finish> {
        self.generations[slot].as_ref().and_then(Generation::finish)
    }

    fn end(&mut self, slot: usize) {
        self.generations[slot] = None;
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
            .set(gauge(self.engine.committed()));
    }
}
