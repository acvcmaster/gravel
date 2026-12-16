//! The CPU mode behind the engine's [`Runner`], so that the APIs, the web page, the command line and the metrics see the
//! same engine as with a card.

use gravel_cpu::{DenseFormat, PartialExecutor, WorkerPool};
use gravel_kernels::dense::WeightFormat;
use gravel_kernels::moe::SLOT_STRIDE;
use gravel_metrics::{
    CacheResult, NgramPlace, Registry, Tier, TierPlacement, format_placement, units,
};
use gravel_model::geometry::{EXPERTS_TOTAL, VOCAB};
use gravel_model::pack::Pack;
use gravel_model::recipe::{Recipe, Runtime};
use gravel_sys::direct_io::ensure_not_rotational;

use super::model::{CpuModel, CpuTimes, Parts};
use super::plan::{CpuError, CpuPlan, CpuRequest};
use super::routed::RoutedExperts;
use super::sample::choose;
use super::state::Sequence;
use super::weights::CpuWeights;
use crate::backend::{CardOptions, Runner};
use crate::decode::{DecodeError, Finish, GenerationOptions, Step, uniform};
use crate::experts::cache::{CacheCounters, CacheError};
use crate::experts::service::decode_pool;
use crate::experts::store::ExpertShare;
use crate::ngram::{NgramSnapshot, NgramStore, TablePlace};
use crate::vision::PromptImages;

/// Tokens of a chunk without the prompt path's setting.
const DEFAULT_CHUNK: usize = 512;

/// The dense format of the CPU mode for a card's setting.
fn dense_format(format: WeightFormat) -> DenseFormat {
    match format {
        WeightFormat::Bf16 => DenseFormat::Bf16,
        WeightFormat::Int8Rows => DenseFormat::Int8Rows,
    }
}

/// What the CPU mode takes of the RAM with these options, with as many experts in RAM as `--expert-ram` asks for; with
/// `auto`, all of them. [`CpuPlan::fit`] makes it for what is available.
#[must_use]
pub fn plan(options: &CardOptions) -> CpuPlan {
    CpuPlan::new(&request(options))
}

/// What the CPU mode's plan depends on with these options.
#[must_use]
pub fn request(options: &CardOptions) -> CpuRequest {
    let engine = &options.engine;
    CpuRequest {
        format: dense_format(engine.format),
        context: engine.context,
        chunk: chunk(options),
        snapshots: engine.snapshots,
        ngram: engine.ngram,
        keep_free: options.keep_free,
        loaders: options.readers,
        experts: options.expert_ram,
    }
}

/// Tokens of a chunk of a prompt.
fn chunk(options: &CardOptions) -> usize {
    options
        .engine
        .prompt
        .map_or(DEFAULT_CHUNK, |prompt| prompt.chunk)
}

/// The generation in the slot: [`crate::decode::Generation`] without a card.
struct Current {
    /// The options.
    options: GenerationOptions,
    /// The prompt.
    prompt: Vec<u32>,
    /// Prompt tokens that are committed, the reused ones included.
    fed: usize,
    /// The state of the random numbers.
    random: u64,
    /// The last token, not yet run.
    last: Option<u32>,
    /// What the next token will be, whatever the model chooses.
    forced: Option<u32>,
    /// Tokens generated.
    generated: usize,
    /// Why it ended.
    finish: Option<Finish>,
}

/// The model on the CPU, with one slot.
pub struct CpuRunner {
    /// The model.
    model: CpuModel,
    /// The sequence.
    sequence: Sequence,
    /// The generation, if one runs.
    current: Option<Current>,
    /// The logits of the last token.
    logits: Vec<f32>,
    /// Expert evaluations published last.
    evaluations: u64,
    /// The n-gram counters published last.
    ngram: NgramSnapshot,
    /// Where the n-gram table is.
    table: TablePlace,
    /// What the cache of experts had done when it was published last, if not all experts are in RAM.
    cache: Option<CacheCounters>,
}

impl CpuRunner {
    /// Loads the model into RAM. This pins the calling thread, which then has to run it.
    ///
    /// # Errors
    ///
    /// Fails if the CPU lacks AVX2, FMA or F16C, if the CPUs cannot be had, if the RAM does not suffice, with the
    /// numbers, and if the pack or the drive fails.
    pub fn load((options, pack): (&CardOptions, &Pack)) -> Result<Self, DecodeError> {
        if let Some(reason) = pack.recipe().refusal(Runtime::Cpu) {
            return Err(DecodeError::WrongRecipe(reason));
        }

        if pack.recipe() == Recipe::MlxAffine4 {
            return Err(DecodeError::WrongRecipe(
                "the CPU mode cannot run a pack of mlx-affine4 yet: its kernels for MLX's affine 4-bit are not written \
                 (docs/spec/macos.md)"
                    .to_owned(),
            ));
        }

        gravel_cpu::Simd::require()?;
        let cpus = options.engine.cpus.resolve()?;
        let plan = CpuPlan::resolve(&request(options))?;
        let engine = &options.engine;
        NgramStore::probe((pack, engine.ngram))?;
        if plan.share != ExpertShare::All {
            // The experts that are not in RAM are read from the pack while the model runs.
            ensure_not_rotational(pack.path())
                .map_err(|error| DecodeError::Store(CacheError::Disk(error).into()))?;
        }

        if let (Err(error), TablePlace::Ram) =
            (ensure_not_rotational(pack.path()), engine.ngram.table)
        {
            tracing::warn!(
                "{error}. The table is in RAM, so the pack may be there, but the start is slow"
            );
        }

        let format = dense_format(engine.format);
        tracing::info!(
            "running on the CPU alone, with {} threads on CPUs {}: {} of experts{}, {} of dense weights in {}, {} of \
             KV cells for {} tokens",
            cpus.pool.len(),
            units::cpus(&cpus.pool),
            units::bytes(plan.experts),
            match plan.share {
                ExpertShare::All => String::new(),
                ExpertShare::Cached(places) => format!(
                    " ({} of {} in RAM, not pinned, the rest read from the SSD)",
                    units::count(places as u64),
                    units::count(EXPERTS_TOTAL as u64)
                ),
            },
            units::bytes(plan.dense),
            match format {
                DenseFormat::Bf16 => "BF16",
                DenseFormat::Int8Rows => "int8",
            },
            units::bytes(plan.cells),
            units::count(engine.context as u64),
        );
        let experts = RoutedExperts::load((pack, plan.share, options.readers))?;
        let weights = CpuWeights::load((pack, format, options.readers))?;
        let ngram = NgramStore::open((pack, engine.ngram))?;
        let chunk = chunk(options);
        // After the weights: the threads that load them would inherit the pin.
        let pool = WorkerPool::new(&decode_pool(&cpus))?;
        let executor = PartialExecutor::detect((pool, chunk))?;
        let model = CpuModel::new(Parts {
            weights,
            experts,
            executor,
            ngram,
            ngram_scale: pack.ngram().scale,
            chunk,
        })?;
        let table = engine.ngram.table;
        tracing::info!(
            "n-gram table: {}",
            match table {
                TablePlace::Ssd => format!(
                    "read from the SSD, with {} of cache",
                    units::bytes(engine.ngram.cache_bytes as u64)
                ),
                TablePlace::Ram => format!("in RAM, {}", units::bytes(plan.table)),
            }
        );
        Ok(Self {
            ngram: model.ngram().counters().snapshot(),
            cache: model.experts().counters(),
            model,
            sequence: Sequence::new((engine.context, engine.snapshots)),
            current: None,
            logits: vec![0.0; VOCAB],
            evaluations: 0,
            table,
        })
    }

    /// Tokens of context.
    #[must_use]
    pub fn context(&self) -> usize {
        self.sequence.context()
    }

    /// Publishes what stays the same: every expert runs from RAM, where all or a share of them are.
    #[expect(
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss,
        reason = "sizes far below 2^52"
    )]
    pub fn publish_plan(&self, metrics: &Registry) {
        let in_ram = self.model.experts().in_ram();
        let placement = TierPlacement {
            tier: Tier::Ram,
            percent: 100.0 * in_ram as f64 / EXPERTS_TOTAL as f64,
            experts: in_ram as i64,
            bytes: (in_ram * SLOT_STRIDE) as i64,
        };
        metrics.record_placement(&placement);
        for line in format_placement(&[("RAM (CPU mode)".to_owned(), placement)]).lines() {
            tracing::info!("{line}");
        }

        metrics.record_ngram_place(match self.table {
            TablePlace::Ssd => NgramPlace::Ssd,
            TablePlace::Ram => NgramPlace::Ram,
        });
        metrics.memory.pinned_ram.set(0);
        metrics.experts.ram_experts.set(in_ram as i64);
        metrics
            .memory
            .kv_cells_total
            .set(self.sequence.context() as i64);
        metrics.pipeline.slots_total.set(1);
    }

    /// Where the time of the forward passes went so far.
    #[must_use]
    pub fn times(&self) -> CpuTimes {
        self.model.times
    }

    /// The logits of the last token that chose one, for comparisons.
    #[must_use]
    pub fn last_logits(&self) -> &[f32] {
        &self.logits
    }

    /// Runs a chunk and, at the end of the prompt or after it, chooses a token.
    fn run(&mut self, (tokens, choose_one): (&[u32], bool)) -> Result<Option<u32>, DecodeError> {
        let Self {
            model,
            sequence,
            current,
            logits,
            ..
        } = self;
        let current = current
            .as_mut()
            .ok_or(DecodeError::Misuse("no sequence was started"))?;
        if !choose_one {
            model.forward((sequence, tokens, None))?;
            return Ok(None);
        }

        model.forward((sequence, tokens, Some(logits.as_mut_slice())))?;
        let draw = uniform(&mut current.random);
        choose((logits, current.options.sampling, draw))
            .map(Some)
            .ok_or(DecodeError::Misuse("the logits are not finite"))
    }

    /// Feeds the next part of the prompt, or generates the next token.
    fn advance(&mut self) -> Result<Step, DecodeError> {
        let (fed, length) = {
            let current = self
                .current
                .as_ref()
                .ok_or(DecodeError::Misuse("no sequence was started"))?;
            (current.fed, current.prompt.len())
        };
        if fed + 1 < length {
            let end = (fed + self.model.chunk()).min(length - 1);
            let tokens = self.prompt_part((fed, end));
            self.run((&tokens, false))?;
            self.set_fed(end);
            return Ok(Step {
                rows: end - fed,
                fed: end - fed,
                token: None,
            });
        }

        if fed + 1 == length {
            // The state before the last token serves this prompt again and any that goes on from it.
            self.sequence.snapshot();
            let tokens = self.prompt_part((fed, length));
            let chosen = self.run((&tokens, true))?;
            self.set_fed(length);
            if let Some(current) = &mut self.current {
                current.last = chosen;
            }

            let token = self.next_token()?;
            return Ok(Step {
                rows: 1,
                fed: 1,
                token,
            });
        }

        let token = self.next_token()?;
        Ok(Step {
            rows: usize::from(token.is_some()),
            fed: 0,
            token,
        })
    }

    /// A copy of some tokens of the prompt.
    fn prompt_part(&self, (start, end): (usize, usize)) -> Vec<u32> {
        self.current
            .as_ref()
            .map_or_else(Vec::new, |current| current.prompt[start..end].to_vec())
    }

    /// Notes how much of the prompt is committed.
    fn set_fed(&mut self, fed: usize) {
        if let Some(current) = &mut self.current {
            current.fed = fed;
        }
    }

    /// The next token, as [`crate::decode::Generation::next_token`] gives it.
    fn next_token(&mut self) -> Result<Option<u32>, DecodeError> {
        let (finished, generated, last) = {
            let current = self
                .current
                .as_mut()
                .ok_or(DecodeError::Misuse("no sequence was started"))?;
            (
                current.finish.is_some(),
                current.generated,
                current.last.take(),
            )
        };
        if finished {
            return Ok(None);
        }

        let Some(last) = last else {
            return Err(DecodeError::Misuse("the generation failed earlier"));
        };
        let chosen = match generated {
            0 => last,
            _ => self
                .run((&[last], true))?
                .ok_or(DecodeError::Misuse("no token was chosen"))?,
        };
        let current = self
            .current
            .as_mut()
            .ok_or(DecodeError::Misuse("no sequence was started"))?;
        let token = current.forced.take().unwrap_or(chosen);
        current.last = Some(token);
        current.generated += 1;
        current.finish = match () {
            () if current.options.stop.contains(&token) => Some(Finish::Stop),
            () if current.generated == current.options.max_tokens => Some(Finish::Length),
            () => None,
        };
        Ok(Some(token))
    }

    /// Publishes what the cache of experts did since the last time, if not all experts are in RAM: the same series as with
    /// a card.
    fn publish_cache(&mut self, metrics: &Registry) {
        let now = self.model.experts().counters();
        let (Some(now), Some(before)) = (now, std::mem::replace(&mut self.cache, now)) else {
            return;
        };
        let experts = &metrics.experts;
        experts
            .ram_lookups
            .get(CacheResult::Hit)
            .add(now.hits - before.hits);
        experts
            .ram_lookups
            .get(CacheResult::Miss)
            .add(now.misses - before.misses);
        experts
            .ssd_reads
            .add((now.reads + now.direct_reads).saturating_sub(before.reads + before.direct_reads));
        experts.ssd_read_bytes.add(now.bytes - before.bytes);
        experts.prefetches.add(now.prefetched - before.prefetched);
        experts
            .prefetch_hits
            .add(now.prefetch_hits - before.prefetch_hits);
    }
}

impl Runner for CpuRunner {
    fn slots(&self) -> usize {
        1
    }

    fn reusable(&self, (_, prompt, images): (usize, &[u32], &PromptImages)) -> usize {
        if !images.is_empty() {
            return 0;
        }

        self.sequence.start(prompt).reused()
    }

    fn begin(
        &mut self,
        (_, prompt, options): (usize, &[u32], GenerationOptions),
    ) -> Result<usize, DecodeError> {
        self.current = None;
        options.sampling.check()?;
        if prompt.is_empty() {
            return Err(DecodeError::EmptyPrompt);
        }

        if options.max_tokens == 0 {
            return Err(DecodeError::Misuse("a generation needs at least one token"));
        }

        if !options.images.is_empty() {
            return Err(CpuError::Images.into());
        }

        if prompt.len() > self.sequence.context() {
            return Err(DecodeError::ContextFull {
                needed: prompt.len(),
                context: self.sequence.context(),
            });
        }

        let reused = self.sequence.resume(prompt);
        self.current = Some(Current {
            random: options.seed,
            options,
            prompt: prompt.to_vec(),
            fed: reused,
            last: None,
            forced: None,
            generated: 0,
            finish: None,
        });
        Ok(reused)
    }

    fn needs_pass(&self, _: usize) -> bool {
        false
    }

    fn pass(&mut self, _: (usize, bool)) -> Result<Step, DecodeError> {
        self.advance()
    }

    fn step(&mut self, slots: &[usize]) -> Vec<Result<Step, DecodeError>> {
        slots.iter().map(|_| self.advance()).collect()
    }

    fn force(&mut self, (_, token): (usize, u32)) {
        if let Some(current) = &mut self.current {
            current.forced = Some(token);
        }
    }

    fn replace(&mut self, (_, token): (usize, u32)) {
        if let Some(current) = &mut self.current {
            current.last = current.last.map(|_| token);
            current.finish =
                (current.generated >= current.options.max_tokens).then_some(Finish::Length);
        }
    }

    fn finish(&self, _: usize) -> Option<Finish> {
        self.current.as_ref().and_then(|current| current.finish)
    }

    fn end(&mut self, _: usize) {
        self.current = None;
    }

    fn publish(&mut self, metrics: &Registry) {
        let evaluations = self.model.evaluations;
        metrics
            .experts
            .hits
            .get(Tier::Ram)
            .add(evaluations - self.evaluations);
        self.evaluations = evaluations;
        self.publish_cache(metrics);
        let now = self.model.ngram().counters().snapshot();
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
            .set(i64::try_from(self.sequence.position()).unwrap_or(i64::MAX));
    }
}
