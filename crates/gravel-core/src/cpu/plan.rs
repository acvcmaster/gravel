//! What the CPU mode takes of the RAM. All of it has a size known from the settings, so it is checked as a whole before
//! anything is read, and refused with the numbers.
//!
//! The routed experts are all in RAM, or as many as `--expert-ram` gives (or, with `auto`, as fit) in a cache, the rest on
//! the SSD, as with a card (`docs/spec/ssd-experts.md`).

use gravel_cpu::DenseFormat;
use gravel_metrics::units;

use super::experts::CpuExperts;
use super::model::CpuModel;
use super::state::{Recurrent, Sequence};
use super::weights::CpuWeights;
use crate::experts::cache::{MIN_PLACES, PLACE_RAM};
use crate::experts::store::{ExpertShare, available_bytes};
use crate::ngram::{NgramConfig, TABLE_BYTES, TablePlace};
use crate::ram::{ExpertRam, RamError};
use gravel_model::geometry::EXPERTS_TOTAL;

/// What the plan depends on.
#[derive(Clone, Copy, Debug)]
pub struct CpuRequest {
    /// The format of the dense weights.
    pub format: DenseFormat,
    /// Tokens of context.
    pub context: usize,
    /// Tokens of a chunk of a prompt.
    pub chunk: usize,
    /// Snapshots for prefix reuse.
    pub snapshots: usize,
    /// Where the n-gram table is, and its cache.
    pub ngram: NgramConfig,
    /// Bytes that must stay available. The n-gram cache is taken out of them, up to the size it has by default.
    pub keep_free: u64,
    /// Threads that load the weights.
    pub loaders: usize,
    /// How much RAM the routed experts may take.
    pub experts: ExpertRam,
}

/// The sizes, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuPlan {
    /// How many routed experts are in RAM.
    pub share: ExpertShare,
    /// What `--expert-ram` asked for.
    pub asked: ExpertRam,
    /// The routed experts in RAM.
    pub experts: u64,
    /// The dense weights, the embedding included.
    pub dense: u64,
    /// The KV cells and compressed keys of the context.
    pub cells: u64,
    /// The recurrent state and its snapshots.
    pub state: u64,
    /// Working memory of a chunk, or of loading if that is more: loading ends before a chunk's is taken.
    pub scratch: u64,
    /// The n-gram table, or 0 if it is on the SSD.
    pub table: u64,
    /// What the n-gram cache takes beyond its default size.
    pub cache: u64,
    /// What must stay available.
    pub keep_free: u64,
}

/// A CPU mode that does not fit. Nothing was loaded.
#[derive(Debug, thiserror::Error)]
pub enum CpuError {
    /// Too little RAM.
    #[error(
        "too little RAM for the CPU mode: {experts} for {which}, {dense} for the dense weights, {cells} for the \
         KV cells of the context, {state} for the recurrent state and its snapshots, {scratch} of working memory, \
         {table} for the n-gram table, {cache} of n-gram cache beyond the default and {keep_free} that must stay \
         free are {needed}, but only {available} are available, {short} short{advice}",
        experts = units::bytes(plan.experts),
        which = plan.experts_text(),
        dense = units::bytes(plan.dense),
        cells = units::bytes(plan.cells),
        state = units::bytes(plan.state),
        scratch = units::bytes(plan.scratch),
        table = units::bytes(plan.table),
        cache = units::bytes(plan.cache),
        keep_free = units::bytes(plan.keep_free),
        needed = units::bytes(plan.needed()),
        available = units::bytes(*available),
        short = units::bytes(plan.needed().saturating_sub(*available)),
        advice = plan.advice(*available)
    )]
    TooLittleRam {
        /// What was asked for.
        plan: CpuPlan,
        /// What the kernel says is available.
        available: u64,
    },
    /// `/proc/meminfo` could not be read.
    #[error("cannot read MemAvailable from /proc/meminfo")]
    UnknownRam,
    /// `--expert-ram` asks for fewer experts than a layer may need, or for as many as there are.
    #[error(transparent)]
    ExpertRam(RamError),
    /// A request with images.
    #[error("the CPU mode, --gpu none, takes no images")]
    Images,
}

impl CpuPlan {
    /// Makes the plan.
    #[must_use]
    pub fn new(request: &CpuRequest) -> Self {
        let default = NgramConfig::default().cache_bytes;
        let (table, cache) = match request.ngram.table {
            TablePlace::Ram => (TABLE_BYTES, 0),
            TablePlace::Ssd => (0, request.ngram.cache_bytes.saturating_sub(default)),
        };
        let share = match request.experts {
            ExpertRam::Auto | ExpertRam::All => ExpertShare::All,
            ExpertRam::Bytes(bytes) => {
                ExpertShare::Cached(usize::try_from(bytes / PLACE_RAM as u64).unwrap_or(usize::MAX))
            }
        };
        Self {
            share,
            asked: request.experts,
            experts: Self::expert_bytes(share),
            dense: CpuWeights::bytes(request.format),
            cells: Sequence::cell_bytes(request.context),
            state: Recurrent::BYTES * (1 + request.snapshots as u64),
            scratch: CpuModel::scratch_bytes(request.chunk).max(Self::loading(request)),
            table: table as u64,
            cache: cache as u64,
            keep_free: request.keep_free,
        }
    }

    /// Bytes that the threads that load the experts and then the dense weights take beyond them.
    fn loading(request: &CpuRequest) -> u64 {
        let per_thread = CpuWeights::load_bytes_per_thread(request.format)
            .max(CpuExperts::LOAD_BYTES_PER_THREAD);
        per_thread * request.loaders.max(1) as u64
    }

    /// Bytes of RAM that a share of the routed experts takes.
    const fn expert_bytes(share: ExpertShare) -> u64 {
        match share {
            ExpertShare::All => CpuExperts::BYTES,
            ExpertShare::Cached(places) => (places * PLACE_RAM) as u64,
        }
    }

    /// The same plan with another share of the experts.
    #[must_use]
    pub fn with_share(&self, share: ExpertShare) -> Self {
        Self {
            share,
            experts: Self::expert_bytes(share),
            ..*self
        }
    }

    /// The plan with the fewest experts in RAM that runs.
    #[must_use]
    pub fn least(&self) -> Self {
        self.with_share(ExpertShare::Cached(MIN_PLACES))
    }

    /// Experts in RAM.
    #[must_use]
    pub fn experts_in_ram(&self) -> usize {
        match self.share {
            ExpertShare::All => EXPERTS_TOTAL,
            ExpertShare::Cached(places) => places,
        }
    }

    /// What `experts` holds, for messages.
    fn experts_text(&self) -> String {
        match self.share {
            ExpertShare::All => "the experts".to_owned(),
            ExpertShare::Cached(places) => format!(
                "{} of the {} experts (the rest on the SSD)",
                units::count(places as u64),
                units::count(EXPERTS_TOTAL as u64)
            ),
        }
    }

    /// How many experts fit in a cache beside the rest of the plan, or `None` if fewer than [`MIN_PLACES`].
    fn fitting(&self, available: u64) -> Option<usize> {
        let empty = self.with_share(ExpertShare::Cached(0));
        let left = available.checked_sub(empty.needed())?;
        let places = usize::try_from(left / PLACE_RAM as u64).unwrap_or(usize::MAX);
        (places >= MIN_PLACES).then_some(places.min(EXPERTS_TOTAL - 1))
    }

    /// Makes the plan for what is available, which decides how many experts `--expert-ram auto` puts in RAM: all of them
    /// if they fit, or else as many as fit.
    ///
    /// # Errors
    ///
    /// Fails with the numbers if it does not fit, with the least that would run when the experts are `auto`, and if
    /// `--expert-ram` asks for fewer experts than a layer may need or for as many as there are.
    pub fn fit((request, available): (&CpuRequest, u64)) -> Result<Self, CpuError> {
        let plan = Self::new(request);
        match (request.experts, plan.share) {
            (ExpertRam::Auto, _) => {
                if plan.check_against(available).is_ok() {
                    return Ok(plan);
                }

                let Some(places) = plan.fitting(available) else {
                    return Err(CpuError::TooLittleRam {
                        plan: plan.least(),
                        available,
                    });
                };
                Ok(plan.with_share(ExpertShare::Cached(places)))
            }
            (ExpertRam::Bytes(asked), ExpertShare::Cached(places)) => {
                if places < MIN_PLACES {
                    return Err(CpuError::ExpertRam(RamError::ExpertRamTooSmall {
                        asked,
                        places,
                    }));
                }

                if places >= EXPERTS_TOTAL {
                    return Err(CpuError::ExpertRam(RamError::ExpertRamAboveAll {
                        asked,
                        all: CpuExperts::BYTES,
                    }));
                }

                plan.check_against(available)?;
                Ok(plan)
            }
            _ => {
                plan.check_against(available)?;
                Ok(plan)
            }
        }
    }

    /// [`Self::fit`] for what is available now.
    ///
    /// # Errors
    ///
    /// As [`Self::fit`], and fails if the kernel does not say what is available.
    pub fn resolve(request: &CpuRequest) -> Result<Self, CpuError> {
        Self::fit((request, available_bytes().ok_or(CpuError::UnknownRam)?))
    }

    /// Bytes that the engine takes, without what the n-gram cache has by default.
    #[must_use]
    pub fn taken(&self) -> u64 {
        [
            self.experts,
            self.dense,
            self.cells,
            self.state,
            self.scratch,
            self.table,
            self.cache,
        ]
        .into_iter()
        .fold(0, u64::saturating_add)
    }

    /// Bytes that have to be available.
    #[must_use]
    pub fn needed(&self) -> u64 {
        self.taken().saturating_add(self.keep_free)
    }

    /// What would make it fit, if something alone would.
    fn advice(&self, available: u64) -> String {
        if self.table > 0 && self.needed() - self.table <= available {
            return ". With the n-gram table on the SSD it fits: --ngram-table ssd".to_owned();
        }

        if self.dense > CpuWeights::bytes(DenseFormat::Int8Rows)
            && self.needed() - self.dense + CpuWeights::bytes(DenseFormat::Int8Rows) <= available
        {
            return ". With int8 dense weights it fits: --dense int8".to_owned();
        }

        let fits_cached = self.least().needed() <= available;
        match (self.asked, self.share) {
            (ExpertRam::All, _) if fits_cached => {
                ". With --expert-ram auto, the experts that do not fit stay on the SSD".to_owned()
            }
            (ExpertRam::Auto, ExpertShare::Cached(_)) => format!(
                ". That is the least that runs, with {} experts in RAM and the rest on the SSD",
                units::count(MIN_PLACES as u64)
            ),
            (ExpertRam::Bytes(_), _) if fits_cached => format!(
                ". With --expert-ram auto, {} experts fit",
                units::count(self.fitting(available).unwrap_or(0) as u64)
            ),
            _ => String::new(),
        }
    }

    /// Compares it with what is available.
    ///
    /// # Errors
    ///
    /// Fails with the numbers if it does not fit.
    pub fn check_against(&self, available: u64) -> Result<(), CpuError> {
        if self.needed() > available {
            return Err(CpuError::TooLittleRam {
                plan: *self,
                available,
            });
        }

        Ok(())
    }

    /// Compares it with what is available now.
    ///
    /// # Errors
    ///
    /// Fails with the numbers if it does not fit, and if the kernel does not say what is available.
    pub fn check(&self) -> Result<(), CpuError> {
        self.check_against(available_bytes().ok_or(CpuError::UnknownRam)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The defaults of the settings.
    const REQUEST: CpuRequest = CpuRequest {
        format: DenseFormat::Bf16,
        context: 32_768,
        chunk: 512,
        snapshots: 4,
        ngram: NgramConfig::DEFAULT,
        keep_free: 2 << 30,
        loaders: 6,
        experts: ExpertRam::Auto,
    };

    mod new {
        use super::*;

        #[test]
        fn takes_about_25_gb_by_default_and_the_table_on_top_in_ram() {
            let plan = CpuPlan::new(&REQUEST);
            let taken = plan.taken();
            assert!((24_000_000_000..27_000_000_000).contains(&taken), "{taken}");
            assert_eq!(plan.cells, 10 * 32_768 * (2 * 512 * 2 + 32 * 4));
            let ram = CpuPlan::new(&CpuRequest {
                ngram: NgramConfig {
                    table: TablePlace::Ram,
                    ..NgramConfig::DEFAULT
                },
                ..REQUEST
            });
            assert_eq!(ram.taken() - taken, TABLE_BYTES as u64);
        }
    }

    mod loading {
        use super::*;

        #[test]
        fn counts_the_pieces_of_every_loading_thread_when_they_exceed_a_chunk() {
            let plan = CpuPlan::new(&REQUEST);
            assert_eq!(plan.scratch, CpuModel::scratch_bytes(512));
            let many = CpuRequest {
                format: DenseFormat::Int8Rows,
                loaders: 256,
                ..REQUEST
            };
            let piece = gravel_cpu::dense::PIECE_BYTES as u64;
            assert_eq!(CpuPlan::new(&many).scratch, 256 * 2 * piece);
            let bf16 = CpuRequest {
                format: DenseFormat::Bf16,
                ..many
            };
            assert!(CpuExperts::LOAD_BYTES_PER_THREAD < piece);
            assert_eq!(CpuPlan::new(&bf16).scratch, 256 * piece);
        }
    }

    mod check_against {
        use super::*;

        #[test]
        fn refuses_one_byte_too_few_with_every_number_and_advice() {
            let plan = CpuPlan::new(&REQUEST);
            assert!(plan.check_against(plan.needed()).is_ok());
            let error = plan
                .check_against(plan.needed() - 1)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("for the experts") && error.contains("1 B short"),
                "{error}"
            );
            assert!(error.ends_with("--dense int8"), "{error}");
            let int8 = CpuPlan::new(&CpuRequest {
                format: DenseFormat::Int8Rows,
                ..REQUEST
            });
            let error = int8.check_against(0).unwrap_err().to_string();
            assert!(error.ends_with(" short"), "{error}");
        }

        #[test]
        fn fits_the_defaults_in_40_gib_but_refuses_the_table_in_ram_and_advises_the_ssd() {
            // A machine with 47 GiB of RAM has about 40 GiB available.
            let available = 40 << 30;
            assert!(CpuPlan::new(&REQUEST).check_against(available).is_ok());
            for format in [DenseFormat::Bf16, DenseFormat::Int8Rows] {
                let ram = CpuPlan::new(&CpuRequest {
                    format,
                    ngram: NgramConfig {
                        table: TablePlace::Ram,
                        ..NgramConfig::DEFAULT
                    },
                    ..REQUEST
                });
                let error = ram.check_against(available).unwrap_err().to_string();
                assert!(
                    error.contains("for the n-gram table") && error.ends_with("--ngram-table ssd"),
                    "{error}"
                );
            }
        }
    }

    mod fit {
        use super::*;

        #[test]
        fn keeps_all_experts_when_they_fit_and_else_as_many_as_fit_with_auto() {
            let all = CpuPlan::fit((&REQUEST, 40 << 30)).unwrap();
            assert_eq!(all.share, ExpertShare::All);
            assert_eq!(all.experts, CpuExperts::BYTES);
            // 16 GiB available: the rest of the plan and a cache of what is left.
            let available = 16 << 30;
            let some = CpuPlan::fit((&REQUEST, available)).unwrap();
            let ExpertShare::Cached(places) = some.share else {
                panic!("{some:?}");
            };
            assert!((MIN_PLACES..EXPERTS_TOTAL).contains(&places), "{places}");
            assert!(some.needed() <= available, "{some:?}");
            assert!(some.with_share(ExpertShare::Cached(places + 1)).needed() > available);
            assert_eq!(some.experts, (places * PLACE_RAM) as u64);
        }

        #[test]
        fn refuses_less_than_the_least_that_runs_with_its_numbers() {
            let int8 = CpuRequest {
                format: DenseFormat::Int8Rows,
                ..REQUEST
            };
            let least = CpuPlan::new(&int8).least();
            assert!(CpuPlan::fit((&int8, least.needed())).is_ok());
            let error = CpuPlan::fit((&int8, least.needed() - 1)).unwrap_err();
            let CpuError::TooLittleRam { plan, .. } = &error else {
                panic!("{error}");
            };
            assert_eq!(plan.share, ExpertShare::Cached(MIN_PLACES));
            let text = error.to_string();
            assert!(
                text.contains("for 256 of the 10,240 experts (the rest on the SSD)")
                    && text.ends_with("That is the least that runs, with 256 experts in RAM and the rest on the SSD"),
                "{text}"
            );
        }

        #[test]
        fn takes_exactly_the_experts_asked_for_and_refuses_too_few_or_all() {
            let asked = |bytes: u64| CpuRequest {
                experts: ExpertRam::Bytes(bytes),
                ..REQUEST
            };
            let plan = CpuPlan::fit((&asked(4 << 30), 40 << 30)).unwrap();
            assert_eq!(plan.share, ExpertShare::Cached((4 << 30) / PLACE_RAM));
            let too_few = CpuPlan::fit((&asked(256 << 20), 40 << 30)).unwrap_err();
            assert!(
                matches!(
                    too_few,
                    CpuError::ExpertRam(RamError::ExpertRamTooSmall { .. })
                ),
                "{too_few}"
            );
            let too_many = CpuPlan::fit((&asked(CpuExperts::BYTES), 40 << 30)).unwrap_err();
            assert!(
                too_many.to_string().contains("use --expert-ram all"),
                "{too_many}"
            );
            // A size that does not fit is refused, not made smaller, and auto is suggested.
            let error = CpuPlan::fit((&asked(16 << 30), 20 << 30))
                .unwrap_err()
                .to_string();
            assert!(error.contains("With --expert-ram auto, "), "{error}");
        }

        #[test]
        fn refuses_all_that_does_not_fit_and_suggests_auto() {
            let all = CpuRequest {
                experts: ExpertRam::All,
                format: DenseFormat::Int8Rows,
                ..REQUEST
            };
            let error = CpuPlan::fit((&all, 16 << 30)).unwrap_err().to_string();
            assert!(
                error.ends_with(
                    "With --expert-ram auto, the experts that do not fit stay on the SSD"
                ),
                "{error}"
            );
        }
    }
}
