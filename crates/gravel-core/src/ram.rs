//! What goes where in the RAM. All of it has a size known from the configuration, so it is checked as a whole before
//! anything is loaded, and refused with the numbers.
//!
//! The parts check again for themselves when they are taken, but none of them knows what comes after it.

use crate::decode::HostWeights;
use crate::experts::cache::{MIN_PLACES, PLACE_RAM};
use crate::experts::store::{ExpertShare, available_bytes};
use crate::ngram::{NgramConfig, TABLE_BYTES, TablePlace};
use gravel_metrics::units;
use gravel_model::geometry::EXPERTS_PER_LAYER;

/// How much RAM the routed experts may take, as `--expert-ram` says.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpertRam {
    /// All of them if they fit beside the rest of the plan, or else as many as fit, the rest on the SSD.
    #[default]
    Auto,
    /// All of them, pinned, or the engine does not start.
    All,
    /// This many bytes, the rest on the SSD.
    Bytes(u64),
}

/// What the plan depends on.
#[derive(Clone, Copy, Debug)]
pub struct RamRequest {
    /// How much RAM the experts may take.
    pub experts: ExpertRam,
    /// Layers, from the first. All 40, except in tests.
    pub layers: usize,
    /// Snapshots for prefix reuse, of all slots together.
    pub snapshots: usize,
    /// Where the n-gram table is, and its cache.
    pub ngram: NgramConfig,
    /// Bytes that the drafter pins.
    pub drafter: u64,
    /// Bytes that the images of requests may take: see [`crate::vision::ImageLimits::ram_bytes`].
    pub images: u64,
    /// Bytes that must stay available. The n-gram cache is taken out of them, up to the size it has by default.
    pub keep_free: u64,
}

/// The sizes, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamPlan {
    /// How many experts are in RAM.
    pub share: ExpertShare,
    /// What was asked for.
    pub asked: ExpertRam,
    /// Experts of the layers loaded.
    pub experts: usize,
    /// The experts and the embedding: all pinned, or with a cache, the cache, the embedding pinned and the pinned staging
    /// memory for copies.
    pub weights: u64,
    /// The snapshots, pinned.
    pub snapshots: u64,
    /// The n-gram table, or 0 if it is on the SSD.
    pub table: u64,
    /// What the n-gram cache takes beyond its default size.
    pub cache: u64,
    /// What the drafter pins.
    pub drafter: u64,
    /// What the images of requests may take, which is not taken before there are any.
    pub images: u64,
    /// What must stay available.
    pub keep_free: u64,
}

/// A configuration that does not fit into the RAM. Nothing was loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RamError {
    /// It is too large.
    #[error(
        "too little RAM: {weights} for {experts}, {snapshots} for the snapshots of prefix \
         reuse, {table} for the n-gram table, {cache} of n-gram cache beyond the default, {drafter} for the drafter, \
         {images} for the images of requests and {keep_free} that must stay free are {needed}, but only {available} \
         are available, {short} short{advice}",
        weights = units::bytes(plan.weights),
        experts = plan.experts_text(),
        snapshots = units::bytes(plan.snapshots),
        table = units::bytes(plan.table),
        cache = units::bytes(plan.cache),
        drafter = units::bytes(plan.drafter),
        images = units::bytes(plan.images),
        keep_free = units::bytes(plan.keep_free),
        needed = units::bytes(plan.needed()),
        available = units::bytes(*available),
        short = units::bytes(plan.needed().saturating_sub(*available)),
        advice = plan.advice(*available)
    )]
    TooLittle {
        /// What was asked for.
        plan: RamPlan,
        /// What the kernel says is available.
        available: u64,
    },
    /// `/proc/meminfo` could not be read, so the space cannot be checked.
    #[error("cannot read MemAvailable from /proc/meminfo")]
    Unknown,
    /// `--expert-ram` asks for fewer experts than one request of the CPU may need.
    #[error(
        "--expert-ram {} holds {places} experts, fewer than the {MIN_PLACES} that one request of the CPU may need: give it at \
         least {}",
        units::bytes(*asked),
        units::bytes(least_bytes())
    )]
    ExpertRamTooSmall {
        /// Bytes asked for.
        asked: u64,
        /// Experts that they hold.
        places: usize,
    },
    /// `--expert-ram` asks for at least as much as all experts take.
    #[error(
        "--expert-ram {} is as much as all experts take ({}): use --expert-ram all, which pins them",
        units::bytes(*asked),
        units::bytes(*all)
    )]
    ExpertRamAboveAll {
        /// Bytes asked for.
        asked: u64,
        /// What all experts take.
        all: u64,
    },
}

/// Bytes of the smallest cache of experts.
const fn least_bytes() -> u64 {
    (MIN_PLACES * PLACE_RAM) as u64
}

impl RamPlan {
    /// Makes the plan.
    #[must_use]
    pub fn new(request: &RamRequest) -> Self {
        // Each snapshot is rounded up by itself, as the engine does, so that slots can share them out in any way.
        let snapshot = HostWeights::snapshot_bytes((1, request.layers));
        let default = NgramConfig::default().cache_bytes;
        let (table, cache) = match request.ngram.table {
            TablePlace::Ram => (TABLE_BYTES, 0),
            TablePlace::Ssd => (0, request.ngram.cache_bytes.saturating_sub(default)),
        };
        let experts = request.layers * EXPERTS_PER_LAYER;
        let share = match request.experts {
            ExpertRam::Auto | ExpertRam::All => ExpertShare::All,
            ExpertRam::Bytes(bytes) => {
                ExpertShare::Cached(usize::try_from(bytes / PLACE_RAM as u64).unwrap_or(usize::MAX))
            }
        };
        Self {
            share,
            asked: request.experts,
            experts,
            weights: HostWeights::bytes_with((share, request.layers)) as u64,
            snapshots: request.snapshots.saturating_mul(snapshot) as u64,
            table: table as u64,
            cache: cache as u64,
            drafter: request.drafter,
            images: request.images,
            keep_free: request.keep_free,
        }
    }

    /// Bytes that have to be available.
    #[must_use]
    pub fn needed(&self) -> u64 {
        self.taken().saturating_add(self.keep_free)
    }

    /// Bytes that the engine takes, without what the n-gram cache has by default.
    #[must_use]
    pub fn taken(&self) -> u64 {
        let parts = [
            self.weights,
            self.snapshots,
            self.table,
            self.cache,
            self.drafter,
            self.images,
        ];
        parts.into_iter().fold(0, u64::saturating_add)
    }

    /// The same plan with another share of the experts.
    #[must_use]
    pub fn with_share(&self, share: ExpertShare) -> Self {
        let layers = self.experts / EXPERTS_PER_LAYER;
        Self {
            share,
            weights: HostWeights::bytes_with((share, layers)) as u64,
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
            ExpertShare::All => self.experts,
            ExpertShare::Cached(places) => places,
        }
    }

    /// What `weights` holds, for messages.
    fn experts_text(&self) -> String {
        match self.share {
            ExpertShare::All => "all experts and the embedding".to_owned(),
            ExpertShare::Cached(places) => format!(
                "{} of the {} experts (the rest on the SSD), the embedding and staging memory",
                units::count(places as u64),
                units::count(self.experts as u64)
            ),
        }
    }

    /// What would make it fit: the table on the SSD, or experts on the SSD, if either is enough.
    fn advice(&self, available: u64) -> String {
        if self.table > 0 && self.needed() - self.table <= available {
            return ". With the n-gram table on the SSD it fits: --ngram-table ssd".to_owned();
        }

        let least = self.least();
        let fits_cached = least.needed() <= available;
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

    /// How many experts fit in a cache beside the rest of the plan, or `None` if fewer than [`MIN_PLACES`].
    fn fitting(&self, available: u64) -> Option<usize> {
        let empty = self.with_share(ExpertShare::Cached(0));
        let left = available.checked_sub(empty.needed())?;
        let places = usize::try_from(left / PLACE_RAM as u64).unwrap_or(usize::MAX);
        (places >= MIN_PLACES).then_some(places.min(self.experts - 1))
    }

    /// Makes the plan for what is available, which decides how many experts `--expert-ram auto` puts in RAM.
    ///
    /// # Errors
    ///
    /// Fails with the numbers if it does not fit, with the least that would run when the experts are `auto`, and if
    /// `--expert-ram` asks for fewer experts than may be needed or for as many as there are.
    pub fn fit((request, available): (&RamRequest, u64)) -> Result<Self, RamError> {
        let plan = Self::new(request);
        match (request.experts, plan.share) {
            (ExpertRam::Auto, _) => {
                if plan.check_against(available).is_ok() {
                    return Ok(plan);
                }

                let Some(places) = plan.fitting(available) else {
                    return Err(RamError::TooLittle {
                        plan: plan.least(),
                        available,
                    });
                };
                Ok(plan.with_share(ExpertShare::Cached(places)))
            }
            (ExpertRam::Bytes(asked), ExpertShare::Cached(places)) => {
                if places < MIN_PLACES {
                    return Err(RamError::ExpertRamTooSmall { asked, places });
                }

                if places >= plan.experts {
                    let all = ExpertShare::All.bytes(plan.experts / EXPERTS_PER_LAYER) as u64;
                    return Err(RamError::ExpertRamAboveAll { asked, all });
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
    pub fn resolve(request: &RamRequest) -> Result<Self, RamError> {
        Self::fit((request, available_bytes().ok_or(RamError::Unknown)?))
    }

    /// Bytes that are pinned: all experts and the embedding, or only the embedding and the staging memory, and the
    /// snapshots and the drafter.
    #[must_use]
    pub fn pinned(&self) -> u64 {
        let weights = match self.share {
            ExpertShare::All => self.weights,
            ExpertShare::Cached(_) => {
                self.weights - ExpertShare::Cached(self.experts_in_ram()).bytes(0) as u64
            }
        };
        [weights, self.snapshots, self.drafter]
            .into_iter()
            .fold(0, u64::saturating_add)
    }

    /// Compares it with what is available.
    ///
    /// # Errors
    ///
    /// Fails with the numbers if it does not fit.
    pub fn check_against(&self, available: u64) -> Result<(), RamError> {
        if self.needed() > available {
            return Err(RamError::TooLittle {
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
    pub fn check(&self) -> Result<(), RamError> {
        self.check_against(available_bytes().ok_or(RamError::Unknown)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What one slot takes by default.
    const REQUEST: RamRequest = RamRequest {
        experts: ExpertRam::Auto,
        layers: 40,
        snapshots: 4,
        ngram: NgramConfig::DEFAULT,
        drafter: 0,
        images: 0,
        keep_free: 2 << 30,
    };

    /// A plan with another n-gram configuration.
    fn with(ngram: NgramConfig) -> RamPlan {
        RamPlan::new(&RamRequest { ngram, ..REQUEST })
    }

    mod new {
        use super::*;

        #[test]
        fn takes_by_default_what_it_took_before_there_was_a_choice() {
            let plan = RamPlan::new(&REQUEST);
            assert_eq!((plan.table, plan.cache), (0, 0));
            let pinned = HostWeights::bytes(40) + HostWeights::snapshot_bytes((4, 40));
            assert_eq!(plan.taken(), pinned as u64);
        }

        #[test]
        fn counts_the_drafter_and_the_images() {
            let plan = RamPlan::new(&RamRequest {
                drafter: 11,
                images: 13,
                ..REQUEST
            });
            assert_eq!(plan.taken(), RamPlan::new(&REQUEST).taken() + 24);
            let error = plan.check_against(0).unwrap_err().to_string();
            assert!(error.contains(" 11 B for the drafter, 13 B for"), "{error}");
            assert!(error.ends_with(" short"), "{error}");
        }

        #[test]
        fn counts_the_table_or_the_larger_cache_but_not_both() {
            let cache_bytes = 1 << 30;
            let cache = with(NgramConfig {
                cache_bytes,
                ..NgramConfig::DEFAULT
            });
            assert_eq!((cache.table, cache.cache), (0, 768 << 20));
            let table = with(NgramConfig {
                cache_bytes,
                table: TablePlace::Ram,
                ..NgramConfig::DEFAULT
            });
            assert_eq!((table.table, table.cache), (20_480_458_752, 0));
        }
    }

    mod fit {
        use super::*;

        /// The plan with all experts in RAM.
        fn all() -> RamPlan {
            RamPlan::new(&REQUEST)
        }

        #[test]
        fn auto_keeps_all_experts_pinned_when_they_fit_as_before() {
            let plan = RamPlan::fit((&REQUEST, all().needed())).unwrap();
            assert_eq!(plan, all());
            assert_eq!(plan.share, ExpertShare::All);
            assert_eq!(plan.pinned(), plan.weights + plan.snapshots);
        }

        #[test]
        fn auto_puts_as_many_experts_in_ram_as_fit_and_the_rest_on_the_ssd() {
            let available = all().needed() - 1;
            let plan = RamPlan::fit((&REQUEST, available)).unwrap();
            let ExpertShare::Cached(places) = plan.share else {
                panic!("{plan:?}");
            };
            assert!(plan.needed() <= available);
            assert!(plan.with_share(ExpertShare::Cached(places + 1)).needed() > available);
            assert!(places < 10_240);
            let small = RamPlan::fit((&REQUEST, 8 << 30)).unwrap();
            assert!(
                matches!(small.share, ExpertShare::Cached(places) if (2_000..3_000).contains(&places))
            );
            assert!(small.pinned() < 2 << 30, "{small:?}");
        }

        #[test]
        fn auto_refuses_below_the_least_and_prints_it() {
            let least = all().least();
            assert!(RamPlan::fit((&REQUEST, least.needed())).is_ok());
            let error = RamPlan::fit((&REQUEST, least.needed() - 1)).unwrap_err();
            assert!(matches!(error, RamError::TooLittle { plan, .. } if plan == least));
            let text = error.to_string();
            assert!(text.contains(&units::bytes(least.needed())), "{text}");
            assert!(text.contains("256 of the 10,240 experts"), "{text}");
            assert!(text.contains("the least that runs"), "{text}");
        }

        #[test]
        fn all_refuses_what_does_not_fit_and_suggests_auto() {
            let request = RamRequest {
                experts: ExpertRam::All,
                ..REQUEST
            };
            let error = RamPlan::fit((&request, 8 << 30)).unwrap_err().to_string();
            assert!(error.contains("--expert-ram auto"), "{error}");
        }

        #[test]
        fn a_size_is_kept_exactly_or_refused_with_the_numbers() {
            let with = |bytes| RamRequest {
                experts: ExpertRam::Bytes(bytes),
                ..REQUEST
            };
            let plan = RamPlan::fit((&with(4 << 30), 40 << 30)).unwrap();
            assert_eq!(plan.share, ExpertShare::Cached((4 << 30) / PLACE_RAM));
            let small = RamPlan::fit((&with(1 << 20), 40 << 30)).unwrap_err();
            assert!(matches!(
                small,
                RamError::ExpertRamTooSmall { places: 0, .. }
            ));
            let large = RamPlan::fit((&with(20 << 30), 40 << 30)).unwrap_err();
            assert!(large.to_string().contains("--expert-ram all"), "{large}");
            let short = RamPlan::fit((&with(4 << 30), 4 << 30)).unwrap_err();
            assert!(matches!(short, RamError::TooLittle { .. }));
        }
    }

    mod check_against {
        use super::*;

        #[test]
        fn refuses_one_byte_too_few_with_every_number() {
            use gravel_metrics::units;

            let plan = with(NgramConfig {
                table: TablePlace::Ram,
                ..NgramConfig::DEFAULT
            });
            let needed = plan.needed();
            assert!(plan.check_against(needed).is_ok());
            let error = plan.check_against(needed - 1).unwrap_err().to_string();
            for number in [
                plan.weights,
                plan.snapshots,
                plan.table,
                plan.keep_free,
                needed,
                needed - 1,
            ] {
                let shown = units::bytes(number);
                assert!(error.contains(&shown), "{shown}: {error}");
            }

            assert!(error.contains(", 1 B short"), "{error}");
        }

        #[test]
        fn suggests_the_ssd_only_if_that_helps() {
            let plan = with(NgramConfig {
                table: TablePlace::Ram,
                ..NgramConfig::DEFAULT
            });
            let advised = |available| {
                let error = plan.check_against(available).unwrap_err();
                error.to_string().contains("--ngram-table ssd")
            };
            assert!(advised(30_000_000_000));
            assert!(!advised(10_000_000_000));
        }
    }
}
