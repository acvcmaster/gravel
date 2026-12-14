//! What goes where in the RAM. All of it has a size known from the configuration, so it is checked as a whole before
//! anything is loaded, and refused with the numbers.
//!
//! The parts check again for themselves when they are taken, but none of them knows what comes after it.

use crate::decode::HostWeights;
use crate::experts::store::available_bytes;
use crate::ngram::{NgramConfig, TABLE_BYTES, TablePlace};
use gravel_metrics::units;

/// What the plan depends on.
#[derive(Clone, Copy, Debug)]
pub struct RamRequest {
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
    /// The experts and the embedding, pinned.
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
        "too little RAM: {weights} for the experts and the embedding, {snapshots} for the snapshots of prefix \
         reuse, {table} for the n-gram table, {cache} of n-gram cache beyond the default, {drafter} for the drafter, \
         {images} for the images of requests and {keep_free} that must stay free are {needed}, but only {available} \
         are available, {short} short{advice}",
        weights = units::bytes(plan.weights),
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
        Self {
            weights: HostWeights::bytes(request.layers) as u64,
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

    /// What would make it fit, if the table alone is too much.
    fn advice(&self, available: u64) -> &'static str {
        if self.table > 0 && self.needed() - self.table <= available {
            return ". With the n-gram table on the SSD it fits: --ngram-table ssd";
        }

        ""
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
