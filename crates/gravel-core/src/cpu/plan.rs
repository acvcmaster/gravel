//! What the CPU mode takes of the RAM. All of it has a size known from the settings, so it is checked as a whole before
//! anything is read, and refused with the numbers.

use gravel_cpu::DenseFormat;
use gravel_metrics::units;

use super::experts::CpuExperts;
use super::model::CpuModel;
use super::state::{Recurrent, Sequence};
use super::weights::CpuWeights;
use crate::experts::store::available_bytes;
use crate::ngram::{NgramConfig, TABLE_BYTES, TablePlace};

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
}

/// The sizes, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuPlan {
    /// The routed experts.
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
        "too little RAM for the CPU mode: {experts} for the experts, {dense} for the dense weights, {cells} for the \
         KV cells of the context, {state} for the recurrent state and its snapshots, {scratch} of working memory, \
         {table} for the n-gram table, {cache} of n-gram cache beyond the default and {keep_free} that must stay \
         free are {needed}, but only {available} are available, {short} short{advice}",
        experts = units::bytes(plan.experts),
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
        Self {
            experts: CpuExperts::BYTES,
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

        String::new()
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
}
