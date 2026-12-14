//! The n-gram table as the engine sees it, wherever its rows are.

use gravel_metrics::units;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use gravel_kernels::ple::RowMailbox;
use gravel_model::geometry::{NGRAM_ROWS, VOCAB};
use gravel_model::pack::{NGRAM_ROW_BYTES, Pack};
use gravel_sys::cuda::CudaError;
use gravel_sys::direct_io::{DirectIoError, PAGE_SIZE, ReadStatus};

use super::cache::GRAM_BYTES;
use super::hash::{Gram, NgramContext, TOKEN_GRAMS};
use super::metrics::NgramCounters;
use super::ram::RamStore;
use super::ssd::SsdStore;

/// Bytes one token's rows take in the delivered window.
pub const TOKEN_BYTES: usize = TOKEN_GRAMS * GRAM_BYTES;
/// The longest window that can be requested or collected at once.
pub const MAX_WINDOW: usize = 1024;
/// Bytes of the whole table, which is what it takes in RAM.
pub const TABLE_BYTES: usize = NGRAM_ROWS * NGRAM_ROW_BYTES;
/// Pages of the whole table.
pub(super) const TABLE_PAGES: u64 = (TABLE_BYTES / PAGE_SIZE) as u64;

/// What goes wrong on the n-gram path.
#[derive(Debug, thiserror::Error)]
pub enum NgramError {
    /// The reader failed.
    #[error(transparent)]
    DirectIo(#[from] DirectIoError),
    /// The rows could not be written to mapped memory.
    #[error(transparent)]
    Cuda(#[from] CudaError),
    /// A row could not be read.
    #[error("reading n-gram row {row} failed: {status:?}")]
    Read {
        /// The row.
        row: u64,
        /// What the reader reported.
        status: ReadStatus,
    },
    /// The drive did not answer.
    #[error("n-gram reads did not finish within {0:?}")]
    Timeout(Duration),
    /// A token outside the vocabulary.
    #[error("token {0} is outside the vocabulary")]
    Token(u32),
    /// A window that does not fit.
    #[error("a window of {} tokens, but at most {} fit", units::count(*tokens as u64), units::count(*limit as u64))]
    WindowTooLong {
        /// The window's tokens.
        tokens: usize,
        /// The most that fit.
        limit: usize,
    },
    /// The reads could not be set up, most often because their buffers may not be locked.
    #[error(
        "cannot set up {depth} reads of the n-gram table at the same time (--ngram-queue-depth). Their buffers take {} \
         of locked memory, and the limit for all programs of this user together is {} (`ulimit -l`)",
        units::bytes(*bytes as u64),
        units::limit(*limit)
    )]
    Reader {
        /// The queue depth.
        depth: usize,
        /// Bytes of the buffers.
        bytes: usize,
        /// `RLIMIT_MEMLOCK`.
        limit: u64,
        /// The cause.
        source: DirectIoError,
    },
    /// The table does not fit into the RAM. Nothing was read.
    #[error(
        "the n-gram table takes {} of RAM with --ngram-table ram, but only {} are available, {} short",
        units::bytes(*needed),
        units::bytes(*available),
        units::bytes(needed.saturating_sub(*available))
    )]
    NotEnoughRam {
        /// Bytes of the table.
        needed: u64,
        /// What the kernel says is available.
        available: u64,
    },
    /// `/proc/meminfo` could not be read, so the space cannot be checked.
    #[error("cannot read MemAvailable from /proc/meminfo")]
    UnknownRam,
    /// The table could not be loaded into the RAM.
    #[error("loading the n-gram table from {path} into RAM: {source}")]
    Load {
        /// The file.
        path: PathBuf,
        /// The cause.
        source: std::io::Error,
    },
    /// The configuration cannot work.
    #[error("n-gram configuration: {0}")]
    Config(String),
    /// The file does not hold the whole table.
    #[error("{path} has {pages} complete pages, but the n-gram table ends at page {needed}")]
    TableTruncated {
        /// The file.
        path: PathBuf,
        /// Its complete pages.
        pages: u64,
        /// The end of the table.
        needed: u64,
    },
}

/// Where the rows are read from while the model runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TablePlace {
    /// From the pack, through a cache. The pack has to be on an SSD.
    #[default]
    Ssd,
    /// From ordinary memory that holds the whole table, [`TABLE_BYTES`], loaded once at the start.
    Ram,
}

impl fmt::Display for TablePlace {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Ssd => "ssd",
            Self::Ram => "ram",
        })
    }
}

impl FromStr for TablePlace {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        match text {
            "ssd" => Ok(Self::Ssd),
            "ram" => Ok(Self::Ram),
            _ => Err("must be ssd or ram".to_owned()),
        }
    }
}

/// How to run the store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramConfig {
    /// Where the rows are read from while the model runs. With [`TablePlace::Ram`] there is no cache and no queue.
    pub table: TablePlace,
    /// Memory for cached rows, bookkeeping included. It is taken, and touched, at start.
    pub cache_bytes: usize,
    /// Page reads that can be in flight at once, a multiple of [`GRAM_ROWS`]. Their buffers count
    /// against `RLIMIT_MEMLOCK`, often 8 MiB or 2,048 pages, which all of the user's processes share.
    pub queue_depth: usize,
    /// How long `collect` waits for the drive before it gives up.
    pub timeout: Duration,
    /// Threads that load the table with [`TablePlace::Ram`].
    pub readers: usize,
}

impl NgramConfig {
    /// The SSD, with 256 MiB of cache, a queue for two windows of 8 tokens, and 10 s.
    pub const DEFAULT: Self = Self {
        table: TablePlace::Ssd,
        cache_bytes: 256 << 20,
        queue_depth: 256,
        timeout: Duration::from_secs(10),
        readers: 6,
    };
}

impl Default for NgramConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Where the table is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableLocation<'a> {
    /// The file holding it.
    pub path: &'a Path,
    /// The page of its first row.
    pub first_page: u64,
}

impl<'a> TableLocation<'a> {
    /// Where it is in a pack.
    fn of(pack: &'a Pack) -> Self {
        Self {
            path: pack.path(),
            first_page: pack.ngram().offset / PAGE_SIZE as u64,
        }
    }

    /// Refuses a file that ends before the table does, from its complete pages.
    pub(super) fn check(&self, pages: u64) -> Result<(), NgramError> {
        let needed = self.first_page + TABLE_PAGES;
        if pages < needed {
            return Err(NgramError::TableTruncated {
                path: self.path.to_owned(),
                pages,
                needed,
            });
        }

        Ok(())
    }
}

/// Consecutive tokens of one sequence.
#[derive(Clone, Copy, Debug)]
pub struct NgramWindow<'a> {
    /// The tokens before the window.
    pub context: NgramContext,
    /// The window's tokens.
    pub tokens: &'a [u32],
}

/// What a request did, in n-grams of [`GRAM_ROWS`] rows each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Requested {
    /// N-grams whose reads were started.
    pub started: usize,
    /// N-grams that found the queue, or their cache set, full. `collect` will read them.
    pub deferred: usize,
}

/// Where rows are delivered, `[tokens, 16, 128]` bytes.
pub(super) enum Target<'a> {
    /// Memory the GPU reads, from this token on.
    Mailbox(&'a RowMailbox, usize),
    /// Ordinary memory.
    Bytes(&'a mut [u8]),
}

impl Target<'_> {
    /// Writes one n-gram's rows at its place in the window.
    pub fn put(&mut self, (place, rows): (usize, &[u8])) -> Result<(), NgramError> {
        match self {
            Self::Mailbox(mailbox, first) => {
                Ok(mailbox.write(((*first * TOKEN_GRAMS + place) * GRAM_BYTES, rows))?)
            }
            Self::Bytes(bytes) => {
                bytes[place * GRAM_BYTES..(place + 1) * GRAM_BYTES].copy_from_slice(rows);
                Ok(())
            }
        }
    }

    /// Checks that a window fits.
    pub fn check(&self, tokens: usize) -> Result<(), NgramError> {
        let limit = match self {
            Self::Mailbox(mailbox, first) => mailbox.capacity().saturating_sub(*first),
            Self::Bytes(bytes) => bytes.len() / TOKEN_BYTES,
        };
        if tokens <= limit {
            return Ok(());
        }

        Err(NgramError::WindowTooLong { tokens, limit })
    }
}

/// Computes the n-grams of a window, after checking it.
pub(super) fn load_grams(
    (window, grams): (NgramWindow<'_>, &mut Vec<Gram>),
) -> Result<(), NgramError> {
    if window.tokens.len() > MAX_WINDOW {
        return Err(NgramError::WindowTooLong {
            tokens: window.tokens.len(),
            limit: MAX_WINDOW,
        });
    }

    let outside = window
        .tokens
        .iter()
        .find(|token| usize::try_from(**token).is_ok_and(|id| id >= VOCAB));
    if let Some(token) = outside {
        return Err(NgramError::Token(*token));
    }

    grams.clear();
    let mut context = window.context;
    for token in window.tokens {
        grams.extend(context.grams(*token));
        context = context.then(*token);
    }

    Ok(())
}

/// What holds the rows. It is chosen once, and asked once for each window, not for each row.
enum Rows {
    /// The SSD, behind a cache.
    Ssd(Box<SsdStore>),
    /// Memory.
    Ram(RamStore),
}

impl Rows {
    /// Delivers a window's rows.
    fn deliver(
        &mut self,
        (start, window, target): (Instant, NgramWindow<'_>, Target<'_>),
    ) -> Result<(), NgramError> {
        match self {
            Self::Ssd(store) => store.deliver((start, window, target)),
            Self::Ram(store) => store.deliver((window, target)),
        }
    }
}

/// The n-gram table. One thread drives it. The rows are the same bytes wherever they come from.
pub struct NgramStore {
    /// What holds the rows.
    rows: Rows,
}

impl NgramStore {
    /// Opens the table of a pack.
    ///
    /// # Errors
    ///
    /// With the table on the SSD, fails if the pack is on a rotational disk or an unknown device, or the configuration
    /// cannot work. With the table in RAM, fails if that does not suffice, with the numbers, or the pack cannot be read.
    pub fn open((pack, config): (&Pack, NgramConfig)) -> Result<Self, NgramError> {
        Self::open_at((TableLocation::of(pack), config))
    }

    /// Opens a table at a page of any file.
    ///
    /// # Errors
    ///
    /// As [`Self::open`], and if the file ends before the table does.
    pub fn open_at(
        (location, config): (TableLocation<'_>, NgramConfig),
    ) -> Result<Self, NgramError> {
        let rows = match config.table {
            TablePlace::Ssd => Rows::Ssd(Box::new(SsdStore::open_at((location, config))?)),
            TablePlace::Ram => Rows::Ram(RamStore::load((location, config.readers))?),
        };
        Ok(Self { rows })
    }

    /// Checks that [`Self::open`] can read from the pack like this, without taking the memory for the rows. Whether a table
    /// in RAM fits is for [`crate::ram::RamPlan`].
    ///
    /// # Errors
    ///
    /// As [`Self::open`].
    pub fn probe((pack, config): (&Pack, NgramConfig)) -> Result<(), NgramError> {
        let location = TableLocation::of(pack);
        match config.table {
            TablePlace::Ssd => SsdStore::probe((location, config)),
            TablePlace::Ram => super::ram::probe(location),
        }
    }

    /// The counters, which any thread can read while the store runs.
    #[must_use]
    pub fn counters(&self) -> Arc<NgramCounters> {
        match &self.rows {
            Rows::Ssd(store) => store.counters(),
            Rows::Ram(store) => store.counters(),
        }
    }

    /// The n-grams the cache can hold. 0 if the table is in RAM, which has no cache.
    #[must_use]
    pub fn cached_grams(&self) -> usize {
        match &self.rows {
            Rows::Ssd(store) => store.cached_grams(),
            Rows::Ram(_) => 0,
        }
    }

    /// Starts reading what a window needs and the cache lacks. Never waits. Tokens may be guesses: a
    /// failed read of one that is never collected is only counted. If the table is in RAM, there is nothing to start,
    /// and this only checks the window.
    ///
    /// # Errors
    ///
    /// Fails if a token is outside the vocabulary, the window is too long or the reader fails.
    pub fn request(&mut self, window: NgramWindow<'_>) -> Result<Requested, NgramError> {
        match &mut self.rows {
            Rows::Ssd(store) => store.request(window),
            Rows::Ram(store) => store.check(window),
        }
    }

    /// Delivers a window's rows to a mailbox and rings it, waiting for the drive as needed. On failure
    /// the mailbox is marked failed, so a kernel waiting on it stops at once.
    ///
    /// The rows are `[tokens, 16, 128]` FP8 bytes, in head order, for the tokens in order.
    ///
    /// # Errors
    ///
    /// Fails if any row could not be read, after which the window's rows are not usable.
    pub fn collect(
        &mut self,
        (window, mailbox): (NgramWindow<'_>, &RowMailbox),
    ) -> Result<(), NgramError> {
        self.collect_batch((&[window], mailbox))
    }

    /// As [`Self::collect`], for the windows of several sequences, whose rows are delivered one after the other.
    /// The timeout counts for all of them together.
    ///
    /// # Errors
    ///
    /// As [`Self::collect`], and then no window's rows are usable.
    pub fn collect_batch(
        &mut self,
        (windows, mailbox): (&[NgramWindow<'_>], &RowMailbox),
    ) -> Result<(), NgramError> {
        let start = Instant::now();
        let mut first = 0;
        let delivered = windows.iter().try_for_each(|window| {
            let target = Target::Mailbox(mailbox, first);
            first += window.tokens.len();
            self.rows.deliver((start, *window, target))
        });
        match delivered {
            Ok(()) => mailbox.publish(),
            Err(_) => mailbox.fail(),
        }

        delivered
    }

    /// As [`Self::collect`], to ordinary memory.
    ///
    /// # Errors
    ///
    /// As [`Self::collect`].
    pub fn collect_bytes(
        &mut self,
        (window, out): (NgramWindow<'_>, &mut [u8]),
    ) -> Result<(), NgramError> {
        self.rows
            .deliver((Instant::now(), window, Target::Bytes(out)))
    }

    /// Takes in finished reads without waiting.
    ///
    /// # Errors
    ///
    /// Fails if the reader fails. A failed read is not an error here.
    pub fn advance(&mut self) -> Result<(), NgramError> {
        match &mut self.rows {
            Rows::Ssd(store) => store.advance(),
            Rows::Ram(_) => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    mod table_place {
        use super::super::TablePlace;

        #[test]
        fn reads_back_what_it_prints() {
            for place in [TablePlace::Ssd, TablePlace::Ram] {
                assert_eq!(place.to_string().parse(), Ok(place));
            }

            assert!("SSD".parse::<TablePlace>().is_err());
        }
    }
}
