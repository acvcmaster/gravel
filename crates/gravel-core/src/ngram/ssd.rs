//! The n-gram table on the SSD: reads n-grams into the cache and delivers the rows of a window from there.

use std::sync::Arc;
use std::time::{Duration, Instant};

use gravel_metrics::units;
use gravel_model::pack::NGRAM_ROW_BYTES;
use gravel_sys::direct_io::{
    Completion, DirectFile, PAGE_SIZE, PageRead, PageReader, ReadStatus, UringMode,
};
use gravel_sys::pinned::locked_limit;

use super::cache::{EntryState, GramCache};
use super::hash::{GRAM_ROWS, Gram, TOKEN_GRAMS};
use super::metrics::NgramCounters;
use super::store::{
    MAX_WINDOW, NgramConfig, NgramError, NgramWindow, Requested, TableLocation, Target, load_grams,
};

/// Rows of one page.
const PAGE_ROWS: u64 = (PAGE_SIZE / NGRAM_ROW_BYTES) as u64;
/// How long `collect` spins before it sleeps between looks. It covers the slowest reads of a healthy
/// drive, because waking up costs about as much as a read.
const SPIN: Duration = Duration::from_millis(2);
/// The sleep between looks after [`SPIN`].
const NAP: Duration = Duration::from_micros(50);

/// An n-gram being read.
#[derive(Clone, Copy, Debug)]
struct Flight {
    /// The cache entry it fills.
    entry: usize,
    /// Its rows, in head order.
    rows: [u64; GRAM_ROWS],
    /// Reads still out.
    remaining: usize,
    /// The first failure.
    failure: Option<(u64, ReadStatus)>,
    /// When its reads were submitted.
    submitted: Instant,
}

/// An n-gram of the window being collected whose rows are still on their way.
#[derive(Clone, Copy, Debug)]
struct Pending {
    /// Its cache entry.
    entry: usize,
    /// Its flight.
    flight: usize,
    /// Its place in the window, in n-grams.
    place: usize,
}

/// The error for a cache that cannot hold anything.
fn too_small(config: NgramConfig) -> NgramError {
    NgramError::Config(format!(
        "a cache of {} is below the smallest, {}",
        units::bytes(config.cache_bytes as u64),
        units::bytes(GramCache::MIN_BYTES as u64)
    ))
}

/// The n-gram table behind its cache. One thread drives it.
pub(super) struct SsdStore {
    /// The reader.
    reader: PageReader,
    /// The page of the table's first row.
    first_page: u64,
    /// The cache.
    cache: GramCache,
    /// One slot per n-gram that can be in flight. A finished slot keeps its failure until it is reused.
    flights: Vec<Flight>,
    /// Slots of `flights` not in use.
    free_flights: Vec<usize>,
    /// Reads prepared and not yet submitted.
    batch: Vec<PageRead>,
    /// Finished reads, drained at once.
    completions: Vec<Completion>,
    /// The n-grams of the window at hand.
    grams: Vec<Gram>,
    /// The n-grams `collect` waits for.
    pending: Vec<Pending>,
    /// The counters.
    counters: Arc<NgramCounters>,
    /// How long `collect` waits.
    timeout: Duration,
}

impl SsdStore {
    /// Opens the file and sets up the reads, after checking the configuration.
    fn reader(
        (location, config): (TableLocation<'_>, NgramConfig),
    ) -> Result<PageReader, NgramError> {
        let depth = config.queue_depth;
        if depth == 0 || !depth.is_multiple_of(GRAM_ROWS) {
            return Err(NgramError::Config(format!(
                "a queue depth of {depth} is not a positive multiple of {GRAM_ROWS}"
            )));
        }

        if config.cache_bytes < GramCache::MIN_BYTES {
            return Err(too_small(config));
        }

        let file = DirectFile::open(location.path)?;
        location.check(file.pages())?;
        PageReader::new((vec![file], depth, UringMode::DeferTaskrun)).map_err(|source| {
            NgramError::Reader {
                depth,
                bytes: depth * PAGE_SIZE,
                limit: locked_limit(),
                source,
            }
        })
    }

    /// Checks that a table can be read like this.
    ///
    /// # Errors
    ///
    /// As [`Self::open_at`].
    pub fn probe(request: (TableLocation<'_>, NgramConfig)) -> Result<(), NgramError> {
        Self::reader(request).map(drop)
    }

    /// Opens a table at a page of any file.
    ///
    /// # Errors
    ///
    /// Fails if the file is on a rotational disk or an unknown device, if it ends before the table does, and if the
    /// configuration cannot work.
    pub fn open_at(
        (location, config): (TableLocation<'_>, NgramConfig),
    ) -> Result<Self, NgramError> {
        let reader = Self::reader((location, config))?;
        let cache = GramCache::new(config.cache_bytes).ok_or_else(|| too_small(config))?;
        let idle = Flight {
            entry: 0,
            rows: [0; GRAM_ROWS],
            remaining: 0,
            failure: None,
            submitted: Instant::now(),
        };
        let depth = config.queue_depth;
        let flights = depth / GRAM_ROWS;
        Ok(Self {
            reader,
            first_page: location.first_page,
            cache,
            flights: vec![idle; flights],
            free_flights: (0..flights).collect(),
            batch: Vec::with_capacity(depth),
            completions: Vec::with_capacity(depth),
            grams: Vec::with_capacity(MAX_WINDOW * TOKEN_GRAMS),
            pending: Vec::with_capacity(MAX_WINDOW * TOKEN_GRAMS),
            counters: Arc::new(NgramCounters::default()),
            timeout: config.timeout,
        })
    }

    /// The counters, which any thread can read while the store runs.
    pub fn counters(&self) -> Arc<NgramCounters> {
        Arc::clone(&self.counters)
    }

    /// The n-grams the cache can hold.
    pub fn cached_grams(&self) -> usize {
        self.cache.capacity()
    }

    /// Starts reading what a window needs and the cache lacks. Never waits. Tokens may be guesses: a
    /// failed read of one that is never collected is only counted.
    ///
    /// # Errors
    ///
    /// Fails if a token is outside the vocabulary, the window is too long or the reader fails.
    pub fn request(&mut self, window: NgramWindow<'_>) -> Result<Requested, NgramError> {
        load_grams((window, &mut self.grams))?;
        self.advance()?;
        let mut requested = Requested::default();
        for place in 0..self.grams.len() {
            let gram = self.grams[place];
            if self.cache.find(gram).is_some() {
                continue;
            }

            match self.prepare(gram) {
                Some(_) => requested.started += 1,
                None => requested.deferred += 1,
            }
        }

        self.submit()?;
        Ok(requested)
    }

    /// Takes in finished reads without waiting.
    ///
    /// # Errors
    ///
    /// Fails if the reader fails. A failed read is not an error here.
    pub fn advance(&mut self) -> Result<(), NgramError> {
        let Self {
            reader,
            completions,
            flights,
            free_flights,
            cache,
            counters,
            ..
        } = self;
        reader.poll(completions)?;
        if completions.is_empty() {
            return Ok(());
        }

        let now = Instant::now();
        for completion in completions.drain(..) {
            let (index, head) = split_tag(completion.tag);
            let flight = &mut flights[index];
            let row = flight.rows[head];
            let complete = completion.status == ReadStatus::Complete;
            if complete {
                let page = reader.page(&completion.slot);
                cache
                    .row_mut((flight.entry, head))
                    .copy_from_slice(&page[row_range(row)]);
            } else {
                flight.failure.get_or_insert((row, completion.status));
            }

            reader.release(completion.slot);
            counters.completed((now.duration_since(flight.submitted), !complete));
            flight.remaining -= 1;
            if flight.remaining == 0 {
                cache.finish((flight.entry, flight.failure.is_none()));
                free_flights.push(index);
            }
        }

        Ok(())
    }

    /// Takes a cache entry and a flight for an n-gram and adds its reads to the batch. Returns the
    /// flight, or `None` if there is no room for now.
    fn prepare(&mut self, gram: Gram) -> Option<usize> {
        let index = *self.free_flights.last()?;
        let allocation = self.cache.allocate(gram)?;
        self.free_flights.pop();
        if allocation.wasted {
            self.counters.wasted(GRAM_ROWS as u64);
        }

        let rows = gram.rows();
        self.flights[index] = Flight {
            entry: allocation.entry,
            rows,
            remaining: GRAM_ROWS,
            failure: None,
            submitted: Instant::now(),
        };
        let first_page = self.first_page;
        self.batch
            .extend(rows.iter().enumerate().map(|(head, row)| PageRead {
                file: 0,
                page: first_page + row / PAGE_ROWS,
                tag: (index * GRAM_ROWS + head) as u64,
            }));
        Some(index)
    }

    /// Submits the batch. If that fails, gives up the n-grams in it.
    fn submit(&mut self) -> Result<(), NgramError> {
        if self.batch.is_empty() {
            return Ok(());
        }

        let submitted = self.reader.submit(&self.batch);
        if let Ok(accepted) = submitted {
            // Every flight stands for `GRAM_ROWS` page buffers, and buffers are released as soon as
            // their read is seen, so a free flight always has room.
            assert_eq!(accepted, self.batch.len(), "the reader ran out of buffers");
            self.counters
                .submitted((accepted as u64, self.reader.in_flight() as u64));
        } else {
            for read in self.batch.iter().step_by(GRAM_ROWS) {
                let (index, _) = split_tag(read.tag);
                self.flights[index].remaining = 0;
                self.cache.finish((self.flights[index].entry, false));
                self.free_flights.push(index);
            }
        }

        self.batch.clear();
        submitted?;
        Ok(())
    }

    /// Delivers a window's rows, in as many rounds as the queue and the cache sets make necessary. The timeout counts
    /// from `start`.
    pub fn deliver(
        &mut self,
        (start, window, mut target): (Instant, NgramWindow<'_>, Target<'_>),
    ) -> Result<(), NgramError> {
        let began = Instant::now();
        target.check(window.tokens.len())?;
        load_grams((window, &mut self.grams))?;
        self.advance()?;
        let mut next = 0;
        while next < self.grams.len() {
            next = self.start_round((next, &mut target))?;
            if self.pending.is_empty() && next < self.grams.len() {
                // Other n-grams' reads hold every flight or the whole set; any of them helps.
                let before = self.reader.in_flight();
                self.wait_until((start, |store| store.reader.in_flight() < before))?;
            }

            self.finish_round((start, &mut target))?;
        }

        self.counters.waited(began.elapsed());
        Ok(())
    }

    /// Walks the window from an n-gram on: delivers what is ready, and notes and starts the rest. Stops
    /// where there is no room, and returns that place. Takes in no finished reads, so that nothing in
    /// `pending` can be evicted before it is delivered.
    fn start_round(
        &mut self,
        (from, target): (usize, &mut Target<'_>),
    ) -> Result<usize, NgramError> {
        self.pending.clear();
        let mut next = from;
        while next < self.grams.len() {
            let gram = self.grams[next];
            let found = self.cache.find(gram);
            match found {
                Some(entry) if self.cache.state(entry) == EntryState::Ready => {
                    self.put((entry, next, target))?;
                }
                _ => {
                    let flight = match found {
                        Some(entry) => self.flight_of(entry),
                        None => self.prepare(gram),
                    };
                    let Some(flight) = flight else {
                        break;
                    };

                    self.pending.push(Pending {
                        entry: self.flights[flight].entry,
                        flight,
                        place: next,
                    });
                }
            }

            next += 1;
        }

        self.submit()?;
        Ok(next)
    }

    /// Waits for everything `start_round` noted and delivers it.
    fn finish_round(
        &mut self,
        (start, target): (Instant, &mut Target<'_>),
    ) -> Result<(), NgramError> {
        for index in 0..self.pending.len() {
            let Pending {
                entry,
                flight,
                place,
            } = self.pending[index];
            self.wait_until((start, |store| {
                store.cache.state(entry) != EntryState::Loading
            }))?;
            if let Some((row, status)) = self.flights[flight].failure {
                return Err(NgramError::Read { row, status });
            }

            self.put((entry, place, target))?;
        }

        Ok(())
    }

    /// The flight that fills an entry.
    fn flight_of(&self, entry: usize) -> Option<usize> {
        self.flights
            .iter()
            .position(|flight| flight.remaining > 0 && flight.entry == entry)
    }

    /// Copies an entry's rows to the target.
    fn put(
        &mut self,
        (entry, place, target): (usize, usize, &mut Target<'_>),
    ) -> Result<(), NgramError> {
        let first = self.cache.deliver(entry);
        self.counters.delivered((GRAM_ROWS as u64, !first));
        target.put((place, self.cache.rows(entry)))
    }

    /// Takes in finished reads until a condition holds, or the timeout passes since `start`.
    fn wait_until(
        &mut self,
        (start, done): (Instant, impl Fn(&Self) -> bool),
    ) -> Result<(), NgramError> {
        loop {
            self.advance()?;
            if done(self) {
                return Ok(());
            }

            let waited = start.elapsed();
            if waited > self.timeout {
                return Err(NgramError::Timeout(self.timeout));
            }

            if waited > SPIN {
                std::thread::sleep(NAP);
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

/// The flight and the head of a read's tag.
#[expect(
    clippy::cast_possible_truncation,
    reason = "tags are made from small indices"
)]
fn split_tag(tag: u64) -> (usize, usize) {
    let tag = tag as usize;
    (tag / GRAM_ROWS, tag % GRAM_ROWS)
}

/// The bytes of a row within its page.
fn row_range(row: u64) -> std::ops::Range<usize> {
    let start = (row % PAGE_ROWS) as usize * NGRAM_ROW_BYTES;
    start..start + NGRAM_ROW_BYTES
}

#[cfg(test)]
pub(super) mod tests {
    use super::{
        GRAM_ROWS, NGRAM_ROW_BYTES, NgramConfig, NgramError, NgramWindow, PAGE_SIZE, ReadStatus,
        SsdStore, TableLocation,
    };
    use crate::ngram::cache::GramCache;
    use crate::ngram::hash::NgramContext;
    use crate::ngram::store::{NgramStore, TABLE_PAGES, TOKEN_BYTES};
    use gravel_sys::file::{make_sparse, write_all_at};
    use std::fs::File;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    /// The queue of most tests. Tests run in parallel and share the user's locked memory, so it is small.
    pub const QUEUE: usize = 64;
    /// The page the test tables start at, as a pack's does not start at page 0 either.
    pub const FIRST_PAGE: u64 = 3;

    /// A sparse file as long as the real table, where only the rows a test asks for are written.
    pub struct Table {
        /// Its directory, removed at the end.
        dir: PathBuf,
        /// The file's path.
        path: PathBuf,
        /// The file, for writing.
        pub file: File,
    }

    /// The bytes of a row in a test table: its number, and then a pattern of it.
    pub fn content(row: u64) -> [u8; NGRAM_ROW_BYTES] {
        std::array::from_fn(|index| {
            let byte = row.to_le_bytes()[index % 8];
            byte.wrapping_add(u8::try_from(index / 8).unwrap())
        })
    }

    impl Table {
        /// Creates the table on the workspace's disk, which is an SSD.
        pub fn new(name: &str) -> Self {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/ngram-test")
                .join(format!("{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("table.bin");
            let file = File::create(&path).unwrap();
            // Rows are written far into the 20.5 GB file. Unless it is sparse, NTFS first writes zeros to everything
            // below each write, gigabytes on a slow disk, which starves the reads of the tests running beside it.
            make_sparse(&file).unwrap();
            file.set_len((FIRST_PAGE + TABLE_PAGES) * PAGE_SIZE as u64)
                .unwrap();
            Self { dir, path, file }
        }

        /// Writes the rows a window needs, and returns what collecting it must deliver.
        pub fn fill(&self, window: NgramWindow<'_>) -> Vec<u8> {
            let mut context = window.context;
            let mut expected = Vec::new();
            for token in window.tokens {
                for row in context.grams(*token).iter().flat_map(|gram| gram.rows()) {
                    let offset = FIRST_PAGE * PAGE_SIZE as u64 + row * NGRAM_ROW_BYTES as u64;
                    write_all_at(&self.file, (&content(row), offset)).unwrap();
                    expected.extend(content(row));
                }

                context = context.then(*token);
            }

            self.file.sync_all().unwrap();
            expected
        }

        /// Where it is.
        pub fn location(&self) -> TableLocation<'_> {
            TableLocation {
                path: &self.path,
                first_page: FIRST_PAGE,
            }
        }

        /// Opens a store that reads it from the SSD.
        pub fn open(&self, (cache_bytes, queue_depth): (usize, usize)) -> NgramStore {
            let location = self.location();
            let config = NgramConfig {
                cache_bytes,
                queue_depth,
                // No test here is about the timeout. A window read in many small rounds can take seconds on the slow disks
                // of shared CI machines, so it must not end a test.
                timeout: Duration::from_secs(60),
                ..NgramConfig::default()
            };
            NgramStore::open_at((location, config)).unwrap()
        }
    }

    impl Drop for Table {
        fn drop(&mut self) {
            drop(std::fs::remove_dir_all(&self.dir));
        }
    }

    /// Collects a window into fresh memory.
    pub fn collect(store: &mut NgramStore, window: NgramWindow<'_>) -> Result<Vec<u8>, NgramError> {
        let mut out = vec![0x55; window.tokens.len() * TOKEN_BYTES];
        store.collect_bytes((window, &mut out))?;
        Ok(out)
    }

    /// A window at the start of a sequence.
    pub fn window(tokens: &[u32]) -> NgramWindow<'_> {
        NgramWindow {
            context: NgramContext::START,
            tokens,
        }
    }

    mod collect_rows {
        use super::{GRAM_ROWS, GramCache, QUEUE, Table, collect, window};

        #[test]
        fn delivers_every_row_in_head_order_cold_and_warm() {
            let table = Table::new("cold-warm");
            let tokens = [5, 6, 7, 248_044, 8, 5, 6, 7];
            let expected = table.fill(window(&tokens));
            let mut store = table.open((1 << 20, QUEUE));
            assert!(collect(&mut store, window(&tokens)).unwrap() == expected);
            let cold = store.counters().snapshot();
            assert!(collect(&mut store, window(&tokens)).unwrap() == expected);
            let warm = store.counters().snapshot();
            assert_eq!(warm.reads, cold.reads, "the second time reads nothing");
            assert_eq!(warm.row_hits - cold.row_hits, 8 * 16);
            assert_eq!(cold.row_misses, cold.reads);
            assert_eq!((cold.in_flight, cold.failed_reads), (0, 0));
        }

        #[test]
        fn works_when_the_queue_and_the_cache_are_far_smaller_than_the_window() {
            let table = Table::new("tiny");
            let tokens: Vec<u32> = (0..200).map(|index| index * 911 % 50).collect();
            let expected = table.fill(window(&tokens));
            let mut store = table.open((GramCache::MIN_BYTES, GRAM_ROWS));
            for _ in 0..2 {
                assert!(collect(&mut store, window(&tokens)).unwrap() == expected);
            }

            assert!(store.counters().snapshot().peak_in_flight <= GRAM_ROWS as u64);
        }

        #[test]
        fn matches_after_random_requests_for_other_tokens() {
            let table = Table::new("random");
            let mut state = 0x1234_5678_9abc_def1u64;
            let mut next = |limit: u64| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                u32::try_from(state % limit).unwrap()
            };
            // Two sets of 8 entries and a queue of 4 n-grams keep eviction and deferral busy.
            let mut store = table.open((2 * GramCache::MIN_BYTES, 4 * GRAM_ROWS));
            for _ in 0..120 {
                let drafted: Vec<u32> = (0..8).map(|_| next(6)).collect();
                let real: Vec<u32> = (0..=next(8)).map(|_| next(6)).collect();
                table.fill(window(&drafted));
                let expected = table.fill(window(&real));
                store.request(window(&drafted)).unwrap();
                store.request(window(&real)).unwrap();
                assert!(collect(&mut store, window(&real)).unwrap() == expected);
            }

            assert!(store.counters().snapshot().wasted_rows > 0);
        }
    }

    mod request_rows {
        use super::{NgramContext, NgramWindow, QUEUE, Table, collect, window};

        #[test]
        fn makes_collect_read_nothing_more_and_rejected_drafts_cost_only_reads() {
            let table = Table::new("drafts");
            let accepted = [10, 11];
            let drafted = [10, 11, 12, 13];
            let expected = table.fill(window(&accepted));
            table.fill(window(&drafted));
            let mut store = table.open((1 << 20, QUEUE));
            let requested = store.request(window(&drafted)).unwrap();
            assert_eq!((requested.started, requested.deferred), (8, 0));
            assert_eq!(store.request(window(&drafted)).unwrap().started, 0);
            assert!(collect(&mut store, window(&accepted)).unwrap() == expected);
            assert_eq!(store.counters().snapshot().reads, 8 * 8);

            // The token that replaces the first rejected one shares no n-gram with it.
            let replacement = NgramWindow {
                context: NgramContext::after(&accepted),
                tokens: &[99],
            };
            let expected = table.fill(replacement);
            assert!(collect(&mut store, replacement).unwrap() == expected);
        }

        #[test]
        fn defers_what_does_not_fit_the_queue() {
            let table = Table::new("deferred");
            let tokens = [1, 2, 3];
            let expected = table.fill(window(&tokens));
            let mut store = table.open((1 << 20, 16));
            let requested = store.request(window(&tokens)).unwrap();
            assert_eq!((requested.started, requested.deferred), (2, 4));
            assert!(collect(&mut store, window(&tokens)).unwrap() == expected);
        }
    }

    mod probe {
        use super::{NgramConfig, NgramError, QUEUE, SsdStore, Table, TableLocation};

        #[test]
        fn finds_what_opening_would_find() {
            let table = Table::new("probe");
            let config = NgramConfig {
                queue_depth: QUEUE,
                ..NgramConfig::DEFAULT
            };
            SsdStore::probe((table.location(), config)).unwrap();
            let bad = NgramConfig {
                queue_depth: 20,
                ..config
            };
            let refused = SsdStore::probe((table.location(), bad));
            assert!(matches!(refused, Err(NgramError::Config(_))));
            let short = TableLocation {
                first_page: super::FIRST_PAGE + 1,
                ..table.location()
            };
            let refused = SsdStore::probe((short, config));
            assert!(matches!(refused, Err(NgramError::TableTruncated { .. })));
        }

        #[test]
        // The refusal comes from `io_uring`, which takes at most 32,768 entries, and from the limit on locked memory.
        // Overlapped reads on Windows have neither, and really can keep 65,536 reads in flight.
        #[cfg(target_os = "linux")]
        fn names_the_option_if_the_reads_cannot_be_set_up() {
            let table = Table::new("probe-depth");
            // More than `io_uring` takes, whatever the limit on locked memory.
            let config = NgramConfig {
                queue_depth: 65_536,
                ..NgramConfig::DEFAULT
            };
            let error = SsdStore::probe((table.location(), config)).unwrap_err();
            let text = error.to_string();
            assert!(
                text.contains("cannot set up 65536 reads") && text.contains("--ngram-queue-depth"),
                "{text}"
            );
        }
    }

    mod failures {
        use super::{
            NgramConfig, NgramError, NgramStore, PAGE_SIZE, QUEUE, ReadStatus, TABLE_PAGES, Table,
            TableLocation, collect, window,
        };

        #[test]
        fn a_read_that_comes_up_short_is_an_error_and_is_not_cached() {
            let table = Table::new("short");
            let tokens = [20, 21];
            let expected = table.fill(window(&tokens));
            let mut store = table.open((1 << 20, QUEUE));
            let whole = (super::FIRST_PAGE + TABLE_PAGES) * PAGE_SIZE as u64;
            table.file.set_len(PAGE_SIZE as u64).unwrap();
            // A failed read of a drafted token is no error until someone needs the row.
            store.request(window(&tokens)).unwrap();
            let error = collect(&mut store, window(&tokens)).unwrap_err();
            assert!(
                matches!(
                    error,
                    NgramError::Read {
                        status: ReadStatus::Short(0),
                        ..
                    }
                ),
                "{error}"
            );
            assert!(store.counters().snapshot().failed_reads > 0);

            // Once the file is whole again the same store delivers the right rows.
            table.file.set_len(whole).unwrap();
            assert!(table.fill(window(&tokens)) == expected);
            while store.counters().snapshot().in_flight > 0 {
                store.advance().unwrap();
            }

            assert!(collect(&mut store, window(&tokens)).unwrap() == expected);
        }

        #[test]
        fn a_truncated_table_is_refused_at_open() {
            let table = Table::new("truncated");
            let location = TableLocation {
                path: &table.path,
                first_page: super::FIRST_PAGE + 1,
            };
            let opened = NgramStore::open_at((location, NgramConfig::default()));
            assert!(matches!(opened, Err(NgramError::TableTruncated { .. })));
        }

        #[test]
        fn bad_tokens_windows_and_configurations_are_refused() {
            let table = Table::new("refused");
            let mut store = table.open((1 << 20, QUEUE));
            let outside = store.request(window(&[1, 248_320]));
            assert!(matches!(outside, Err(NgramError::Token(248_320))));
            let long = store.request(window(&[1; 1025]));
            assert!(matches!(long, Err(NgramError::WindowTooLong { .. })));
            let small = store.collect_bytes((window(&[1, 2]), &mut [0; 2048]));
            assert!(matches!(
                small,
                Err(NgramError::WindowTooLong { limit: 1, .. })
            ));
            for (cache_bytes, queue_depth) in [(100, 256), (1 << 20, 0), (1 << 20, 20)] {
                let location = TableLocation {
                    path: &table.path,
                    first_page: super::FIRST_PAGE,
                };
                let config = NgramConfig {
                    cache_bytes,
                    queue_depth,
                    ..NgramConfig::default()
                };
                let opened = NgramStore::open_at((location, config));
                assert!(matches!(opened, Err(NgramError::Config(_))));
            }
        }
    }
}
