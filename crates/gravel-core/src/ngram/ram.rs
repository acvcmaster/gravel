//! The n-gram table in ordinary memory: loaded once, then only copied from.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use gravel_cpu::Topology;
use gravel_cpu::topology::confine_current_thread;
use gravel_model::pack::NGRAM_ROW_BYTES;
use gravel_sys::direct_io::PAGE_SIZE;
use gravel_sys::file::UnbufferedFile;
use gravel_sys::host_memory::HostMemory;

use super::cache::GRAM_BYTES;
use super::hash::Gram;
use super::metrics::NgramCounters;
use super::store::{
    MAX_WINDOW, NgramError, NgramWindow, Requested, TABLE_BYTES, TOKEN_BYTES, TableLocation,
    Target, load_grams,
};
use crate::experts::store::available_bytes;

/// Bytes that one read takes, a huge page, so that each is first touched by one thread.
const PIECE: usize = 2 << 20;

/// Opens the file for direct reads: a copy of the table in the page cache would compete with the one that is loaded. The
/// disk may be a rotational one, because it is only read here.
fn open(location: TableLocation<'_>) -> Result<UnbufferedFile, NgramError> {
    let failed = |source| NgramError::Load {
        path: location.path.to_owned(),
        source,
    };
    let file = UnbufferedFile::open(location.path).map_err(failed)?;
    let bytes = file.length().map_err(failed)?;
    location.check(bytes / PAGE_SIZE as u64)?;
    Ok(file)
}

/// Checks that the table can be read from a file.
pub(super) fn probe(location: TableLocation<'_>) -> Result<(), NgramError> {
    open(location).map(drop)
}

/// Refuses a table that does not fit into what is available.
fn check_ram((needed, available): (u64, u64)) -> Result<(), NgramError> {
    if needed > available {
        return Err(NgramError::NotEnoughRam { needed, available });
    }

    Ok(())
}

/// The table in RAM. One thread drives it.
pub(super) struct RamStore {
    /// The rows, in order.
    table: HostMemory,
    /// The n-grams of the window at hand.
    grams: Vec<Gram>,
    /// The counters. Only the time of each `collect` is counted: there are no reads and no cache.
    counters: Arc<NgramCounters>,
}

impl RamStore {
    /// Loads the whole table. What else has to fit beside it is the caller's to check: see [`crate::ram::RamPlan`].
    ///
    /// # Errors
    ///
    /// Fails with the numbers if the RAM does not suffice for the table, and if the file cannot be read or is too
    /// short.
    pub fn load((location, readers): (TableLocation<'_>, usize)) -> Result<Self, NgramError> {
        let available = available_bytes().ok_or(NgramError::UnknownRam)?;
        check_ram((TABLE_BYTES as u64, available))?;
        Self::load_pieces((location, readers, &|_| true))
    }

    /// Loads the pieces of the table that are wanted, by number. The others stay zero and take no memory.
    fn load_pieces(
        (location, readers, wanted): (TableLocation<'_>, usize, &(dyn Fn(usize) -> bool + Sync)),
    ) -> Result<Self, NgramError> {
        let file = open(location)?;
        let failed = |source| NgramError::Load {
            path: location.path.to_owned(),
            source,
        };
        let mut table = HostMemory::new(TABLE_BYTES).map_err(failed)?;
        let first = location.first_page * PAGE_SIZE as u64;
        {
            let pieces = table.as_mut_slice().chunks_mut(PIECE).enumerate();
            let work = Mutex::new(pieces.filter(|(index, _)| wanted(*index)));
            let next = || work.lock().unwrap_or_else(PoisonError::into_inner).next();
            // Nothing else runs yet, so loading may use every CPU, even if the caller was confined to a few.
            let everywhere = Topology::detect().map(|topology| topology.all());
            let run = || -> std::io::Result<()> {
                if let Ok(cpus) = &everywhere {
                    drop(confine_current_thread(cpus));
                }

                while let Some((index, piece)) = next() {
                    file.read_exact_at((piece, first + (index * PIECE) as u64))?;
                }

                Ok(())
            };
            std::thread::scope(|scope| {
                let readers: Vec<_> = (0..readers.max(1)).map(|_| scope.spawn(run)).collect();
                readers
                    .into_iter()
                    .try_for_each(|reader| match reader.join() {
                        Ok(result) => result,
                        Err(panic) => std::panic::resume_unwind(panic),
                    })
            })
            .map_err(failed)?;
        }

        Ok(Self {
            table,
            grams: Vec::with_capacity(MAX_WINDOW * TOKEN_BYTES / GRAM_BYTES),
            counters: Arc::new(NgramCounters::default()),
        })
    }

    /// The counters.
    pub fn counters(&self) -> Arc<NgramCounters> {
        Arc::clone(&self.counters)
    }

    /// Checks a window. Nothing has to be started for it.
    pub fn check(&mut self, window: NgramWindow<'_>) -> Result<Requested, NgramError> {
        load_grams((window, &mut self.grams))?;
        Ok(Requested::default())
    }

    /// Delivers a window's rows.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "rows are below the number of rows, and this target is 64-bit"
    )]
    pub fn deliver(
        &mut self,
        (window, mut target): (NgramWindow<'_>, Target<'_>),
    ) -> Result<(), NgramError> {
        let began = Instant::now();
        target.check(window.tokens.len())?;
        load_grams((window, &mut self.grams))?;
        let (table, _) = self.table.as_slice().as_chunks::<NGRAM_ROW_BYTES>();
        let mut rows = [0; GRAM_BYTES];
        for (place, gram) in self.grams.iter().enumerate() {
            let (outs, _) = rows.as_chunks_mut::<NGRAM_ROW_BYTES>();
            for (out, row) in outs.iter_mut().zip(gram.rows()) {
                *out = table[row as usize];
            }

            target.put((place, &rows))?;
        }

        self.counters.waited(began.elapsed());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use gravel_sys::file::write_all_at;
    use std::collections::HashSet;

    use super::super::hash::NgramContext;
    use super::super::ssd::tests::{FIRST_PAGE, QUEUE, Table, collect, content, window};
    use super::super::store::{TABLE_PAGES, TablePlace};
    use super::*;

    /// Loads only the pieces of a test table that hold the rows of a window, because the whole one is 20 GB.
    fn load(table: &Table, window: NgramWindow<'_>) -> RamStore {
        let mut grams = Vec::new();
        load_grams((window, &mut grams)).unwrap();
        let pieces: HashSet<usize> = grams
            .iter()
            .flat_map(|gram| gram.rows())
            .map(|row| usize::try_from(row).unwrap() * NGRAM_ROW_BYTES / PIECE)
            .collect();
        RamStore::load_pieces((table.location(), 2, &|piece| pieces.contains(&piece))).unwrap()
    }

    /// Delivers a window into fresh memory.
    fn deliver(store: &mut RamStore, window: NgramWindow<'_>) -> Result<Vec<u8>, NgramError> {
        let mut out = vec![0x55; window.tokens.len() * TOKEN_BYTES];
        store.deliver((window, Target::Bytes(&mut out)))?;
        Ok(out)
    }

    mod deliver_rows {
        use super::*;

        #[test]
        fn gives_the_bytes_that_the_ssd_gives() {
            let table = Table::new("ram-same");
            let middle = NgramWindow {
                context: NgramContext::after(&[7, 8]),
                tokens: &[5, 6, 248_044, 5, 6, 248_319],
            };
            for tokens in [window(&[0, 1, 1]), middle] {
                let expected = table.fill(tokens);
                let mut ram = load(&table, tokens);
                assert_eq!(ram.check(tokens).unwrap(), Requested::default());
                assert!(deliver(&mut ram, tokens).unwrap() == expected);
                let mut ssd = table.open((1 << 20, QUEUE));
                assert!(collect(&mut ssd, tokens).unwrap() == expected);

                let counted = ram.counters().snapshot();
                assert_eq!(counted.wait_latency.counts.iter().sum::<u64>(), 1);
                assert_eq!(
                    (counted.reads, counted.row_hits, counted.row_misses),
                    (0, 0, 0)
                );
            }
        }

        #[test]
        fn refuses_what_the_ssd_refuses() {
            let table = Table::new("ram-refused");
            let mut store = load(&table, window(&[]));
            let outside = store.check(window(&[1, 248_320]));
            assert!(matches!(outside, Err(NgramError::Token(248_320))));
            let long = store.check(window(&[1; 1025]));
            assert!(matches!(long, Err(NgramError::WindowTooLong { .. })));
            let small = store.deliver((window(&[1, 2]), Target::Bytes(&mut [0; 2048])));
            assert!(matches!(
                small,
                Err(NgramError::WindowTooLong { limit: 1, .. })
            ));
        }
    }

    mod load_table {
        use super::*;

        #[test]
        #[cfg_attr(
            windows,
            ignore = "maps the whole 20.5 GB table to fill one piece: Windows has no overcommit and commits all of it"
        )]
        fn reaches_the_last_row() {
            let table = Table::new("ram-last");
            let last = (TABLE_BYTES / NGRAM_ROW_BYTES - 1) as u64;
            let offset = FIRST_PAGE * PAGE_SIZE as u64 + last * NGRAM_ROW_BYTES as u64;
            write_all_at(&table.file, (&content(last), offset)).unwrap();
            table.file.sync_all().unwrap();
            let piece = (TABLE_BYTES - 1) / PIECE;
            let loaded =
                RamStore::load_pieces((table.location(), 2, &|index| index == piece)).unwrap();
            let end = loaded.table.as_slice().last_chunk::<NGRAM_ROW_BYTES>();
            assert_eq!(end, Some(&content(last)));
        }

        #[test]
        fn refuses_a_file_that_ends_too_early() {
            let table = Table::new("ram-truncated");
            let location = TableLocation {
                first_page: FIRST_PAGE + 1,
                ..table.location()
            };
            let loaded = RamStore::load_pieces((location, 2, &|_| false));
            let Err(NgramError::TableTruncated { pages, needed, .. }) = loaded else {
                panic!("a short table was accepted");
            };
            assert_eq!((pages + 1, needed), (needed, FIRST_PAGE + 1 + TABLE_PAGES));
        }
    }

    mod check_ram_space {
        use super::*;

        #[test]
        fn names_the_option_and_the_numbers() {
            assert!(check_ram((10, 10)).is_ok());
            let error = check_ram((10, 9)).unwrap_err().to_string();
            let option = format!("--ngram-table {}", TablePlace::Ram);
            assert!(
                error.contains("10 B") && error.contains("9 B") && error.contains(&option),
                "{error}"
            );
        }
    }
}
