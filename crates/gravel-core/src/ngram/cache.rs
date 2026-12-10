//! A set-associative cache of n-grams, each with the [`GRAM_ROWS`] rows its hash selects.
//!
//! This is only the bookkeeping and the memory. [`super::NgramStore`] fills it from the SSD.

use gravel_model::pack::NGRAM_ROW_BYTES;

use super::hash::{GRAM_ROWS, Gram};

/// Bytes of one n-gram's rows.
pub const GRAM_BYTES: usize = GRAM_ROWS * NGRAM_ROW_BYTES;
/// Entries of one set.
const WAYS: usize = 8;
/// What unfilled memory holds: the NaN code of FP8 E4M3, which can't pass for a row.
const NAN_CODE: u8 = 0xff;
/// Spreads keys over the sets; 2^64 divided by the golden ratio.
const SPREAD: u64 = 0x9e37_79b9_7f4a_7c15;

/// What an entry holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryState {
    /// Nothing.
    Empty,
    /// Its rows are being read. Such an entry is never evicted.
    Loading,
    /// Its rows.
    Ready,
}

/// The bookkeeping of one entry.
#[derive(Clone, Copy, Debug)]
struct Entry {
    /// The n-gram's key, valid unless the entry is empty.
    key: u64,
    /// When it was last used, in lookups.
    used: u64,
    /// What it holds.
    state: EntryState,
    /// Whether its rows have not been delivered since they were read.
    fresh: bool,
}

/// What an allocation found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Allocation {
    /// The entry, now loading.
    pub entry: usize,
    /// Whether it replaced an n-gram that was read and never delivered.
    pub wasted: bool,
}

/// The cache.
#[derive(Debug)]
pub struct GramCache {
    /// All entries, set by set.
    entries: Vec<Entry>,
    /// The rows of each entry.
    rows: Vec<u8>,
    /// Counts lookups, as the clock of `Entry::used`.
    clock: u64,
}

impl GramCache {
    /// Bytes one entry takes, with its bookkeeping.
    const ENTRY_TOTAL: usize = GRAM_BYTES + size_of::<Entry>();
    /// The smallest usable cache: one set.
    pub const MIN_BYTES: usize = WAYS * Self::ENTRY_TOTAL;

    /// Creates an empty cache of at most `bytes`, rounded down to whole sets, or returns `None` if
    /// not even one set fits. Touches all of its memory, so nothing faults in later.
    pub fn new(bytes: usize) -> Option<Self> {
        let entries = bytes / Self::MIN_BYTES * WAYS;
        if entries == 0 {
            return None;
        }

        let empty = Entry {
            key: 0,
            used: 0,
            state: EntryState::Empty,
            fresh: false,
        };
        Some(Self {
            entries: vec![empty; entries],
            rows: vec![NAN_CODE; entries * GRAM_BYTES],
            clock: 0,
        })
    }

    /// The number of n-grams it can hold.
    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    /// The first entry of an n-gram's set.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the high half of the product is below the number of sets"
    )]
    fn set_start(&self, gram: Gram) -> usize {
        let sets = (self.entries.len() / WAYS) as u128;
        let spread = u128::from(gram.key().wrapping_mul(SPREAD));
        ((spread * sets) >> 64) as usize * WAYS
    }

    /// Finds an n-gram that is ready or loading, and marks it as used now.
    pub fn find(&mut self, gram: Gram) -> Option<usize> {
        let start = self.set_start(gram);
        self.clock += 1;
        let found = self.entries[start..start + WAYS]
            .iter()
            .position(|entry| entry.state != EntryState::Empty && entry.key == gram.key())?;
        self.entries[start + found].used = self.clock;
        Some(start + found)
    }

    /// Takes an entry for an n-gram that [`Self::find`] did not find: an empty one, or else the least
    /// recently used. Returns `None` if every entry of the set is loading.
    pub fn allocate(&mut self, gram: Gram) -> Option<Allocation> {
        let start = self.set_start(gram);
        let (way, victim) = self.entries[start..start + WAYS]
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.state != EntryState::Loading)
            .min_by_key(|(_, entry)| (entry.state == EntryState::Ready, entry.used))?;
        let wasted = victim.state == EntryState::Ready && victim.fresh;
        self.entries[start + way] = Entry {
            key: gram.key(),
            used: self.clock,
            state: EntryState::Loading,
            fresh: true,
        };
        Some(Allocation {
            entry: start + way,
            wasted,
        })
    }

    /// What an entry holds.
    pub fn state(&self, entry: usize) -> EntryState {
        self.entries[entry].state
    }

    /// Ends the loading of an entry, with its rows complete or given up.
    pub fn finish(&mut self, (entry, complete): (usize, bool)) {
        self.entries[entry].state = if complete {
            EntryState::Ready
        } else {
            EntryState::Empty
        };
    }

    /// Notes a delivery, and returns whether it is the first since the rows were read.
    pub fn deliver(&mut self, entry: usize) -> bool {
        std::mem::replace(&mut self.entries[entry].fresh, false)
    }

    /// The rows of an entry.
    pub fn rows(&self, entry: usize) -> &[u8] {
        &self.rows[entry * GRAM_BYTES..(entry + 1) * GRAM_BYTES]
    }

    /// One row of a loading entry, to fill.
    pub fn row_mut(&mut self, (entry, head): (usize, usize)) -> &mut [u8] {
        let start = entry * GRAM_BYTES + head * NGRAM_ROW_BYTES;
        &mut self.rows[start..start + NGRAM_ROW_BYTES]
    }
}

#[cfg(test)]
mod tests {
    use super::{EntryState, GramCache, WAYS};
    use crate::ngram::hash::{Gram, NgramContext};

    /// Distinct n-grams.
    fn grams(count: u32) -> Vec<Gram> {
        (0..count)
            .map(|token| NgramContext::START.grams(token)[0])
            .collect()
    }

    mod new_cache {
        use super::{GramCache, WAYS};

        #[test]
        fn stays_within_its_bytes_and_refuses_less_than_one_set() {
            assert!(GramCache::new(GramCache::MIN_BYTES - 1).is_none());
            let cache = GramCache::new(3 * GramCache::MIN_BYTES - 1).unwrap();
            assert_eq!(cache.capacity(), 2 * WAYS);
        }
    }

    mod allocate_entry {
        use super::{EntryState, GramCache, WAYS, grams};

        #[test]
        fn evicts_the_least_recently_used_and_reports_undelivered_rows() {
            let mut cache = GramCache::new(GramCache::MIN_BYTES).unwrap();
            let grams = grams(10);
            for gram in &grams[..WAYS] {
                assert!(cache.find(*gram).is_none());
                let taken = cache.allocate(*gram).unwrap();
                assert!(!taken.wasted);
                cache.finish((taken.entry, true));
            }

            let first = cache.find(grams[0]).unwrap();
            assert!(cache.deliver(first));
            assert!(!cache.deliver(first));
            assert!(cache.find(grams[8]).is_none());
            assert!(cache.allocate(grams[8]).unwrap().wasted);
            assert!(cache.find(grams[0]).is_some(), "used last, so kept");
            assert!(cache.find(grams[1]).is_none(), "used first, so evicted");
        }

        #[test]
        fn never_evicts_a_loading_entry() {
            let mut cache = GramCache::new(GramCache::MIN_BYTES).unwrap();
            let grams = grams(10);
            let entries: Vec<usize> = grams[..WAYS]
                .iter()
                .map(|gram| cache.allocate(*gram).unwrap().entry)
                .collect();
            assert!(cache.allocate(grams[8]).is_none());
            cache.finish((entries[3], false));
            assert_eq!(cache.state(entries[3]), EntryState::Empty);
            assert!(
                cache.find(grams[3]).is_none(),
                "a failed read leaves nothing"
            );
            assert_eq!(cache.allocate(grams[8]).unwrap().entry, entries[3]);
        }
    }
}
