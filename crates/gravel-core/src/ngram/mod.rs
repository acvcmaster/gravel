//! The n-gram table: which rows a token needs, where they come from, and their delivery to memory the GPU reads.
//!
//! The rows come from the SSD, through a cache, or from RAM that holds the whole table: see [`TablePlace`]. They are the
//! same bytes either way.
//!
//! Each token needs 16 rows of 128 bytes: 8 chosen by the last two tokens and 8 by the last three. The
//! hash scatters them, so a miss costs 8 reads of unrelated pages. [`NgramStore`] caches n-grams,
//! not rows or pages, because all 8 rows of an n-gram are needed or not needed together.
//!
//! Use it in two steps. [`NgramStore::request`] starts the reads as soon as token ids are known, drafted
//! ones included, and never waits. [`NgramStore::collect`] delivers the rows of the window that really
//! runs, waits for what is missing and reads what was never requested. Nothing ties the two
//! together, so a rejected draft costs its reads and needs no cancelling.

mod cache;
mod hash;
mod metrics;
mod ram;
mod ssd;
mod store;

pub use cache::GRAM_BYTES;
pub use hash::{GRAM_ROWS, Gram, NgramContext, TOKEN_GRAMS};
pub use metrics::{LATENCY_BOUNDS, LatencySnapshot, NgramCounters, NgramSnapshot};
pub use store::{
    MAX_WINDOW, NgramConfig, NgramError, NgramStore, NgramWindow, Requested, TABLE_BYTES,
    TOKEN_BYTES, TableLocation, TablePlace,
};
