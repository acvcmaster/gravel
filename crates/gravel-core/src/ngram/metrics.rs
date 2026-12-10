//! Counters of the n-gram path, written by the decoding thread and read by any other.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Upper bounds of the latency buckets, in nanoseconds. A last bucket holds everything above.
pub const LATENCY_BOUNDS: [u64; 14] = [
    10_000,
    25_000,
    50_000,
    75_000,
    100_000,
    150_000,
    250_000,
    500_000,
    1_000_000,
    2_000_000,
    5_000_000,
    10_000_000,
    25_000_000,
    100_000_000,
];
/// Buckets of a latency histogram.
const BUCKETS: usize = LATENCY_BOUNDS.len() + 1;

/// A latency histogram being written.
#[derive(Debug, Default)]
struct Latency {
    /// Observations per bucket.
    counts: [AtomicU64; BUCKETS],
    /// The sum of all observations, in nanoseconds.
    sum: AtomicU64,
}

impl Latency {
    /// Records one observation.
    fn observe(&self, value: Duration) {
        let nanos = u64::try_from(value.as_nanos()).unwrap_or(u64::MAX);
        let bucket = LATENCY_BOUNDS.partition_point(|bound| *bound < nanos);
        self.counts[bucket].fetch_add(1, Ordering::Relaxed);
        self.sum.fetch_add(nanos, Ordering::Relaxed);
    }

    /// Copies it.
    fn snapshot(&self) -> LatencySnapshot {
        LatencySnapshot {
            counts: std::array::from_fn(|bucket| self.counts[bucket].load(Ordering::Relaxed)),
            sum_nanos: self.sum.load(Ordering::Relaxed),
        }
    }
}

/// A copy of a latency histogram.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LatencySnapshot {
    /// Observations per bucket, not cumulative: one per bound of [`LATENCY_BOUNDS`], then the rest.
    pub counts: [u64; BUCKETS],
    /// The sum of all observations, in nanoseconds.
    pub sum_nanos: u64,
}

/// The counters. All of them only grow, except `in_flight`.
#[derive(Debug, Default)]
pub struct NgramCounters {
    /// See [`NgramSnapshot::read_latency`].
    read_latency: Latency,
    /// See [`NgramSnapshot::wait_latency`].
    wait_latency: Latency,
    /// See [`NgramSnapshot::reads`].
    reads: AtomicU64,
    /// See [`NgramSnapshot::failed_reads`].
    failed_reads: AtomicU64,
    /// See [`NgramSnapshot::row_hits`].
    row_hits: AtomicU64,
    /// See [`NgramSnapshot::row_misses`].
    row_misses: AtomicU64,
    /// See [`NgramSnapshot::wasted_rows`].
    wasted_rows: AtomicU64,
    /// See [`NgramSnapshot::in_flight`].
    in_flight: AtomicU64,
    /// See [`NgramSnapshot::peak_in_flight`].
    peak_in_flight: AtomicU64,
}

/// The counters at one moment. Fields are read one by one, so a reader racing with the decoding thread
/// may see a window partly counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NgramSnapshot {
    /// Time from submitting a page read to seeing it complete. The store only looks while it runs, so a
    /// read issued ahead of time is recorded late: this is an upper bound for those.
    pub read_latency: LatencySnapshot,
    /// Time each `collect` spent before all its rows were delivered, one observation per call.
    pub wait_latency: LatencySnapshot,
    /// Pages read, one per row: the rate of this is the SSD's IOPS.
    pub reads: u64,
    /// Pages whose read failed or came up short.
    pub failed_reads: u64,
    /// Collected rows that needed no read since they were last collected.
    pub row_hits: u64,
    /// Collected rows that were read for this use, whether ahead of time or on demand.
    pub row_misses: u64,
    /// Rows evicted without ever being collected, mostly of rejected drafts.
    pub wasted_rows: u64,
    /// Page reads in flight, the queue depth.
    pub in_flight: u64,
    /// The most page reads ever in flight at once.
    pub peak_in_flight: u64,
}

impl NgramCounters {
    /// Copies every counter.
    #[must_use]
    pub fn snapshot(&self) -> NgramSnapshot {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        NgramSnapshot {
            read_latency: self.read_latency.snapshot(),
            wait_latency: self.wait_latency.snapshot(),
            reads: load(&self.reads),
            failed_reads: load(&self.failed_reads),
            row_hits: load(&self.row_hits),
            row_misses: load(&self.row_misses),
            wasted_rows: load(&self.wasted_rows),
            in_flight: load(&self.in_flight),
            peak_in_flight: load(&self.peak_in_flight),
        }
    }

    /// Records submitted page reads, given how many are in flight now.
    pub(super) fn submitted(&self, (reads, in_flight): (u64, u64)) {
        self.reads.fetch_add(reads, Ordering::Relaxed);
        self.in_flight.store(in_flight, Ordering::Relaxed);
        self.peak_in_flight.fetch_max(in_flight, Ordering::Relaxed);
    }

    /// Records one finished page read.
    pub(super) fn completed(&self, (latency, failed): (Duration, bool)) {
        self.read_latency.observe(latency);
        self.failed_reads
            .fetch_add(u64::from(failed), Ordering::Relaxed);
        self.in_flight.fetch_sub(1, Ordering::Relaxed);
    }

    /// Records delivered rows, which were a hit or were read for this use.
    pub(super) fn delivered(&self, (rows, hit): (u64, bool)) {
        let counter = if hit {
            &self.row_hits
        } else {
            &self.row_misses
        };
        counter.fetch_add(rows, Ordering::Relaxed);
    }

    /// Records rows evicted before anyone collected them.
    pub(super) fn wasted(&self, rows: u64) {
        self.wasted_rows.fetch_add(rows, Ordering::Relaxed);
    }

    /// Records the duration of one `collect`.
    pub(super) fn waited(&self, duration: Duration) {
        self.wait_latency.observe(duration);
    }
}

#[cfg(test)]
mod tests {
    use super::{Duration, NgramCounters};

    #[test]
    fn latencies_land_in_the_bucket_whose_bound_includes_them() {
        let counters = NgramCounters::default();
        counters.waited(Duration::from_nanos(10_000));
        counters.waited(Duration::from_nanos(10_001));
        counters.waited(Duration::from_secs(1));
        let latency = counters.snapshot().wait_latency;
        assert_eq!((latency.counts[0], latency.counts[1]), (1, 1));
        assert_eq!(latency.counts[14], 1);
        assert_eq!(latency.sum_nanos, 1_000_020_001);
    }
}
