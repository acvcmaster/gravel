//! The metric primitives: relaxed atomic counters, gauges and fixed-bucket histograms.

use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::time::Duration;

/// A monotonically increasing count.
///
/// Aligned to a cache line, so two counters updated from different threads never share one.
#[derive(Debug, Default)]
#[repr(align(64))]
pub struct Counter(AtomicU64);

impl Counter {
    /// Adds one.
    #[inline]
    pub fn inc(&self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }

    /// Adds `value`.
    #[inline]
    pub fn add(&self, value: u64) {
        self.0.fetch_add(value, Ordering::Relaxed);
    }

    /// Reads the current count.
    #[must_use]
    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

/// An integer value that can go up and down.
#[derive(Debug, Default)]
#[repr(align(64))]
pub struct Gauge(AtomicI64);

impl Gauge {
    /// Replaces the value.
    #[inline]
    pub fn set(&self, value: i64) {
        self.0.store(value, Ordering::Relaxed);
    }

    /// Adds `value`, which may be negative.
    #[inline]
    pub fn add(&self, value: i64) {
        self.0.fetch_add(value, Ordering::Relaxed);
    }

    /// Reads the current value.
    #[must_use]
    pub fn get(&self) -> i64 {
        self.0.load(Ordering::Relaxed)
    }
}

/// A floating-point value that is only ever replaced as a whole.
#[derive(Debug, Default)]
#[repr(align(64))]
pub struct FloatGauge(AtomicU64);

impl FloatGauge {
    /// Replaces the value.
    #[inline]
    pub fn set(&self, value: f64) {
        self.0.store(value.to_bits(), Ordering::Relaxed);
    }

    /// Reads the current value.
    #[must_use]
    pub fn get(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::Relaxed))
    }
}

/// The upper bounds of a histogram, in integer base units, and how to print them.
#[derive(Debug)]
pub struct Buckets {
    /// Strictly increasing inclusive upper bounds. The implicit last bucket is `+Inf`.
    pub bounds: &'static [u64],
    /// Decimal digits between a base unit and the exposed unit: 9 turns nanoseconds into seconds.
    pub decimals: u32,
}

/// The bucket layouts of the registry.
pub mod buckets {
    use super::Buckets;

    /// One microsecond, in nanoseconds.
    const US: u64 = 1_000;
    /// One millisecond, in nanoseconds.
    const MS: u64 = 1_000_000;
    /// One second, in nanoseconds.
    const S: u64 = 1_000_000_000;

    /// Whole-request and waiting times: 1 ms to 10 minutes.
    pub static REQUEST: Buckets = Buckets {
        bounds: &[
            MS,
            5 * MS,
            10 * MS,
            25 * MS,
            50 * MS,
            100 * MS,
            250 * MS,
            500 * MS,
            S,
            2 * S,
            5 * S,
            10 * S,
            30 * S,
            60 * S,
            120 * S,
            300 * S,
            600 * S,
        ],
        decimals: 9,
    };

    /// Gaps between tokens and draft windows: 100 us to 10 s.
    pub static TOKEN: Buckets = Buckets {
        bounds: &[
            100 * US,
            250 * US,
            500 * US,
            MS,
            2 * MS,
            3 * MS,
            5 * MS,
            8 * MS,
            12 * MS,
            20 * MS,
            35 * MS,
            50 * MS,
            100 * MS,
            250 * MS,
            500 * MS,
            S,
            10 * S,
        ],
        decimals: 9,
    };

    /// Pipeline stages and peer round trips: 1 us to 1 s.
    pub static STAGE: Buckets = Buckets {
        bounds: &[
            US,
            2 * US,
            5 * US,
            10 * US,
            25 * US,
            50 * US,
            100 * US,
            250 * US,
            500 * US,
            MS,
            2 * MS,
            5 * MS,
            10 * MS,
            25 * MS,
            50 * MS,
            100 * MS,
            S,
        ],
        decimals: 9,
    };

    /// SSD reads: 10 us to 100 ms.
    pub static DISK: Buckets = Buckets {
        bounds: &[
            10 * US,
            25 * US,
            50 * US,
            75 * US,
            100 * US,
            150 * US,
            250 * US,
            500 * US,
            MS,
            2 * MS,
            5 * MS,
            10 * MS,
            25 * MS,
            100 * MS,
        ],
        decimals: 9,
    };
}

/// A fixed-bucket histogram of `u64` observations.
///
/// `count` is not stored: the exposition derives it from the buckets, so a scrape racing with
/// observers still sees the `+Inf` bucket equal to `_count`.
#[derive(Debug)]
pub struct Histogram {
    /// The bucket layout.
    spec: &'static Buckets,
    /// Non-cumulative counts, one per bound and one for `+Inf`.
    counts: Box<[AtomicU64]>,
    /// The sum of all observations, in base units.
    sum: AtomicU64,
}

impl Histogram {
    /// Creates an empty histogram.
    #[must_use]
    pub fn new(spec: &'static Buckets) -> Self {
        let counts = (0..=spec.bounds.len()).map(|_| AtomicU64::new(0)).collect();
        Self {
            spec,
            counts,
            sum: AtomicU64::new(0),
        }
    }

    /// Records one observation in base units.
    #[inline]
    pub fn observe(&self, value: u64) {
        let bucket = self.spec.bounds.partition_point(|bound| *bound < value);
        self.counts[bucket].fetch_add(1, Ordering::Relaxed);
        self.sum.fetch_add(value, Ordering::Relaxed);
    }

    /// Records a duration in a histogram whose base unit is the nanosecond.
    #[inline]
    pub fn observe_duration(&self, value: Duration) {
        self.observe(u64::try_from(value.as_nanos()).unwrap_or(u64::MAX));
    }

    /// Adds observations that were counted elsewhere, in a histogram with the same bounds. Returns whether it has:
    /// with other bounds nothing is added, because nobody can tell which bucket an observation belongs in.
    #[must_use]
    pub fn absorb(&self, counted: &HistogramSnapshot) -> bool {
        if counted.bounds != self.spec.bounds || counted.counts.len() != self.counts.len() {
            return false;
        }

        self.counts
            .iter()
            .zip(&counted.counts)
            .filter(|(_, more)| **more > 0)
            .for_each(|(count, more)| {
                count.fetch_add(*more, Ordering::Relaxed);
            });
        self.sum.fetch_add(counted.sum, Ordering::Relaxed);
        true
    }

    /// The bucket layout.
    #[must_use]
    pub fn spec(&self) -> &'static Buckets {
        self.spec
    }

    /// Copies the current state.
    #[must_use]
    pub fn snapshot(&self) -> HistogramSnapshot {
        HistogramSnapshot {
            bounds: self.spec.bounds,
            counts: self
                .counts
                .iter()
                .map(|count| count.load(Ordering::Relaxed))
                .collect(),
            sum: self.sum.load(Ordering::Relaxed),
        }
    }
}

/// A copy of a histogram at one moment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HistogramSnapshot {
    /// The upper bounds in base units.
    pub bounds: &'static [u64],
    /// Non-cumulative counts: one per bound, then `+Inf`.
    pub counts: Vec<u64>,
    /// The sum of all observations in base units.
    pub sum: u64,
}

impl HistogramSnapshot {
    /// The number of observations.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.counts.iter().sum()
    }

    /// What was observed since `earlier`, a previous snapshot of the same histogram.
    ///
    /// An `earlier` that is empty or has a different shape counts as "nothing observed yet".
    #[must_use]
    pub fn since(&self, earlier: &Self) -> Self {
        let same_shape = earlier.counts.len() == self.counts.len();
        let counts = self
            .counts
            .iter()
            .enumerate()
            .map(|(index, count)| {
                let before = if same_shape { earlier.counts[index] } else { 0 };
                count.saturating_sub(before)
            })
            .collect();
        Self {
            bounds: self.bounds,
            counts,
            sum: self.sum.saturating_sub(earlier.sum),
        }
    }

    /// Estimates a quantile (`0.0..=1.0`) in base units by interpolating inside its bucket.
    ///
    /// Returns `None` without observations. A quantile in the `+Inf` bucket returns the largest
    /// finite bound, so it is a lower bound of the real value.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "an estimate of a latency, far below the 2^52 where the conversions round"
    )]
    pub fn quantile(&self, quantile: f64) -> Option<u64> {
        let total = self.count();
        if total == 0 {
            return None;
        }
        let rank = (quantile.clamp(0.0, 1.0) * total as f64).max(1.0);
        let mut seen = 0u64;
        for (index, count) in self.counts.iter().enumerate() {
            let before = seen;
            seen += count;
            if (seen as f64) < rank || *count == 0 {
                continue;
            }
            let Some(upper) = self.bounds.get(index) else {
                return self.bounds.last().copied();
            };
            let lower = if index == 0 {
                0
            } else {
                self.bounds[index - 1]
            };
            let inside = (rank - before as f64) / *count as f64;
            return Some(lower + ((upper - lower) as f64 * inside) as u64);
        }
        self.bounds.last().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small layout for exact assertions.
    static SMALL: Buckets = Buckets {
        bounds: &[10, 20, 40],
        decimals: 0,
    };

    mod observe {
        use super::*;

        #[test]
        fn bounds_are_inclusive_and_the_overflow_goes_to_inf() {
            let histogram = Histogram::new(&SMALL);
            for value in [0, 10, 11, 20, 40, 41] {
                histogram.observe(value);
            }

            let snapshot = histogram.snapshot();
            assert_eq!(snapshot.counts, vec![2, 2, 1, 1]);
            assert_eq!(snapshot.sum, 122);
            assert_eq!(snapshot.count(), 6);
        }
    }

    mod observe_duration {
        use super::*;

        #[test]
        fn records_nanoseconds_and_saturates() {
            static NS: Buckets = Buckets {
                bounds: &[1_000],
                decimals: 9,
            };
            let histogram = Histogram::new(&NS);
            histogram.observe_duration(Duration::from_micros(1));
            assert_eq!(histogram.snapshot().counts, vec![1, 0]);
            histogram.observe_duration(Duration::MAX);
            assert_eq!(histogram.snapshot().counts, vec![1, 1]);
        }
    }

    mod absorb {
        use super::*;

        #[test]
        fn gives_what_observing_would_have_given() {
            let (counted, observed) = (Histogram::new(&SMALL), Histogram::new(&SMALL));
            for value in [0, 10, 11, 40, 99] {
                counted.observe(value);
                observed.observe(value);
            }

            let target = Histogram::new(&SMALL);
            target.observe(20);
            observed.observe(20);
            assert!(target.absorb(&counted.snapshot()));
            assert_eq!(target.snapshot(), observed.snapshot());
        }

        #[test]
        fn refuses_other_bounds_and_adds_nothing() {
            static OTHER: Buckets = Buckets {
                bounds: &[10, 20, 41],
                decimals: 0,
            };
            let counted = Histogram::new(&OTHER);
            counted.observe(41);
            let target = Histogram::new(&SMALL);
            assert!(!target.absorb(&counted.snapshot()));
            assert_eq!(target.snapshot().count(), 0);
        }
    }

    mod since {
        use super::*;

        #[test]
        fn subtracts_the_earlier_snapshot() {
            let histogram = Histogram::new(&SMALL);
            histogram.observe(5);
            let earlier = histogram.snapshot();
            histogram.observe(5);
            histogram.observe(100);
            let delta = histogram.snapshot().since(&earlier);
            assert_eq!(delta.counts, vec![1, 0, 0, 1]);
            assert_eq!(delta.sum, 105);
        }

        #[test]
        fn an_empty_earlier_snapshot_means_everything_is_new() {
            let histogram = Histogram::new(&SMALL);
            histogram.observe(5);
            let delta = histogram.snapshot().since(&HistogramSnapshot::default());
            assert_eq!(delta.count(), 1);
        }
    }

    mod quantile {
        use super::*;

        #[test]
        fn is_none_without_observations() {
            assert_eq!(Histogram::new(&SMALL).snapshot().quantile(0.5), None);
        }

        #[test]
        fn interpolates_inside_the_bucket() {
            let histogram = Histogram::new(&SMALL);
            (0..4).for_each(|_| histogram.observe(15));
            assert_eq!(histogram.snapshot().quantile(0.5), Some(15));
            assert_eq!(histogram.snapshot().quantile(1.0), Some(20));
        }

        #[test]
        fn saturates_at_the_largest_finite_bound() {
            let histogram = Histogram::new(&SMALL);
            histogram.observe(1_000);
            assert_eq!(histogram.snapshot().quantile(0.99), Some(40));
        }
    }

    mod gauges {
        use super::*;

        #[test]
        fn integer_gauge_goes_up_and_down() {
            let gauge = Gauge::default();
            gauge.add(3);
            gauge.add(-5);
            assert_eq!(gauge.get(), -2);
            gauge.set(7);
            assert_eq!(gauge.get(), 7);
        }

        #[test]
        fn float_gauge_round_trips() {
            let gauge = FloatGauge::default();
            gauge.set(2.5);
            assert!((gauge.get() - 2.5).abs() < f64::EPSILON);
        }
    }

    mod counters {
        use super::*;

        #[test]
        fn concurrent_increments_are_not_lost() {
            let counter = Counter::default();
            std::thread::scope(|scope| {
                (0..8).for_each(|_| {
                    scope.spawn(|| (0..10_000).for_each(|_| counter.inc()));
                });
            });
            assert_eq!(counter.get(), 80_000);
        }

        #[test]
        fn are_a_cache_line_wide() {
            assert_eq!(std::mem::align_of::<Counter>(), 64);
        }
    }
}
