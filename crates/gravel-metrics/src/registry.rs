//! The typed registry: one field for each metric in the plan's metrics table.

use std::sync::atomic::{AtomicU32, Ordering};

use crate::labels::{
    Api, CacheResult, Direction, DraftPosition, Drafter, Family, GpuId, LabelSet, NgramPlace,
    Outcome, Stage, Tier, TokenKind, VramPurpose, WindowSize,
};
use crate::primitives::{Counter, FloatGauge, Gauge, Histogram, buckets};

/// The Requests group.
#[derive(Debug)]
pub struct RequestMetrics {
    /// Finished requests by API and outcome.
    pub total: Family<(Api, Outcome), Counter>,
    /// Token counts by API and kind.
    pub tokens: Family<(Api, TokenKind), Counter>,
    /// Tool calls voided after they started, by API, in streams and whole responses alike.
    pub tool_call_aborts: Family<Api, Counter>,
    /// Requests being served now.
    pub in_flight: Gauge,
    /// Time from arrival to the start of processing, recorded by the engine.
    pub queue: Histogram,
    /// Time from arrival to the first generated output of a stream, recorded by the server.
    pub ttft: Histogram,
    /// Time between generated outputs of one request, recorded by the server.
    pub inter_token: Histogram,
    /// Time from arrival to the end of the response, recorded by the server.
    pub duration: Histogram,
}

/// The Pipeline group.
#[derive(Debug)]
pub struct PipelineMetrics {
    /// Prompt tokens processed.
    pub prefill_tokens: Counter,
    /// Tokens generated.
    pub decode_tokens: Counter,
    /// Prompt throughput over the last [`crate::SummaryTracker`] interval.
    pub prefill_tokens_per_second: FloatGauge,
    /// Decode throughput over the last [`crate::SummaryTracker`] interval.
    pub decode_tokens_per_second: FloatGauge,
    /// Duration of one decode window, by window size.
    pub window_duration: Family<WindowSize, Histogram>,
    /// Duration of each pipeline stage.
    pub stage_duration: Family<Stage, Histogram>,
    /// Slots holding a request.
    pub slots_active: Gauge,
    /// Slots configured.
    pub slots_total: Gauge,
}

/// The Drafting group.
#[derive(Debug)]
pub struct DraftingMetrics {
    /// Draft tokens proposed, by drafter and window position.
    pub proposed: Family<(Drafter, DraftPosition), Counter>,
    /// Draft tokens accepted, by drafter and window position.
    pub accepted: Family<(Drafter, DraftPosition), Counter>,
    /// Draft windows run, by drafter.
    pub windows: Family<Drafter, Counter>,
}

/// The Experts group.
#[derive(Debug)]
pub struct ExpertMetrics {
    /// Expert activations by the tier that served them.
    pub hits: Family<Tier, Counter>,
    /// Experts swapped between tiers.
    pub swaps: Counter,
    /// Bytes moved by swaps, by destination tier.
    pub bytes_moved: Family<Tier, Counter>,
    /// Peer or RAM work that missed its deadline.
    pub deadline_misses: Counter,
    /// Round-trip time to the peer card.
    pub peer_round_trip: Histogram,
    /// Share of the routed experts placed in each tier, in percent.
    pub tier_percent: Family<Tier, FloatGauge>,
    /// Routed experts placed in each tier.
    pub tier_count: Family<Tier, Gauge>,
    /// Bytes of routed experts placed in each tier.
    pub tier_bytes: Family<Tier, Gauge>,
    /// Copies into a card started because a window was predicted to use them, by card. Add to it through
    /// [`Registry::count_predictions`].
    pub predicted_copies: Family<GpuId, Counter>,
    /// Those of them whose window used the expert, by card.
    pub predicted_copies_used: Family<GpuId, Counter>,
    /// Experts that the CPU and the copies to the cards asked of a cache of experts in RAM, by whether it had them. Only
    /// when not all experts are in RAM.
    pub ram_lookups: Family<CacheResult, Counter>,
    /// Experts read from the SSD, into the cache or straight for a copy to a card.
    pub ssd_reads: Counter,
    /// Bytes of those reads.
    pub ssd_read_bytes: Counter,
    /// Experts read from the SSD in advance, because they were predicted.
    pub prefetches: Counter,
    /// Of those, the ones that were asked for while still in RAM.
    pub prefetch_hits: Counter,
    /// Experts that the RAM holds: all of them, or the places of the cache.
    pub ram_experts: Gauge,
}

/// The N-gram group.
#[derive(Debug)]
pub struct NgramMetrics {
    /// 1 for the place where the table is. Set it through [`Registry::record_ngram_place`].
    pub place: Family<NgramPlace, Gauge>,
    /// Latency of one SSD read.
    pub read_latency: Histogram,
    /// SSD reads issued.
    pub reads: Counter,
    /// SSD reads per second over the last [`crate::SummaryTracker`] interval.
    pub iops: FloatGauge,
    /// SSD reads in flight.
    pub queue_depth: Gauge,
    /// Row cache lookups by result.
    pub cache_lookups: Family<CacheResult, Counter>,
}

/// The Memory group.
#[derive(Debug)]
pub struct MemoryMetrics {
    /// Video memory by GPU and purpose. Set it through [`Registry::record_vram`].
    pub vram: Family<(GpuId, VramPurpose), Gauge>,
    /// Pinned system memory.
    pub pinned_ram: Gauge,
    /// Key-value cells in use.
    pub kv_cells_used: Gauge,
    /// Key-value cells available.
    pub kv_cells_total: Gauge,
    /// Prefix cache lookups by result.
    pub prefix_cache_lookups: Family<CacheResult, Counter>,
    /// Prompt tokens reused from the prefix cache.
    pub prefix_cache_tokens: Counter,
}

/// The GPU group. Fill it with [`Registry::record_gpu`].
#[derive(Debug, Default)]
pub struct GpuMetrics {
    /// Core utilization in percent.
    pub utilization: Family<GpuId, FloatGauge>,
    /// Power draw in watts.
    pub power: Family<GpuId, FloatGauge>,
    /// The power limit in force, in watts.
    pub power_limit: Family<GpuId, FloatGauge>,
    /// When the card was read, in seconds since 1970. It stands still if the readings fail.
    pub sampled: Family<GpuId, FloatGauge>,
    /// Graphics clock in MHz.
    pub graphics_clock: Family<GpuId, FloatGauge>,
    /// Memory clock in MHz.
    pub memory_clock: Family<GpuId, FloatGauge>,
    /// Temperature in degrees Celsius.
    pub temperature: Family<GpuId, FloatGauge>,
    /// `PCIe` throughput in bytes per second.
    pub pcie: Family<(GpuId, Direction), FloatGauge>,
    /// Video memory in use in bytes.
    pub memory_used: Family<GpuId, Gauge>,
    /// Video memory in total in bytes.
    pub memory_total: Family<GpuId, Gauge>,
}

/// One reading of a GPU's telemetry, filled in by the caller from NVML. The `PCIe` throughput is not part of it, because
/// reading it takes tens of milliseconds: [`Registry::record_pcie`] stores it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuSnapshot {
    /// The GPU index.
    pub gpu: usize,
    /// Core utilization in percent.
    pub utilization_percent: f64,
    /// Power draw in watts.
    pub power_watts: f64,
    /// The power limit in force, in watts.
    pub power_limit_watts: f64,
    /// When this was read, in seconds since 1970.
    pub sampled_seconds: f64,
    /// Graphics clock in MHz.
    pub graphics_clock_mhz: f64,
    /// Memory clock in MHz.
    pub memory_clock_mhz: f64,
    /// Temperature in degrees Celsius.
    pub temperature_celsius: f64,
    /// Video memory in use in bytes.
    pub memory_used_bytes: i64,
    /// Video memory in total in bytes.
    pub memory_total_bytes: i64,
}

/// Every metric of the engine. Share it with an `Arc`; observing takes `&self`.
#[derive(Debug)]
pub struct Registry {
    /// The Requests group.
    pub requests: RequestMetrics,
    /// The Pipeline group.
    pub pipeline: PipelineMetrics,
    /// The Drafting group.
    pub drafting: DraftingMetrics,
    /// The Experts group.
    pub experts: ExpertMetrics,
    /// The N-gram group.
    pub ngram: NgramMetrics,
    /// The Memory group.
    pub memory: MemoryMetrics,
    /// The GPU group.
    pub gpu: GpuMetrics,
    /// A bit for each GPU with telemetry, which decides the exposed GPU group series.
    pub(crate) gpus_seen: AtomicU32,
    /// A bit for each GPU with a video memory figure, which decides the exposed VRAM series.
    pub(crate) vram_seen: AtomicU32,
    /// A bit for each GPU that counts predicted copies, which decides the exposed series of them.
    pub(crate) predicting_seen: AtomicU32,
}

impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}

impl Registry {
    /// Creates a registry with every series at zero.
    #[must_use]
    pub fn new() -> Self {
        Self {
            requests: RequestMetrics {
                total: Family::default(),
                tokens: Family::default(),
                tool_call_aborts: Family::default(),
                in_flight: Gauge::default(),
                queue: Histogram::new(&buckets::REQUEST),
                ttft: Histogram::new(&buckets::REQUEST),
                inter_token: Histogram::new(&buckets::TOKEN),
                duration: Histogram::new(&buckets::REQUEST),
            },
            pipeline: PipelineMetrics {
                prefill_tokens: Counter::default(),
                decode_tokens: Counter::default(),
                prefill_tokens_per_second: FloatGauge::default(),
                decode_tokens_per_second: FloatGauge::default(),
                window_duration: Family::with(|| Histogram::new(&buckets::TOKEN)),
                stage_duration: Family::with(|| Histogram::new(&buckets::STAGE)),
                slots_active: Gauge::default(),
                slots_total: Gauge::default(),
            },
            drafting: DraftingMetrics {
                proposed: Family::default(),
                accepted: Family::default(),
                windows: Family::default(),
            },
            experts: ExpertMetrics {
                hits: Family::default(),
                swaps: Counter::default(),
                bytes_moved: Family::default(),
                deadline_misses: Counter::default(),
                peer_round_trip: Histogram::new(&buckets::STAGE),
                tier_percent: Family::default(),
                tier_count: Family::default(),
                tier_bytes: Family::default(),
                predicted_copies: Family::default(),
                predicted_copies_used: Family::default(),
                ram_lookups: Family::default(),
                ssd_reads: Counter::default(),
                ssd_read_bytes: Counter::default(),
                prefetches: Counter::default(),
                prefetch_hits: Counter::default(),
                ram_experts: Gauge::default(),
            },
            ngram: NgramMetrics {
                place: Family::default(),
                read_latency: Histogram::new(&buckets::DISK),
                reads: Counter::default(),
                iops: FloatGauge::default(),
                queue_depth: Gauge::default(),
                cache_lookups: Family::default(),
            },
            memory: MemoryMetrics {
                vram: Family::default(),
                pinned_ram: Gauge::default(),
                kv_cells_used: Gauge::default(),
                kv_cells_total: Gauge::default(),
                prefix_cache_lookups: Family::default(),
                prefix_cache_tokens: Counter::default(),
            },
            gpu: GpuMetrics::default(),
            gpus_seen: AtomicU32::new(0),
            vram_seen: AtomicU32::new(0),
            predicting_seen: AtomicU32::new(0),
        }
    }

    /// Counts one finished request.
    #[inline]
    pub fn count_request(&self, labels: (Api, Outcome)) {
        self.requests.total.get(labels).inc();
    }

    /// Stores one GPU's telemetry and makes its series visible.
    pub fn record_gpu(&self, snapshot: &GpuSnapshot) {
        let id = GpuId::new(snapshot.gpu);
        self.gpus_seen.fetch_or(1 << id.index(), Ordering::Relaxed);
        let gpu = &self.gpu;
        gpu.utilization.get(id).set(snapshot.utilization_percent);
        gpu.power.get(id).set(snapshot.power_watts);
        gpu.power_limit.get(id).set(snapshot.power_limit_watts);
        gpu.sampled.get(id).set(snapshot.sampled_seconds);
        gpu.graphics_clock.get(id).set(snapshot.graphics_clock_mhz);
        gpu.memory_clock.get(id).set(snapshot.memory_clock_mhz);
        gpu.temperature.get(id).set(snapshot.temperature_celsius);
        gpu.memory_used.get(id).set(snapshot.memory_used_bytes);
        gpu.memory_total.get(id).set(snapshot.memory_total_bytes);
    }

    /// Stores one GPU's `PCIe` throughput in bytes per second, received and transmitted. It is shown with the GPU's other
    /// series, once [`Self::record_gpu`] has made them visible.
    pub fn record_pcie(&self, (gpu, [rx, tx]): (usize, [f64; 2])) {
        let id = GpuId::new(gpu);
        self.gpu.pcie.get((id, Direction::Rx)).set(rx);
        self.gpu.pcie.get((id, Direction::Tx)).set(tx);
    }

    /// Stores the video memory one GPU uses for one purpose and makes its VRAM series visible.
    pub fn record_vram(&self, ((gpu, purpose), bytes): ((GpuId, VramPurpose), i64)) {
        self.vram_seen.fetch_or(1 << gpu.index(), Ordering::Relaxed);
        self.memory.vram.get((gpu, purpose)).set(bytes);
    }

    /// Adds one card's predicted copies and those of them that its windows used, both since the last call, and makes its
    /// series visible. Zeros make them visible too: a card that counts and has predicted nothing is not one without a count.
    pub fn count_predictions(&self, (gpu, [predicted, used]): (GpuId, [u64; 2])) {
        self.predicting_seen
            .fetch_or(1 << gpu.index(), Ordering::Relaxed);
        self.experts.predicted_copies.get(gpu).add(predicted);
        self.experts.predicted_copies_used.get(gpu).add(used);
    }

    /// Stores where the n-gram table is. If it is in RAM, the series of SSD reads and of the row cache are not exposed,
    /// because neither exists then and zeros would look like a fault.
    pub fn record_ngram_place(&self, place: NgramPlace) {
        for each in NgramPlace::ALL {
            self.ngram.place.get(*each).set(i64::from(*each == place));
        }
    }

    /// Whether the n-gram table is in RAM.
    #[must_use]
    pub(crate) fn ngram_in_ram(&self) -> bool {
        self.ngram.place.get(NgramPlace::Ram).get() == 1
    }

    /// Whether a GPU has reported telemetry.
    #[must_use]
    pub(crate) fn gpu_seen(&self, gpu: usize) -> bool {
        self.gpus_seen.load(Ordering::Relaxed) & (1 << gpu) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod record_gpu {
        use super::*;

        #[test]
        fn stores_every_field_and_marks_the_gpu_seen() {
            let registry = Registry::new();
            assert!(!registry.gpu_seen(1));
            registry.record_gpu(&GpuSnapshot {
                gpu: 1,
                power_watts: 180.0,
                power_limit_watts: 250.0,
                sampled_seconds: 1_797_000_000.5,
                memory_used_bytes: 42,
                ..GpuSnapshot::default()
            });
            assert!(registry.gpu_seen(1));
            assert!(!registry.gpu_seen(0));
            let id = GpuId::new(1);
            assert!((registry.gpu.power.get(id).get() - 180.0).abs() < f64::EPSILON);
            assert!((registry.gpu.power_limit.get(id).get() - 250.0).abs() < f64::EPSILON);
            assert!((registry.gpu.sampled.get(id).get() - 1_797_000_000.5).abs() < f64::EPSILON);
            assert_eq!(registry.gpu.memory_used.get(id).get(), 42);
        }

        #[test]
        fn keeps_the_pcie_throughput_that_was_read_last() {
            let registry = Registry::new();
            registry.record_pcie((1, [5.0, 7.0]));
            registry.record_gpu(&GpuSnapshot {
                gpu: 1,
                ..GpuSnapshot::default()
            });
            let id = GpuId::new(1);
            let read = |direction| registry.gpu.pcie.get((id, direction)).get();
            assert!((read(Direction::Rx) - 5.0).abs() < f64::EPSILON);
            assert!((read(Direction::Tx) - 7.0).abs() < f64::EPSILON);
        }
    }

    mod record_pcie {
        use super::*;

        #[test]
        fn stores_both_directions_without_making_the_gpu_visible() {
            let registry = Registry::new();
            registry.record_pcie((2, [1e9, 3e8]));
            assert!(!registry.gpu_seen(2));
            let id = GpuId::new(2);
            assert!((registry.gpu.pcie.get((id, Direction::Rx)).get() - 1e9).abs() < f64::EPSILON);
            assert!((registry.gpu.pcie.get((id, Direction::Tx)).get() - 3e8).abs() < f64::EPSILON);
        }
    }

    mod record_vram {
        use super::*;

        #[test]
        fn stores_the_value_and_exposes_only_the_vram_series() {
            let registry = Registry::new();
            let labels = (GpuId::new(2), VramPurpose::Kv);
            registry.record_vram((labels, 1024));
            assert_eq!(registry.memory.vram.get(labels).get(), 1024);
            assert_eq!(registry.vram_seen.load(Ordering::Relaxed), 1 << 2);
            assert!(!registry.gpu_seen(2));
        }
    }

    mod count_predictions {
        use super::*;

        #[test]
        fn adds_to_the_card_and_exposes_only_its_series() {
            let registry = Registry::new();
            let gpu = GpuId::new(1);
            registry.count_predictions((gpu, [0, 0]));
            assert_eq!(registry.predicting_seen.load(Ordering::Relaxed), 1 << 1);
            registry.count_predictions((gpu, [10, 4]));
            registry.count_predictions((gpu, [5, 3]));
            assert_eq!(registry.experts.predicted_copies.get(gpu).get(), 15);
            assert_eq!(registry.experts.predicted_copies_used.get(gpu).get(), 7);
            assert_eq!(
                registry.experts.predicted_copies.get(GpuId::new(0)).get(),
                0
            );
            assert!(!registry.gpu_seen(1));
        }
    }

    mod count_request {
        use super::*;

        #[test]
        fn counts_only_the_given_combination() {
            let registry = Registry::new();
            registry.count_request((Api::OpenAiChat, Outcome::Ok));
            let total = &registry.requests.total;
            assert_eq!(total.get((Api::OpenAiChat, Outcome::Ok)).get(), 1);
            assert_eq!(total.get((Api::OpenAiChat, Outcome::Error)).get(), 0);
        }
    }
}
