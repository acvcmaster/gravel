//! Console output: the placement line, a line per request and the periodic summary.

use std::fmt;
use std::time::Duration;

use crate::labels::{Api, CacheResult, DraftPosition, Drafter, GpuId, LabelSet, Outcome, Tier};
use crate::primitives::HistogramSnapshot;
use crate::registry::Registry;
use crate::table::{Align, Table};
use crate::units;

/// One tier of the placement chosen at start.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierPlacement {
    /// The tier.
    pub tier: Tier,
    /// The share of the routed experts, in percent.
    pub percent: f64,
    /// The number of routed experts.
    pub experts: i64,
    /// The bytes of those experts.
    pub bytes: i64,
}

impl Registry {
    /// Publishes one tier's placement as gauges.
    pub fn record_placement(&self, placement: &TierPlacement) {
        let experts = &self.experts;
        experts
            .tier_percent
            .get(placement.tier)
            .set(placement.percent);
        experts
            .tier_count
            .get(placement.tier)
            .set(placement.experts);
        experts.tier_bytes.get(placement.tier).set(placement.bytes);
    }
}

/// Converts bytes to GiB for display.
#[allow(
    clippy::cast_precision_loss,
    reason = "a display value with one decimal digit"
)]
fn gib(bytes: i64) -> f64 {
    bytes as f64 / f64::from(1u32 << 30)
}

/// Formats the placement chosen at start: the experts, their share and their bytes on each tier, which `tiers` name.
#[must_use]
pub fn format_placement(tiers: &[(String, TierPlacement)]) -> Table {
    let total: i64 = tiers.iter().map(|(_, tier)| tier.experts).sum();
    let number = |value: i64| u64::try_from(value).unwrap_or(0);
    let mut table = Table::new((
        format!("Placement of the {} experts", units::count(number(total))),
        &[Align::Left, Align::Right, Align::Right, Align::Right],
    ));
    for (name, tier) in tiers {
        table.row([
            name.clone(),
            format!("{} experts", units::count(number(tier.experts))),
            units::percent(tier.percent),
            units::bytes(number(tier.bytes)),
        ]);
    }

    table
}

/// The facts of one finished request. Its [`fmt::Display`] is the per-request console line.
///
/// It holds nothing the client sent, so a line cannot leak a prompt or an API key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RequestLine<'a> {
    /// The request id.
    pub id: &'a str,
    /// The API.
    pub api: Api,
    /// The outcome.
    pub outcome: Outcome,
    /// The HTTP status sent.
    pub status: u16,
    /// Prompt tokens, including cached ones.
    pub prompt_tokens: u64,
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: u64,
    /// Generated tokens.
    pub completion_tokens: u64,
    /// Time to the first generated output of a stream, if there was one.
    pub ttft: Option<Duration>,
    /// Total time.
    pub duration: Duration,
}

impl fmt::Display for RequestLine<'_> {
    #[allow(
        clippy::cast_precision_loss,
        reason = "a display value, for which rounding above 2^53 tokens does not matter"
    )]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} api={} outcome={} status={} prompt={} cached={} completion={} ttft=",
            self.id,
            self.api.as_str(),
            self.outcome.as_str(),
            self.status,
            self.prompt_tokens,
            self.cached_tokens,
            self.completion_tokens,
        )?;
        match self.ttft {
            Some(ttft) => write!(f, "{:.1}ms", ttft.as_secs_f64() * 1e3)?,
            None => f.write_str("-")?,
        }
        write!(f, " dur={:.1}ms", self.duration.as_secs_f64() * 1e3)?;
        // Without the first output's time there is no telling the prompt from the answer.
        let generating = self
            .ttft
            .map_or(Duration::ZERO, |ttft| self.duration.saturating_sub(ttft));
        if self.completion_tokens > 1 && !generating.is_zero() {
            let tokens = per_second(((self.completion_tokens - 1) as f64, generating));
            write!(f, " decode={tokens:.1}tok/s")?;
        }

        Ok(())
    }
}

/// A count over a time span as a rate.
fn per_second((amount, span): (f64, Duration)) -> f64 {
    let seconds = span.as_secs_f64();
    if seconds > 0.0 { amount / seconds } else { 0.0 }
}

/// A part over a whole in percent, 0 for an empty whole.
#[allow(
    clippy::cast_precision_loss,
    reason = "a display value, for which rounding above 2^53 does not matter"
)]
fn percent((part, whole): (u64, u64)) -> f64 {
    if whole == 0 {
        return 0.0;
    }

    part as f64 * 100.0 / whole as f64
}

/// The counters a summary compares between two ticks.
#[derive(Clone, Debug, Default)]
struct Totals {
    /// Prompt tokens.
    prefill: u64,
    /// Decoded tokens.
    decode: u64,
    /// Draft tokens proposed.
    proposed: u64,
    /// Draft tokens accepted.
    accepted: u64,
    /// Draft windows.
    windows: u64,
    /// Expert hits on the main card.
    hits_main: u64,
    /// Expert hits on the peer card.
    hits_peer: u64,
    /// Expert hits in RAM.
    hits_ram: u64,
    /// Expert swaps.
    swaps: u64,
    /// Deadline misses.
    deadline_misses: u64,
    /// N-gram reads.
    reads: u64,
    /// Row cache hits.
    cache_hits: u64,
    /// Row cache misses.
    cache_misses: u64,
    /// Time to first token.
    ttft: HistogramSnapshot,
    /// N-gram read latency.
    read_latency: HistogramSnapshot,
}

impl Totals {
    /// Reads the current values.
    fn read(registry: &Registry) -> Self {
        let sum_positions = |family: &crate::Family<(Drafter, DraftPosition), crate::Counter>| {
            family.iter().map(|(_, counter)| counter.get()).sum()
        };
        let (experts, ngram) = (&registry.experts, &registry.ngram);
        Self {
            prefill: registry.pipeline.prefill_tokens.get(),
            decode: registry.pipeline.decode_tokens.get(),
            proposed: sum_positions(&registry.drafting.proposed),
            accepted: sum_positions(&registry.drafting.accepted),
            windows: registry.drafting.windows.iter().map(|(_, c)| c.get()).sum(),
            hits_main: experts.hits.get(Tier::Main).get(),
            hits_peer: experts.hits.get(Tier::Peer).get(),
            hits_ram: experts.hits.get(Tier::Ram).get(),
            swaps: experts.swaps.get(),
            deadline_misses: experts.deadline_misses.get(),
            reads: ngram.reads.get(),
            cache_hits: ngram.cache_lookups.get(CacheResult::Hit).get(),
            cache_misses: ngram.cache_lookups.get(CacheResult::Miss).get(),
            ttft: registry.requests.ttft.snapshot(),
            read_latency: ngram.read_latency.snapshot(),
        }
    }
}

/// One GPU in a summary.
#[derive(Clone, Copy, Debug, PartialEq)]
struct GpuLine {
    /// The GPU index.
    gpu: usize,
    /// Utilization in percent.
    utilization: f64,
    /// Power in watts.
    power: f64,
    /// Graphics clock in MHz.
    clock: f64,
    /// Video memory in use, in bytes.
    used: i64,
    /// Video memory in total, in bytes.
    total: i64,
}

/// The periodic summary for one interval. Its [`fmt::Display`] is the console line.
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    /// Decoded tokens per second.
    pub decode_tokens_per_second: f64,
    /// Prompt tokens per second.
    pub prefill_tokens_per_second: f64,
    /// Median time to first token, if a request started in the interval.
    pub ttft_p50: Option<Duration>,
    /// Draft tokens accepted over those proposed, in percent.
    pub acceptance_percent: f64,
    /// Accepted draft tokens per window.
    pub accepted_per_window: f64,
    /// Share of the expert hits served by the main card, in percent.
    pub main_hit_percent: f64,
    /// Share of the expert hits served by the peer card, in percent.
    pub peer_hit_percent: f64,
    /// Share of the expert hits served by RAM, in percent.
    pub ram_hit_percent: f64,
    /// Expert swaps.
    pub swaps: u64,
    /// Deadline misses.
    pub deadline_misses: u64,
    /// Whether the n-gram table is in RAM. The four figures of its reads and cache mean nothing then.
    pub ngram_in_ram: bool,
    /// Median n-gram read latency.
    pub ngram_read_p50: Option<Duration>,
    /// 99th percentile n-gram read latency.
    pub ngram_read_p99: Option<Duration>,
    /// N-gram reads per second.
    pub ngram_iops: f64,
    /// Row cache hits over lookups, in percent.
    pub ngram_cache_hit_percent: f64,
    /// Slots holding a request.
    pub slots_active: i64,
    /// Slots configured.
    pub slots_total: i64,
    /// The GPUs that have reported.
    gpus: Vec<GpuLine>,
}

/// Formats an optional latency.
fn millis(value: Option<Duration>) -> String {
    value.map_or_else(
        || "-".to_owned(),
        |latency| format!("{:.2}ms", latency.as_secs_f64() * 1e3),
    )
}

impl fmt::Display for Summary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "decode {:.1} tok/s | prefill {:.1} tok/s | ttft p50 {} | draft accept {:.1}% {:.2}/window \
             | experts main {:.1}% peer {:.1}% ram {:.1}% swaps {} misses {} | ngram ",
            self.decode_tokens_per_second,
            self.prefill_tokens_per_second,
            millis(self.ttft_p50),
            self.acceptance_percent,
            self.accepted_per_window,
            self.main_hit_percent,
            self.peer_hit_percent,
            self.ram_hit_percent,
            self.swaps,
            self.deadline_misses,
        )?;
        if self.ngram_in_ram {
            f.write_str("in ram")?;
        } else {
            write!(
                f,
                "p50 {} p99 {} {:.0} iops cache {:.1}%",
                millis(self.ngram_read_p50),
                millis(self.ngram_read_p99),
                self.ngram_iops,
                self.ngram_cache_hit_percent,
            )?;
        }

        write!(f, " | slots {}/{}", self.slots_active, self.slots_total)?;
        self.gpus.iter().try_for_each(|gpu| {
            write!(
                f,
                " | gpu{} {:.0}% {:.0}W {:.0}MHz {:.1}/{:.1}GiB",
                gpu.gpu,
                gpu.utilization,
                gpu.power,
                gpu.clock,
                gib(gpu.used),
                gib(gpu.total)
            )
        })
    }
}

/// Computes summaries by comparing the registry with the previous tick.
#[derive(Debug, Default)]
pub struct SummaryTracker {
    /// The totals at the previous tick.
    last: Totals,
}

impl SummaryTracker {
    /// Creates a tracker whose first interval starts at zero.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Closes an interval of length `elapsed`: returns its summary and publishes the rates that
    /// are gauges in the exposition (tokens per second, IOPS).
    #[allow(
        clippy::cast_precision_loss,
        reason = "rates for display and gauges, for which rounding above 2^53 does not matter"
    )]
    pub fn tick(&mut self, (registry, elapsed): (&Registry, Duration)) -> Summary {
        let now = Totals::read(registry);
        let last = &self.last;
        let delta = |pick: fn(&Totals) -> u64| pick(&now).saturating_sub(pick(last));
        let rate = |pick: fn(&Totals) -> u64| per_second((delta(pick) as f64, elapsed));
        let (main, peer, ram) = (
            delta(|t| t.hits_main),
            delta(|t| t.hits_peer),
            delta(|t| t.hits_ram),
        );
        let hits = main + peer + ram;
        let cache_hits = delta(|t| t.cache_hits);
        let read_latency = now.read_latency.since(&last.read_latency);
        let ttft = now.ttft.since(&last.ttft);
        let windows = delta(|t| t.windows);
        let summary = Summary {
            decode_tokens_per_second: rate(|t| t.decode),
            prefill_tokens_per_second: rate(|t| t.prefill),
            ttft_p50: ttft.quantile(0.5).map(Duration::from_nanos),
            acceptance_percent: percent((delta(|t| t.accepted), delta(|t| t.proposed))),
            accepted_per_window: if windows == 0 {
                0.0
            } else {
                delta(|t| t.accepted) as f64 / windows as f64
            },
            main_hit_percent: percent((main, hits)),
            peer_hit_percent: percent((peer, hits)),
            ram_hit_percent: percent((ram, hits)),
            swaps: delta(|t| t.swaps),
            deadline_misses: delta(|t| t.deadline_misses),
            ngram_in_ram: registry.ngram_in_ram(),
            ngram_read_p50: read_latency.quantile(0.5).map(Duration::from_nanos),
            ngram_read_p99: read_latency.quantile(0.99).map(Duration::from_nanos),
            ngram_iops: rate(|t| t.reads),
            ngram_cache_hit_percent: percent((cache_hits, cache_hits + delta(|t| t.cache_misses))),
            slots_active: registry.pipeline.slots_active.get(),
            slots_total: registry.pipeline.slots_total.get(),
            gpus: gpu_lines(registry),
        };
        registry
            .pipeline
            .decode_tokens_per_second
            .set(summary.decode_tokens_per_second);
        registry
            .pipeline
            .prefill_tokens_per_second
            .set(summary.prefill_tokens_per_second);
        registry.ngram.iops.set(summary.ngram_iops);
        self.last = now;
        summary
    }
}

/// Reads the GPUs that have reported.
fn gpu_lines(registry: &Registry) -> Vec<GpuLine> {
    (0..GpuId::CARDINALITY)
        .filter(|gpu| registry.gpu_seen(*gpu))
        .map(|gpu| {
            let id = GpuId::new(gpu);
            let metrics = &registry.gpu;
            GpuLine {
                gpu,
                utilization: metrics.utilization.get(id).get(),
                power: metrics.power.get(id).get(),
                clock: metrics.graphics_clock.get(id).get(),
                used: metrics.memory_used.get(id).get(),
                total: metrics.memory_total.get(id).get(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GpuSnapshot, NgramPlace};

    mod format_placement {
        use super::*;

        #[test]
        fn names_count_share_and_bytes_of_each_tier() {
            let tier = |(tier, percent, experts)| TierPlacement {
                tier,
                percent,
                experts,
                bytes: experts * (1 << 20),
            };
            let table = format_placement(&[
                ("card 0 (main)".to_owned(), tier((Tier::Main, 36.3, 3718))),
                ("card 1 (peer)".to_owned(), tier((Tier::Peer, 63.7, 6522))),
                ("RAM".to_owned(), tier((Tier::Ram, 0.0, 0))),
            ]);
            assert_eq!(
                table.lines(),
                [
                    "Placement of the 10,240 experts",
                    "  card 0 (main)  3,718 experts  36.3%  3.6 GiB",
                    "  card 1 (peer)  6,522 experts  63.7%  6.4 GiB",
                    "  RAM                0 experts   0.0%      0 B",
                ]
            );
        }
    }

    mod record_placement {
        use super::*;

        #[test]
        fn publishes_all_three_gauges() {
            let registry = Registry::new();
            registry.record_placement(&TierPlacement {
                tier: Tier::Peer,
                percent: 65.0,
                experts: 6656,
                bytes: 1024,
            });
            assert_eq!(registry.experts.tier_count.get(Tier::Peer).get(), 6656);
            assert_eq!(registry.experts.tier_bytes.get(Tier::Peer).get(), 1024);
            let share = registry.experts.tier_percent.get(Tier::Peer).get();
            assert!((share - 65.0).abs() < f64::EPSILON);
        }
    }

    mod request_line {
        use super::*;

        /// A line with fixed values.
        fn line(ttft: Option<Duration>) -> RequestLine<'static> {
            RequestLine {
                id: "req-1",
                api: Api::OpenAiChat,
                outcome: Outcome::Ok,
                status: 200,
                prompt_tokens: 10,
                cached_tokens: 4,
                completion_tokens: 21,
                ttft,
                duration: Duration::from_millis(1100),
            }
        }

        #[test]
        fn prints_timings_and_decode_rate() {
            assert_eq!(
                line(Some(Duration::from_millis(100))).to_string(),
                "req-1 api=openai_chat outcome=ok status=200 prompt=10 cached=4 completion=21 \
                 ttft=100.0ms dur=1100.0ms decode=20.0tok/s"
            );
        }

        #[test]
        fn has_no_decode_rate_for_a_whole_response() {
            let text = line(None).to_string();
            assert!(text.ends_with("ttft=- dur=1100.0ms"), "{text}");
        }

        #[test]
        fn prints_a_dash_without_a_first_token() {
            let text = RequestLine {
                completion_tokens: 0,
                ..line(None)
            }
            .to_string();
            assert!(text.ends_with("completion=0 ttft=- dur=1100.0ms"), "{text}");
        }
    }

    mod tick {
        use super::*;

        #[test]
        fn computes_rates_over_the_interval_only() {
            let registry = Registry::new();
            let mut tracker = SummaryTracker::new();
            registry.pipeline.decode_tokens.add(1000);
            tracker.tick((&registry, Duration::from_secs(1)));
            registry.pipeline.decode_tokens.add(500);
            registry.pipeline.prefill_tokens.add(2000);
            let summary = tracker.tick((&registry, Duration::from_secs(2)));
            assert!((summary.decode_tokens_per_second - 250.0).abs() < 1e-9);
            assert!((summary.prefill_tokens_per_second - 1000.0).abs() < 1e-9);
            let gauge = registry.pipeline.decode_tokens_per_second.get();
            assert!((gauge - 250.0).abs() < 1e-9);
        }

        #[test]
        fn computes_acceptance_tiers_and_ngram_rates() {
            let registry = Registry::new();
            let mut tracker = SummaryTracker::new();
            let at = (Drafter::Dflash2, DraftPosition::new(0));
            registry.drafting.proposed.get(at).add(100);
            registry.drafting.accepted.get(at).add(60);
            registry.drafting.windows.get(Drafter::Dflash2).add(20);
            registry.experts.hits.get(Tier::Main).add(75);
            registry.experts.hits.get(Tier::Ram).add(25);
            registry.ngram.reads.add(50);
            registry.ngram.cache_lookups.get(CacheResult::Hit).add(9);
            registry.ngram.cache_lookups.get(CacheResult::Miss).add(1);
            registry.ngram.read_latency.observe(80_000);
            let summary = tracker.tick((&registry, Duration::from_secs(1)));
            assert!((summary.acceptance_percent - 60.0).abs() < 1e-9);
            assert!((summary.accepted_per_window - 3.0).abs() < 1e-9);
            assert!((summary.main_hit_percent - 75.0).abs() < 1e-9);
            assert!((summary.ram_hit_percent - 25.0).abs() < 1e-9);
            assert!((summary.ngram_iops - 50.0).abs() < 1e-9);
            assert!((summary.ngram_cache_hit_percent - 90.0).abs() < 1e-9);
            assert!(summary.ngram_read_p50.is_some());
            assert!((registry.ngram.iops.get() - 50.0).abs() < 1e-9);
        }

        #[test]
        fn prints_every_group_and_each_reporting_gpu() {
            let registry = Registry::new();
            registry.pipeline.slots_total.set(4);
            registry.pipeline.slots_active.set(1);
            registry.record_gpu(&GpuSnapshot {
                gpu: 1,
                utilization_percent: 98.0,
                power_watts: 180.0,
                graphics_clock_mhz: 2700.0,
                memory_used_bytes: 1 << 30,
                memory_total_bytes: 16 << 30,
                ..GpuSnapshot::default()
            });
            let text = SummaryTracker::new()
                .tick((&registry, Duration::from_secs(1)))
                .to_string();
            [
                "decode 0.0 tok/s",
                "prefill",
                "ttft p50 -",
                "draft accept",
                "experts main",
            ]
            .iter()
            .chain(&[
                "ngram p50",
                "iops",
                "slots 1/4",
                "gpu1 98% 180W 2700MHz 1.0/16.0GiB",
            ])
            .for_each(|part| assert!(text.contains(part), "{part} missing from {text}"));
            assert!(!text.contains("gpu0"));
        }

        #[test]
        fn has_no_figures_of_reads_if_the_table_is_in_ram() {
            let registry = Registry::new();
            registry.record_ngram_place(NgramPlace::Ram);
            let text = SummaryTracker::new()
                .tick((&registry, Duration::from_secs(1)))
                .to_string();
            assert!(text.contains("| ngram in ram | slots"), "{text}");
            assert!(!text.contains("iops"), "{text}");
        }

        #[test]
        fn a_zero_interval_does_not_divide_by_zero() {
            let registry = Registry::new();
            registry.pipeline.decode_tokens.add(5);
            let summary = SummaryTracker::new().tick((&registry, Duration::ZERO));
            assert!(summary.decode_tokens_per_second.abs() < f64::EPSILON);
        }
    }
}
