//! Prometheus text exposition format 0.0.4.

use std::fmt::Write as _;
use std::sync::atomic::Ordering;

use crate::labels::{CacheResult, Family, LabelSet};
use crate::primitives::{Buckets, Counter, FloatGauge, Gauge, Histogram};
use crate::registry::Registry;

/// The `Content-Type` of the text format.
pub const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// The name and help text of one metric.
type Meta = (&'static str, &'static str);

/// Reads a metric as a sample value.
type Reader<M> = fn(&M) -> f64;

/// The label pairs of one series.
type Pairs<'a> = &'a [(&'a str, &'a str)];

/// Builds the exposition text.
struct Writer {
    /// The text so far.
    out: String,
    /// A bit for each GPU whose series the current group exposes.
    gpu_mask: u32,
}

/// Appends a value in the format's float syntax.
fn push_float(out: &mut String, value: f64) {
    match value {
        v if v.is_nan() => out.push_str("NaN"),
        v if v == f64::INFINITY => out.push_str("+Inf"),
        v if v == f64::NEG_INFINITY => out.push_str("-Inf"),
        v => {
            let _ = write!(out, "{v}");
        }
    }
}

/// Prints an integer in base units in the exposed unit, exactly, with no trailing zeros.
fn scaled_decimal((value, decimals): (u64, u32)) -> String {
    if decimals == 0 {
        return value.to_string();
    }

    let divisor = 10u64.pow(decimals);
    let fraction = value % divisor;
    if fraction == 0 {
        return (value / divisor).to_string();
    }

    let digits = format!("{fraction:0width$}", width = decimals as usize);
    format!("{}.{}", value / divisor, digits.trim_end_matches('0'))
}

/// Converts a sum in base units to the exposed unit.
#[allow(
    clippy::cast_precision_loss,
    reason = "the text format's values are floats; rounding above 2^53 ns (104 days) is accepted"
)]
fn scaled_float((value, spec): (u64, &Buckets)) -> f64 {
    value as f64 / 10f64.powi(i32::try_from(spec.decimals).unwrap_or(0))
}

/// Appends `{a="b",c="d"}`, or nothing for no labels. The values are static and need no escaping,
/// which a test verifies.
fn push_labels(out: &mut String, (pairs, le): (Pairs<'_>, Option<&str>)) {
    if pairs.is_empty() && le.is_none() {
        return;
    }

    out.push('{');
    pairs.iter().enumerate().for_each(|(index, (name, value))| {
        if index > 0 {
            out.push(',');
        }
        let _ = write!(out, "{name}=\"{value}\"");
    });
    if let Some(le) = le {
        if !pairs.is_empty() {
            out.push(',');
        }
        let _ = write!(out, "le=\"{le}\"");
    }
    out.push('}');
}

impl Writer {
    /// Writes the `# HELP` and `# TYPE` lines.
    fn header(&mut self, ((name, help), kind): (Meta, &str)) {
        let _ = writeln!(self.out, "# HELP {name} {help}");
        let _ = writeln!(self.out, "# TYPE {name} {kind}");
    }

    /// Writes one sample line.
    fn sample(&mut self, (name, pairs, value): (&str, Pairs<'_>, f64)) {
        self.out.push_str(name);
        push_labels(&mut self.out, (pairs, None));
        self.out.push(' ');
        push_float(&mut self.out, value);
        self.out.push('\n');
    }

    /// Writes an unlabelled metric of the given type.
    fn scalar(&mut self, (meta, kind, value): (Meta, &str, f64)) {
        self.header((meta, kind));
        self.sample((meta.0, &[], value));
    }

    /// Writes a family of a numeric metric of the given type.
    fn family<L: LabelSet, M>(
        &mut self,
        (meta, kind, family, read): (Meta, &str, &Family<L, M>, Reader<M>),
    ) {
        self.header((meta, kind));
        let mut pairs = Vec::new();
        family
            .iter()
            .filter(|(index, _)| L::gpu(*index).is_none_or(|gpu| self.gpu_mask & (1 << gpu) != 0))
            .collect::<Vec<_>>()
            .into_iter()
            .for_each(|(index, metric)| {
                pairs.clear();
                L::pairs(index, &mut pairs);
                self.sample((meta.0, &pairs, read(metric)));
            });
    }

    /// Writes the buckets, sum and count of one histogram series.
    fn histogram_series(&mut self, ((name, pairs), histogram): ((&str, Pairs<'_>), &Histogram)) {
        let spec = histogram.spec();
        let snapshot = histogram.snapshot();
        let mut cumulative = 0u64;
        snapshot
            .counts
            .iter()
            .enumerate()
            .for_each(|(index, count)| {
                cumulative += count;
                let le = spec.bounds.get(index).map_or_else(
                    || "+Inf".to_owned(),
                    |b| scaled_decimal((*b, spec.decimals)),
                );
                let _ = write!(self.out, "{name}_bucket");
                push_labels(&mut self.out, (pairs, Some(&le)));
                let _ = writeln!(self.out, " {cumulative}");
            });
        let _ = write!(self.out, "{name}_sum");
        push_labels(&mut self.out, (pairs, None));
        self.out.push(' ');
        push_float(&mut self.out, scaled_float((snapshot.sum, spec)));
        self.out.push('\n');
        let _ = write!(self.out, "{name}_count");
        push_labels(&mut self.out, (pairs, None));
        let _ = writeln!(self.out, " {cumulative}");
    }

    /// Writes an unlabelled histogram.
    fn histogram(&mut self, (meta, histogram): (Meta, &Histogram)) {
        self.header((meta, "histogram"));
        self.histogram_series(((meta.0, &[]), histogram));
    }

    /// Writes a family of histograms.
    fn histograms<L: LabelSet>(&mut self, (meta, family): (Meta, &Family<L, Histogram>)) {
        self.header((meta, "histogram"));
        let mut pairs = Vec::new();
        family.iter().for_each(|(index, histogram)| {
            pairs.clear();
            L::pairs(index, &mut pairs);
            self.histogram_series(((meta.0, &pairs), histogram));
        });
    }
}

/// Reads a counter as a sample value.
#[allow(
    clippy::cast_precision_loss,
    reason = "the text format's values are floats; a count above 2^53 is rounded"
)]
fn count(metric: &Counter) -> f64 {
    metric.get() as f64
}

/// Reads an integer gauge as a sample value.
#[allow(
    clippy::cast_precision_loss,
    reason = "the text format's values are floats; a value above 2^53 is rounded"
)]
fn level(metric: &Gauge) -> f64 {
    metric.get() as f64
}

/// Reads a float gauge as a sample value.
fn float(metric: &FloatGauge) -> f64 {
    metric.get()
}

impl Registry {
    /// Renders every metric in the Prometheus text format, 0.0.4.
    ///
    /// Series are never reset, and only a GPU that has reported has series in the group it reported
    /// to, so a card with known memory use but no telemetry yet does not read as 0 W. The cost is that of a
    /// scrape: this allocates, but holds no lock that an observer could wait on.
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        let mut w = Writer {
            out: String::with_capacity(128 * 1024),
            gpu_mask: 0,
        };
        self.render_requests(&mut w);
        self.render_pipeline(&mut w);
        self.render_drafting(&mut w);
        self.render_experts(&mut w);
        self.render_ngram(&mut w);
        self.render_memory(&mut w);
        self.render_gpu(&mut w);
        w.out
    }

    /// Renders the Requests group.
    fn render_requests(&self, w: &mut Writer) {
        let r = &self.requests;
        w.family((
            (
                "gravel_requests_total",
                "Finished requests by API and outcome.",
            ),
            "counter",
            &r.total,
            count,
        ));
        w.family((
            ("gravel_tokens_total", "Tokens by API and kind."),
            "counter",
            &r.tokens,
            count,
        ));
        w.family((
            (
                "gravel_tool_call_aborts_total",
                "Tool calls voided after they started, by API.",
            ),
            "counter",
            &r.tool_call_aborts,
            count,
        ));
        w.scalar((
            ("gravel_requests_in_flight", "Requests being served now."),
            "gauge",
            level(&r.in_flight),
        ));
        w.histogram((
            (
                "gravel_request_queue_seconds",
                "Time from arrival to the start of processing.",
            ),
            &r.queue,
        ));
        w.histogram((
            (
                "gravel_time_to_first_token_seconds",
                "Time from arrival to the first generated output.",
            ),
            &r.ttft,
        ));
        w.histogram((
            (
                "gravel_inter_token_seconds",
                "Time between generated outputs of one request.",
            ),
            &r.inter_token,
        ));
        w.histogram((
            (
                "gravel_request_duration_seconds",
                "Time from arrival to the end of the response.",
            ),
            &r.duration,
        ));
    }

    /// Renders the Pipeline group.
    fn render_pipeline(&self, w: &mut Writer) {
        let p = &self.pipeline;
        w.scalar((
            ("gravel_prefill_tokens_total", "Prompt tokens processed."),
            "counter",
            count(&p.prefill_tokens),
        ));
        w.scalar((
            ("gravel_decode_tokens_total", "Tokens generated."),
            "counter",
            count(&p.decode_tokens),
        ));
        w.scalar((
            (
                "gravel_prefill_tokens_per_second",
                "Prompt throughput over the last summary interval.",
            ),
            "gauge",
            float(&p.prefill_tokens_per_second),
        ));
        w.scalar((
            (
                "gravel_decode_tokens_per_second",
                "Decode throughput over the last summary interval.",
            ),
            "gauge",
            float(&p.decode_tokens_per_second),
        ));
        w.histograms((
            (
                "gravel_window_duration_seconds",
                "Duration of one decode window, by window size in tokens.",
            ),
            &p.window_duration,
        ));
        w.histograms((
            (
                "gravel_stage_duration_seconds",
                "Duration of each pipeline stage.",
            ),
            &p.stage_duration,
        ));
        w.scalar((
            ("gravel_slots_active", "Slots holding a request."),
            "gauge",
            level(&p.slots_active),
        ));
        w.scalar((
            ("gravel_slots_total", "Slots configured."),
            "gauge",
            level(&p.slots_total),
        ));
    }

    /// Renders the Drafting group.
    fn render_drafting(&self, w: &mut Writer) {
        let d = &self.drafting;
        w.family((
            (
                "gravel_draft_proposed_tokens_total",
                "Draft tokens proposed, by drafter and window position.",
            ),
            "counter",
            &d.proposed,
            count,
        ));
        w.family((
            (
                "gravel_draft_accepted_tokens_total",
                "Draft tokens accepted, by drafter and window position.",
            ),
            "counter",
            &d.accepted,
            count,
        ));
        w.family((
            (
                "gravel_draft_windows_total",
                "Draft windows run, by drafter.",
            ),
            "counter",
            &d.windows,
            count,
        ));
    }

    /// Renders the Experts group.
    fn render_experts(&self, w: &mut Writer) {
        let e = &self.experts;
        w.gpu_mask = self.predicting_seen.load(Ordering::Relaxed);
        w.family((
            (
                "gravel_expert_hits_total",
                "Expert activations by the tier that served them.",
            ),
            "counter",
            &e.hits,
            count,
        ));
        w.scalar((
            (
                "gravel_expert_swaps_total",
                "Experts swapped between tiers.",
            ),
            "counter",
            count(&e.swaps),
        ));
        w.family((
            (
                "gravel_expert_bytes_moved_total",
                "Bytes moved by swaps, by destination tier.",
            ),
            "counter",
            &e.bytes_moved,
            count,
        ));
        w.scalar((
            (
                "gravel_expert_deadline_misses_total",
                "Peer or RAM work that missed its deadline.",
            ),
            "counter",
            count(&e.deadline_misses),
        ));
        w.histogram((
            (
                "gravel_peer_round_trip_seconds",
                "Round-trip time to the peer card.",
            ),
            &e.peer_round_trip,
        ));
        w.family((
            (
                "gravel_tier_allocation_percent",
                "Share of the routed experts placed in each tier, in percent.",
            ),
            "gauge",
            &e.tier_percent,
            float,
        ));
        w.family((
            (
                "gravel_tier_allocation_experts",
                "Routed experts placed in each tier.",
            ),
            "gauge",
            &e.tier_count,
            level,
        ));
        w.family((
            (
                "gravel_tier_allocation_bytes",
                "Bytes of routed experts placed in each tier.",
            ),
            "gauge",
            &e.tier_bytes,
            level,
        ));
        w.family((
            (
                "gravel_expert_predicted_copies_total",
                "Copies into a card started because a window was predicted to use them, by card.",
            ),
            "counter",
            &e.predicted_copies,
            count,
        ));
        w.family((
            (
                "gravel_expert_predicted_copies_used_total",
                "Predicted copies whose window used the expert, by card.",
            ),
            "counter",
            &e.predicted_copies_used,
            count,
        ));
        self.render_expert_storage(w);
    }

    /// Renders the part of the Experts group about where the experts are kept: RAM and SSD.
    fn render_expert_storage(&self, w: &mut Writer) {
        let e = &self.experts;
        w.scalar((
            (
                "gravel_expert_ram_experts",
                "Routed experts that the RAM holds: all of them, or as many as --expert-ram keeps in a cache.",
            ),
            "gauge",
            level(&e.ram_experts),
        ));
        w.family((
            (
                "gravel_expert_ram_lookups_total",
                "Experts asked of the cache of experts in RAM, by whether it had them. None while all experts are in RAM.",
            ),
            "counter",
            &e.ram_lookups,
            count,
        ));
        w.scalar((
            (
                "gravel_expert_ssd_reads_total",
                "Routed experts read from the SSD, 1.69 MiB each.",
            ),
            "counter",
            count(&e.ssd_reads),
        ));
        w.scalar((
            (
                "gravel_expert_ssd_read_bytes_total",
                "Bytes of routed experts read from the SSD.",
            ),
            "counter",
            count(&e.ssd_read_bytes),
        ));
        w.scalar((
            (
                "gravel_expert_prefetches_total",
                "Routed experts read from the SSD in advance, because they were predicted.",
            ),
            "counter",
            count(&e.prefetches),
        ));
        w.scalar((
            (
                "gravel_expert_prefetch_hits_total",
                "Prefetched experts that were asked for while still in RAM.",
            ),
            "counter",
            count(&e.prefetch_hits),
        ));
    }

    /// Renders the N-gram group.
    fn render_ngram(&self, w: &mut Writer) {
        let n = &self.ngram;
        w.family((
            (
                "gravel_ngram_table_location",
                "1 for where the n-gram table is. In RAM there are no SSD reads and no row cache, and no series of them.",
            ),
            "gauge",
            &n.place,
            level,
        ));
        if self.ngram_in_ram() {
            return;
        }

        w.histogram((
            (
                "gravel_ngram_read_seconds",
                "Time from issuing one SSD read to seeing it complete, which is later than its end for a read \
                 issued ahead of time.",
            ),
            &n.read_latency,
        ));
        w.scalar((
            ("gravel_ngram_reads_total", "SSD reads issued."),
            "counter",
            count(&n.reads),
        ));
        w.scalar((
            (
                "gravel_ngram_iops",
                "SSD reads per second over the last summary interval.",
            ),
            "gauge",
            float(&n.iops),
        ));
        w.scalar((
            ("gravel_ngram_queue_depth", "SSD reads in flight."),
            "gauge",
            level(&n.queue_depth),
        ));
        w.family((
            (
                "gravel_ngram_cache_lookups_total",
                "Row cache lookups by result.",
            ),
            "counter",
            &n.cache_lookups,
            count,
        ));
        w.scalar((
            (
                "gravel_ngram_cache_hit_ratio",
                "Row cache hits over all lookups since start, 0 before the first lookup.",
            ),
            "gauge",
            self.ngram_cache_hit_ratio(),
        ));
    }

    /// Renders the Memory group.
    fn render_memory(&self, w: &mut Writer) {
        let m = &self.memory;
        w.gpu_mask = self.vram_seen.load(Ordering::Relaxed);
        w.family((
            ("gravel_vram_bytes", "Video memory by GPU and purpose."),
            "gauge",
            &m.vram,
            level,
        ));
        w.scalar((
            ("gravel_pinned_ram_bytes", "Pinned system memory."),
            "gauge",
            level(&m.pinned_ram),
        ));
        w.scalar((
            ("gravel_kv_cells_used", "Key-value cells in use."),
            "gauge",
            level(&m.kv_cells_used),
        ));
        w.scalar((
            ("gravel_kv_cells_total", "Key-value cells available."),
            "gauge",
            level(&m.kv_cells_total),
        ));
        w.family((
            (
                "gravel_prefix_cache_lookups_total",
                "Prefix cache lookups by result.",
            ),
            "counter",
            &m.prefix_cache_lookups,
            count,
        ));
        w.scalar((
            (
                "gravel_prefix_cache_tokens_total",
                "Prompt tokens reused from the prefix cache.",
            ),
            "counter",
            count(&m.prefix_cache_tokens),
        ));
    }

    /// Renders the GPU group.
    fn render_gpu(&self, w: &mut Writer) {
        let g = &self.gpu;
        w.gpu_mask = self.gpus_seen.load(Ordering::Relaxed);
        w.family((
            (
                "gravel_gpu_utilization_percent",
                "Core utilization in percent.",
            ),
            "gauge",
            &g.utilization,
            float,
        ));
        w.family((
            ("gravel_gpu_power_watts", "Power draw in watts."),
            "gauge",
            &g.power,
            float,
        ));
        w.family((
            (
                "gravel_gpu_power_limit_watts",
                "The power limit in force, in watts.",
            ),
            "gauge",
            &g.power_limit,
            float,
        ));
        w.family((
            (
                "gravel_gpu_sampled_timestamp_seconds",
                "When the values of this group were read, in seconds since 1970. It stands still if reading fails.",
            ),
            "gauge",
            &g.sampled,
            float,
        ));
        w.family((
            ("gravel_gpu_graphics_clock_mhz", "Graphics clock in MHz."),
            "gauge",
            &g.graphics_clock,
            float,
        ));
        w.family((
            ("gravel_gpu_memory_clock_mhz", "Memory clock in MHz."),
            "gauge",
            &g.memory_clock,
            float,
        ));
        w.family((
            (
                "gravel_gpu_temperature_celsius",
                "Temperature in degrees Celsius.",
            ),
            "gauge",
            &g.temperature,
            float,
        ));
        w.family((
            (
                "gravel_gpu_pcie_throughput_bytes_per_second",
                "PCIe throughput in bytes per second, by direction seen from the GPU.",
            ),
            "gauge",
            &g.pcie,
            float,
        ));
        w.family((
            (
                "gravel_gpu_memory_used_bytes",
                "Video memory in use in bytes.",
            ),
            "gauge",
            &g.memory_used,
            level,
        ));
        w.family((
            (
                "gravel_gpu_memory_total_bytes",
                "Video memory in total in bytes.",
            ),
            "gauge",
            &g.memory_total,
            level,
        ));
    }

    /// Row cache hits over all lookups since start, 0 before the first lookup.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        reason = "a ratio, for which rounding above 2^53 lookups does not matter"
    )]
    pub fn ngram_cache_hit_ratio(&self) -> f64 {
        let lookups = &self.ngram.cache_lookups;
        let hits = lookups.get(CacheResult::Hit).get();
        let total = hits + lookups.get(CacheResult::Miss).get();
        if total == 0 {
            return 0.0;
        }

        hits as f64 / total as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod scaled_decimal {
        use super::*;

        #[test]
        fn prints_exact_decimals_without_float_noise() {
            assert_eq!(scaled_decimal((1_000_000, 9)), "0.001");
            assert_eq!(scaled_decimal((2_500_000_000, 9)), "2.5");
            assert_eq!(scaled_decimal((600_000_000_000, 9)), "600");
            assert_eq!(scaled_decimal((7, 0)), "7");
        }
    }

    mod push_float {
        use super::*;

        #[test]
        fn uses_the_spellings_of_the_format() {
            let render = |value| {
                let mut out = String::new();
                push_float(&mut out, value);
                out
            };
            assert_eq!(render(f64::NAN), "NaN");
            assert_eq!(render(f64::INFINITY), "+Inf");
            assert_eq!(render(f64::NEG_INFINITY), "-Inf");
            assert_eq!(render(1.5), "1.5");
            assert_eq!(render(1e21), "1000000000000000000000");
        }
    }

    mod push_labels {
        use super::*;

        #[test]
        fn joins_labels_and_appends_le_last() {
            let mut out = String::new();
            push_labels(&mut out, (&[("a", "b"), ("c", "d")], Some("0.5")));
            assert_eq!(out, "{a=\"b\",c=\"d\",le=\"0.5\"}");
        }

        #[test]
        fn writes_nothing_for_no_labels() {
            let mut out = String::new();
            push_labels(&mut out, (&[], None));
            assert_eq!(out, "");
        }
    }

    mod ngram_cache_hit_ratio {
        use super::*;

        #[test]
        fn is_zero_before_the_first_lookup_and_a_ratio_after() {
            let registry = Registry::new();
            assert!(registry.ngram_cache_hit_ratio().abs() < f64::EPSILON);
            registry.ngram.cache_lookups.get(CacheResult::Hit).add(3);
            registry.ngram.cache_lookups.get(CacheResult::Miss).inc();
            assert!((registry.ngram_cache_hit_ratio() - 0.75).abs() < f64::EPSILON);
        }
    }
}
