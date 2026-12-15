//! Validates the output of `render_prometheus` against the 0.0.4 text format, strictly, and checks
//! that every metric of the plan's table is present.

#![allow(clippy::unwrap_used, reason = "tests may panic on unexpected values")]

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use gravel_metrics::{
    Api, Direction, DraftPosition, Drafter, GpuId, GpuSnapshot, NgramPlace, Outcome, Registry,
    Stage, Tier, TokenKind, VramPurpose, WindowSize,
};

/// One parsed sample line.
#[derive(Debug)]
struct Sample {
    /// The metric name with any suffix.
    name: String,
    /// The labels, in order.
    labels: Vec<(String, String)>,
    /// The value.
    value: f64,
}

/// Whether a name matches `[a-zA-Z_:][a-zA-Z0-9_:]*`.
fn valid_metric_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_' || c == ':')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
}

/// Whether a name matches `[a-zA-Z_][a-zA-Z0-9_]*`.
fn valid_label_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Parses a value with the spellings the format allows.
fn parse_value(text: &str) -> f64 {
    match text {
        "+Inf" => f64::INFINITY,
        "-Inf" => f64::NEG_INFINITY,
        "NaN" => f64::NAN,
        other => {
            assert!(
                other
                    .chars()
                    .all(|c| c.is_ascii_digit() || "+-.eE".contains(c)),
                "bad value {other:?}"
            );
            other.parse().unwrap()
        }
    }
}

/// Parses a sample line strictly, with no timestamp allowed, since this exporter emits none.
fn parse_sample(line: &str) -> Sample {
    assert!(!line.ends_with(' '), "trailing space: {line:?}");
    let (head, value) = line.rsplit_once(' ').unwrap();
    let value = parse_value(value);
    let Some((name, rest)) = head.split_once('{') else {
        assert!(valid_metric_name(head), "bad name in {line:?}");
        return Sample {
            name: head.to_owned(),
            labels: Vec::new(),
            value,
        };
    };
    assert!(valid_metric_name(name), "bad name in {line:?}");
    let body = rest.strip_suffix('}').unwrap();
    let labels = body
        .split(',')
        .map(|pair| {
            let (label, quoted) = pair.split_once('=').unwrap();
            assert!(valid_label_name(label), "bad label in {line:?}");
            assert!(!label.starts_with("__"), "reserved label in {line:?}");
            let inner = quoted
                .strip_prefix('"')
                .and_then(|q| q.strip_suffix('"'))
                .unwrap();
            assert!(!inner.contains(['"', '\\', '\n']), "bad value in {line:?}");
            (label.to_owned(), inner.to_owned())
        })
        .collect();
    Sample {
        name: name.to_owned(),
        labels,
        value,
    }
}

/// What the validator learned from a document.
#[derive(Debug, Default)]
struct Document {
    /// The type of each family.
    types: HashMap<String, String>,
    /// Every sample.
    samples: Vec<Sample>,
}

/// Maps a sample name to its family name given the declared histograms.
fn family_of<'a>(name: &'a str, types: &HashMap<String, String>) -> &'a str {
    ["_bucket", "_sum", "_count"]
        .iter()
        .find_map(|suffix| {
            let base = name.strip_suffix(suffix)?;
            (types.get(base).map(String::as_str) == Some("histogram")).then_some(base)
        })
        .unwrap_or(name)
}

/// Validates a whole document line by line: the order of HELP, TYPE and samples, the grouping of a
/// family, the uniqueness of series, the prefix and the counter naming.
fn validate(text: &str) -> Document {
    assert!(text.ends_with('\n'), "must end with a line feed");
    assert!(!text.contains('\r'), "must use line feeds only");
    let mut document = Document::default();
    let mut helped = HashSet::new();
    let mut finished = HashSet::new();
    let mut current: Option<String> = None;
    let mut seen_series = HashSet::new();
    text.lines().for_each(|line| {
        assert!(!line.is_empty(), "blank line");
        if let Some(rest) = line.strip_prefix("# HELP ") {
            let (name, help) = rest.split_once(' ').unwrap();
            assert!(valid_metric_name(name), "{line}");
            assert!(name.starts_with("gravel_"), "{line}");
            assert!(!help.is_empty(), "empty help: {line}");
            assert!(!help.contains('\\'), "{line}");
            assert!(helped.insert(name.to_owned()), "second HELP: {line}");
            assert!(!finished.contains(name), "family split: {line}");
            if let Some(previous) = current.replace(name.to_owned()) {
                finished.insert(previous);
            }
            return;
        }

        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let (name, kind) = rest.split_once(' ').unwrap();
            assert!(["counter", "gauge", "histogram"].contains(&kind), "{line}");
            assert_eq!(current.as_deref(), Some(name), "TYPE without HELP: {line}");
            assert!(helped.contains(name), "{line}");
            let previous = document.types.insert(name.to_owned(), kind.to_owned());
            assert!(previous.is_none(), "second TYPE: {line}");
            if kind == "counter" {
                assert!(name.ends_with("_total"), "counter name: {line}");
            }
            return;
        }

        assert!(!line.starts_with('#'), "unexpected comment: {line}");
        let sample = parse_sample(line);
        let family = family_of(&sample.name, &document.types);
        assert_eq!(
            current.as_deref(),
            Some(family),
            "sample outside family: {line}"
        );
        assert!(
            document.types.contains_key(family),
            "sample before TYPE: {line}"
        );
        let key = format!("{}{:?}", sample.name, sample.labels);
        assert!(seen_series.insert(key), "duplicate series: {line}");
        if document.types[family] == "counter" {
            assert!(sample.value >= 0.0, "negative counter: {line}");
        }
        document.samples.push(sample);
    });
    validate_histograms(&document);
    document
}

/// A family name and the labels other than `le`.
type SeriesKey = (String, Vec<(String, String)>);

/// Checks each histogram series: increasing `le`, non-decreasing counts, `+Inf` last and equal to
/// `_count`, and a `_sum`.
fn validate_histograms(document: &Document) {
    let mut series: HashMap<SeriesKey, Vec<(f64, f64)>> = HashMap::new();
    let mut counts = HashMap::new();
    let mut sums = HashSet::new();
    document.samples.iter().for_each(|sample| {
        let family = family_of(&sample.name, &document.types);
        if document.types[family] != "histogram" {
            return;
        }

        let others: Vec<_> = sample
            .labels
            .iter()
            .filter(|(name, _)| name != "le")
            .cloned()
            .collect();
        let key = (family.to_owned(), others);
        match sample.name.strip_prefix(family).unwrap() {
            "_bucket" => {
                let le = sample.labels.last().unwrap();
                assert_eq!(le.0, "le", "le must be present on {sample:?}");
                series
                    .entry(key)
                    .or_default()
                    .push((parse_value(&le.1), sample.value));
            }
            "_count" => {
                counts.insert(key, sample.value);
            }
            "_sum" => {
                sums.insert(key);
            }
            other => panic!("bad histogram suffix {other:?}"),
        }
    });
    assert!(!series.is_empty());
    for (key, buckets) in &series {
        assert!(buckets.len() >= 2, "{key:?}");
        assert!(
            buckets
                .windows(2)
                .all(|w| w[0].0 < w[1].0 && w[0].1 <= w[1].1),
            "not monotonic: {key:?} {buckets:?}"
        );
        let (le, last) = *buckets.last().unwrap();
        assert!(le.is_infinite(), "{key:?} lacks +Inf");
        assert!((counts[key] - last).abs() < f64::EPSILON, "{key:?}");
        assert!(sums.contains(key), "{key:?} lacks _sum");
    }
}

/// A registry with something in every group.
fn busy_registry() -> Registry {
    let registry = Registry::new();
    registry.count_request((Api::OpenAiChat, Outcome::Ok));
    registry
        .requests
        .tokens
        .get((Api::OpenAiChat, TokenKind::Prompt))
        .add(5);
    registry
        .requests
        .ttft
        .observe_duration(Duration::from_millis(30));
    registry
        .requests
        .ttft
        .observe_duration(Duration::from_secs(10_000));
    registry
        .pipeline
        .window_duration
        .get(WindowSize::new(4))
        .observe_duration(Duration::from_millis(7));
    registry
        .pipeline
        .stage_duration
        .get(Stage::Attention)
        .observe_duration(Duration::from_micros(70));
    registry
        .drafting
        .accepted
        .get((Drafter::Mtp, DraftPosition::new(3)))
        .add(2);
    registry.experts.hits.get(Tier::Peer).inc();
    registry.ngram.read_latency.observe(90_000);
    registry.record_vram(((GpuId::new(0), VramPurpose::Experts), 1 << 34));
    registry.count_predictions((GpuId::new(0), [11, 4]));
    registry.record_gpu(&GpuSnapshot {
        gpu: 1,
        power_watts: 180.5,
        ..GpuSnapshot::default()
    });
    registry.record_pcie((1, [1e9, 0.0]));
    registry
}

/// Every metric name of the plan's table, by group.
const REQUIRED: &[&str] = &[
    "gravel_requests_total",
    "gravel_tokens_total",
    "gravel_tool_call_aborts_total",
    "gravel_request_queue_seconds",
    "gravel_time_to_first_token_seconds",
    "gravel_inter_token_seconds",
    "gravel_prefill_tokens_total",
    "gravel_decode_tokens_total",
    "gravel_prefill_tokens_per_second",
    "gravel_decode_tokens_per_second",
    "gravel_window_duration_seconds",
    "gravel_stage_duration_seconds",
    "gravel_draft_proposed_tokens_total",
    "gravel_draft_accepted_tokens_total",
    "gravel_expert_hits_total",
    "gravel_expert_swaps_total",
    "gravel_expert_bytes_moved_total",
    "gravel_expert_deadline_misses_total",
    "gravel_peer_round_trip_seconds",
    "gravel_tier_allocation_percent",
    "gravel_tier_allocation_experts",
    "gravel_tier_allocation_bytes",
    "gravel_expert_predicted_copies_total",
    "gravel_expert_predicted_copies_used_total",
    "gravel_expert_ram_experts",
    "gravel_expert_ram_lookups_total",
    "gravel_expert_ssd_reads_total",
    "gravel_expert_ssd_read_bytes_total",
    "gravel_expert_prefetches_total",
    "gravel_expert_prefetch_hits_total",
    "gravel_ngram_read_seconds",
    "gravel_ngram_iops",
    "gravel_ngram_queue_depth",
    "gravel_ngram_cache_hit_ratio",
    "gravel_vram_bytes",
    "gravel_pinned_ram_bytes",
    "gravel_kv_cells_used",
    "gravel_kv_cells_total",
    "gravel_prefix_cache_lookups_total",
    "gravel_gpu_utilization_percent",
    "gravel_gpu_power_watts",
    "gravel_gpu_power_limit_watts",
    "gravel_gpu_sampled_timestamp_seconds",
    "gravel_gpu_graphics_clock_mhz",
    "gravel_gpu_memory_clock_mhz",
    "gravel_gpu_temperature_celsius",
    "gravel_gpu_pcie_throughput_bytes_per_second",
];

#[test]
fn an_empty_registry_is_valid() {
    validate(&Registry::new().render_prometheus());
}

#[test]
fn a_busy_registry_is_valid_and_covers_the_plan() {
    let document = validate(&busy_registry().render_prometheus());
    for name in REQUIRED {
        assert!(document.types.contains_key(*name), "{name} is missing");
    }
}

#[test]
fn a_table_in_ram_has_no_series_of_reads_or_of_a_cache() {
    let registry = busy_registry();
    let series = |registry: &Registry| {
        let document = validate(&registry.render_prometheus());
        let names = document.types.keys();
        names
            .filter(|name| name.starts_with("gravel_ngram"))
            .count()
    };
    registry.record_ngram_place(NgramPlace::Ssd);
    let text = registry.render_prometheus();
    assert!(text.contains("gravel_ngram_table_location{location=\"ssd\"} 1\n"));
    assert!(text.contains("gravel_ngram_table_location{location=\"ram\"} 0\n"));
    assert_eq!(series(&registry), 7);
    registry.record_ngram_place(NgramPlace::Ram);
    let text = registry.render_prometheus();
    assert!(text.contains("gravel_ngram_table_location{location=\"ssd\"} 0\n"));
    assert!(text.contains("gravel_ngram_table_location{location=\"ram\"} 1\n"));
    assert_eq!(series(&registry), 1);
}

#[test]
fn values_reach_the_text() {
    let text = busy_registry().render_prometheus();
    for line in [
        "gravel_requests_total{api=\"openai_chat\",outcome=\"ok\"} 1\n",
        "gravel_tokens_total{api=\"openai_chat\",kind=\"prompt\"} 5\n",
        "gravel_expert_hits_total{tier=\"peer\"} 1\n",
        "gravel_draft_accepted_tokens_total{drafter=\"mtp\",position=\"3\"} 2\n",
        "gravel_gpu_power_watts{gpu=\"1\"} 180.5\n",
        "gravel_gpu_pcie_throughput_bytes_per_second{gpu=\"1\",direction=\"rx\"} 1000000000\n",
        "gravel_vram_bytes{gpu=\"0\",purpose=\"experts\"} 17179869184\n",
        "gravel_expert_predicted_copies_total{gpu=\"0\"} 11\n",
        "gravel_expert_predicted_copies_used_total{gpu=\"0\"} 4\n",
        "gravel_window_duration_seconds_bucket{size=\"4\",le=\"0.008\"} 1\n",
        "gravel_time_to_first_token_seconds_bucket{le=\"+Inf\"} 2\n",
        "gravel_time_to_first_token_seconds_count 2\n",
    ] {
        assert!(text.contains(line), "{line} missing");
    }
}

#[test]
fn a_gpu_that_never_reported_has_no_series() {
    let text = busy_registry().render_prometheus();
    assert!(!text.contains("gpu=\"2\""));
    assert!(text.contains("gravel_vram_bytes{gpu=\"0\",purpose=\"experts\"}"));
    assert!(!text.contains("gravel_vram_bytes{gpu=\"1\""));
    assert!(text.contains("gravel_gpu_power_watts{gpu=\"1\"}"));
    assert!(!text.contains("gravel_gpu_power_watts{gpu=\"0\"}"));
    assert!(
        text.contains("gravel_gpu_pcie_throughput_bytes_per_second{gpu=\"1\",direction=\"tx\"}")
    );
    let direction = Direction::Tx;
    assert_eq!(direction.as_str(), "tx");
}

#[test]
fn only_a_card_that_counts_predicted_copies_has_their_series() {
    let registry = Registry::new();
    let text = registry.render_prometheus();
    assert!(text.contains("# TYPE gravel_expert_predicted_copies_total counter\n"));
    assert!(!text.contains("gravel_expert_predicted_copies_total{"));
    registry.count_predictions((GpuId::new(1), [0, 0]));
    let text = registry.render_prometheus();
    validate(&text);
    assert!(text.contains("gravel_expert_predicted_copies_total{gpu=\"1\"} 0\n"));
    assert!(text.contains("gravel_expert_predicted_copies_used_total{gpu=\"1\"} 0\n"));
    assert!(!text.contains("gravel_expert_predicted_copies_total{gpu=\"0\"}"));
    assert!(!text.contains("gravel_gpu_power_watts{gpu=\"1\"}"));
}

#[test]
fn a_scrape_racing_with_observers_stays_valid() {
    let registry = busy_registry();
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        let stop = &stop;
        let registry = &registry;
        let observers: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(move || {
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        registry.requests.ttft.observe(1_000_000);
                        registry.pipeline.decode_tokens.inc();
                    }
                })
            })
            .collect();
        for _ in 0..50 {
            validate(&registry.render_prometheus());
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        for observer in observers {
            observer.join().unwrap();
        }
    });
}

#[test]
fn the_series_count_is_bounded() {
    let text = busy_registry().render_prometheus();
    let lines = text.lines().filter(|line| !line.starts_with('#')).count();
    assert!(lines < 2_000, "{lines} samples");
}

/// One small valid histogram, for the tests below to break.
const VALID_HISTOGRAM: &str = "# HELP gravel_h h.\n# TYPE gravel_h histogram\n\
    gravel_h_bucket{le=\"1\"} 1\ngravel_h_bucket{le=\"+Inf\"} 2\ngravel_h_sum 3\ngravel_h_count 2\n";

#[test]
fn the_validator_accepts_a_correct_document() {
    validate(VALID_HISTOGRAM);
}

/// Each case breaks one rule, and the validator must notice.
mod the_validator_rejects {
    use super::{VALID_HISTOGRAM, validate};

    /// Validates the valid document after a replacement that must apply.
    fn broken((from, to): (&str, &str)) {
        assert!(VALID_HISTOGRAM.contains(from), "{from}");
        validate(&VALID_HISTOGRAM.replace(from, to));
    }

    #[test]
    #[should_panic(expected = "not monotonic")]
    fn decreasing_buckets() {
        broken(("{le=\"1\"} 1", "{le=\"1\"} 3"));
    }

    #[test]
    #[should_panic(expected = "gravel_h")]
    fn a_count_that_differs_from_inf() {
        broken(("gravel_h_count 2", "gravel_h_count 5"));
    }

    #[test]
    #[should_panic(expected = "lacks _sum")]
    fn a_missing_sum() {
        broken(("gravel_h_sum 3\n", ""));
    }

    #[test]
    #[should_panic(expected = "lacks +Inf")]
    fn a_missing_inf_bucket() {
        broken(("{le=\"+Inf\"}", "{le=\"2\"}"));
    }

    #[test]
    #[should_panic(expected = "TYPE without HELP")]
    fn a_type_before_its_help() {
        broken(("# HELP gravel_h h.\n", ""));
    }

    #[test]
    #[should_panic(expected = "sample outside family")]
    fn a_sample_before_its_type() {
        broken(("# TYPE gravel_h histogram\n", ""));
    }

    #[test]
    #[should_panic(expected = "duplicate series")]
    fn a_duplicate_series() {
        broken(("gravel_h_sum 3\n", "gravel_h_sum 3\ngravel_h_sum 3\n"));
    }

    #[test]
    #[should_panic(expected = "must end with a line feed")]
    fn a_missing_last_line_feed() {
        validate(VALID_HISTOGRAM.trim_end());
    }

    #[test]
    #[should_panic(expected = "bad value")]
    fn a_bad_value_spelling() {
        broken(("gravel_h_sum 3", "gravel_h_sum inf"));
    }

    #[test]
    #[should_panic(expected = "bad label")]
    fn a_bad_label_name() {
        broken(("{le=\"1\"}", "{1le=\"1\"}"));
    }

    #[test]
    #[should_panic(expected = "counter name")]
    fn a_counter_without_the_total_suffix() {
        validate("# HELP gravel_c c.\n# TYPE gravel_c counter\ngravel_c 1\n");
    }

    #[test]
    #[should_panic(expected = "other_c")]
    fn a_foreign_prefix() {
        validate("# HELP other_c c.\n# TYPE other_c gauge\nother_c 1\n");
    }
}
