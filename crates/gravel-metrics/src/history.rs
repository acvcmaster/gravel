//! A bounded history of the series that the web page's metrics view draws, which the server keeps for the life of its
//! process, so that a page that opens late or again still has the time before it.
//!
//! A sample is taken from the Prometheus text itself, so its series have exactly the names and labels of `/metrics`,
//! and a page can read a sample of the history as if it had asked for `/metrics` then. Counters stay counters: thinning
//! keeps whole samples and never averages them, so that the growth between any two kept samples is the true one.
//!
//! Every sample of the last [`FINE_SECONDS`] is kept, and before them the last sample of each [`COARSE_SECONDS`], for
//! [`KEPT_SECONDS`] in all. That is the thinning of the page (`web/src/metrics.ts`), with the last sample of a slot in
//! place of the average of its points.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use crate::registry::Registry;

/// How often the server takes a sample: the default interval of the page, and the most often that the engine publishes
/// the counters of experts, n-grams and drafts.
pub const HISTORY_STEP: Duration = Duration::from_secs(1);

/// Every sample of so many last seconds is kept.
pub const FINE_SECONDS: f64 = 300.0;

/// Before them, one sample for every so many seconds.
pub const COARSE_SECONDS: f64 = 2.0;

/// The longest time that the page shows, and the oldest sample that is kept, in seconds.
pub const KEPT_SECONDS: f64 = 3600.0;

/// The most recent samples kept, whatever the step: twice those of [`FINE_SECONDS`] at [`HISTORY_STEP`].
const MOST_FINE: usize = 600;

/// The most older samples kept: one for each slot of [`COARSE_SECONDS`] in [`KEPT_SECONDS`], and one for a slot that
/// has just begun.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a small positive constant"
)]
const MOST_COARSE: usize = (KEPT_SECONDS / COARSE_SECONDS) as usize + 1;

/// The most series kept. A server with more keeps the first of them, which no server of this kind does.
pub const MOST_SERIES: usize = 128;

/// The names of the sample lines that the page needs to draw its charts and tiles over time. The page reads the
/// other values only from the latest `/metrics`.
const KEPT_LINES: &[&str] = &[
    "gravel_decode_tokens_total",
    "gravel_prefill_tokens_total",
    "gravel_time_to_first_token_seconds_sum",
    "gravel_time_to_first_token_seconds_count",
    "gravel_inter_token_seconds_sum",
    "gravel_inter_token_seconds_count",
    "gravel_requests_in_flight",
    "gravel_slots_active",
    "gravel_slots_total",
    "gravel_ngram_cache_lookups_total",
    "gravel_ngram_read_seconds_bucket",
    "gravel_ngram_read_seconds_sum",
    "gravel_ngram_read_seconds_count",
    "gravel_expert_predicted_copies_total",
    "gravel_expert_predicted_copies_used_total",
    "gravel_expert_hits_total",
    "gravel_expert_bytes_moved_total",
    "gravel_tier_allocation_experts",
    "gravel_expert_ram_experts",
    "gravel_expert_ram_lookups_total",
    "gravel_expert_ssd_reads_total",
    "gravel_expert_ssd_read_bytes_total",
    "gravel_expert_prefetches_total",
    "gravel_expert_prefetch_hits_total",
    "gravel_draft_proposed_tokens_total",
    "gravel_draft_accepted_tokens_total",
    "gravel_gpu_power_watts",
    "gravel_gpu_power_limit_watts",
    "gravel_gpu_sampled_timestamp_seconds",
    "gravel_gpu_utilization_percent",
    "gravel_gpu_graphics_clock_mhz",
    "gravel_gpu_temperature_celsius",
    "gravel_gpu_pcie_throughput_bytes_per_second",
    "gravel_vram_bytes",
];

/// Lines kept only with this label: the page tells the main card by its dense weights, and needs no other memory over
/// time.
const ONLY_WITH: &[(&str, &str)] = &[("gravel_vram_bytes", "purpose=\"dense\"")];

/// Lines kept as their sum over this label, which the page adds up anyway. It sums a series by some of its labels, so a
/// sum over the others reads the same as the series that made it.
const SUMMED_OVER: &[(&str, &str)] = &[
    ("gravel_draft_proposed_tokens_total", "position"),
    ("gravel_draft_accepted_tokens_total", "position"),
];

/// One sample.
#[derive(Clone, Debug)]
struct Sample {
    /// When it was taken, in seconds since the start of the server.
    at: f64,
    /// The value of each series, in the order of [`Kept::series`]. Series that came later are missing at the end, and a
    /// value that is not a number is NaN.
    values: Box<[f64]>,
}

/// What the history holds.
#[derive(Debug, Default)]
struct Kept {
    /// The series, each as the part of its line before the value: its name and its labels.
    series: Vec<String>,
    /// The names of the lines that count, as the page reads them from the `# TYPE` lines.
    counters: Vec<String>,
    /// The samples of the last [`FINE_SECONDS`], oldest first.
    fine: VecDeque<Sample>,
    /// One sample for each [`COARSE_SECONDS`] before them, oldest first.
    coarse: VecDeque<Sample>,
}

/// The slot of [`COARSE_SECONDS`] that a time is in.
#[allow(
    clippy::cast_possible_truncation,
    reason = "times are seconds of one process, far below 2^63 slots"
)]
fn slot(at: f64) -> i64 {
    (at / COARSE_SECONDS).floor() as i64
}

/// The key under which a line is kept, or `None` if it is not kept.
fn kept_key(key: &str) -> Option<String> {
    let name = key.split('{').next().unwrap_or(key);
    if !KEPT_LINES.contains(&name) {
        return None;
    }

    if ONLY_WITH
        .iter()
        .any(|(line, label)| *line == name && !key.contains(label))
    {
        return None;
    }

    let summed = SUMMED_OVER.iter().find(|(line, _)| *line == name);
    Some(summed.map_or_else(|| key.to_owned(), |(_, label)| without_label((key, label))))
}

/// A key without one of its labels, and without braces if none is left.
fn without_label((key, label): (&str, &str)) -> String {
    let Some((name, labels)) = key.split_once('{') else {
        return key.to_owned();
    };
    let labels = labels.strip_suffix('}').unwrap_or(labels);
    let prefix = format!("{label}=\"");
    let left: Vec<&str> = labels
        .split(',')
        .filter(|pair| !pair.is_empty() && !pair.starts_with(&prefix))
        .collect();
    if left.is_empty() {
        return name.to_owned();
    }

    format!("{name}{{{}}}", left.join(","))
}

/// The names that a `# TYPE` line makes counters of, as the page reads them: a counter itself, and the count and the
/// buckets of a histogram.
fn counters_of(rest: &str) -> Vec<String> {
    let mut parts = rest.split(' ');
    let (Some(name), Some(kind)) = (parts.next(), parts.next()) else {
        return Vec::new();
    };
    match kind {
        "counter" => vec![name.to_owned()],
        "histogram" => vec![format!("{name}_count"), format!("{name}_bucket")],
        _ => Vec::new(),
    }
}

/// Appends a JSON string. Names and label values of the registry are fixed, but quotes are escaped all the same.
fn push_string(out: &mut String, text: &str) {
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }

    out.push('"');
}

/// Appends a JSON number, or `null` for a value that is not one.
fn push_number(out: &mut String, value: f64) {
    if value.is_finite() {
        let _ = write!(out, "{value}");
        return;
    }

    out.push_str("null");
}

impl Kept {
    /// Reads one sample from the text of `/metrics`.
    fn read(&mut self, text: &str) -> Box<[f64]> {
        let mut values: Vec<Option<f64>> = vec![None; self.series.len()];
        text.lines()
            .for_each(|line| self.read_line((line, &mut values)));
        values
            .into_iter()
            .map(|value| value.unwrap_or(f64::NAN))
            .collect()
    }

    /// Reads one line of `/metrics` into the values of a sample, and notes the counters of a `# TYPE` line.
    fn read_line(&mut self, (line, values): (&str, &mut Vec<Option<f64>>)) {
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let new: Vec<String> = counters_of(rest)
                .into_iter()
                .filter(|name| KEPT_LINES.contains(&name.as_str()) && !self.counters.contains(name))
                .collect();
            self.counters.extend(new);
            return;
        }

        let Some((key, value)) = line.rsplit_once(' ').filter(|_| !line.starts_with('#')) else {
            return;
        };
        let Some(key) = kept_key(key) else {
            return;
        };
        let value = value.parse::<f64>().unwrap_or(f64::NAN);
        let index = match self.series.iter().position(|known| *known == key) {
            Some(index) => index,
            None if self.series.len() < MOST_SERIES => {
                self.series.push(key);
                values.push(None);
                self.series.len() - 1
            }
            None => return,
        };
        values[index] = Some(values[index].map_or(value, |sum| sum + value));
    }

    /// Adds a sample, and thins and drops what is older.
    fn push(&mut self, sample: Sample) {
        let at = sample.at;
        if self
            .fine
            .back()
            .or(self.coarse.back())
            .is_some_and(|last| last.at >= at)
        {
            return;
        }

        self.fine.push_back(sample);
        while self
            .fine
            .front()
            .is_some_and(|first| first.at <= at - FINE_SECONDS || self.fine.len() > MOST_FINE)
        {
            let Some(old) = self.fine.pop_front() else {
                break;
            };
            // The last sample of each slot stays.
            if self
                .coarse
                .back()
                .is_some_and(|last| slot(last.at) == slot(old.at))
            {
                self.coarse.pop_back();
            }

            self.coarse.push_back(old);
        }

        while self
            .coarse
            .front()
            .is_some_and(|first| first.at < at - KEPT_SECONDS || self.coarse.len() > MOST_COARSE)
        {
            self.coarse.pop_front();
        }
    }

    /// The samples, oldest first.
    fn samples(&self) -> impl Iterator<Item = &Sample> {
        self.coarse.iter().chain(&self.fine)
    }
}

/// The history. Share it; taking a sample and reading it take `&self`.
#[derive(Debug, Default)]
pub struct History {
    /// What it holds, behind a lock that only the sampler and a reader of the history take.
    kept: Mutex<Kept>,
}

/// What [`History::to_json`] writes besides the samples.
#[derive(Clone, Copy, Debug)]
pub struct HistoryView {
    /// Only samples taken after this, in seconds since the start of the server. At 0, all of them, also the one taken at
    /// the start.
    pub since: f64,
    /// Now, in seconds since the start of the server.
    pub now: f64,
    /// When the server started, in seconds since 1970. It tells one process of the server from the next.
    pub start: f64,
}

impl History {
    /// An empty history.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes a sample of the registry at `at` seconds since the start of the server, to the millisecond that the JSON
    /// tells, so that a time read from it asks for exactly what came after. A time that is not later than the last
    /// sample's is ignored.
    pub fn record(&self, (registry, at): (&Registry, f64)) {
        self.record_text((&registry.render_prometheus(), at));
    }

    /// Takes a sample from the text of `/metrics`.
    fn record_text(&self, (text, at): (&str, f64)) {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        let values = kept.read(text);
        kept.push(Sample {
            at: (at * 1000.0).round() / 1000.0,
            values,
        });
    }

    /// How many samples it holds.
    #[must_use]
    pub fn len(&self) -> usize {
        let kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        kept.fine.len() + kept.coarse.len()
    }

    /// Whether it holds no sample.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bytes that its samples and names take on the heap, without what the allocator adds.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        let kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        let names = |names: &[String]| -> usize {
            names
                .iter()
                .map(|name| name.capacity() + size_of::<String>())
                .sum()
        };
        let samples = (kept.fine.capacity() + kept.coarse.capacity()) * size_of::<Sample>()
            + kept
                .samples()
                .map(|sample| sample.values.len() * size_of::<f64>())
                .sum::<usize>();
        names(&kept.series) + names(&kept.counters) + samples
    }

    /// The samples taken after `view.since`, or all of them for 0, as JSON:
    ///
    /// `{"start": S, "now": N, "step": 1, "series": [KEY, ...], "counters": [NAME, ...], "samples": [[AT, V, ...], ...]}`.
    ///
    /// A key is the part of a line of `/metrics` before its value. Each sample holds its time in seconds since the
    /// start, then the value of each series in their order. A sample ends early if later series did not exist yet,
    /// and a value that is not a number is `null`.
    #[must_use]
    pub fn to_json(&self, view: HistoryView) -> String {
        // The rows are copied under the lock and written after it, so that the sampler never waits for a reader.
        let (series, counters, samples) = {
            let kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
            let samples: Vec<Sample> = kept
                .samples()
                .filter(|sample| sample.at > view.since || view.since <= 0.0)
                .cloned()
                .collect();
            (kept.series.clone(), kept.counters.clone(), samples)
        };
        let mut out = String::with_capacity(64 * 1024);
        let _ = write!(
            out,
            "{{\"start\":{:.3},\"now\":{:.3},\"step\":{},\"series\":[",
            view.start,
            view.now,
            HISTORY_STEP.as_secs_f64()
        );
        let list = |out: &mut String, names: &[String]| {
            names.iter().enumerate().for_each(|(index, name)| {
                if index > 0 {
                    out.push(',');
                }

                push_string(out, name);
            });
        };
        list(&mut out, &series);
        out.push_str("],\"counters\":[");
        list(&mut out, &counters);
        out.push_str("],\"samples\":[");
        samples.iter().enumerate().for_each(|(index, sample)| {
            if index > 0 {
                out.push(',');
            }

            let _ = write!(out, "[{:.3}", sample.at);
            sample.values.iter().for_each(|value| {
                out.push(',');
                push_number(&mut out, *value);
            });
            out.push(']');
        });
        out.push_str("]}");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A text of `/metrics` with a counter, a gauge of one card, and lines that are not kept.
    fn text((tokens, power): (u64, f64)) -> String {
        format!(
            "# HELP gravel_decode_tokens_total Tokens generated.\n# TYPE gravel_decode_tokens_total counter\n\
             gravel_decode_tokens_total {tokens}\n# TYPE gravel_gpu_power_watts gauge\n\
             gravel_gpu_power_watts{{gpu=\"0\"}} {power}\ngravel_pinned_ram_bytes 7\n"
        )
    }

    /// The samples of a history as JSON values, after `since`.
    fn samples((history, since): (&History, f64)) -> Vec<serde_like::Row> {
        serde_like::rows(&history.to_json(HistoryView {
            since,
            now: 0.0,
            start: 0.0,
        }))
    }

    /// Just enough reading of the JSON for the tests, without a dependency.
    mod serde_like {
        /// One sample: its time and its values, `None` for `null`.
        pub type Row = (f64, Vec<Option<f64>>);

        /// The rows of `"samples"`.
        pub fn rows(json: &str) -> Vec<Row> {
            let start = json.find("\"samples\":[").unwrap() + "\"samples\":[".len();
            let body = &json[start..json.len() - 2];
            body.split("],")
                .filter(|row| !row.is_empty())
                .map(|row| {
                    let row = row.trim_start_matches('[').trim_end_matches(']');
                    let mut cells = row.split(',');
                    let at = cells.next().unwrap().parse().unwrap();
                    (at, cells.map(|cell| cell.parse().ok()).collect())
                })
                .collect()
        }
    }

    mod record {
        use super::*;

        #[test]
        fn keeps_only_the_lines_that_the_page_draws_and_knows_the_counters() {
            let history = History::new();
            history.record_text((&text((5, 120.5)), 1.0));
            let json = history.to_json(HistoryView {
                since: 0.0,
                now: 1.5,
                start: 1_797_000_000.25,
            });
            assert_eq!(
                json,
                "{\"start\":1797000000.250,\"now\":1.500,\"step\":1,\
                 \"series\":[\"gravel_decode_tokens_total\",\"gravel_gpu_power_watts{gpu=\\\"0\\\"}\"],\
                 \"counters\":[\"gravel_decode_tokens_total\"],\"samples\":[[1.000,5,120.5]]}"
            );
        }

        #[test]
        fn takes_the_lines_of_a_real_registry() {
            let registry = Registry::new();
            registry.pipeline.decode_tokens.add(42);
            registry.record_gpu(&crate::GpuSnapshot {
                gpu: 0,
                power_watts: 99.0,
                ..crate::GpuSnapshot::default()
            });
            registry.record_vram(((crate::GpuId::new(0), crate::VramPurpose::Dense), 8));
            registry.record_vram(((crate::GpuId::new(0), crate::VramPurpose::Kv), 9));
            let history = History::new();
            history.record((&registry, 1.0));
            let json = history.to_json(HistoryView {
                since: 0.0,
                now: 1.0,
                start: 0.0,
            });
            for kept in [
                "\"gravel_decode_tokens_total\"",
                "\"gravel_gpu_power_watts{gpu=\\\"0\\\"}\"",
                "\"gravel_vram_bytes{gpu=\\\"0\\\",purpose=\\\"dense\\\"}\"",
                "\"gravel_draft_proposed_tokens_total{drafter=\\\"mtp\\\"}\"",
                "\"gravel_time_to_first_token_seconds_count\"",
                "\"gravel_ngram_read_seconds_bucket{le=\\\"+Inf\\\"}\"",
            ] {
                assert!(json.contains(kept), "{kept} in {json}");
            }

            for left_out in [
                "purpose=\\\"kv\\\"",
                "position",
                "gravel_time_to_first_token_seconds_bucket",
                "gravel_requests_total",
                "gravel_stage_duration",
            ] {
                assert!(!json.contains(left_out), "{left_out} in {json}");
            }

            for counter in [
                "\"gravel_decode_tokens_total\"",
                "\"gravel_ngram_read_seconds_count\"",
                "\"gravel_ngram_read_seconds_bucket\"",
            ] {
                let counters = &json[json.find("\"counters\"").unwrap()..];
                assert!(counters.contains(counter), "{counter}");
            }

            let [(_, values)] = &samples((&history, 0.0))[..] else {
                panic!("not one sample");
            };
            assert!(values.contains(&Some(42.0)));
            assert!(values.contains(&Some(99.0)));
        }

        #[test]
        fn takes_the_series_of_the_experts_on_the_ssd() {
            let registry = Registry::new();
            let experts = &registry.experts;
            experts.ram_experts.set(2421);
            experts.ram_lookups.get(crate::CacheResult::Hit).add(30);
            experts.ram_lookups.get(crate::CacheResult::Miss).add(10);
            experts.ssd_reads.add(10);
            experts.ssd_read_bytes.add(17_721_344);
            experts.prefetches.add(4);
            experts.prefetch_hits.add(3);
            let history = History::new();
            history.record((&registry, 1.0));
            let json = history.to_json(HistoryView {
                since: 0.0,
                now: 1.0,
                start: 0.0,
            });
            let (series, counters) = json.split_at(json.find("\"counters\"").unwrap());
            for (key, value) in [
                ("gravel_expert_ram_experts", 2421.0),
                ("gravel_expert_ram_lookups_total{result=\\\"hit\\\"}", 30.0),
                ("gravel_expert_ram_lookups_total{result=\\\"miss\\\"}", 10.0),
                ("gravel_expert_ssd_reads_total", 10.0),
                ("gravel_expert_ssd_read_bytes_total", 17_721_344.0),
                ("gravel_expert_prefetches_total", 4.0),
                ("gravel_expert_prefetch_hits_total", 3.0),
            ] {
                let first = format!("[\"{key}");
                let index = series
                    .trim_end_matches("\"],")
                    .split("\",\"")
                    .position(|part| part == key || part.ends_with(&first))
                    .unwrap_or_else(|| panic!("{key} in {series}"));
                assert_eq!(samples((&history, 0.0))[0].1[index], Some(value), "{key}");
            }
            for counter in [
                "gravel_expert_ram_lookups_total",
                "gravel_expert_ssd_reads_total",
                "gravel_expert_ssd_read_bytes_total",
                "gravel_expert_prefetches_total",
                "gravel_expert_prefetch_hits_total",
            ] {
                assert!(counters.contains(&format!("\"{counter}\"")), "{counter}");
            }
            assert!(!counters.contains("\"gravel_expert_ram_experts\""));
        }

        #[test]
        fn sums_the_drafts_over_their_positions() {
            let registry = Registry::new();
            let proposed = &registry.drafting.proposed;
            proposed
                .get((crate::Drafter::Mtp, crate::DraftPosition::new(0)))
                .add(3);
            proposed
                .get((crate::Drafter::Mtp, crate::DraftPosition::new(2)))
                .add(4);
            let history = History::new();
            history.record((&registry, 1.0));
            let json = history.to_json(HistoryView {
                since: 0.0,
                now: 1.0,
                start: 0.0,
            });
            let series = json[..json.find("\"counters\"").unwrap()].to_owned();
            let index = series
                .split("\",\"")
                .position(|key| {
                    key.ends_with("gravel_draft_proposed_tokens_total{drafter=\\\"mtp\\\"}")
                })
                .unwrap();
            assert_eq!(samples((&history, 0.0))[0].1[index], Some(7.0));
        }

        #[test]
        fn adds_series_that_appear_later_at_the_end() {
            let history = History::new();
            history.record_text((
                "# TYPE gravel_decode_tokens_total counter\ngravel_decode_tokens_total 1\n",
                1.0,
            ));
            history.record_text((&text((2, 50.0)), 2.0));
            assert_eq!(
                samples((&history, 0.0)),
                [(1.0, vec![Some(1.0)]), (2.0, vec![Some(2.0), Some(50.0)])]
            );
        }

        #[test]
        fn writes_null_for_what_is_not_a_number() {
            let history = History::new();
            history.record_text(("gravel_gpu_power_watts{gpu=\"0\"} NaN\n", 1.0));
            history.record_text(("gravel_gpu_power_watts{gpu=\"0\"} +Inf\n", 2.0));
            assert_eq!(
                samples((&history, 0.0)),
                [(1.0, vec![None]), (2.0, vec![None])]
            );
        }

        #[test]
        fn ignores_a_time_that_does_not_go_forward() {
            let history = History::new();
            history.record_text((&text((1, 1.0)), 5.0));
            history.record_text((&text((2, 1.0)), 5.0));
            history.record_text((&text((3, 1.0)), 4.0));
            assert_eq!(history.len(), 1);
        }

        #[test]
        fn keeps_at_most_its_number_of_series() {
            let lines = (0..MOST_SERIES + 20).fold(String::new(), |mut lines, gpu| {
                let _ = writeln!(lines, "gravel_gpu_power_watts{{gpu=\"{gpu}\"}} 1");
                lines
            });
            let history = History::new();
            history.record_text((&lines, 1.0));
            assert_eq!(samples((&history, 0.0))[0].1.len(), MOST_SERIES);
        }
    }

    mod thinning {
        use super::*;

        /// A history with a sample every `step` seconds up to `end`, whose counter is the time in tenths.
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "small test values"
        )]
        fn filled((step, end): (f64, f64)) -> History {
            let history = History::new();
            let steps = (end / step).round() as u64;
            for index in 0..=steps {
                let at = index as f64 * step;
                history.record_text((&text(((at * 10.0).round() as u64, 100.0)), at));
            }

            history
        }

        #[test]
        fn keeps_every_sample_of_the_last_minutes_and_one_for_every_two_seconds_before() {
            let end = 2.0 * KEPT_SECONDS;
            let history = filled((1.0, end));
            let rows = samples((&history, 0.0));
            let (old, recent): (Vec<_>, Vec<_>) =
                rows.iter().partition(|(at, _)| *at <= end - FINE_SECONDS);
            assert_eq!(recent.len(), 300);
            assert!(
                recent
                    .windows(2)
                    .all(|pair| (pair[1].0 - pair[0].0 - 1.0).abs() < 1e-9)
            );
            // The last old sample begins a slot that the next one ends.
            assert!(
                old[..old.len() - 1].windows(2).all(|pair| (pair[1].0
                    - pair[0].0
                    - COARSE_SECONDS)
                    .abs()
                    < 1e-9)
            );
            assert!(old[0].0 >= end - KEPT_SECONDS, "{}", old[0].0);
            assert!(old[0].0 <= end - KEPT_SECONDS + COARSE_SECONDS);
            assert_eq!(rows.len(), 300 + 1650 + 1);
        }

        #[test]
        fn keeps_counters_as_counters() {
            let history = filled((1.0, KEPT_SECONDS));
            let rows = samples((&history, 0.0));
            // The counter is the time in tenths in every kept sample, so the growth between any two is the true one.
            assert!(rows.len() > 1000);
            assert!(
                rows.iter()
                    .all(|(at, values)| values[0] == Some((at * 10.0).round()))
            );
        }

        #[test]
        fn stays_bounded_however_often_it_is_fed() {
            let history = filled((0.05, 2.0 * KEPT_SECONDS));
            assert!(
                history.len() <= MOST_FINE + MOST_COARSE,
                "{}",
                history.len()
            );
            let rows = samples((&history, 0.0));
            assert!(rows[0].0 >= KEPT_SECONDS - 0.001, "{}", rows[0].0);
            // Two cards and every other kept series: well below a megabyte for the time and the bounds above.
            assert!(
                history.heap_bytes() < 300 * 1024,
                "{}",
                history.heap_bytes()
            );
        }

        #[test]
        fn holds_an_hour_of_two_cards_in_about_a_megabyte() {
            let registry = Registry::new();
            for gpu in 0..2 {
                registry.record_gpu(&crate::GpuSnapshot {
                    gpu,
                    ..crate::GpuSnapshot::default()
                });
                registry.record_pcie((gpu, [1.0, 2.0]));
            }

            registry.record_vram(((crate::GpuId::new(0), crate::VramPurpose::Dense), 8));
            registry.count_predictions((crate::GpuId::new(0), [0, 0]));
            let history = History::new();
            for second in 0..4000u32 {
                history.record((&registry, f64::from(second)));
            }

            let bytes = history.heap_bytes();
            assert_eq!(history.len(), 300 + 1650 + 1);
            assert!(bytes < 1200 * 1024, "{bytes}");
        }

        #[test]
        fn gives_only_what_came_after_a_time() {
            let history = filled((1.0, 20.0));
            let rows = samples((&history, 17.0));
            assert_eq!(
                rows.iter().map(|(at, _)| *at).collect::<Vec<_>>(),
                [18.0, 19.0, 20.0]
            );
            assert_eq!(samples((&history, 20.0)).len(), 0);
            // From the start, also the sample taken then.
            assert_eq!(samples((&history, 0.0)).len(), 21);
        }
    }

    mod without_label {
        use super::*;

        #[test]
        fn drops_one_label_wherever_it_is() {
            assert_eq!(
                without_label(("a{drafter=\"mtp\",position=\"1\"}", "position")),
                "a{drafter=\"mtp\"}"
            );
            assert_eq!(
                without_label(("a{position=\"1\",drafter=\"mtp\"}", "position")),
                "a{drafter=\"mtp\"}"
            );
            assert_eq!(without_label(("a{position=\"1\"}", "position")), "a");
            assert_eq!(without_label(("a", "position")), "a");
        }
    }
}
