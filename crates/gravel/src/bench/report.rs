//! Turns the samples into a report with every condition they were taken under.

use std::fmt::Write as _;

use gravel_core::backend::Telemetry;

use super::{Leg, Results};
use crate::cli::Workload;

/// The middle of some values and their range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary {
    /// The median, which is the mean of the two in the middle for an even count.
    pub median: f64,
    /// The smallest.
    pub min: f64,
    /// The largest.
    pub max: f64,
}

impl Summary {
    /// Summarizes values. `None` if there are none.
    pub fn of(mut values: Vec<f64>) -> Option<Self> {
        values.sort_by(f64::total_cmp);
        let middle = values.len() / 2;
        let (min, max) = (*values.first()?, *values.last()?);
        let median = if values.len() % 2 == 1 {
            values[middle]
        } else {
            f64::midpoint(values[middle - 1], values[middle])
        };
        Some(Self { median, min, max })
    }

    /// The range over the median, in percent.
    pub fn spread(&self) -> f64 {
        (self.max - self.min) * 100.0 / self.median
    }
}

/// What was read of the card while requests ran.
fn sensors((leg, unit): (&Leg, &str)) -> String {
    let range = |read: fn(&Telemetry) -> u32| {
        let values = leg
            .sensors
            .iter()
            .map(|sample| f64::from(read(sample)))
            .collect();
        Summary::of(values).map_or_else(
            || "unknown".to_owned(),
            |found| format!("{:.0} ({:.0} to {:.0})", found.median, found.min, found.max),
        )
    };
    match unit {
        "graphics" => range(|sample| sample.graphics_clock_mhz),
        "memory" => range(|sample| sample.memory_clock_mhz),
        "power" => range(|sample| sample.power_mw / 1000),
        _ => range(|sample| sample.temperature_c),
    }
}

/// The letters of the settings, in the order of [`Results::settings`].
const LETTERS: [char; 2] = ['A', 'B'];

/// Lists what the requests ran under.
fn conditions(results: &Results) -> String {
    let mut out = String::new();
    let mut line = |name: &str, text: &str| {
        let _ = writeln!(out, "{name:<10} {text}");
    };
    line("engine", &results.build);
    line("machine", &results.machine);
    for (setting, letter) in results.settings.iter().zip(LETTERS) {
        line("setting", &format!("{letter}: {setting}"));
    }

    let order: Vec<String> = results
        .legs
        .iter()
        .map(|leg| LETTERS[leg.setting].to_string())
        .collect();
    line(
        "order",
        &format!(
            "{}, each a new engine that first runs every workload once without measuring it, then {} times",
            order.join(" "),
            results.runs
        ),
    );
    line(
        "requests",
        &format!(
            "one at a time, no reasoning, default sampling with the seeds 1 to {}, up to {} tokens of answer, or 1 \
             after the long prompt",
            results.runs, results.tokens
        ),
    );
    for workload in &results.workloads {
        let usage = results
            .legs
            .first()
            .and_then(|leg| leg.samples.iter().find(|(found, _)| found == workload))
            .map(|(_, sample)| sample.usage);
        if let Some(usage) = usage {
            let text = format!(
                "crates/gravel/bench, {}: {} tokens",
                workload.name(),
                usage.prompt_tokens
            );
            line("prompt", &text);
        }
    }

    for (number, leg) in results.legs.iter().enumerate() {
        let limit = leg.sensors.first().map_or_else(
            || "unknown".to_owned(),
            |sample| (sample.power_limit_mw / 1000).to_string(),
        );
        line(
            "card",
            &format!(
                "run {} of {}, under load: graphics {} MHz, memory {} MHz, {} W of {limit} W, {} °C",
                number + 1,
                LETTERS[leg.setting],
                sensors((leg, "graphics")),
                sensors((leg, "memory")),
                sensors((leg, "power")),
                sensors((leg, "temperature")),
            ),
        );
    }

    out
}

/// The speeds of one workload with one setting, in the order they were measured.
fn speeds((results, setting, workload): (&Results, usize, Workload)) -> Vec<f64> {
    results
        .legs
        .iter()
        .filter(|leg| leg.setting == setting)
        .flat_map(|leg| &leg.samples)
        .filter(|(found, _)| *found == workload)
        .filter_map(|(_, sample)| sample.speed(workload))
        .collect()
}

/// Lists the speeds next to the targets.
fn table(results: &Results) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:<11} {:<8} {:>9} {:>9} {:>9} {:>8} {:>9}",
        "tok/s", "setting", "median", "min", "max", "spread", "target"
    );
    let mut raw = String::new();
    for workload in &results.workloads {
        for (setting, letter) in LETTERS.iter().enumerate().take(results.settings.len()) {
            let speeds = speeds((results, setting, *workload));
            let each: Vec<String> = speeds.iter().map(|speed| format!("{speed:.1}")).collect();
            let _ = writeln!(
                raw,
                "{:<11} {letter:<8} {}",
                workload.name(),
                each.join(" ")
            );
            let Some(found) = Summary::of(speeds) else {
                let _ = writeln!(
                    out,
                    "{:<11} {letter:<8} {:>38} {:>9.0}",
                    workload.name(),
                    "no answer had enough tokens",
                    workload.target()
                );
                continue;
            };
            let _ = writeln!(
                out,
                "{:<11} {letter:<8} {:>9.1} {:>9.1} {:>9.1} {:>7.1}% {:>9.0}",
                workload.name(),
                found.median,
                found.min,
                found.max,
                found.spread(),
                workload.target()
            );
        }
    }

    let _ = write!(out, "\nEvery run, in the order measured:\n{raw}");
    out
}

/// What a reader has to know to read the table right.
fn notes(results: &Results) -> String {
    let mut notes = vec![
        "The targets are those of docs/plan.md, for peer mode on two cards with drafting.".to_owned(),
        "Prefill counts from sending the request to its first token. The others count the tokens after it."
            .to_owned(),
    ];
    let samples = || results.legs.iter().flat_map(|leg| &leg.samples);
    let short = samples()
        .filter(|(workload, _)| *workload != Workload::Prefill)
        .filter(|(_, sample)| sample.usage.completion_tokens < u64::from(results.tokens))
        .count();
    if short > 0 {
        notes.push(format!(
            "{short} answers ended by themselves before {} tokens, so their speeds rest on fewer.",
            results.tokens
        ));
    }

    let cached: u64 = samples()
        .map(|(_, sample)| sample.usage.cached_prompt_tokens)
        .sum();
    if cached > 0 {
        notes.push(format!(
            "{cached} prompt tokens came from a cache and do not count in prefill."
        ));
    }

    if results.settings.len() == 1 {
        notes.push(
            "One setting only: this compares nothing. Use --against for an A-B-B-A run.".to_owned(),
        );
    }

    notes.join("\n")
}

/// The whole report.
pub fn render(results: &Results) -> String {
    format!(
        "{}\n{}\n{}\n",
        conditions(results),
        table(results),
        notes(results)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    mod summary {
        use super::*;

        #[test]
        fn takes_the_middle_of_any_order() {
            assert_eq!(Summary::of(Vec::new()), None);
            let odd = Summary::of(vec![3.0, 1.0, 10.0]).unwrap();
            assert_eq!((odd.median, odd.min, odd.max), (3.0, 1.0, 10.0));
            let even = Summary::of(vec![4.0, 1.0, 2.0, 10.0]).unwrap();
            assert!((even.median - 3.0).abs() < f64::EPSILON);
            assert!((even.spread() - 300.0).abs() < 1e-9);
        }
    }
}
