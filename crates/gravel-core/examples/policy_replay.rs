//! Replays routing traces through the production residency code to compare swap policies.
//!
//! `cargo run --release -p gravel-core --example policy_replay -- TRACE.jsonl...`
//!
//! Each line of a trace is one token: `{"position": n, "routing": [[[expert, weight]; 8]; 40]}`. A
//! position of 0 starts a new text. All texts run one after the other on one card that starts with the
//! placement that knows nothing. A copy lands one window after it was planned. The copies per window are
//! varied, because the link sets them: one expert is 1.77 MB. A slot is busy for two windows per swap, so
//! there are twice as many spare slots as copies, taken from the card's slots. Windows hold consecutive tokens of the text, so drafted tokens that would be
//! rejected are not in it.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::unwrap_used,
    reason = "an analysis tool, not engine code"
)]

use gravel_core::experts::ExpertId;
use gravel_core::experts::policy::{Heat, Policy};
use gravel_core::experts::residency::{Load, Residency};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::io::Write;

/// Copies per window compared.
const COPIES: [usize; 4] = [8, 32, 128, 512];

/// Writes one line to stdout.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*).unwrap()
    };
}

/// The experts of one token.
type Token = Vec<ExpertId>;

/// Reads the texts of a trace file.
fn read_texts(path: &str) -> Vec<Vec<Token>> {
    let mut texts: Vec<Vec<Token>> = Vec::new();
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        if record["position"].as_u64() == Some(0) || texts.is_empty() {
            texts.push(Vec::new());
        }

        let token = record["routing"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .flat_map(|(layer, picks)| {
                picks.as_array().unwrap().iter().map(move |pick| {
                    ExpertId::new((layer, pick[0].as_u64().unwrap() as usize)).unwrap()
                })
            })
            .collect();
        texts.last_mut().unwrap().push(token);
    }

    texts
}

/// Tokens of a text that count as its start, when most experts are used for the first time.
const START: usize = 256;

/// What one replay measured.
#[derive(Clone, Copy, Default)]
struct Outcome {
    /// Expert evaluations, and those on the host.
    evaluations: [usize; 2],
    /// Distinct experts run on the host, summed over windows.
    host_experts: usize,
    /// Copies made.
    copies: usize,
    /// Windows.
    windows: usize,
}

/// One setting of the card.
#[derive(Clone, Copy)]
struct Card {
    /// Slots, spares included.
    slots: usize,
    /// Rows of a window.
    rows: usize,
    /// Copies per window at most.
    copies: usize,
}

/// Replays the texts one after the other. Returns each text's start and, if it is longer, the rest.
fn replay((texts, policy, card): (&[Vec<Token>], Policy, Card)) -> Vec<[Outcome; 2]> {
    let spares = 2 * card.copies;
    let mut residency = Residency::new((card.slots, spares)).unwrap();
    let mut heat = Heat::new(policy);
    for id in ExpertId::interleaved()
        .into_iter()
        .take(card.slots - spares)
    {
        let load = residency.start_load(id).unwrap();
        residency.finish_load(load);
    }

    residency.begin_window(&heat);
    residency.end_window();
    let mut in_flight: Vec<Load> = Vec::new();
    texts
        .iter()
        .map(|text| {
            let mut outcomes = [Outcome::default(); 2];
            for (index, window) in text.chunks(card.rows).enumerate() {
                let outcome = &mut outcomes[usize::from(index * card.rows >= START)];
                residency.begin_window(&heat);
                let uses: Vec<ExpertId> = window.iter().flatten().copied().collect();
                let missed: Vec<ExpertId> = uses
                    .iter()
                    .copied()
                    .filter(|id| !residency.is_resident(*id))
                    .collect();
                outcome.evaluations[0] += uses.len();
                outcome.evaluations[1] += missed.len();
                outcome.host_experts += missed.iter().collect::<BTreeSet<_>>().len();
                outcome.windows += 1;
                heat.advance(window.len());
                for id in &uses {
                    heat.touch(*id);
                }

                residency.end_window();
                // Last window's copies landed while this one ran.
                for load in in_flight.drain(..) {
                    residency.finish_load(load);
                }

                in_flight = residency.plan((&heat, &missed, card.copies));
                outcome.copies += in_flight.len();
            }

            outcomes
        })
        .collect()
}

fn main() {
    let texts: Vec<Vec<Token>> = std::env::args()
        .skip(1)
        .flat_map(|path| read_texts(&path))
        .collect();
    assert!(!texts.is_empty(), "name at least one trace");
    let lengths: Vec<usize> = texts.iter().map(Vec::len).collect();
    say!("texts of {lengths:?} tokens, in order");
    let decayed = |half_life| Policy::Decayed { half_life };
    let mixed = |slow, slow_weight| Policy::Mixed {
        fast: 16.0,
        slow,
        slow_weight,
    };
    let policies = [
        ("lru", Policy::Lru),
        ("decayed 16", decayed(16.0)),
        ("decayed 64", decayed(64.0)),
        ("decayed 256", decayed(256.0)),
        ("decayed 1024", decayed(1024.0)),
        ("mixed 16+256 w0.25", mixed(256.0, 0.25)),
        ("mixed 16+1024 w0.1", mixed(1024.0, 0.1)),
    ];
    say!(
        "per text, its first {START} tokens and then the rest: host share of evaluations %, distinct host \
         experts per window, copies per window"
    );
    for (slots, rows, copies) in [3400, 6000].into_iter().flat_map(|slots| {
        [1, 8]
            .into_iter()
            .flat_map(move |rows| COPIES.map(|copies| (slots, rows, copies)))
    }) {
        say!("-- {slots} slots, windows of {rows}, up to {copies} copies per window");
        let card = Card {
            slots,
            rows,
            copies,
        };
        for (name, policy) in policies {
            let mut line = format!("{name:<20}");
            let outcomes = replay((&texts, policy, card));
            for outcome in outcomes
                .into_iter()
                .flatten()
                .filter(|part| part.windows > 0)
            {
                let [all, host] = outcome.evaluations.map(|count| count as f64);
                let windows = outcome.windows as f64;
                write!(
                    line,
                    " | {:>5.1}% {:>6.1} {:>5.1}",
                    host / all * 100.0,
                    outcome.host_experts as f64 / windows,
                    outcome.copies as f64 / windows
                )
                .unwrap();
            }

            say!("{line}");
        }
    }
}
