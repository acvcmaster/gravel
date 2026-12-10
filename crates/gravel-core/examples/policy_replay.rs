//! Replays routing traces through the production residency code to compare swap policies, copy limits and
//! initial placements.
//!
//! `cargo run --release -p gravel-core --example policy_replay -- policies TEST.jsonl... [-- LEARN.jsonl...]`
//!
//! - `policies` compares policies and copy limits, starting from the equal share of every layer.
//! - `placement` compares that start with one learned from the texts after `--`, under the default policy.
//!
//! Each line of a trace is one token: `{"position": n, "routing": [[[expert, weight]; 8]; 40]}`. A position of
//! 0 starts a new text. The test texts run one after the other on one card, so every text but the first is a
//! change of text. Windows hold consecutive tokens of the text, so drafted tokens that would be rejected are
//! not in it.
//!
//! A card lands as many copies per window as its link moves in 8 ms: 1.77 MB each at the measured 25.3 and
//! 7.0 GB/s. Copies beyond that wait, and keep their slots. A slot is busy for two windows per swap, so twice as
//! many slots as the copy limit are spare, taken from the card's slots.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::unwrap_used,
    reason = "an analysis tool, not engine code"
)]

use gravel_core::experts::ExpertId;
use gravel_core::experts::policy::{Heat, Policy};
use gravel_core::experts::residency::{Load, Residency};
use std::collections::{BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::io::Write;

/// Tokens of a text that count as its start, when most experts are used for the first time.
const START: usize = 256;

/// A card.
#[derive(Clone, Copy)]
struct Card {
    /// Its name.
    name: &'static str,
    /// Its slots.
    slots: usize,
    /// The copies its link lands per window of 8 ms.
    link: usize,
    /// The copy limits compared.
    limits: [usize; 4],
    /// The limit used when placements are compared.
    usual_limit: usize,
}

/// The two cards, each as the only one.
const CARDS: [Card; 2] = [
    Card {
        name: "5070",
        slots: 3400,
        link: 114,
        limits: [32, 64, 96, 128],
        usual_limit: 64,
    },
    Card {
        name: "5060 Ti",
        slots: 6000,
        link: 31,
        limits: [16, 24, 32, 64],
        usual_limit: 32,
    },
];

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

/// What one part of a replay measured.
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

/// One setting of a card.
#[derive(Clone, Copy)]
struct Setting<'a> {
    /// Slots, spares included.
    slots: usize,
    /// Copies the link lands per window.
    link: usize,
    /// Rows of a window.
    rows: usize,
    /// Copies started per window at most.
    limit: usize,
    /// How experts are ranked.
    policy: Policy,
    /// The initial placement, most wanted first.
    order: &'a [ExpertId],
}

/// Replays the texts one after the other. Returns each text's start and, if it is longer, the rest.
fn replay((texts, setting): (&[Vec<Token>], Setting<'_>)) -> Vec<[Outcome; 2]> {
    let mut residency = Residency::new((setting.slots, 2 * setting.limit)).unwrap();
    let mut heat = Heat::new(setting.policy).with_order(setting.order);
    for id in setting.order.iter().take(residency.capacity()) {
        let load = residency.start_load(*id).unwrap();
        residency.finish_load(load);
    }

    residency.begin_window(&heat);
    residency.end_window();
    let mut in_flight: VecDeque<Load> = VecDeque::new();
    texts
        .iter()
        .map(|text| {
            let mut outcomes = [Outcome::default(); 2];
            for (index, window) in text.chunks(setting.rows).enumerate() {
                let outcome = &mut outcomes[usize::from(index * setting.rows >= START)];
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
                // What the link moved while this window ran.
                for _ in 0..setting.link.min(in_flight.len()) {
                    residency.finish_load(in_flight.pop_front().unwrap());
                }

                let loads = residency.plan((&heat, &missed, setting.limit));
                outcome.copies += loads.len();
                in_flight.extend(loads);
            }

            outcomes
        })
        .collect()
}

/// An initial placement from the share of each learning text that used an expert, every text counting the
/// same. Experts that no text used follow in the order of the equal share.
fn learned_order(texts: &[Vec<Token>]) -> Vec<ExpertId> {
    let mut order = ExpertId::interleaved();
    let mut shares = vec![0.0f64; order.len()];
    for text in texts {
        for id in text.iter().flatten() {
            shares[id.index()] += 1.0 / text.len() as f64;
        }
    }

    order.sort_by(|left, right| shares[right.index()].total_cmp(&shares[left.index()]));
    order
}

/// One line of a table: for each part of each text, the host's share of evaluations, the distinct experts it
/// runs per window, and the copies per window.
fn describe(outcomes: Vec<[Outcome; 2]>) -> String {
    let mut line = String::new();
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

    line
}

/// Policies against copy limits, from the equal share.
fn compare_policies(texts: &[Vec<Token>]) {
    let decayed = |half_life| Policy::Decayed { half_life };
    let policies = [
        ("lru", Policy::Lru),
        ("decayed 16", decayed(16.0)),
        ("decayed 32", decayed(32.0)),
        ("decayed 64", decayed(64.0)),
        ("decayed 128", decayed(128.0)),
        ("decayed 256", decayed(256.0)),
        (
            "mixed 16+256 w0.25",
            Policy::Mixed {
                fast: 16.0,
                slow: 256.0,
                slow_weight: 0.25,
            },
        ),
    ];
    let order = ExpertId::interleaved();
    for (card, rows) in CARDS
        .iter()
        .flat_map(|card| [1, 8].map(|rows| (card, rows)))
    {
        for limit in card.limits {
            let Card {
                name, slots, link, ..
            } = *card;
            say!(
                "-- {name}: {slots} slots, {link} copies land per window, {rows} rows, limit {limit}"
            );
            for (policy_name, policy) in policies {
                let setting = Setting {
                    slots,
                    link,
                    rows,
                    limit,
                    policy,
                    order: &order,
                };
                say!("{policy_name:<20}{}", describe(replay((texts, setting))));
            }
        }
    }
}

/// The equal share against a placement learned from other texts.
fn compare_placements((texts, learning): (&[Vec<Token>], &[Vec<Token>])) {
    let orders = [
        ("equal share", ExpertId::interleaved()),
        ("learned", learned_order(learning)),
        // Not possible in practice: it shows the most that a static placement could give.
        ("learned on the test", learned_order(texts)),
    ];
    for (card, rows) in CARDS
        .iter()
        .flat_map(|card| [1, 8].map(|rows| (card, rows)))
    {
        let Card {
            name,
            slots,
            link,
            usual_limit: limit,
            ..
        } = *card;
        say!("-- {name}: {slots} slots, {link} copies land per window, {rows} rows, limit {limit}");
        for (order_name, order) in &orders {
            let setting = Setting {
                slots,
                link,
                rows,
                limit,
                policy: Policy::DEFAULT,
                order,
            };
            say!("{order_name:<20}{}", describe(replay((texts, setting))));
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mode, paths) = args.split_first().unwrap();
    let mut groups = paths.split(|arg| arg == "--").map(|paths| {
        paths
            .iter()
            .flat_map(|path| read_texts(path))
            .collect::<Vec<_>>()
    });
    let texts = groups.next().unwrap();
    let learning = groups.next().unwrap_or_default();
    assert!(!texts.is_empty(), "name at least one test trace");
    let lengths = |texts: &[Vec<Token>]| texts.iter().map(Vec::len).collect::<Vec<_>>();
    say!(
        "test texts of {:?} tokens in order, learning texts of {:?}",
        lengths(&texts),
        lengths(&learning)
    );
    say!(
        "per text, its first {START} tokens and then the rest: host share of evaluations, distinct host \
         experts per window, copies per window"
    );
    match mode.as_str() {
        "policies" => compare_policies(&texts),
        "placement" => compare_placements((&texts, &learning)),
        _ => panic!("the first argument is `policies` or `placement`"),
    }
}
