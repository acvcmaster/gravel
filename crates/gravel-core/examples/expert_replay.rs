//! Replays a trace of `expert_trace` through the production residency code, with and without predicting which
//! experts a window will use, and counts the misses that a prediction would have caught in time.
//!
//! ```text
//! cargo run --release -p gravel-core --example expert_replay -- TRACE.jsonl [--copy-us 70] [--learn OTHER.jsonl]
//! ```
//!
//! # The model of time
//!
//! - Windows begin and last as the trace recorded them (`at_us`, `us`). Layer `l` plans its experts at
//!   `start + duration * (l + 0.5) / 40`. That is when an expert of the layer has to be on the card, and when the
//!   routes of the layer could be known to the host, [`HOST_US`] later.
//! - The link moves one expert in `--copy-us` microseconds, one copy at a time. Predicted copies go first, the one
//!   with the earliest deadline among those that can still land in time; a copy that cannot is never started. The
//!   swaps of today's policy take the link when no predicted copy waits, in the order they were planned.
//! - Today's policy is the engine's: decayed heat, and after each window the copies of its missed experts that are
//!   hotter than what they replace, at most `copies_per_window`, into `2 * copies_per_window` spare slots.
//! - A predicted copy that landed before its layer planned runs on the card. It enters the table for good at the next
//!   boundary, as any copy does.
//! - Windows do not get shorter when fewer experts run on the CPU. That makes every deadline a little later than it
//!   would be.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::unwrap_used,
    reason = "an analysis tool, not engine code"
)]

use gravel_core::experts::ExpertId;
use gravel_core::experts::policy::{Heat, Policy};
use gravel_core::experts::predict::TokenExperts;
use gravel_core::experts::residency::{Load, Residency};
use gravel_model::geometry::{EXPERTS_PER_LAYER, EXPERTS_PER_TOKEN, EXPERTS_TOTAL, LAYERS};
use std::collections::{HashMap, VecDeque};
use std::io::Write;

/// Microseconds from a layer's routes to the host knowing them.
const HOST_US: f64 = 20.0;
/// Microseconds that the CPU takes for one missed expert, the middle of the measured 36 to 51.
const CPU_US: f64 = 45.0;

/// Writes one line to stdout.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*).unwrap()
    };
}

/// Experts by index, each with a chance.
type Chances = Vec<(usize, f64)>;

/// One window of the trace.
struct Window {
    /// Whether it is the last chunk of a prompt pass.
    is_prompt: bool,
    /// Its rows.
    rows: usize,
    /// The tokens of its rows.
    tokens: Vec<u32>,
    /// The experts of its routes, `[40][rows][8]`.
    routes: Vec<u16>,
    /// Distinct experts that the CPU ran in the engine.
    host_experts: usize,
    /// When it began, in microseconds.
    at: f64,
    /// How long it took, in microseconds.
    duration: f64,
    /// From `router_ahead`: for each layer below the last, the best experts of the next layer by its router on this
    /// layer's input. Empty otherwise.
    ahead: Vec<Vec<u8>>,
}

impl Window {
    /// The experts of one row in one layer.
    fn picks(&self, (layer, row): (usize, usize)) -> &[u16] {
        let at = (layer * self.rows + row) * EXPERTS_PER_TOKEN;
        &self.routes[at..at + EXPERTS_PER_TOKEN]
    }

    /// The distinct experts it uses.
    fn used(&self) -> Vec<ExpertId> {
        let mut seen = vec![false; EXPERTS_TOTAL];
        let mut used = Vec::new();
        for (at, expert) in self.routes.iter().enumerate() {
            let layer = at / (self.rows * EXPERTS_PER_TOKEN);
            let id = ExpertId::new((layer, usize::from(*expert))).unwrap();
            if !std::mem::replace(&mut seen[id.index()], true) {
                used.push(id);
            }
        }

        used
    }

    /// When a layer plans its experts.
    fn plan_time(&self, layer: usize) -> f64 {
        self.at + self.duration * (layer as f64 + 0.5) / LAYERS as f64
    }
}

/// A trace: its slots, its limit of copies and its windows.
type Trace = (usize, usize, Vec<Window>);

/// Reads a trace.
fn read(path: &str) -> Trace {
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    let header: serde_json::Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    let windows = lines
        .map(|line| {
            let record: serde_json::Value = serde_json::from_str(line).unwrap();
            let numbers = |name: &str| -> Vec<u64> {
                record[name]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|value| value.as_u64().unwrap())
                    .collect()
            };
            let rows = record["rows"].as_u64().unwrap() as usize;
            let routes: Vec<u16> = numbers("routes")
                .into_iter()
                .map(|value| value as u16)
                .collect();
            let runners = record["runners"].as_str().unwrap().as_bytes();
            let mut host = vec![false; EXPERTS_TOTAL];
            for (at, expert) in routes.iter().enumerate() {
                if runners[at] == b'0' {
                    let layer = at / (rows * EXPERTS_PER_TOKEN);
                    host[layer * EXPERTS_PER_LAYER + usize::from(*expert)] = true;
                }
            }

            Window {
                is_prompt: record["kind"] == "prompt",
                rows,
                tokens: numbers("tokens")
                    .into_iter()
                    .map(|value| value as u32)
                    .collect(),
                routes,
                host_experts: host.iter().filter(|is_host| **is_host).count(),
                at: record["at_us"].as_f64().unwrap(),
                duration: record["us"].as_f64().unwrap(),
                ahead: record["ahead"].as_array().map_or_else(Vec::new, |layers| {
                    layers
                        .iter()
                        .map(|experts| {
                            experts
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|expert| expert.as_u64().unwrap() as u8)
                                .collect()
                        })
                        .collect()
                }),
            }
        })
        .collect();
    (
        header["slots"].as_u64().unwrap() as usize,
        header["copies_per_window"].as_u64().unwrap() as usize,
        windows,
    )
}

/// How often each expert followed a key, sparse.
#[derive(Default)]
struct Counts {
    /// Times the key was seen.
    seen: u32,
    /// Uses of each expert after it.
    uses: HashMap<u16, u32>,
}

/// What experts each token id, or pair of ids, took in each layer.
#[derive(Default)]
struct TokenTable {
    /// By key: the token, or the pair with the top bit set.
    keys: HashMap<u64, Counts>,
}

impl TokenTable {
    /// The key of a token after another.
    fn pair((before, token): (u32, u32)) -> u64 {
        1 << 63 | u64::from(before) << 32 | u64::from(token)
    }

    /// Learns a window.
    fn learn(&mut self, window: &Window) {
        for row in 0..window.rows {
            let token = window.tokens[row];
            let mut keys = vec![u64::from(token)];
            if row > 0 {
                keys.push(Self::pair((window.tokens[row - 1], token)));
            }

            for key in keys {
                let counts = self.keys.entry(key).or_default();
                counts.seen += 1;
                for layer in 0..LAYERS {
                    for expert in window.picks((layer, row)) {
                        let id = ExpertId::new((layer, usize::from(*expert))).unwrap();
                        *counts.uses.entry(id.index() as u16).or_default() += 1;
                    }
                }
            }
        }
    }

    /// The chance of each expert for one row, from the pair if it was seen and else from the token.
    fn row(&self, (window, row, pairs): (&Window, usize, bool)) -> Chances {
        let token = window.tokens[row];
        let pair = (pairs && row > 0)
            .then(|| self.keys.get(&Self::pair((window.tokens[row - 1], token))))
            .flatten();
        let Some(counts) = pair.or_else(|| self.keys.get(&u64::from(token))) else {
            return Vec::new();
        };
        counts
            .uses
            .iter()
            .map(|(index, uses)| {
                (
                    usize::from(*index),
                    f64::from(*uses) / f64::from(counts.seen),
                )
            })
            .collect()
    }
}

/// Which experts of layer `l + ahead` followed each expert of layer `l` in the same row.
struct Transitions {
    /// Layers ahead.
    ahead: usize,
    /// `[layer][expert][expert ahead]`.
    counts: Vec<u32>,
    /// `[layer][expert]`.
    seen: Vec<u32>,
}

impl Transitions {
    /// Nothing learned.
    fn new(ahead: usize) -> Self {
        Self {
            ahead,
            counts: vec![0; EXPERTS_TOTAL * EXPERTS_PER_LAYER],
            seen: vec![0; EXPERTS_TOTAL],
        }
    }

    /// Learns a window.
    fn learn(&mut self, window: &Window) {
        for layer in 0..LAYERS - self.ahead {
            for row in 0..window.rows {
                for from in window.picks((layer, row)) {
                    let index = layer * EXPERTS_PER_LAYER + usize::from(*from);
                    self.seen[index] += 1;
                    for to in window.picks((layer + self.ahead, row)) {
                        self.counts[index * EXPERTS_PER_LAYER + usize::from(*to)] += 1;
                    }
                }
            }
        }
    }

    /// The chance of each expert of layer `layer + ahead` for one row, the mean over the row's experts in `layer`.
    fn row(&self, (window, layer, row): (&Window, usize, usize)) -> Chances {
        let mut chances = vec![0.0; EXPERTS_PER_LAYER];
        for from in window.picks((layer, row)) {
            let index = layer * EXPERTS_PER_LAYER + usize::from(*from);
            if self.seen[index] == 0 {
                continue;
            }

            let seen = f64::from(self.seen[index]);
            for (to, chance) in chances.iter_mut().enumerate() {
                *chance += f64::from(self.counts[index * EXPERTS_PER_LAYER + to])
                    / seen
                    / EXPERTS_PER_TOKEN as f64;
            }
        }

        let first = (layer + self.ahead) * EXPERTS_PER_LAYER;
        chances
            .into_iter()
            .enumerate()
            .filter(|(_, chance)| *chance > 0.0)
            .map(|(expert, chance)| (first + expert, chance))
            .collect()
    }
}

/// An idea of what to fetch.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Idea {
    /// Nothing: today's policy.
    Today,
    /// The experts that each row's token id took before, or its pair of ids if `pairs`.
    Tokens {
        /// Whether pairs of ids are used where they were seen.
        pairs: bool,
    },
    /// The experts of layer `l + ahead` that followed those of layer `l`.
    Next {
        /// Layers ahead.
        ahead: usize,
    },
    /// Both of the above, with pairs and one layer ahead.
    Both,
    /// As `Tokens` without pairs, with the engine's bounded table.
    Kept,
    /// The best `fetch` experts of layer `l + 1` by its router on the input of layer `l`, known when layer `l` is
    /// routed. Only for traces of `router_ahead`.
    Router {
        /// Experts fetched per layer.
        fetch: usize,
    },
    /// Every expert of the window, known at its start. No predictor can do better.
    KnowAll,
    /// The experts of layer `l + ahead`, known exactly when layer `l` is routed: the most that the router of a later layer, or
    /// any predictor that reads the state of layer `l`, could give.
    KnowAhead {
        /// Layers ahead.
        ahead: usize,
    },
}

/// One predicted copy that waits for the link.
#[derive(Clone, Copy)]
struct Wanted {
    /// The expert.
    id: ExpertId,
    /// When it is known.
    known: f64,
    /// When its layer plans.
    deadline: f64,
    /// Its chance of being used in the window.
    chance: f64,
}

/// A copy on the link.
struct Copy {
    /// The slot it goes to.
    load: Load,
    /// When it lands.
    lands: f64,
    /// The deadline of a predicted copy.
    deadline: Option<f64>,
}

/// What a replay counted over the decode windows.
#[derive(Default, Clone, Copy)]
struct Tally {
    /// Windows.
    windows: usize,
    /// Expert evaluations.
    evaluations: usize,
    /// Of them on the CPU.
    host_evaluations: usize,
    /// Distinct experts on the CPU, summed over windows.
    misses: usize,
    /// The same, as the engine had them when the trace was recorded.
    recorded_misses: usize,
    /// Predicted copies that landed in time for a window that used them.
    caught: usize,
    /// Predicted copies whose expert the window did not use.
    wasted: usize,
    /// Predicted copies made.
    predicted: usize,
    /// Copies of today's policy made.
    swaps: usize,
}

/// A setting of the replay.
#[derive(Clone, Copy)]
struct Setting {
    /// What is predicted.
    idea: Idea,
    /// The least chance worth a copy.
    threshold: f64,
    /// Spare slots on top of today's.
    extra: usize,
    /// Microseconds of one copy.
    copy_us: f64,
}

/// The state of a replay.
struct Replay {
    /// The setting.
    setting: Setting,
    /// The slots.
    residency: Residency,
    /// Today's heat.
    heat: Heat,
    /// The most copies of today's policy per window.
    limit: usize,
    /// Copies of today's policy that wait for the link, in order.
    swaps: VecDeque<Load>,
    /// Copies on the link or landed and not yet at a boundary.
    flying: Vec<Copy>,
    /// When the link is free.
    free_at: f64,
    /// Token ids.
    tokens: TokenTable,
    /// Token ids, as the engine keeps them.
    kept: TokenExperts,
    /// One layer ahead.
    next: Transitions,
    /// What was counted.
    tally: Tally,
}

impl Replay {
    /// Starts from the engine's initial placement.
    fn new((setting, slots, limit): (Setting, usize, usize)) -> Self {
        let order = ExpertId::interleaved();
        let mut residency = Residency::new((slots, 2 * limit + setting.extra)).unwrap();
        let heat = Heat::new(Policy::DEFAULT).with_order(&order);
        for id in order.iter().take(residency.capacity()) {
            let load = residency.start_load(*id).unwrap();
            residency.finish_load(load);
        }

        residency.begin_window(&heat);
        residency.end_window();
        let ahead = match setting.idea {
            Idea::Next { ahead } => ahead,
            _ => 1,
        };
        Self {
            setting,
            residency,
            heat,
            limit,
            swaps: VecDeque::new(),
            flying: Vec::new(),
            free_at: 0.0,
            tokens: TokenTable::default(),
            kept: TokenExperts::default(),
            next: Transitions::new(ahead),
            tally: Tally::default(),
        }
    }

    /// Learns a window without replaying it.
    fn learn(&mut self, window: &Window) {
        self.tokens.learn(window);
        self.kept.learn((&window.tokens, &window.routes));
        self.next.learn(window);
    }

    /// The copies that each idea wants at the window's start, and when each layer is routed.
    fn wanted(&self, window: &Window) -> Vec<Wanted> {
        let start = window.at;
        let mut wanted = Vec::new();
        let mut add = |(rows, known, layer_of): (Vec<Chances>, f64, Option<usize>)| {
            let mut missing = HashMap::<usize, f64>::new();
            for row in rows {
                for (index, chance) in row {
                    *missing.entry(index).or_insert(1.0) *= 1.0 - chance.min(1.0);
                }
            }

            for (index, missing) in missing {
                let id =
                    ExpertId::new((index / EXPERTS_PER_LAYER, index % EXPERTS_PER_LAYER)).unwrap();
                if layer_of.is_some_and(|layer| layer != id.layer()) {
                    continue;
                }

                wanted.push(Wanted {
                    id,
                    known,
                    deadline: window.plan_time(id.layer()),
                    chance: 1.0 - missing,
                });
            }
        };
        let token_rows = |pairs| {
            (0..window.rows)
                .map(|row| self.tokens.row((window, row, pairs)))
                .collect()
        };
        let ahead_rows = |layer| {
            (0..window.rows)
                .map(|row| self.next.row((window, layer, row)))
                .collect()
        };
        let exact = |layer: usize| {
            vec![
                window
                    .used()
                    .into_iter()
                    .filter(|id| id.layer() == layer)
                    .map(|id| (id.index(), 1.0))
                    .collect(),
            ]
        };
        let routed = |layer: usize| window.plan_time(layer) + HOST_US;
        match self.setting.idea {
            Idea::Today => {}
            Idea::Tokens { pairs } => add((token_rows(pairs), start, None)),
            Idea::Kept => {
                let chances = self
                    .kept
                    .predict((&window.tokens, 0.0))
                    .into_iter()
                    .map(|(id, chance)| (id.index(), chance))
                    .collect();
                add((vec![chances], start, None));
            }
            Idea::Next { ahead } => {
                for layer in 0..LAYERS - ahead {
                    add((ahead_rows(layer), routed(layer), Some(layer + ahead)));
                }
            }
            Idea::Both => {
                add((token_rows(true), start, None));
                for layer in 0..LAYERS - 1 {
                    add((ahead_rows(layer), routed(layer), Some(layer + 1)));
                }
            }
            Idea::Router { fetch } => {
                for (layer, best) in window.ahead.iter().enumerate() {
                    let first = (layer + 1) * EXPERTS_PER_LAYER;
                    let chances = best
                        .iter()
                        .take(fetch)
                        .enumerate()
                        .map(|(rank, expert)| {
                            (first + usize::from(*expert), 1.0 - rank as f64 / 100.0)
                        })
                        .collect();
                    add((vec![chances], routed(layer), Some(layer + 1)));
                }
            }
            Idea::KnowAll => {
                for layer in 0..LAYERS {
                    add((exact(layer), start, None));
                }
            }
            Idea::KnowAhead { ahead } => {
                for layer in ahead..LAYERS {
                    add((exact(layer), routed(layer - ahead), None));
                }
            }
        }

        wanted.retain(|wanted| wanted.chance >= self.setting.threshold);
        wanted
    }

    /// Runs the link until `until`, with predicted copies first.
    fn run_link(&mut self, (mut wanted, until): (Vec<Wanted>, f64)) {
        loop {
            let now = self.free_at;
            if now >= until {
                return;
            }

            let lands = now + self.setting.copy_us;
            wanted.retain(|wanted| wanted.deadline >= lands);
            let best = wanted
                .iter()
                .enumerate()
                .filter(|(_, wanted)| wanted.known <= now)
                .min_by(|left, right| {
                    left.1
                        .deadline
                        .total_cmp(&right.1.deadline)
                        .then(right.1.chance.total_cmp(&left.1.chance))
                })
                .map(|(at, _)| at);
            if let Some(at) = best {
                let wanted = wanted.swap_remove(at);
                if let Some(load) = self.residency.start_load(wanted.id) {
                    self.flying.push(Copy {
                        load,
                        lands,
                        deadline: Some(wanted.deadline),
                    });
                    self.tally.predicted += 1;
                    self.free_at = lands;
                }

                continue;
            }

            if let Some(load) = self.swaps.pop_front() {
                self.flying.push(Copy {
                    load,
                    lands,
                    deadline: None,
                });
                self.free_at = lands;
                continue;
            }

            let next = wanted
                .iter()
                .map(|wanted| wanted.known)
                .filter(|known| *known > now)
                .fold(until, f64::min);
            self.free_at = next;
        }
    }

    /// Replays one window.
    fn window(&mut self, window: &Window) {
        // Everything that landed before the boundary enters the table there.
        self.run_link((Vec::new(), window.at));
        let mut index = 0;
        while index < self.flying.len() {
            if self.flying[index].lands <= window.at {
                let copy = self.flying.swap_remove(index);
                self.residency.finish_load(copy.load);
            } else {
                index += 1;
            }
        }

        self.residency.begin_window(&self.heat);
        let used = window.used();
        let resident: Vec<bool> = used
            .iter()
            .map(|id| self.residency.is_resident(*id))
            .collect();
        if !window.is_prompt {
            let wanted = self.wanted(window);
            let before = self.flying.len();
            self.run_link((wanted, window.at + window.duration));
            let mut is_used = vec![false; EXPERTS_TOTAL];
            for id in &used {
                is_used[id.index()] = true;
            }

            let mut caught = vec![false; EXPERTS_TOTAL];
            for copy in &self.flying[before..] {
                let Some(deadline) = copy.deadline else {
                    continue;
                };
                if !is_used[copy.load.expert.index()] {
                    self.tally.wasted += 1;
                } else if copy.lands <= deadline {
                    caught[copy.load.expert.index()] = true;
                    self.tally.caught += 1;
                }
            }

            let missed: Vec<&ExpertId> = used
                .iter()
                .zip(&resident)
                .filter(|(id, resident)| !**resident && !caught[id.index()])
                .map(|(id, _)| id)
                .collect();
            let mut is_missed = vec![false; EXPERTS_TOTAL];
            for id in &missed {
                is_missed[id.index()] = true;
            }

            self.tally.windows += 1;
            self.tally.misses += missed.len();
            self.tally.recorded_misses += window.host_experts;
            self.tally.evaluations += window.routes.len();
            self.tally.host_evaluations += window
                .routes
                .iter()
                .enumerate()
                .filter(|(at, expert)| {
                    let layer = at / (window.rows * EXPERTS_PER_TOKEN);
                    is_missed[layer * EXPERTS_PER_LAYER + usize::from(**expert)]
                })
                .count();
        }

        self.residency.end_window();
        self.heat.advance(window.rows);
        let mut missed = Vec::new();
        for (at, expert) in window.routes.iter().enumerate() {
            let layer = at / (window.rows * EXPERTS_PER_TOKEN);
            let id = ExpertId::new((layer, usize::from(*expert))).unwrap();
            self.heat.touch(id);
            if !self.residency.is_resident(id) {
                missed.push(id);
            }
        }

        let loads = self.residency.plan((&self.heat, &missed, self.limit));
        self.tally.swaps += loads.len();
        self.swaps.extend(loads);
        self.free_at = self.free_at.max(window.at + window.duration);
        self.learn(window);
    }
}

/// Replays the windows under a setting, after learning from others.
fn replay((setting, trace, learning): (Setting, &Trace, &[Window])) -> Tally {
    let (slots, limit, windows) = trace;
    let mut replay = Replay::new((setting, *slots, *limit));
    for window in learning {
        replay.learn(window);
    }

    for window in windows {
        replay.window(window);
    }

    replay.tally
}

/// Prints a tally against today's.
fn print((name, tally, today): (&str, Tally, Tally)) {
    let windows = tally.windows.max(1) as f64;
    let saved = today.misses as f64 - tally.misses as f64;
    say!(
        "{name:<34} | {:>6.2} | {:>5.2}% | {:>6.1}% | {:>6.2} | {:>6.2} | {:>6.2} | {:>6.2} | {:>+6.3}",
        tally.misses as f64 / windows,
        100.0 * tally.host_evaluations as f64 / tally.evaluations.max(1) as f64,
        100.0 * tally.caught as f64 / today.misses.max(1) as f64,
        tally.caught as f64 / windows,
        tally.wasted as f64 / windows,
        tally.predicted as f64 / windows,
        tally.swaps as f64 / windows,
        saved / windows * CPU_US / 1000.0,
    );
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str| {
        let at = arguments.iter().position(|argument| argument == name)?;
        arguments.get(at + 1).map(String::as_str)
    };
    let trace = read(&arguments[0]);
    let learning = get("--learn").map_or_else(Vec::new, |path| read(path).2);
    let copy_us: f64 = get("--copy-us").map_or(70.0, |text| text.parse().unwrap());
    let (slots, limit, windows) = &trace;
    let decode: Vec<&Window> = windows.iter().filter(|window| !window.is_prompt).collect();
    let rows: usize = decode.iter().map(|window| window.rows).sum();
    let duration: f64 = decode.iter().map(|window| window.duration).sum();
    say!(
        "{} windows ({} decode, {rows} rows), {slots} slots, {limit} copies per window, {copy_us} us per copy, mean decode window {:.2} ms, learned beforehand from {} windows",
        windows.len(),
        decode.len(),
        duration / decode.len().max(1) as f64 / 1000.0,
        learning.len()
    );
    say!(
        "{:<34} | misses | CPU    | caught | caught | wasted | pred.  | swaps  | ms saved",
        "idea, least chance, extra spares"
    );
    say!(
        "{:<34} | /window| evals  | of today| /window| /window| /window| /window| /window",
        ""
    );
    let setting = |(idea, threshold, extra)| Setting {
        idea,
        threshold,
        extra,
        copy_us,
    };
    let today = replay((setting((Idea::Today, 1.0, 0)), &trace, &learning));
    say!(
        "recorded by the engine: {:.2} distinct experts on the CPU per decode window",
        today.recorded_misses as f64 / today.windows.max(1) as f64
    );
    print(("today", today, today));
    let mut settings = vec![
        (Idea::Today, 1.0, 32),
        (Idea::KnowAll, 1.0, 0),
        (Idea::KnowAll, 1.0, 32),
        (Idea::KnowAhead { ahead: 1 }, 1.0, 0),
        (Idea::KnowAhead { ahead: 2 }, 1.0, 0),
        (Idea::KnowAhead { ahead: 3 }, 1.0, 0),
    ];
    for threshold in [0.1, 0.25, 0.5, 0.75] {
        settings.extend([
            (Idea::Tokens { pairs: false }, threshold, 0),
            (Idea::Tokens { pairs: true }, threshold, 0),
            (Idea::Kept, threshold, 0),
            (Idea::Next { ahead: 1 }, threshold, 0),
            (Idea::Next { ahead: 2 }, threshold, 0),
            (Idea::Both, threshold, 0),
        ]);
    }

    settings.extend([
        (Idea::Tokens { pairs: true }, 0.25, 32),
        (Idea::Kept, 0.25, 32),
        (Idea::Kept, 0.5, 32),
        (Idea::Next { ahead: 1 }, 0.25, 32),
        (Idea::Both, 0.25, 32),
    ]);
    if windows.iter().any(|window| !window.ahead.is_empty()) {
        settings.retain(|(idea, _, _)| {
            matches!(
                idea,
                Idea::Today | Idea::KnowAll | Idea::KnowAhead { .. } | Idea::Kept
            )
        });
        for fetch in [8, 12, 16, 24] {
            settings.extend([
                (Idea::Router { fetch }, 0.0, 0),
                (Idea::Router { fetch }, 0.0, 32),
            ]);
        }
    }

    for (idea, threshold, extra) in settings {
        let tally = replay((setting((idea, threshold, extra)), &trace, &learning));
        print((&format!("{idea:?} {threshold} +{extra}"), tally, today));
    }
}
