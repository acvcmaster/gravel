//! How many drafts a window verifies: the number with the most expected tokens per second.
//!
//! Two things are learned while the engine runs: how often a draft is kept, by its position and by the margin it was
//! drawn with, and how long a round takes.
//!
//! # The time of a round
//!
//! A round of `n` rows takes `drafter + card(n) + n * misses`, and each part is learned on its own, see [`Times`]:
//!
//! - **The drafter** takes the same time whatever is verified.
//! - **The card's part** is a line that hardly rises with the rows and changes slowly.
//! - **The experts that the CPU runs** take a time for each row that depends on the text and on what the card holds, so it changes
//!   fast, by a factor of 5 between texts.
//!
//! Measured on the 5070 with int8 (`docs/spec/drafting.md`). Because every round says something about every part, no size has an old
//! time that only another round of that size could correct. One time for each size would have: a size that was tried while the engine was
//! cold kept looking slow.
//!
//! # What the decision may see
//!
//! Whether draft `i` is verified may depend on the margins up to `i`, which do not depend on that draft, but not on later
//! ones, which do. Otherwise sampled text would no longer have the model's distribution: see `docs/spec/drafting.md`. So
//! [`WindowPolicy::drafts`] goes from the first draft on and uses averages for what it must not see. Whether to draft at all,
//! [`WindowPolicy::wants_drafts`], is decided before anything is drawn.

use super::{MAX_DRAFTS, RoundRecord};

/// Where a margin belongs: below the first of these, below the second and so on, or above all. In logits.
const MARGIN_STEPS: [f32; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];
/// Classes of margins.
const CLASSES: usize = MARGIN_STEPS.len() + 1;
/// How many judged drafts back each count of the acceptance reaches, about. It is long because a margin means the same in every text:
/// drafts with one below 0.5 were kept in 21 to 36% of the cases, and those above 8 always, in stories as well as in code. Texts differ
/// in how often each margin comes, and that shows at once.
const MEMORY: f64 = 400.0;
/// How many drafts the first guess of an acceptance counts as.
const PRIOR_WEIGHT: f64 = 4.0;
/// The first guess.
const PRIOR: f64 = 0.7;
/// The weight of a new time in an average that changes fast.
const FAST: f64 = 0.1;
/// How many rounds back the line of the card's part reaches, about.
const LINE_MEMORY: f64 = 300.0;
/// What a row adds to the card's part, as a share of it, until it is known.
const ROW_SHARE: f64 = 0.02;
/// How much that guess counts for, as the sum of squared distances of so many rounds from their mean size.
const ROW_WEIGHT: f64 = 30.0;
/// The drafter's time, as a share of the card's part, until it is known.
const DRAFTER_SHARE: f64 = 0.3;
/// While drafting pays, every so many rounds the longest window runs, so that the acceptance at every position keeps being measured.
const EXPLORE_EVERY: u64 = 64;
/// While drafting does not pay, every so many rounds draft all the same, so that the policy notices when it does.
const TRY_EVERY: u64 = 32;
/// After a round that kept a draft, so many more draft whatever the policy thinks, so that it soon sees when drafts start to hold.
const FURTHER_TRIES: u32 = 2;

/// How often something was kept, with old events fading.
#[derive(Clone, Copy, Debug, Default)]
struct Rate {
    /// Drafts kept.
    kept: f64,
    /// Drafts judged.
    judged: f64,
}

impl Rate {
    /// Counts a draft.
    fn add(&mut self, is_kept: bool) {
        let fade = 1.0 - 1.0 / MEMORY;
        self.kept = self.kept * fade + f64::from(u8::from(is_kept));
        self.judged = self.judged * fade + 1.0;
    }

    /// The share that is kept, with a guess for when little is known.
    fn share(&self, guess: f64) -> f64 {
        (self.kept + guess * PRIOR_WEIGHT) / (self.judged + PRIOR_WEIGHT)
    }
}

/// An average in which old values fade.
#[derive(Clone, Copy, Debug, Default)]
struct Mean(Option<f64>);

impl Mean {
    /// Takes in a value.
    fn add(&mut self, value: f64) {
        self.0 = Some(
            self.0
                .map_or(value, |before| before + FAST * (value - before)),
        );
    }
}

/// A line through points whose weight fades. The slope starts from a guess.
#[derive(Clone, Copy, Debug, Default)]
struct Line {
    /// The sum of the weights.
    weight: f64,
    /// The mean of the places.
    place: f64,
    /// The mean of the values.
    value: f64,
    /// The sum of the squared distances of the places from their mean.
    spread: f64,
    /// The sum of the products of both distances.
    product: f64,
}

impl Line {
    /// Takes in a point.
    fn add(&mut self, (place, value): (f64, f64)) {
        let fade = 1.0 - 1.0 / LINE_MEMORY;
        self.weight = self.weight * fade + 1.0;
        let (from_place, from_value) = (place - self.place, value - self.value);
        self.place += from_place / self.weight;
        self.value += from_value / self.weight;
        self.spread = self.spread * fade + from_place * (place - self.place);
        self.product = self.product * fade + from_place * (value - self.value);
    }

    /// The value at a place. 1 if no point is known.
    fn at(&self, place: f64) -> f64 {
        if self.weight <= 0.0 {
            return 1.0 + ROW_SHARE * place;
        }

        let guess = ROW_SHARE * self.value;
        let slope = (self.product + guess * ROW_WEIGHT) / (self.spread + ROW_WEIGHT);
        self.value + slope.max(0.0) * (place - self.place)
    }
}

/// What the parts of a round take, in seconds. See the module's documentation.
#[derive(Clone, Copy, Debug, Default)]
struct Times {
    /// Drafting.
    drafter: Mean,
    /// The card's part, and everything else, by the number of rows.
    card: Line,
    /// The experts that the CPU runs, for each row.
    misses: Mean,
}

impl Times {
    /// Takes in a round.
    fn add(&mut self, round: &RoundRecord) {
        let rows = float(round.drafts + 1);
        let (drafter, experts) = (round.drafter.as_secs_f64(), round.experts.as_secs_f64());
        if round.is_drafted {
            self.drafter.add(drafter);
        }

        self.misses.add(experts / rows);
        let rest = round.total.as_secs_f64() - drafter - experts;
        self.card.add((rows, rest.max(0.0)));
    }

    /// The expected time of a window of so many rows, without the drafter.
    fn window(&self, rows: usize) -> f64 {
        let rows = float(rows);
        self.card.at(rows) + rows * self.misses.0.unwrap_or(0.0)
    }

    /// The expected time of a round that drafts and verifies so many drafts.
    fn round(&self, drafts: usize) -> f64 {
        let drafter = self
            .drafter
            .0
            .unwrap_or_else(|| DRAFTER_SHARE * self.card.at(1.0));
        drafter + self.window(drafts + 1)
    }
}

/// The class of a margin.
fn class(margin: f32) -> usize {
    MARGIN_STEPS
        .iter()
        .take_while(|step| margin >= **step)
        .count()
}

/// What was learned about drafts and rounds. Sequences can share one, as it says nothing about a text.
#[derive(Clone, Debug)]
pub struct WindowPolicy {
    /// By position and margin.
    by_margin: [[Rate; CLASSES]; MAX_DRAFTS],
    /// By position.
    by_position: [Rate; MAX_DRAFTS],
    /// What the parts of a round take.
    times: Times,
    /// The most drafts that the drafter makes.
    most: usize,
    /// Rounds decided.
    rounds: u64,
    /// Rounds that draft in any case.
    tries: u32,
    /// Whether the current round drafts only to learn.
    is_trying: bool,
}

/// A row count as a number.
#[expect(clippy::cast_precision_loss, reason = "at most 8 rows")]
fn float(rows: usize) -> f64 {
    rows as f64
}

impl WindowPolicy {
    /// A policy for a drafter that makes at most so many drafts.
    #[must_use]
    pub fn new(most: usize) -> Self {
        Self {
            by_margin: Default::default(),
            by_position: Default::default(),
            times: Times::default(),
            most: most.min(MAX_DRAFTS),
            rounds: 0,
            tries: 0,
            is_trying: false,
        }
    }

    /// The share of drafts kept at a position, of those whose predecessors were.
    fn position_share(&self, position: usize) -> f64 {
        self.by_position[position].share(PRIOR)
    }

    /// The same for drafts with this margin.
    fn margin_share(&self, (position, margin): (usize, f32)) -> f64 {
        self.by_margin[position][class(margin)].share(self.position_share(position))
    }

    /// Whether to draft at all in the next round, of which at most `limit` drafts are of use. Must be asked once for each round, before
    /// [`Self::drafts`].
    pub fn wants_drafts(&mut self, limit: usize) -> bool {
        self.rounds += 1;
        let limit = limit.min(self.most);
        if limit == 0 {
            return false;
        }

        self.is_trying = !self.pays(limit);
        !self.is_trying || self.tries > 0 || self.rounds.is_multiple_of(TRY_EVERY)
    }

    /// Whether drafting is expected to give more tokens per second than a window of one row.
    fn pays(&self, limit: usize) -> bool {
        let alone = 1.0 / self.times.window(1);
        let (mut expected, mut chance) = (1.0, 1.0);
        (0..limit).any(|last| {
            chance *= self.position_share(last);
            expected += chance;
            expected / self.times.round(last + 1) > alone
        })
    }

    /// Whether a draft should be verified after those before it, of which `survival` is the chance that all are kept and
    /// `expected` the tokens they give.
    fn extends(&self, (position, limit, known, survival): (usize, usize, f64, f64)) -> bool {
        let now = known / self.times.round(position);
        let mut expected = known;
        let mut chance = survival;
        (position..limit).any(|last| {
            if last > position {
                chance *= self.position_share(last);
            }

            expected += chance;
            expected / self.times.round(last + 1) > now
        })
    }

    /// How many of the drafts with these margins to verify, at most `limit`.
    pub fn drafts<I: IntoIterator<Item = f32>>(&mut self, (margins, limit): (I, usize)) -> usize {
        let limit = limit.min(self.most);
        let is_exploring = !self.is_trying && self.rounds.is_multiple_of(EXPLORE_EVERY);
        // The target's own token always comes.
        let mut expected = 1.0;
        let mut survival = 1.0;
        let mut count = 0;
        for margin in margins.into_iter().take(limit) {
            survival *= self.margin_share((count, margin));
            // A try without a draft would teach nothing.
            let is_certain = is_exploring || self.is_trying && count == 0;
            if !is_certain && !self.extends((count, limit, expected, survival)) {
                break;
            }

            expected += survival;
            count += 1;
        }

        count
    }

    /// Learns from a round and the margins of the drafts that it verified.
    pub fn learn<I: IntoIterator<Item = f32>>(&mut self, (margins, round): (I, &RoundRecord)) {
        if round.is_drafted {
            self.tries = match round.kept {
                0 => self.tries.saturating_sub(1),
                _ => FURTHER_TRIES,
            };
        }

        for (position, margin) in margins.into_iter().enumerate().take(MAX_DRAFTS) {
            // A draft after a rejected one was never judged.
            if position <= round.kept {
                let is_kept = position < round.kept;
                self.by_position[position].add(is_kept);
                self.by_margin[position][class(margin)].add(is_kept);
            }
        }

        self.times.add(round);
    }
}

#[cfg(test)]
mod tests {
    use super::super::verify::Random;
    use super::{MAX_DRAFTS, RoundRecord, WindowPolicy, float};
    use std::time::Duration;

    /// A margin in each class, and how many drafts with such margins were kept, measured with `DFlash` 2 on the 5060 Ti at T=1. The shares
    /// hardly differed between texts.
    const MARGINS: [(f32, f64); 6] = [
        (0.2, 0.22),
        (0.7, 0.27),
        (1.5, 0.4),
        (3.0, 0.65),
        (6.0, 0.92),
        (9.0, 0.99),
    ];

    /// What a text and the state of the machine do to a round. Times in milliseconds.
    #[derive(Clone, Copy, Debug)]
    struct Conditions {
        /// How often each class of margins comes, in any unit.
        margins: [f64; 6],
        /// Multiplies how many are kept of every class. 1 in every real text.
        kept: f64,
        /// The drafter's time.
        drafter: f64,
        /// The card's time for a window of one row, and what each further row adds.
        card: (f64, f64),
        /// The CPU's time for each row.
        misses: f64,
    }

    /// The 5070 alone, with the times measured there.
    const ONE_CARD: Conditions = Conditions {
        margins: [312.0, 199.0, 244.0, 222.0, 98.0, 32.0],
        kept: 1.0,
        drafter: 1.5,
        card: (5.2, 0.12),
        misses: 1.0,
    };

    /// The margins of code.
    const EASY: [f64; 6] = [69.0, 59.0, 109.0, 190.0, 462.0, 1053.0];

    impl Conditions {
        /// The mean time of a round, with or without drafting.
        fn mean(&self, (rows, is_drafted): (usize, bool)) -> f64 {
            let drafter = if is_drafted { self.drafter } else { 0.0 };
            drafter + self.card.0 + self.card.1 * float(rows - 1) + self.misses * float(rows)
        }

        /// The margin that a random number picks.
        fn margin(&self, uniform: f64) -> f32 {
            let mut left = uniform * self.margins.iter().sum::<f64>();
            for (often, (margin, _)) in self.margins.iter().zip(MARGINS) {
                if left < *often {
                    return margin;
                }

                left -= often;
            }

            MARGINS[5].0
        }

        /// The tokens per second of the best fixed number of drafts, and of no drafter.
        fn best(&self) -> (f64, f64) {
            let all: f64 = self.margins.iter().sum();
            let share: f64 = self
                .margins
                .iter()
                .zip(MARGINS)
                .map(|(often, (_, kept))| often / all * (kept * self.kept).min(1.0))
                .sum();
            let speed = |drafts: usize| {
                let tokens: f64 = (0..=drafts)
                    .map(|position| share.powi(i32::try_from(position).unwrap()))
                    .sum();
                1000.0 * tokens / self.mean((drafts + 1, true))
            };
            let alone = 1000.0 / self.mean((1, false));
            ((1..=MAX_DRAFTS).map(speed).fold(alone, f64::max), alone)
        }
    }

    /// A policy and the dice of its rounds.
    struct Run {
        policy: WindowPolicy,
        random: Random,
    }

    impl Run {
        fn new(seed: u64) -> Self {
            Self {
                policy: WindowPolicy::new(MAX_DRAFTS),
                random: Random::new(seed),
            }
        }

        /// One round under these conditions. Returns its drafts, its tokens and its milliseconds.
        fn round(&mut self, now: &Conditions) -> (usize, usize, f64) {
            let is_drafted = self.policy.wants_drafts(MAX_DRAFTS);
            let mut margins: Vec<f32> = Vec::new();
            if is_drafted {
                margins = (0..MAX_DRAFTS)
                    .map(|_| now.margin(self.random.uniform()))
                    .collect();
                let count = self.policy.drafts((margins.iter().copied(), MAX_DRAFTS));
                margins.truncate(count);
            }

            let kept = margins
                .iter()
                .take_while(|margin| {
                    let (_, share) = MARGINS[super::class(**margin)];
                    self.random.uniform() < share * now.kept
                })
                .count();
            let rows = margins.len() + 1;
            // The experts that miss vary from window to window by about half of their mean, the rest by a tenth.
            let experts = now.misses * float(rows) * (0.5 + self.random.uniform());
            let drafter = if is_drafted { now.drafter } else { 0.05 };
            let card = now.card.0 + now.card.1 * float(rows - 1);
            let total = drafter + experts + card * (0.9 + 0.2 * self.random.uniform());
            let time = |milliseconds: f64| Duration::from_secs_f64(milliseconds / 1000.0);
            let record = RoundRecord {
                drafts: margins.len(),
                kept,
                tokens: kept + 1,
                is_drafted,
                total: time(total),
                drafter: time(drafter),
                experts: time(experts),
                ..RoundRecord::default()
            };
            let drafts = margins.len();
            self.policy.learn((margins, &record));
            (drafts, kept + 1, total)
        }

        /// Runs rounds whose CPU time for each row goes from the last of `rounds` to the conditions' own. Returns their tokens per second as
        /// a share of those of the best fixed number of drafts, which is known for every round, and of no drafter.
        fn shares(&mut self, (now, (rounds, misses)): (&Conditions, (u32, f64))) -> (f64, f64) {
            let (mut tokens, mut best, mut alone) = (0.0, 0.0, 0.0);
            for round in 0..rounds {
                let warmth = (-f64::from(round) / 80.0).exp();
                let now = Conditions {
                    misses: now.misses + (misses - now.misses) * warmth,
                    ..*now
                };
                let (_, more, took) = self.round(&now);
                let speeds = now.best();
                tokens += float(more);
                best += speeds.0 * took / 1000.0;
                alone += speeds.1 * took / 1000.0;
            }

            (tokens / best, tokens / alone)
        }
    }

    /// A policy that ran under these conditions for a while.
    fn trained(now: Conditions) -> WindowPolicy {
        let mut run = Run::new(1);
        for _ in 0..3000 {
            run.round(&now);
        }

        run.policy
    }

    /// How many drafts with large margins it verifies.
    fn count(mut policy: WindowPolicy) -> usize {
        policy.rounds = 1;
        policy.drafts(([9.0; MAX_DRAFTS], MAX_DRAFTS))
    }

    mod speed {
        use super::{Conditions, EASY, ONE_CARD, Run};

        /// A story, an essay, JSON and code: how often each class of margins came, and the CPU's time for each row.
        fn texts() -> Vec<Conditions> {
            [
                ([312.0, 199.0, 244.0, 222.0, 98.0, 32.0], 1.0),
                ([409.0, 289.0, 334.0, 244.0, 121.0, 30.0], 0.6),
                ([294.0, 160.0, 175.0, 244.0, 755.0, 1208.0], 2.0),
                (EASY, 2.9),
            ]
            .map(|(margins, misses)| Conditions {
                margins,
                misses,
                ..ONE_CARD
            })
            .to_vec()
        }

        /// The same on two cards, where no expert is in RAM and the card's part includes the wait for the second one.
        fn on_two_cards() -> Vec<Conditions> {
            texts()
                .into_iter()
                .map(|text| Conditions {
                    misses: 0.0,
                    card: (6.0, 0.5),
                    ..text
                })
                .collect()
        }

        #[test]
        fn is_near_the_best_fixed_size_under_steady_conditions() {
            for text in texts().into_iter().chain(on_two_cards()) {
                for seed in 0..10 {
                    let mut run = Run::new(seed);
                    run.shares((&text, (300, text.misses)));
                    let (best, alone) = run.shares((&text, (4000, text.misses)));
                    assert!(
                        best > 0.97 && alone > 0.97,
                        "{text:?}: {best:.3}, {alone:.3}"
                    );
                }
            }
        }

        #[test]
        fn gets_there_within_400_rounds_after_a_cold_start_and_every_change() {
            // 400 rounds are about 4 seconds. Means over many changes, because 400 rounds of one text vary by several percent.
            for texts in [texts(), on_two_cards()] {
                let mut sums = vec![(0.0, 0.0, 0.0); texts.len()];
                for seed in 0..40 {
                    let mut run = Run::new(seed);
                    // The engine is cold: the CPU runs most experts, and the first text warms it up.
                    run.shares((&texts[2], (300, 15.0)));
                    for step in [3, 0, 2, 1, 3, 1, 0, 2, 0] {
                        let text = &texts[step];
                        let early = run.shares((text, (400, 2.0 * text.misses))).0;
                        let late = run.shares((text, (800, text.misses))).0;
                        sums[step] = (
                            sums[step].0 + early,
                            sums[step].1 + late,
                            sums[step].2 + 1.0,
                        );
                    }
                }

                for ((early, late, count), text) in sums.into_iter().zip(&texts) {
                    let (early, late) = (early / count, late / count);
                    assert!(
                        early > 0.97 && late > 0.97,
                        "{text:?}: {early:.3} in the first 400 rounds, {late:.3} after them"
                    );
                }
            }
        }

        #[test]
        fn is_never_clearly_slower_than_without_a_drafter() {
            // Drafts that hardly ever hold, from where drafting always fails to where it nearly pays.
            for kept in [0.0, 0.1, 0.3, 0.5, 0.7] {
                for misses in [0.0, 1.0, 5.0] {
                    let text = Conditions {
                        kept,
                        misses,
                        ..ONE_CARD
                    };
                    let mut run = Run::new(3);
                    run.shares((&text, (300, misses)));
                    let (_, alone) = run.shares((&text, (3000, misses)));
                    assert!(alone > 0.97, "{text:?}: {alone:.3}");
                }
            }
        }
    }

    mod wants_drafts {
        use super::{Conditions, EASY, MAX_DRAFTS, ONE_CARD, Run, WindowPolicy, trained};

        #[test]
        fn drafts_at_first_and_not_without_room() {
            let mut policy = WindowPolicy::new(MAX_DRAFTS);
            assert!(policy.wants_drafts(MAX_DRAFTS));
            assert!(!policy.wants_drafts(0));
        }

        #[test]
        fn stops_when_drafts_never_hold_and_tries_again_now_and_then() {
            let mut policy = trained(Conditions {
                kept: 0.0,
                ..ONE_CARD
            });
            let tries = (0..1600)
                .filter(|_| policy.wants_drafts(MAX_DRAFTS))
                .count();
            assert_eq!(tries, 50);
        }

        #[test]
        fn starts_again_when_they_hold() {
            let mut run = Run::new(2);
            let mut text = Conditions {
                kept: 0.0,
                ..ONE_CARD
            };
            for _ in 0..2000 {
                run.round(&text);
            }

            text = Conditions {
                margins: EASY,
                ..ONE_CARD
            };
            let drafted = (0..600).map(|_| run.round(&text).0).skip(400);
            assert!(drafted.sum::<usize>() > 200 * 3);
        }
    }

    mod drafts {
        use super::{Conditions, EASY, MAX_DRAFTS, ONE_CARD, WindowPolicy, count, trained};

        /// A card on which a row costs nothing, so that every draft that may hold is worth it.
        const FREE_ROWS: Conditions = Conditions {
            margins: EASY,
            card: (6.0, 0.0),
            misses: 0.0,
            ..ONE_CARD
        };

        #[test]
        fn never_exceeds_the_limit_or_what_there_is() {
            let mut policy = trained(FREE_ROWS);
            policy.rounds = 1;
            for limit in 0..=MAX_DRAFTS {
                assert_eq!(policy.drafts(([9.0; MAX_DRAFTS], limit)), limit);
            }

            assert_eq!(policy.drafts(([9.0; 2], MAX_DRAFTS)), 2);
            assert_eq!(policy.drafts(([], MAX_DRAFTS)), 0);
        }

        #[test]
        fn takes_more_drafts_when_rows_are_cheap_and_fewer_when_they_miss() {
            assert_eq!(count(trained(FREE_ROWS)), MAX_DRAFTS);
            let missing = |misses| {
                count(trained(Conditions {
                    margins: [0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
                    misses,
                    ..FREE_ROWS
                }))
            };
            let (few, many) = (missing(0.3), missing(4.0));
            assert!(few > many && many >= 1, "{few} and {many}");
        }

        #[test]
        fn stops_at_the_first_small_margin_if_those_do_not_hold() {
            let mut policy = trained(Conditions {
                margins: EASY,
                misses: 4.0,
                ..ONE_CARD
            });
            policy.rounds = 1;
            let margins = [9.0, 9.0, 9.0, 0.1, 9.0, 9.0, 9.0];
            assert_eq!(policy.drafts((margins, MAX_DRAFTS)), 3);
        }

        #[test]
        fn does_not_look_at_later_margins() {
            // What follows a draft depends on it, so it must not decide whether the draft is verified.
            let policy = trained(Conditions {
                margins: EASY,
                ..ONE_CARD
            });
            for prefix in 0..MAX_DRAFTS {
                let mut counts = Vec::new();
                for later in [0.1, 9.0] {
                    let mut margins = [9.0; MAX_DRAFTS];
                    margins[prefix + 1..].fill(later);
                    counts.push(policy.clone().drafts((margins, MAX_DRAFTS)).min(prefix + 1));
                }

                assert_eq!(counts[0], counts[1], "draft {prefix}");
            }
        }

        #[test]
        fn counts_on_no_more_drafts_than_the_drafter_makes() {
            // With 3 drafts at most, nothing after the third can pay for the ones before it.
            let mut policy = WindowPolicy::new(3);
            assert!(policy.wants_drafts(MAX_DRAFTS));
            assert!(policy.drafts(([9.0; MAX_DRAFTS], MAX_DRAFTS)) <= 3);
        }

        #[test]
        fn runs_the_longest_window_now_and_then_while_drafting_pays() {
            let mut policy = trained(Conditions {
                margins: EASY,
                ..ONE_CARD
            });
            policy.rounds = 0;
            let longest = (0..640)
                .filter(|_| {
                    policy.wants_drafts(MAX_DRAFTS)
                        && policy.drafts(([0.1; MAX_DRAFTS], MAX_DRAFTS)) == MAX_DRAFTS
                })
                .count();
            assert_eq!(longest, 10);
        }

        #[test]
        fn starts_with_a_guess() {
            let mut policy = WindowPolicy::new(MAX_DRAFTS);
            assert!(policy.wants_drafts(MAX_DRAFTS));
            assert!(policy.drafts(([2.0; MAX_DRAFTS], MAX_DRAFTS)) > 1);
        }
    }

    mod learn {
        use super::{Duration, MAX_DRAFTS, RoundRecord, WindowPolicy};

        #[test]
        fn counts_only_drafts_that_were_judged() {
            let mut policy = WindowPolicy::new(MAX_DRAFTS);
            let round = RoundRecord {
                drafts: 5,
                kept: 2,
                tokens: 3,
                is_drafted: true,
                total: Duration::from_millis(10),
                ..RoundRecord::default()
            };
            policy.learn(([1.0; 5], &round));
            let judged: Vec<f64> = policy.by_position.iter().map(|rate| rate.judged).collect();
            assert_eq!(judged, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
            assert!((policy.by_position[1].kept - 1.0).abs() < 1e-12);
            assert!(policy.by_position[2].kept.abs() < 1e-12);
        }

        #[test]
        fn splits_the_time_of_a_round_and_finds_each_part() {
            let mut policy = WindowPolicy::new(MAX_DRAFTS);
            let milliseconds = |value: f64| Duration::from_secs_f64(value / 1000.0);
            for round in 0..2000usize {
                let drafts = round % 8;
                let rows = super::float(drafts + 1);
                let record = RoundRecord {
                    drafts,
                    is_drafted: drafts > 0,
                    drafter: milliseconds(if drafts > 0 { 1.5 } else { 0.0 }),
                    experts: milliseconds(2.0 * rows),
                    total: milliseconds(
                        if drafts > 0 { 1.5 } else { 0.0 } + 2.0 * rows + 5.0 + 0.5 * rows,
                    ),
                    ..RoundRecord::default()
                };
                policy.learn((std::iter::empty(), &record));
            }

            for drafts in [0, 3, 7] {
                let expected = 0.0015 + 0.005 + 0.0025 * super::float(drafts + 1);
                let found = policy.times.round(drafts);
                assert!((found / expected - 1.0).abs() < 0.02, "{drafts}: {found}");
            }

            assert!((policy.times.window(1) / 0.0075 - 1.0).abs() < 0.02);
        }
    }
}
