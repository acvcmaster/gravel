//! How many drafts a window verifies: the number with the most expected tokens per second.
//!
//! Two things are learned while the engine runs: how often a draft is kept, by its position and by the margin it was
//! drawn with, and how long a round takes, by the number of rows. Nothing here was tuned.
//!
//! # What the decision may see
//!
//! Whether draft `i` is verified may depend on the margins up to `i`, which do not depend on that draft, but not on later
//! ones, which do. Otherwise sampled text would no longer have the model's distribution: see `docs/spec/drafting.md`. So
//! [`WindowPolicy::drafts`] goes from the first draft on and uses averages for what it must not see.

use super::MAX_DRAFTS;

/// Where a margin belongs: below the first of these, below the second and so on, or above all. In logits.
const MARGIN_STEPS: [f32; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];
/// Classes of margins.
const CLASSES: usize = MARGIN_STEPS.len() + 1;
/// How many rounds back the acceptance counts reach, about.
const MEMORY: f64 = 400.0;
/// How many drafts the first guess of an acceptance counts as.
const PRIOR_WEIGHT: f64 = 4.0;
/// The first guess.
const PRIOR: f64 = 0.7;
/// The weight of a new time in the average.
const TIME_WEIGHT: f64 = 0.1;
/// What a row adds to the time of a round of 1 row, as a share of it, until it was measured.
const ROW_COST: f64 = 0.1;
/// Every so many rounds the longest window runs, so that every size and position keeps being measured.
const EXPLORE_EVERY: u64 = 64;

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
    /// The average seconds of a round, by its rows less one.
    seconds: [Option<f64>; MAX_DRAFTS + 1],
    /// Rounds decided.
    rounds: u64,
}

impl Default for WindowPolicy {
    fn default() -> Self {
        Self {
            by_margin: Default::default(),
            by_position: Default::default(),
            seconds: [None; MAX_DRAFTS + 1],
            rounds: 0,
        }
    }
}

/// A row count as a number.
#[expect(clippy::cast_precision_loss, reason = "at most 8 rows")]
fn float(rows: usize) -> f64 {
    rows as f64
}

impl WindowPolicy {
    /// The share of drafts kept at a position, of those whose predecessors were.
    fn position_share(&self, position: usize) -> f64 {
        self.by_position[position].share(PRIOR)
    }

    /// The same for drafts with this margin.
    fn margin_share(&self, (position, margin): (usize, f32)) -> f64 {
        self.by_margin[position][class(margin)].share(self.position_share(position))
    }

    /// The expected seconds of a round with this many drafts: measured, or scaled from the nearest size that was.
    fn round_seconds(&self, drafts: usize) -> f64 {
        let cost = |drafts: usize| 1.0 + ROW_COST * float(drafts);
        let nearest = (0..=MAX_DRAFTS)
            .filter_map(|size| Some((size.abs_diff(drafts), size, self.seconds[size]?)))
            .min_by_key(|(distance, ..)| *distance);
        match nearest {
            Some((_, size, seconds)) => seconds * cost(drafts) / cost(size),
            None => cost(drafts),
        }
    }

    /// Whether a draft should be verified after those before it, of which `survival` is the chance that all are kept and
    /// `expected` the tokens they give.
    fn extends(&self, (position, limit, known, survival): (usize, usize, f64, f64)) -> bool {
        let now = known / self.round_seconds(position);
        let mut expected = known;
        let mut chance = survival;
        (position..limit).any(|last| {
            if last > position {
                chance *= self.position_share(last);
            }

            expected += chance;
            expected / self.round_seconds(last + 1) > now
        })
    }

    /// How many of the drafts with these margins to verify, at most `limit`.
    pub fn drafts<I: IntoIterator<Item = f32>>(&mut self, (margins, limit): (I, usize)) -> usize {
        self.rounds += 1;
        let limit = limit.min(MAX_DRAFTS);
        let is_exploring = self.rounds.is_multiple_of(EXPLORE_EVERY);
        // The target's own token always comes.
        let mut expected = 1.0;
        let mut survival = 1.0;
        let mut count = 0;
        for margin in margins.into_iter().take(limit) {
            survival *= self.margin_share((count, margin));
            if !is_exploring && !self.extends((count, limit, expected, survival)) {
                break;
            }

            expected += survival;
            count += 1;
        }

        count
    }

    /// Learns from a round: the margins of the drafts it verified, how many were kept and how long it took.
    pub fn learn<I: IntoIterator<Item = f32>>(
        &mut self,
        (margins, kept, seconds): (I, usize, f64),
    ) {
        let mut drafts = 0;
        for (position, margin) in margins.into_iter().enumerate().take(MAX_DRAFTS) {
            drafts = position + 1;
            // A draft after a rejected one was never judged.
            if position <= kept {
                let is_kept = position < kept;
                self.by_position[position].add(is_kept);
                self.by_margin[position][class(margin)].add(is_kept);
            }
        }

        let average = &mut self.seconds[drafts];
        *average =
            Some(average.map_or(seconds, |before| before + TIME_WEIGHT * (seconds - before)));
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_DRAFTS, WindowPolicy};

    /// A policy that saw every size and these shares of kept drafts for small and large margins.
    fn trained((small, large, row_cost): (f64, f64, f64)) -> WindowPolicy {
        let mut policy = WindowPolicy::default();
        let mut random = super::super::verify::Random::new(1);
        for round in 0..6000usize {
            let margins: Vec<f32> = (0..round % (MAX_DRAFTS + 1))
                .map(|_| if random.uniform() < 0.5 { 0.1 } else { 9.0 })
                .collect();
            let kept = margins
                .iter()
                .take_while(|margin| random.uniform() < if **margin < 1.0 { small } else { large })
                .count();
            let seconds = 0.006 * (1.0 + row_cost * super::float(margins.len()));
            policy.learn((margins, kept, seconds));
        }

        policy
    }

    mod drafts {
        use super::{MAX_DRAFTS, WindowPolicy, trained};

        #[test]
        fn never_exceeds_the_limit_or_what_there_is() {
            let mut policy = trained((1.0, 1.0, 0.0));
            for limit in 0..=MAX_DRAFTS {
                assert_eq!(policy.drafts(([9.0; MAX_DRAFTS], limit)), limit);
            }

            assert_eq!(policy.drafts(([9.0; 2], MAX_DRAFTS)), 2);
            assert_eq!(policy.drafts(([], MAX_DRAFTS)), 0);
        }

        #[test]
        fn verifies_everything_when_drafts_hold_and_nothing_when_they_never_do() {
            assert_eq!(
                trained((0.95, 0.95, 0.1)).drafts(([9.0; MAX_DRAFTS], MAX_DRAFTS)),
                MAX_DRAFTS
            );
            assert_eq!(
                trained((0.01, 0.01, 0.5)).drafts(([9.0; MAX_DRAFTS], MAX_DRAFTS)),
                0
            );
        }

        #[test]
        fn stops_at_the_first_small_margin_if_those_do_not_hold() {
            let mut policy = trained((0.02, 0.98, 0.15));
            let margins = [9.0, 9.0, 9.0, 0.1, 9.0, 9.0, 9.0];
            assert_eq!(policy.drafts((margins, MAX_DRAFTS)), 3);
        }

        #[test]
        fn does_not_look_at_later_margins() {
            // What follows a draft depends on it, so it must not decide whether the draft is verified.
            let policy = trained((0.3, 0.97, 0.2));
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
        fn runs_the_longest_window_now_and_then() {
            let mut policy = trained((0.01, 0.01, 0.5));
            let longest = (0..640)
                .filter(|_| policy.drafts(([0.1; MAX_DRAFTS], MAX_DRAFTS)) == MAX_DRAFTS)
                .count();
            assert_eq!(longest, 10);
        }

        #[test]
        fn starts_with_a_guess() {
            assert!(WindowPolicy::default().drafts(([2.0; MAX_DRAFTS], MAX_DRAFTS)) > 1);
        }
    }

    mod learn {
        use super::WindowPolicy;

        #[test]
        fn counts_only_drafts_that_were_judged() {
            let mut policy = WindowPolicy::default();
            policy.learn(([1.0; 5], 2, 0.01));
            let judged: Vec<f64> = policy.by_position.iter().map(|rate| rate.judged).collect();
            assert_eq!(judged, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
            assert!((policy.by_position[1].kept - 1.0).abs() < 1e-12);
            assert!(policy.by_position[2].kept.abs() < 1e-12);
            assert!(policy.seconds[5].is_some() && policy.seconds[4].is_none());
        }
    }
}
