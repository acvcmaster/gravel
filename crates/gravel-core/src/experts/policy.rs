//! Which experts deserve a slot, judged from the routes of past windows.
//!
//! A [`Heat`] gives every expert a score, and only the order of scores matters. Time is counted in
//! window rows, so a window of 8 rows ages the past as much as 8 windows of 1.

use super::ExpertId;
use gravel_model::geometry::EXPERTS_TOTAL;

/// The growth at which decayed counts are scaled back, well inside `f64`.
const RESCALE_AT: f64 = 1e100;

/// How experts are scored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Policy {
    /// By the last use alone.
    Lru,
    /// By a count of uses that halves every `half_life` rows.
    Decayed {
        /// Rows after which a use counts half.
        half_life: f64,
    },
    /// By the sum of a fast and a slow decayed count, the slow one weighted.
    Mixed {
        /// Half-life of the fast count, in rows.
        fast: f64,
        /// Half-life of the slow count, in rows.
        slow: f64,
        /// What a slow count is worth against a fast one.
        slow_weight: f64,
    },
}

impl Policy {
    /// The policy to start from. It comes from replaying 1,024 tokens of prose and 2,560 of code one after the
    /// other, in both orders, so that each change of text counts too. Judged by the experts left to the host,
    /// with 8-row windows it is the best of the half-lives from 16 to 256 rows on the 5070 and 3.4% from the best
    /// on the 5060 Ti. With single rows it is 8.6% and 1.0% from the best, which is 32. Two texts do not settle
    /// it. See `examples/policy_replay.rs`.
    pub const DEFAULT: Self = Self::Decayed { half_life: 64.0 };
}

/// A count per expert that halves over time. Instead of shrinking every count, later uses weigh more.
#[derive(Clone, Debug)]
struct Decay {
    /// The counts, in units of `gain`.
    counts: Vec<f64>,
    /// What a use weighs now.
    gain: f64,
    /// The half-life in rows.
    half_life: f64,
}

impl Decay {
    /// No uses.
    fn new(half_life: f64) -> Self {
        Self {
            counts: vec![0.0; EXPERTS_TOTAL],
            gain: 1.0,
            half_life,
        }
    }

    /// Lets time pass.
    fn advance(&mut self, rows: usize) {
        #[allow(
            clippy::cast_precision_loss,
            reason = "a window has at most 1,024 rows"
        )]
        let rows = rows as f64;
        self.gain *= (rows / self.half_life).exp2();
        if self.gain > RESCALE_AT {
            let inverse = self.gain.recip();
            self.counts.iter_mut().for_each(|count| *count *= inverse);
            self.gain = 1.0;
        }
    }

    /// Counts one use.
    fn add(&mut self, id: ExpertId) {
        self.counts[id.index()] += self.gain;
    }

    /// The count as of now.
    fn now(&self, id: ExpertId) -> f64 {
        self.counts[id.index()] / self.gain
    }
}

/// The state behind a [`Policy`].
#[derive(Clone, Debug)]
enum State {
    /// The row clock at each expert's last use.
    Lru(Vec<f64>),
    /// One decayed count.
    Decayed(Decay),
    /// Two decayed counts and the weight of the second.
    Mixed([Decay; 2], f64),
}

/// Scores of every expert under one policy.
#[derive(Clone, Debug)]
pub struct Heat {
    /// The policy's state.
    state: State,
    /// Rows seen, starting at 1 so that a used expert always beats an unused one.
    clock: f64,
    /// The experts that the card above holds, by index, or empty if there is no such card.
    above: Vec<bool>,
}

impl Heat {
    /// Starts with no history.
    #[must_use]
    pub fn new(policy: Policy) -> Self {
        let state = match policy {
            Policy::Lru => State::Lru(vec![0.0; EXPERTS_TOTAL]),
            Policy::Decayed { half_life } => State::Decayed(Decay::new(half_life)),
            Policy::Mixed {
                fast,
                slow,
                slow_weight,
            } => State::Mixed([Decay::new(fast), Decay::new(slow)], slow_weight),
        };
        Self {
            state,
            clock: 1.0,
            above: Vec::new(),
        }
    }

    /// Tells which experts the card above holds. They are worth less here than any other, because they run there.
    /// Returns those that it held before and does not any more.
    pub fn set_above(&mut self, above: Vec<bool>) -> Vec<ExpertId> {
        let before = std::mem::replace(&mut self.above, above);
        ExpertId::all()
            .filter(|id| before.get(id.index()) == Some(&true) && !self.is_above(*id))
            .collect()
    }

    /// Whether the card above holds an expert.
    #[must_use]
    pub fn is_above(&self, id: ExpertId) -> bool {
        self.above.get(id.index()) == Some(&true)
    }

    /// Gives every expert of an initial placement a score far below one use, higher for the more wanted. Until
    /// they are used, the least wanted are then evicted first, and any expert that was used beats them.
    #[must_use]
    pub fn with_order(mut self, order: &[ExpertId]) -> Self {
        #[allow(clippy::cast_precision_loss, reason = "there are 10,240 experts")]
        let step = 1e-3 / order.len().max(1) as f64;
        let mut score = 1e-3;
        for id in order {
            match &mut self.state {
                State::Lru(last) => last[id.index()] = score,
                State::Decayed(decay) | State::Mixed([decay, _], _) => {
                    decay.counts[id.index()] = score;
                }
            }

            score -= step;
        }

        self
    }

    /// Forgets the uses of some experts, so that they rank below every expert that was used or placed.
    pub fn forget(&mut self, ids: &[ExpertId]) {
        for id in ids {
            match &mut self.state {
                State::Lru(last) => last[id.index()] = -1.0,
                State::Decayed(decay) => decay.counts[id.index()] = -1.0,
                State::Mixed(decays, _) => decays
                    .iter_mut()
                    .for_each(|decay| decay.counts[id.index()] = -1.0),
            }
        }
    }

    /// Lets a window of `rows` rows pass. Call it before counting that window's uses.
    pub fn advance(&mut self, rows: usize) {
        #[allow(
            clippy::cast_precision_loss,
            reason = "a window has at most 1,024 rows"
        )]
        let passed = rows as f64;
        self.clock += passed;
        match &mut self.state {
            State::Lru(_) => {}
            State::Decayed(decay) => decay.advance(rows),
            State::Mixed(decays, _) => decays.iter_mut().for_each(|decay| decay.advance(rows)),
        }
    }

    /// Counts one row's use of an expert.
    pub fn touch(&mut self, id: ExpertId) {
        match &mut self.state {
            State::Lru(last) => last[id.index()] = self.clock,
            State::Decayed(decay) => decay.add(id),
            State::Mixed(decays, _) => decays.iter_mut().for_each(|decay| decay.add(id)),
        }
    }

    /// The expert's score now. Higher deserves a slot more.
    #[must_use]
    pub fn score(&self, id: ExpertId) -> f64 {
        if self.is_above(id) {
            return -1.0;
        }

        match &self.state {
            State::Lru(last) => last[id.index()],
            State::Decayed(decay) => decay.now(id),
            State::Mixed(decays, slow_weight) => {
                decays[0].now(id) + slow_weight * decays[1].now(id)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Heat, Policy};
    use crate::experts::ExpertId;

    /// Expert `index` of layer 0.
    fn id(index: usize) -> ExpertId {
        ExpertId::new((0, index)).unwrap()
    }

    mod heat {
        use super::{Heat, Policy, id};

        #[test]
        fn lru_orders_by_the_last_use_only() {
            let mut heat = Heat::new(Policy::Lru);
            for _ in 0..5 {
                heat.advance(1);
                heat.touch(id(1));
            }

            heat.advance(1);
            heat.touch(id(2));
            assert!(heat.score(id(2)) > heat.score(id(1)));
            assert!(heat.score(id(1)) > heat.score(id(3)));
        }

        #[test]
        fn a_decayed_use_is_worth_half_after_the_half_life() {
            let mut heat = Heat::new(Policy::Decayed { half_life: 64.0 });
            heat.touch(id(1));
            for _ in 0..8 {
                heat.advance(8);
            }

            assert!((heat.score(id(1)) - 0.5).abs() < 1e-12);
        }

        #[test]
        fn an_order_ranks_unused_experts_below_any_used_one() {
            for policy in [Policy::Lru, Policy::DEFAULT] {
                let mut heat = Heat::new(policy).with_order(&[id(5), id(3)]);
                heat.advance(8);
                heat.touch(id(9));
                assert!(heat.score(id(9)) > heat.score(id(5)));
                assert!(heat.score(id(5)) > heat.score(id(3)));
                assert!(heat.score(id(3)) > heat.score(id(4)));
            }
        }

        #[test]
        fn an_expert_of_the_card_above_is_worth_less_than_an_unused_one() {
            let mut heat = Heat::new(Policy::DEFAULT);
            let holds = |index: usize| {
                let mut above = vec![false; 10_240];
                above[index] = true;
                above
            };
            heat.touch(id(1));
            assert_eq!(heat.set_above(holds(1)), []);
            assert!(heat.score(id(1)) < heat.score(id(2)));
            assert_eq!(heat.set_above(holds(2)), [id(1)]);
            assert!(heat.score(id(1)) > heat.score(id(3)));
        }

        #[test]
        fn decayed_counts_survive_rescaling() {
            let mut heat = Heat::new(Policy::Decayed { half_life: 1.0 });
            let mut steady = 0.0;
            for _ in 0..5000 {
                heat.advance(1);
                heat.touch(id(1));
                steady = heat.score(id(1));
            }

            // 1 + 1/2 + 1/4 + ...
            assert!((steady - 2.0).abs() < 1e-9, "{steady}");
        }

        #[test]
        fn mixed_lets_a_long_habit_beat_one_recent_use() {
            let policy = Policy::Mixed {
                fast: 8.0,
                slow: 1000.0,
                slow_weight: 0.5,
            };
            let mut heat = Heat::new(policy);
            for _ in 0..50 {
                heat.advance(1);
                heat.touch(id(1));
            }

            heat.advance(100);
            heat.touch(id(2));
            assert!(heat.score(id(1)) > heat.score(id(2)));
        }
    }
}
