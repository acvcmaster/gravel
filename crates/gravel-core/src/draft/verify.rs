//! Which drafted tokens are kept, and what replaces the first that is not. See "Verifying" in `docs/spec/drafting.md`.

use gravel_kernels::head::SupportLayout;

/// Random numbers for drafts and their verification: `SplitMix64`.
#[derive(Clone, Copy, Debug)]
pub struct Random(u64);

impl Random {
    /// Starts a sequence of numbers. The same seed gives the same ones.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next number in `[0, 1)`, with 53 bits.
    #[expect(
        clippy::cast_precision_loss,
        reason = "53 bits fit the mantissa exactly"
    )]
    pub fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((mixed ^ (mixed >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Probabilities of some tokens, which add up to 1. Every other token has none.
#[derive(Clone, Debug, PartialEq)]
pub struct Distribution(Vec<(u32, f64)>);

impl Distribution {
    /// Normalizes weights. Returns `None` if one is negative or not finite, or if they add up to nothing.
    #[must_use]
    pub fn new(mut weights: Vec<(u32, f64)>) -> Option<Self> {
        let valid = weights
            .iter()
            .all(|(_, weight)| weight.is_finite() && *weight >= 0.0);
        let total: f64 = weights.iter().map(|(_, weight)| weight).sum();
        if !valid || total <= 0.0 || !total.is_finite() {
            return None;
        }

        for (_, weight) in &mut weights {
            *weight /= total;
        }

        Some(Self(weights))
    }

    /// All probability on one token.
    #[must_use]
    pub fn certain(token: u32) -> Self {
        Self(vec![(token, 1.0)])
    }

    /// Reads what the selection kernel reports for a row. Returns `None` if the row's logits were not finite.
    #[must_use]
    pub fn from_support(words: &[u32]) -> Option<Self> {
        let kept = *words.first()? as usize;
        let ids = words.get(SupportLayout::IDS..)?;
        let probabilities = words.get(SupportLayout::PROBABILITIES..)?;
        Self::new(
            ids.iter()
                .zip(probabilities)
                .take(kept.min(SupportLayout::RANKS))
                .map(|(id, bits)| (*id, f64::from(f32::from_bits(*bits))))
                .collect(),
        )
    }

    /// The probability of a token.
    #[must_use]
    pub fn of(&self, token: u32) -> f64 {
        self.0
            .iter()
            .find(|(id, _)| *id == token)
            .map_or(0.0, |(_, probability)| *probability)
    }

    /// Draws a token.
    pub fn sample(&self, random: &mut Random) -> u32 {
        let target = random.uniform();
        let mut reached = 0.0;
        let chosen = self.0.iter().find(|(_, probability)| {
            reached += probability;
            target < reached
        });
        // Rounding can leave the sum just below the target. Then it is the last token that can occur.
        chosen
            .or_else(|| self.0.iter().rfind(|(_, probability)| *probability > 0.0))
            .map_or(0, |(id, _)| *id)
    }

    /// What is left of this distribution where it exceeds another, normalized, or `None` if nothing is.
    fn excess_over(&self, other: &Self) -> Option<Self> {
        Self::new(
            self.0
                .iter()
                .map(|(id, probability)| (*id, (probability - other.of(*id)).max(0.0)))
                .collect(),
        )
    }
}

/// One drafted token.
#[derive(Clone, Debug, PartialEq)]
pub struct Draft {
    /// The token.
    pub token: u32,
    /// What it was drawn from.
    pub from: Distribution,
    /// The gap between the two best scores it was drawn from. It depends on the tokens before it, but not on this one.
    pub margin: f32,
}

/// What the target says about one draft.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    /// It stays.
    Keep,
    /// This token takes its place, and everything after it goes.
    Replace(u32),
}

/// Keeps a draft or replaces it, so that the result is distributed as `target`.
fn judge((target, draft, random): (&Distribution, &Draft, &mut Random)) -> Verdict {
    let (wanted, drafted) = (target.of(draft.token), draft.from.of(draft.token));
    if random.uniform() * drafted < wanted {
        return Verdict::Keep;
    }

    // Nothing is left only if the two are equal, and then rejecting was a matter of rounding.
    let rest = target.excess_over(&draft.from);
    Verdict::Replace(rest.as_ref().unwrap_or(target).sample(random))
}

/// The tokens that follow the anchor, at least one: the drafts that were kept, then one of the target's own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verified {
    /// The tokens.
    pub tokens: Vec<u32>,
    /// How many of them were drafts.
    pub kept: usize,
}

/// Verifies drafts by the target's best tokens: `chosen[i]` is the one after row `i`, so there is one more than drafts.
#[must_use]
pub fn greedy((drafts, chosen): (&[Draft], &[u32])) -> Verified {
    let kept = drafts
        .iter()
        .zip(chosen)
        .take_while(|(draft, chosen)| draft.token == **chosen)
        .count();
    Verified {
        tokens: chosen[..chosen.len().min(kept + 1)].to_vec(),
        kept,
    }
}

/// Verifies drafts by the target's distributions: `targets[i]` is the one after row `i`, so there is one more than drafts.
pub fn sampled((drafts, targets, random): (&[Draft], &[Distribution], &mut Random)) -> Verified {
    let mut tokens = Vec::with_capacity(targets.len());
    for (draft, target) in drafts.iter().zip(targets) {
        match judge((target, draft, random)) {
            Verdict::Keep => tokens.push(draft.token),
            Verdict::Replace(token) => {
                let kept = tokens.len();
                tokens.push(token);
                return Verified { tokens, kept };
            }
        }
    }

    let kept = tokens.len();
    if let Some(target) = targets.get(kept) {
        tokens.push(target.sample(random));
    }

    Verified { tokens, kept }
}

#[cfg(test)]
mod tests {
    use super::{Distribution, Draft, Random};

    /// A small language model: the distribution of the next token depends on the last one.
    fn model((last, sharpness): (u32, f64)) -> Distribution {
        let weights = (0..5u32)
            .map(|token| {
                let distance = f64::from((token + 5 - (last * 2 + 1) % 5) % 5);
                (token, (-distance * sharpness).exp())
            })
            .collect();
        Distribution::new(weights).unwrap()
    }

    /// Drafts from a model of its own, whose sharpness may differ from the target's.
    fn drafts((last, count, sharpness, random): (u32, usize, f64, &mut Random)) -> Vec<Draft> {
        let mut before = last;
        (0..count)
            .map(|_| {
                let from = model((before, sharpness));
                before = from.sample(random);
                Draft {
                    token: before,
                    from,
                    margin: 0.0,
                }
            })
            .collect()
    }

    mod distribution {
        use super::Distribution;

        #[test]
        fn refuses_weights_that_cannot_be_probabilities() {
            assert!(Distribution::new(vec![(1, 0.0)]).is_none());
            assert!(Distribution::new(vec![(1, -1.0), (2, 3.0)]).is_none());
            assert!(Distribution::new(vec![(1, f64::NAN)]).is_none());
            let half = Distribution::new(vec![(1, 2.0), (2, 2.0)]).unwrap();
            assert!((half.of(1) - 0.5).abs() < 1e-12 && half.of(3).abs() < 1e-12);
        }
    }

    mod from_support {
        use super::Distribution;
        use gravel_kernels::head::SupportLayout;

        #[test]
        fn reads_only_the_ranks_that_are_kept() {
            let mut words = vec![0u32; SupportLayout::WORDS];
            words[0] = 2;
            words[SupportLayout::IDS..][..3].copy_from_slice(&[7, 8, 9]);
            for (rank, value) in [0.75f32, 0.25, 0.5].iter().enumerate() {
                words[SupportLayout::PROBABILITIES + rank] = value.to_bits();
            }

            let found = Distribution::from_support(&words).unwrap();
            assert_eq!(found, Distribution::new(vec![(7, 3.0), (8, 1.0)]).unwrap());
            words[0] = 0;
            assert!(Distribution::from_support(&words).is_none());
        }
    }

    mod greedy {
        use super::super::greedy;
        use super::{Distribution, Draft};

        #[test]
        fn keeps_the_equal_prefix_and_adds_the_targets_token() {
            let draft = |token| Draft {
                token,
                from: Distribution::certain(token),
                margin: 0.0,
            };
            let drafts = [draft(1), draft(2), draft(3)];
            let case = |chosen: [u32; 4]| {
                let verified = greedy((&drafts, &chosen));
                (verified.tokens, verified.kept)
            };
            assert_eq!(case([1, 2, 3, 4]), (vec![1, 2, 3, 4], 3));
            assert_eq!(case([1, 9, 3, 4]), (vec![1, 9], 1));
            assert_eq!(case([9, 2, 3, 4]), (vec![9], 0));
            assert_eq!(greedy((&[], &[5])).tokens, [5]);
        }
    }

    mod sampled {
        use super::super::sampled;
        use super::{Distribution, Draft, Random, drafts, model};

        /// Generates `length` tokens after 0 in rounds. `size` decides how many of a round's drafts are verified.
        fn generate<F: Fn(&[Draft]) -> usize>(
            (length, sharpness, random): (usize, f64, &mut Random),
            size: F,
        ) -> Vec<u32> {
            let mut tokens = vec![0];
            while tokens.len() <= length {
                let last = tokens[tokens.len() - 1];
                let mut proposal = drafts((last, 4, sharpness, random));
                proposal.truncate(size(&proposal));
                let targets: Vec<Distribution> = std::iter::once(last)
                    .chain(proposal.iter().map(|draft| draft.token))
                    .map(|token| model((token, 0.7)))
                    .collect();
                tokens.extend(sampled((&proposal, &targets, random)).tokens);
            }

            tokens[1..=length].to_vec()
        }

        /// The place of 3 tokens among all sequences of them.
        fn place(tokens: &[u32]) -> usize {
            tokens
                .iter()
                .fold(0, |place, token| place * 5 + *token as usize)
        }

        /// The chi-squared statistic of these counts against the model's own probabilities of every sequence of 3 tokens,
        /// which has 124 degrees of freedom.
        fn chi_squared((counts, runs): (&[u32], u32)) -> f64 {
            (0..125u32)
                .map(|index| {
                    let (a, b, c) = (index / 25, index / 5 % 5, index % 5);
                    let chance =
                        model((0, 0.7)).of(a) * model((a, 0.7)).of(b) * model((b, 0.7)).of(c);
                    let expected = chance * f64::from(runs);
                    (f64::from(counts[index as usize]) - expected).powi(2) / expected
                })
                .sum()
        }

        /// The statistic of many sequences.
        fn statistic<F: Fn(&[Draft]) -> usize>(
            (runs, sharpness, seed): (u32, f64, u64),
            size: F,
        ) -> f64 {
            let mut random = Random::new(seed);
            let mut counts = vec![0u32; 125];
            for _ in 0..runs {
                counts[place(&generate((3, sharpness, &mut random), &size))] += 1;
            }

            chi_squared((&counts, runs))
        }

        /// The 99.99% point of chi-squared with 124 degrees of freedom.
        const LIMIT: f64 = 190.0;
        /// Sequences per case.
        const RUNS: u32 = 400_000;

        #[test]
        fn keeps_the_distribution_whatever_the_drafter_and_the_window() {
            // A drafter that is equal to the model, flatter, sharper, and one that prefers what the model avoids.
            for (seed, sharpness) in [(1, 0.7), (2, 0.1), (3, 2.0), (4, -0.7)] {
                for verified in [1, 2, 4] {
                    let found = statistic((RUNS, sharpness, seed), |_| verified);
                    assert!(
                        found < LIMIT,
                        "sharpness {sharpness}, {verified} drafts: {found}"
                    );
                }
            }
        }

        #[test]
        fn keeps_it_when_the_window_depends_on_the_distributions_before_each_draft() {
            let size = |drafts: &[Draft]| {
                drafts
                    .iter()
                    .take_while(|draft| draft.from.of(1) < 0.3)
                    .count()
            };
            let found = statistic((RUNS, 0.1, 5), size);
            assert!(found < LIMIT, "{found}");
        }

        #[test]
        fn the_test_notices_a_window_that_looks_at_the_draft_itself() {
            // Wrong on purpose: it stops before a token it does not like. See the counterexample in the specification.
            let size =
                |drafts: &[Draft]| drafts.iter().take_while(|draft| draft.token != 1).count();
            let found = statistic((RUNS, 0.7, 6), size);
            assert!(found > 10.0 * LIMIT, "{found}");
        }

        #[test]
        fn the_test_notices_two_percent_of_wrong_tokens() {
            // The power of the test: the same statistic when a share of the first tokens is always 1, whatever the model says.
            let contaminated = |(share, seed): (f64, u64)| {
                let mut random = Random::new(seed);
                let mut counts = vec![0u32; 125];
                for _ in 0..RUNS {
                    let mut tokens = generate((3, 0.1, &mut random), |_| 4);
                    if random.uniform() < share {
                        tokens[0] = 1;
                        tokens[1] = model((1, 0.7)).sample(&mut random);
                        tokens[2] = model((tokens[1], 0.7)).sample(&mut random);
                    }

                    counts[place(&tokens)] += 1;
                }

                chi_squared((&counts, RUNS))
            };
            for seed in 10..15 {
                let found = contaminated((0.02, seed));
                assert!(found > LIMIT, "seed {seed}: {found}");
            }
        }
    }
}
