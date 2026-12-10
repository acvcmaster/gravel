//! Harmless variations of the reference, to measure how far apart two correct runs can be.
//!
//! Real kernels add numbers in another order, or round less often, than this reference does. Each
//! option here makes one such change, and nothing else. All are off by default, and then the
//! reference gives the same bits as without this module. `docs/plan.md`, "KLD baseline for
//! rounding noise", says what they are for.
//!
//! The options apply to whatever runs on the current thread between [`Variation::enter`] and the
//! end of its guard, so that the blocks' interfaces don't have to carry them.

use std::cell::Cell;

/// Which harmless changes are active.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent switches that are also used in combination"
)]
pub struct Variation {
    /// Seeds every choice below. Two runs with one seed give the same bits.
    pub seed: u64,
    /// Chooses at random among experts, and among indexer groups, that tie at the top-k cut,
    /// instead of taking the lowest index.
    pub tied_choices: bool,
    /// Adds inner products in fp32 instead of `f64`, in 16 lanes from a random starting term, and
    /// computes softmaxes in fp32. Covers linear layers, norms, attention scores and reads, and the
    /// GDN rule. Convolutions and means over 4 terms keep their `f64` sums.
    pub dot_order: bool,
    /// Adds the experts' outputs in a random order instead of by index. It still rounds each time.
    pub expert_order: bool,
    /// Splits the experts at random over two tiers, each of which adds `weight * output` in fp32
    /// without rounding. Then adds the two sums and the shared expert, and rounds once, as
    /// `docs/spec/decode-contract.md` describes. The outputs of `down` are not rounded either.
    pub partial_sums: bool,
}

thread_local! {
    /// The variation of the code running on this thread.
    static CURRENT: Cell<Variation> = const { Cell::new(Variation {
        seed: 0,
        tied_choices: false,
        dot_order: false,
        expert_order: false,
        partial_sums: false,
    }) };
}

/// Restores the previous variation when dropped.
#[derive(Debug)]
#[must_use]
pub struct Guard(Variation);

impl Drop for Guard {
    fn drop(&mut self) {
        CURRENT.set(self.0);
    }
}

impl Variation {
    /// Makes this the current thread's variation until the guard is dropped.
    pub fn enter(self) -> Guard {
        Guard(CURRENT.replace(self))
    }

    /// The current thread's variation.
    #[must_use]
    pub fn current() -> Self {
        CURRENT.get()
    }

    /// A random number that depends only on the seed and on `context`.
    #[must_use]
    pub fn random<I: IntoIterator<Item = u64>>(&self, context: I) -> u64 {
        context
            .into_iter()
            .fold(mix(self.seed), |state, value| mix(state ^ value))
    }

    /// Shuffles `items`, depending only on the seed and on `context`.
    pub fn shuffle<T>(&self, (items, context): (&mut [T], u64)) {
        for last in (1..items.len()).rev() {
            let bound = last as u64 + 1;
            let random = self.random([context, last as u64]);
            items.swap(last, usize::try_from(random % bound).unwrap_or(0));
        }
    }

    /// Takes the `count` first items of `ranked`, which is sorted from best to worst. If the last
    /// one ties with items after it, the choice among the tied ones is random under
    /// [`Variation::tied_choices`], and otherwise keeps the given order.
    pub fn take_best<T, F: Fn(&T, &T) -> bool>(
        &self,
        (ranked, count, context, tie): (&mut Vec<T>, usize, u64, F),
    ) {
        if self.tied_choices && count > 0 && count < ranked.len() {
            let cut = &ranked[count - 1];
            let start = (0..count)
                .find(|index| tie(&ranked[*index], cut))
                .unwrap_or(count - 1);
            let end = (count..ranked.len())
                .find(|index| !tie(&ranked[*index], cut))
                .unwrap_or(ranked.len());
            self.shuffle((&mut ranked[start..end], context));
        }

        ranked.truncate(count);
    }
}

/// One `SplitMix64` step.
fn mix(value: u64) -> u64 {
    let value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// A context for [`Variation::random`] that identifies a vector by its contents.
#[must_use]
pub fn fingerprint(values: &[f32]) -> u64 {
    values.iter().fold(values.len() as u64, |state, value| {
        mix(state ^ u64::from(value.to_bits()))
    })
}

#[cfg(test)]
mod tests {
    use super::Variation;

    /// Every option on.
    fn everything(seed: u64) -> Variation {
        Variation {
            seed,
            tied_choices: true,
            dot_order: true,
            expert_order: true,
            partial_sums: true,
        }
    }

    mod enter_scope {
        use super::{Variation, everything};

        #[test]
        fn applies_until_the_guard_is_dropped() {
            let outer = everything(1).enter();
            {
                let _inner = everything(2).enter();
                assert_eq!(Variation::current().seed, 2);
            }

            assert_eq!(Variation::current().seed, 1);
            drop(outer);
            assert_eq!(Variation::current(), Variation::default());
        }
    }

    mod take_best_choice {
        use super::{Variation, everything};

        /// Takes 3 of 6 scores where the third ties with two after it.
        fn chosen(variation: &Variation) -> Vec<usize> {
            let scores = [9, 8, 5, 5, 5, 1];
            let mut ranked: Vec<usize> = (0..scores.len()).collect();
            variation.take_best((&mut ranked, 3, 7, |a: &usize, b: &usize| {
                scores[*a] == scores[*b]
            }));
            ranked
        }

        #[test]
        fn keeps_the_lowest_index_by_default() {
            assert_eq!(chosen(&Variation::default()), vec![0, 1, 2]);
        }

        #[test]
        fn only_varies_the_tied_item() {
            let mut seen = [false; 6];
            for seed in 0..40 {
                let chosen = chosen(&everything(seed));
                assert_eq!(chosen[..2], [0, 1]);
                seen[chosen[2]] = true;
            }

            assert_eq!(seen, [false, false, true, true, true, false]);
        }
    }
}
