//! Guesses which experts a window will use from the token ids of its rows, before it starts.
//!
//! The router of a layer reads a row's state, which in the first layers is little more than the row's token. So the
//! experts that a token id took before are a guess for the next time it comes, known as soon as the window's tokens
//! are, drafts included. `docs/spec/expert-prediction.md` has the measurements behind this.
//!
//! Each token keeps, for each layer, the [`KEPT`] experts it took most often, counted as in the space-saving
//! algorithm (Metwally et al. 2005): an expert that is not kept replaces the one with the lowest count and takes that
//! count plus one. So a count is never too low, and an expert taken more often than `1 / KEPT` of the time is always
//! kept. Memory is bounded by [`TOKENS`] tokens of about 2 KiB each.

use super::ExpertId;
use gravel_model::geometry::{EXPERTS_PER_LAYER, EXPERTS_PER_TOKEN, LAYERS};
use std::collections::HashMap;
use std::time::Duration;

/// How the main card guesses the experts that a window will use, and copies them in before they are needed. See
/// `docs/spec/expert-prediction.md`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExpertPrediction {
    /// From the experts that each token of the window took before ([`TokenExperts`]), before the window starts: those
    /// with at least this chance of being used.
    TokenIds {
        /// The least chance worth a copy, above 0 and at most 1.
        least: f64,
    },
    /// From the next layer's router on each layer's expert input, while the window runs.
    Router(RouterAhead),
}

/// How the router ahead guesses and copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouterAhead {
    /// The best experts of each row that a layer lists for the next one, 1 to 32.
    pub best: usize,
    /// How much before the estimated plan of its layer a copy has to land.
    pub margin: Duration,
    /// Slots kept free for its copies on top of those for the swaps, out of the slots for experts.
    pub spares: usize,
    /// Whether listed experts that are only on the SSD are read into RAM even when they are colder than the card's coldest
    /// resident, the bar for a copy to the card. Off by default; measured in `expert-prediction.md` ("Prediction with experts
    /// on the SSD").
    pub cold_prefetch: bool,
}

/// Experts kept for each token and layer. A row takes 8 in each layer, so 16 keeps every expert with a chance of
/// at least one in 16.
pub const KEPT: usize = 16;
/// Tokens kept at most. Later new tokens are not learned: about 40 MiB.
pub const TOKENS: usize = 20_000;
/// The count at which a token's counts are halved, so that they fit `u16` and old habits fade.
const HALVE_AT: u16 = 1024;

/// What one token took in one layer.
#[derive(Clone, Copy, Debug, Default)]
struct Layer {
    /// The experts kept.
    experts: [u8; KEPT],
    /// How often each was taken, at most. 0 for an empty place.
    counts: [u16; KEPT],
}

impl Layer {
    /// Counts one use of an expert.
    fn add(&mut self, expert: u8) {
        let found = (0..KEPT).find(|at| self.counts[*at] > 0 && self.experts[*at] == expert);
        if let Some(at) = found {
            self.counts[at] += 1;
            return;
        }

        let lowest = (0..KEPT).min_by_key(|at| self.counts[*at]).unwrap_or(0);
        self.experts[lowest] = expert;
        self.counts[lowest] += 1;
    }

    /// Halves every count, dropping those that reach 0.
    fn halve(&mut self) {
        self.counts.iter_mut().for_each(|count| *count /= 2);
    }
}

/// Everything known about one token.
#[derive(Clone, Debug)]
struct Token {
    /// Rows with this token seen, in the units of the counts.
    seen: u16,
    /// Each layer.
    layers: Box<[Layer; LAYERS]>,
}

/// The experts that each token id took, learned from finished windows.
#[derive(Debug, Default)]
pub struct TokenExperts {
    /// By token id.
    tokens: HashMap<u32, Token>,
}

impl TokenExperts {
    /// Learns from a window: its tokens, and its routes `[40][rows][8]`, one row per token. Does nothing if the
    /// lengths do not match.
    pub fn learn(&mut self, (tokens, routes): (&[u32], &[u16])) {
        let rows = tokens.len();
        if rows == 0 || routes.len() != LAYERS * rows * EXPERTS_PER_TOKEN {
            return;
        }

        for (row, token) in tokens.iter().enumerate() {
            let is_full = self.tokens.len() >= TOKENS;
            let entry = match self.tokens.get_mut(token) {
                Some(entry) => entry,
                None if is_full => continue,
                None => self.tokens.entry(*token).or_insert_with(|| Token {
                    seen: 0,
                    layers: Box::new([Layer::default(); LAYERS]),
                }),
            };
            entry.seen += 1;
            for (layer, kept) in entry.layers.iter_mut().enumerate() {
                let at = (layer * rows + row) * EXPERTS_PER_TOKEN;
                for expert in &routes[at..at + EXPERTS_PER_TOKEN] {
                    if let Ok(expert) = u8::try_from(*expert) {
                        kept.add(expert);
                    }
                }
            }

            if entry.seen >= HALVE_AT {
                entry.seen /= 2;
                entry.layers.iter_mut().for_each(Layer::halve);
            }
        }
    }

    /// The experts that a window of these tokens will use with a chance of at least `least`, with that chance. The
    /// chance of an expert in a window is `1 - prod(1 - p)` over its rows, each `p` the share of the row token's past
    /// rows that took it. Ordered by layer, then by falling chance.
    #[must_use]
    pub fn predict(&self, (tokens, least): (&[u32], f64)) -> Vec<(ExpertId, f64)> {
        let mut missing: HashMap<usize, f64> = HashMap::new();
        for token in tokens {
            let Some(entry) = self.tokens.get(token) else {
                continue;
            };
            let seen = f64::from(entry.seen.max(1));
            for (layer, kept) in entry.layers.iter().enumerate() {
                for (expert, count) in kept.experts.iter().zip(kept.counts) {
                    if count == 0 {
                        continue;
                    }

                    let chance = (f64::from(count) / seen).min(1.0);
                    let index = layer * EXPERTS_PER_LAYER + usize::from(*expert);
                    *missing.entry(index).or_insert(1.0) *= 1.0 - chance;
                }
            }
        }

        let mut wanted: Vec<(ExpertId, f64)> = missing
            .into_iter()
            .filter_map(|(index, missing)| {
                let id = ExpertId::new((index / EXPERTS_PER_LAYER, index % EXPERTS_PER_LAYER))?;
                Some((id, 1.0 - missing))
            })
            .filter(|(_, chance)| *chance >= least)
            .collect();
        wanted.sort_by(|left, right| {
            left.0
                .layer()
                .cmp(&right.0.layer())
                .then(right.1.total_cmp(&left.1))
                .then(left.0.cmp(&right.0))
        });
        wanted
    }

    /// Tokens known.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether no token is known.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::TokenExperts;
    use crate::experts::ExpertId;

    /// Routes of one row in which every layer takes experts `first` to `first + 7`.
    fn row(first: u16) -> Vec<u16> {
        (0..40).flat_map(|_| first..first + 8).collect()
    }

    mod learn {
        use super::{TokenExperts, row};

        #[test]
        fn ignores_routes_of_another_length() {
            let mut table = TokenExperts::default();
            table.learn((&[1, 2], &row(0)));
            assert!(table.is_empty());
        }

        #[test]
        fn stops_taking_new_tokens_when_full() {
            let mut table = TokenExperts::default();
            for token in 0..u32::try_from(super::super::TOKENS).unwrap() + 5 {
                table.learn((&[token], &row(0)));
            }

            assert_eq!(table.len(), super::super::TOKENS);
        }
    }

    mod predict {
        use super::{ExpertId, TokenExperts, row};

        #[test]
        fn gives_a_token_the_experts_it_always_took() {
            let mut table = TokenExperts::default();
            for _ in 0..3 {
                table.learn((&[7], &row(10)));
            }

            let wanted = table.predict((&[7], 0.5));
            assert_eq!(wanted.len(), 40 * 8);
            assert_eq!(wanted[0], (ExpertId::new((0, 10)).unwrap(), 1.0));
            assert!(table.predict((&[8], 0.0)).is_empty(), "an unknown token");
        }

        #[test]
        fn combines_the_rows_of_a_window() {
            let mut table = TokenExperts::default();
            // Token 1 took experts 0 to 7 once and 100 to 107 once: a chance of a half each.
            table.learn((&[1], &row(0)));
            table.learn((&[1], &row(100)));
            let alone = table.predict((&[1], 0.0));
            assert!(alone.iter().all(|(_, chance)| (chance - 0.5).abs() < 1e-12));
            // Two rows of it: 1 - 0.5 * 0.5.
            let twice = table.predict((&[1, 1], 0.6));
            assert_eq!(twice.len(), 40 * 16);
            assert!(
                twice
                    .iter()
                    .all(|(_, chance)| (chance - 0.75).abs() < 1e-12)
            );
        }

        #[test]
        fn keeps_the_frequent_experts_when_many_come_and_go() {
            let mut table = TokenExperts::default();
            // Experts 0 to 7 every time, and each time 8 others that never come back.
            for time in 0..200u16 {
                let mut routes = Vec::new();
                for _ in 0..40 {
                    routes.extend(0..4);
                    routes.extend((0..4).map(|at| 8 + (time * 4 + at) % 240));
                }

                table.learn((&[3], &routes));
            }

            let wanted = table.predict((&[3], 0.9));
            let layer_0: Vec<usize> = wanted
                .iter()
                .filter(|(id, _)| id.layer() == 0)
                .map(|(id, _)| id.expert())
                .collect();
            assert_eq!(layer_0, [0, 1, 2, 3]);
        }
    }
}
