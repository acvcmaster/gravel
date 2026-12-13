//! Several generations in one window.

use gravel_kernels::head::Sampling;

use super::{Finish, Generation, uniform};
use crate::decode::engine::{Choose, Engine, RowLimits, Segment};
use crate::decode::error::{DecodeError, Result};

/// What a generation got from a piece of work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Step {
    /// Rows that ran for it. A window may have had no room for its prompt, and a drafted token comes with the one before it.
    pub rows: usize,
    /// How many of them were tokens of its prompt.
    pub fed: usize,
    /// The token generated. The end of a prompt gives the first one.
    pub token: Option<u32>,
}

/// The rows of one generation in a window.
struct Part {
    /// Its place among the generations.
    index: usize,
    /// Its slot.
    slot: usize,
    /// The tokens.
    tokens: Vec<u32>,
    /// How many are from the prompt.
    fed: usize,
    /// Whether the last one gets a token.
    choose: Choose,
    /// How to choose it.
    sampling: Sampling,
    /// The random number for it. It is drawn once, so that a window that has to run again gives the same token.
    uniform: [f32; 1],
}

/// Divides a window's rows. Each generation says how many prompt tokens it has left. One that decodes has none left and
/// gets a row, and the others get up to a window's worth each, in order, of what remains.
fn shares((left, limits): (&[usize], RowLimits)) -> Vec<usize> {
    let decoding = left.iter().filter(|left| **left == 0).count();
    let mut room = limits.batch.saturating_sub(decoding);
    left.iter()
        .map(|left| {
            if *left == 0 {
                return 1;
            }

            let rows = (*left).min(limits.window).min(room);
            room -= rows;
            rows
        })
        .collect()
}

impl Generation {
    /// Prompt tokens that were not run yet.
    #[must_use]
    pub fn left(&self) -> usize {
        self.prompt.len() - self.fed
    }

    /// Its next `rows` rows.
    fn part(&mut self, (index, slot, rows): (usize, usize, usize)) -> Result<Part> {
        if self.finish.is_some() {
            return Err(DecodeError::Misuse("the generation has ended"));
        }

        let is_prompt = self.left() > 0;
        // A pass that ended the prompt, or a window of its own, has chosen it already.
        if !is_prompt && self.generated == 0 {
            return Err(DecodeError::Misuse(
                "the first token was not taken from the generation",
            ));
        }

        let tokens = if is_prompt {
            self.prompt[self.fed..self.fed + rows].to_vec()
        } else {
            let last = self.last.take();
            vec![last.ok_or(DecodeError::Misuse("the generation failed earlier"))?]
        };
        let is_last = self.left() <= rows;
        Ok(Part {
            index,
            slot,
            fed: if is_prompt { rows } else { 0 },
            tokens,
            choose: if is_last { Choose::Last } else { Choose::None },
            sampling: self.options.sampling,
            uniform: [if is_last {
                uniform(&mut self.random)
            } else {
                0.0
            }],
        })
    }

    /// Takes in a part that ran, with the tokens that it chose.
    fn accept(&mut self, (part, chosen): (&Part, &[u32])) -> Step {
        self.fed += part.fed;
        let token = chosen.first().map(|chosen| {
            let token = self.forced.take().unwrap_or(*chosen);
            self.last = Some(token);
            self.generated += 1;
            self.finish = match () {
                () if self.options.stop.contains(&token) => Some(Finish::Stop),
                () if self.generated == self.options.max_tokens => Some(Finish::Length),
                () => None,
            };
            token
        });
        Step {
            rows: part.tokens.len(),
            fed: part.fed,
            token,
        }
    }

    /// Runs one window for several generations, each in its slot of an engine for several sequences, and returns what
    /// each got, in order. One that fails is over, and the others are not touched by it.
    ///
    /// If [`Self::feed`] ended the prompt, [`Self::next_token`] has to give the first token before.
    ///
    /// Those that decode get a row each, and prompts share the rest of the window, the first ones first.
    pub fn step_together(
        (engine, generations): (&mut Engine, &mut [(usize, &mut Self)]),
    ) -> Vec<Result<Step>> {
        let left: Vec<usize> = generations
            .iter()
            .map(|(_, generation)| generation.left())
            .collect();
        let mut results: Vec<Result<Step>> = left.iter().map(|_| Ok(Step::default())).collect();
        let mut parts = Vec::with_capacity(generations.len());
        for (index, rows) in shares((&left, engine.row_limits())).into_iter().enumerate() {
            if rows == 0 {
                continue;
            }

            let (slot, generation) = &mut generations[index];
            // As when it runs alone, a snapshot is taken before the window that ends a prompt.
            let ends_prompt = rows == left[index];
            let part = engine
                .check_sequence((*slot, generation.sequence, rows))
                .and_then(|()| {
                    if !ends_prompt {
                        return Ok(());
                    }

                    engine.select(*slot)?;
                    engine.take_snapshot()
                })
                .and_then(|()| generation.part((index, *slot, rows)));
            match part {
                Ok(part) => parts.push(part),
                Err(error) => results[index] = Err(error),
            }
        }

        for (part, result) in run_parts((engine, &parts)) {
            let (_, generation) = &mut generations[part.index];
            results[part.index] = result.map(|chosen| generation.accept((part, &chosen)));
        }

        results
    }
}

/// Runs parts in one window and commits them. If the window fails as a whole, nothing is committed, and each part runs
/// again alone, so that only the one that is to blame fails.
fn run_parts<'a>((engine, parts): (&mut Engine, &'a [Part])) -> Vec<(&'a Part, Result<Vec<u32>>)> {
    if parts.is_empty() {
        return Vec::new();
    }

    match run_window((engine, parts)) {
        Ok(results) => parts.iter().zip(results).collect(),
        Err(error) if parts.len() == 1 => vec![(&parts[0], Err(error))],
        Err(error) => {
            tracing::warn!("a window of {} requests failed: {error}", parts.len());
            parts
                .chunks(1)
                .flat_map(|part| run_parts((engine, part)))
                .collect()
        }
    }
}

/// Runs parts in one window and commits those that did not fail.
fn run_window((engine, parts): (&mut Engine, &[Part])) -> Result<Vec<Result<Vec<u32>>>> {
    let segments: Vec<Segment<'_>> = parts
        .iter()
        .map(|part| Segment {
            slot: part.slot,
            tokens: &part.tokens,
            choose: part.choose,
            sampling: part.sampling,
            uniforms: &part.uniform,
        })
        .collect();
    let output = engine.window_batch(&segments)?;
    let kept: Vec<usize> = parts
        .iter()
        .zip(&output.segments)
        .map(|(part, result)| if result.is_ok() { part.tokens.len() } else { 0 })
        .collect();
    engine.commit_batch(&kept)?;
    Ok(output.segments)
}

#[cfg(test)]
mod tests {
    mod shares {
        use super::super::{RowLimits, shares as divide};

        /// Divides a window with the most rows there can be.
        fn shares(left: &[usize]) -> Vec<usize> {
            divide((left, RowLimits::DEFAULT))
        }

        #[test]
        fn give_every_decoding_slot_a_row_and_prompts_the_rest() {
            assert_eq!(shares(&[0]), [1]);
            assert_eq!(shares(&[0, 100, 0]), [1, 8, 1]);
            assert_eq!(shares(&[3, 100, 100]), [3, 8, 5]);
            assert_eq!(shares(&[100, 100, 100]), [8, 8, 0]);
            assert_eq!(
                shares(&[0, 0, 0, 0, 0, 0, 0, 100]),
                [1, 1, 1, 1, 1, 1, 1, 8]
            );
        }

        #[test]
        fn keep_to_the_limits_that_were_set() {
            let limits = RowLimits {
                window: 3,
                batch: 5,
                ..RowLimits::DEFAULT
            };
            assert_eq!(divide((&[0, 100, 100], limits)), [1, 3, 1]);
            assert_eq!(divide((&[0, 0, 0, 0, 100], limits)), [1, 1, 1, 1, 1]);
        }

        #[test]
        fn never_exceed_a_window_and_always_move_a_prompt() {
            for decoding in 0..8 {
                let mut left = vec![0; decoding];
                left.resize(8, 50);
                let shares = shares(&left);
                assert!(shares.iter().sum::<usize>() <= 16, "{shares:?}");
                assert!(shares[decoding] == 8, "{shares:?}");
            }
        }
    }
}
