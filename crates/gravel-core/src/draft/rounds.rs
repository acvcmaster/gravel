//! A sequence's loop of drafting and verifying. See the module's documentation for the order of a round.

use std::time::Instant;

use gravel_kernels::head::Sampling;

use super::verify::{Distribution, Draft, Random, Verified, greedy, sampled};
use super::{Ask, DraftConfig, MAX_DRAFTS};
use crate::decode::{Choose, Engine, Fed, Result, WindowRequest, WindowTiming};

/// Keeps the numbers of drafts apart from those that a generation without drafts uses.
const SEED: u64 = 0x6472_6166_7421_0001;

/// What ends a sequence, as far as a window can run into it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits<'a> {
    /// How the target chooses.
    pub sampling: Sampling,
    /// Tokens that end the sequence.
    pub stop: &'a [u32],
    /// How many more tokens may come, at least 1.
    pub remaining: usize,
}

/// Rows that the engine committed and the drafter has not followed yet, because the token after the last one can still
/// change.
#[derive(Clone, Debug)]
struct Unfollowed {
    /// Where the rows are.
    fed: Fed,
    /// The token after each of them but the last.
    next: Vec<u32>,
}

/// A window that is not committed yet.
#[derive(Clone, Debug)]
struct OpenWindow {
    /// The tokens that follow the anchor.
    tokens: Vec<u32>,
    /// How many of them were taken.
    taken: usize,
}

/// The drafting of one sequence. It holds no engine and no card memory.
#[derive(Debug)]
pub(crate) struct Rounds {
    /// How to draft.
    config: DraftConfig,
    /// For drafts and their verification.
    random: Random,
    /// What the drafter still has to follow.
    unfollowed: Option<Unfollowed>,
    /// The window whose tokens are being taken.
    open: Option<OpenWindow>,
    /// Rows of the window that the last call ran, or 0 if its token was there already.
    rows: usize,
    /// Timing of the last window.
    timing: WindowTiming,
}

/// How many of a window's tokens count: up to the first that ends the sequence, or the limit.
fn useful((tokens, limits): (&[u32], &Limits<'_>)) -> usize {
    let end = tokens
        .iter()
        .position(|token| limits.stop.contains(token))
        .map_or(tokens.len(), |stop| stop + 1);
    end.min(limits.remaining)
}

impl Rounds {
    /// Starts the drafting of a sequence, if the engine has a drafter.
    pub fn begin((engine, seed): (&mut Engine, u64)) -> Option<Self> {
        let config = engine.begin_drafting()?;
        Some(Self {
            config,
            random: Random::new(seed ^ SEED),
            unfollowed: None,
            open: None,
            rows: 0,
            timing: WindowTiming::default(),
        })
    }

    /// Takes note of a part of the prompt that just ran. `next` has the prompt's tokens after each row, so one less than rows
    /// if this was the last part.
    pub fn fed(&mut self, (engine, fed, next): (&mut Engine, Fed, &[u32])) -> Result<()> {
        if next.len() == fed.rows() {
            return engine.follow((fed, next));
        }

        self.unfollowed = Some(Unfollowed {
            fed,
            next: next.to_vec(),
        });
        Ok(())
    }

    /// The token after `last`, which the caller took. Runs a window unless the last one already gave it.
    pub fn next(&mut self, (engine, last, limits): (&mut Engine, u32, &Limits<'_>)) -> Result<u32> {
        self.rows = 0;
        let agrees = self
            .open
            .as_ref()
            .is_some_and(|open| open.tokens[open.taken - 1] == last);
        if !agrees {
            // The caller put another token in the place of the last one. What was drafted after it is void.
            self.settle(engine)?;
        }

        if self.open.is_none() {
            self.open = Some(self.round((engine, last, limits))?);
        }

        let open = self
            .open
            .as_mut()
            .ok_or(crate::decode::DecodeError::Misuse("a round left no window"))?;
        let token = open.tokens[open.taken];
        open.taken += 1;
        if open.taken == open.tokens.len() {
            self.settle(engine)?;
        }

        Ok(token)
    }

    /// Commits the open window, if there is one, up to the token before the last one taken. The engine is then where it would
    /// be without drafting: only the last token has not run.
    pub fn settle(&mut self, engine: &mut Engine) -> Result<()> {
        let Some(open) = self.open.take() else {
            return Ok(());
        };
        // The anchor's row, and one for each token taken but the last.
        engine.commit(open.taken)?;
        self.unfollowed = Some(Unfollowed {
            fed: Fed::Window(open.taken),
            next: open.tokens[..open.taken - 1].to_vec(),
        });
        Ok(())
    }

    /// Rows of the window that the last call ran, or 0 if its token was there already.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Timing of the last window.
    pub fn timing(&self) -> WindowTiming {
        self.timing
    }

    /// Drafts after `anchor`, and lets the policy pick how many of the drafts to verify.
    fn draft(
        &mut self,
        (engine, anchor, limits): (&mut Engine, u32, &Limits<'_>),
    ) -> Result<Vec<Draft>> {
        // A window of n rows gives at most n tokens, and every row needs a cell.
        let room = engine.context_limit().saturating_sub(engine.position() + 1);
        let limit = MAX_DRAFTS.min(limits.remaining - 1).min(room);
        if limit == 0 {
            return Ok(Vec::new());
        }

        let ask = Ask {
            anchor,
            position: engine.position(),
            sampling: limits.sampling,
            limit,
        };
        let mut drafts = engine.propose((&ask, &mut self.random))?;
        let wanted = match self.config.drafts {
            Some(fixed) => fixed.min(limit),
            None => engine.pick_drafts((&drafts, limit)),
        };
        drafts.truncate(wanted);
        Ok(drafts)
    }

    /// Runs one round after `anchor`.
    fn round(
        &mut self,
        (engine, anchor, limits): (&mut Engine, u32, &Limits<'_>),
    ) -> Result<OpenWindow> {
        let start = Instant::now();
        if let Some(mut unfollowed) = self.unfollowed.take() {
            unfollowed.next.push(anchor);
            engine.follow((unfollowed.fed, &unfollowed.next))?;
        }

        let drafts = self.draft((engine, anchor, limits))?;
        let tokens: Vec<u32> = std::iter::once(anchor)
            .chain(drafts.iter().map(|draft| draft.token))
            .collect();
        engine.prefetch(&tokens)?;
        let output = engine.window(&WindowRequest {
            tokens: &tokens,
            choose: Choose::All,
            sampling: limits.sampling,
            // The kernel chooses with these, but sampled tokens are drawn here, with the drafts in view.
            uniforms: &[0.0; MAX_DRAFTS + 1][..tokens.len()],
        })?;
        let verified = if limits.sampling.temperature > 0.0 {
            let targets = (0..tokens.len())
                .map(|row| engine.distribution(row))
                .collect::<Result<Vec<Distribution>>>()?;
            sampled((&drafts, &targets, &mut self.random))
        } else {
            greedy((&drafts, &output.tokens))
        };
        let Verified { mut tokens, kept } = verified;
        tokens.truncate(useful((&tokens, limits)));
        self.rows = drafts.len() + 1;
        self.timing = output.timing;
        engine.learn((&drafts, (kept, tokens.len()), start.elapsed()));
        Ok(OpenWindow { tokens, taken: 0 })
    }
}

#[cfg(test)]
mod tests {
    mod useful {
        use super::super::{Limits, useful};
        use gravel_kernels::head::Sampling;

        /// What counts of 1, 2, 3, 4.
        fn count((stop, remaining): (&[u32], usize)) -> usize {
            let limits = Limits {
                sampling: Sampling::GREEDY,
                stop,
                remaining,
            };
            useful((&[1, 2, 3, 4], &limits))
        }

        #[test]
        fn ends_at_a_stop_token_or_the_limit() {
            assert_eq!(count((&[], 9)), 4);
            assert_eq!(count((&[], 2)), 2);
            assert_eq!(count((&[9, 3], 9)), 3);
            assert_eq!(count((&[3], 2)), 2);
            assert_eq!(count((&[1], 9)), 1);
        }
    }
}
