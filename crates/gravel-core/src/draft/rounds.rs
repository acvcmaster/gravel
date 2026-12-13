//! A sequence's loop of drafting and verifying. See the module's documentation for the order of a round.

use std::time::Instant;

use gravel_kernels::head::Sampling;

use super::verify::{Distribution, Draft, Random, Verified, greedy, sampled};
use super::{Ask, DraftConfig, MAX_DRAFTS, RoundRecord};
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
    /// Starts the drafting of a generation, if the engine has a drafter. `next` is the first token that has to run.
    pub fn begin((engine, seed, next): (&mut Engine, u64, u32)) -> Result<Option<Self>> {
        Ok(engine.resume_drafting(next)?.map(|config| Self {
            config,
            random: Random::new(seed ^ SEED),
            open: None,
            rows: 0,
            timing: WindowTiming::default(),
        }))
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
        engine.follow((Fed::Window(open.taken), &open.tokens[..open.taken - 1]))
    }

    /// Rows of the window that the last call ran, or 0 if its token was there already.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Timing of the last window.
    pub fn timing(&self) -> WindowTiming {
        self.timing
    }

    /// Drafts after `anchor`, and lets the policy pick how many of the drafts to verify. `None` if the drafter does not run, because
    /// no draft is of use or drafting does not pay.
    fn draft(
        &mut self,
        (engine, anchor, limits): (&mut Engine, u32, &Limits<'_>),
    ) -> Result<Option<Vec<Draft>>> {
        // A window of n rows gives at most n tokens, and every row needs a cell.
        let room = engine.context_limit().saturating_sub(engine.position() + 1);
        let limit = MAX_DRAFTS.min(limits.remaining - 1).min(room);
        let wants = match self.config.drafts {
            Some(fixed) => fixed > 0 && limit > 0,
            None => engine.wants_drafts(limit),
        };
        if !wants {
            return Ok(None);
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
        Ok(Some(drafts))
    }

    /// Runs one round after `anchor`.
    fn round(
        &mut self,
        (engine, anchor, limits): (&mut Engine, u32, &Limits<'_>),
    ) -> Result<OpenWindow> {
        let start = Instant::now();
        engine.complete_follow(anchor)?;
        let proposal = self.draft((engine, anchor, limits))?;
        let is_drafted = proposal.is_some();
        let drafts = proposal.unwrap_or_default();
        let drafter = start.elapsed();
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
        let mut margins = [0.0; MAX_DRAFTS];
        for (margin, draft) in margins.iter_mut().zip(&drafts) {
            *margin = draft.margin;
        }

        let record = RoundRecord {
            margins,
            drafts: drafts.len(),
            kept,
            tokens: tokens.len(),
            is_drafted,
            total: start.elapsed(),
            drafter,
            experts: output.timing.experts,
            window: output.timing,
        };
        engine.learn((&drafts, &record));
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
