//! Makes sure that an answer has a tool call, by deciding the tokens that the model may not choose.
//!
//! A call opens with `<tool_call>` and the function's name, which are the same for every call of that function
//! (`Tokenizer::call_opening`). Where the openings of the allowed functions agree, the next token is forced. Where
//! they differ, the model chooses, and a token that leads to none of them is replaced. The model then writes the
//! arguments. If it ends the call or its turn too early, the missing end is written for it.

use std::collections::VecDeque;
use std::sync::Arc;

use gravel_tokenizer::{Tokenizer, TokenizerError, ids};

/// Where the call is.
#[derive(Debug)]
enum State {
    /// Its name is not complete.
    Opening,
    /// The model writes the arguments.
    Arguments,
    /// These tokens are still missing.
    Ending(VecDeque<u32>),
    /// The call is complete, and the model is free again.
    Done,
}

/// The first call of an answer, which the model has to make.
pub struct ForcedCall {
    /// Writes the end.
    tokenizer: Arc<Tokenizer>,
    /// How the call may open: one sequence of tokens for each allowed function.
    openings: Vec<Vec<u32>>,
    /// The tokens of the call so far.
    written: Vec<u32>,
    /// Where it is.
    state: State,
}

impl ForcedCall {
    /// Requires a call, which begins with the next token. Returns `None` if no function is allowed, which means
    /// that no call is required.
    #[must_use]
    pub fn new(tokenizer: &Arc<Tokenizer>, openings: Vec<Vec<u32>>) -> Option<Self> {
        (!openings.is_empty()).then(|| Self {
            tokenizer: Arc::clone(tokenizer),
            openings,
            written: Vec::new(),
            state: State::Opening,
        })
    }

    /// The tokens that the openings allow next.
    fn allowed(&self) -> impl Iterator<Item = u32> {
        self.openings
            .iter()
            .filter(|opening| opening.starts_with(&self.written))
            .filter_map(|opening| opening.get(self.written.len()).copied())
    }

    /// The next token, if only one is possible.
    #[must_use]
    pub fn next(&self) -> Option<u32> {
        match &self.state {
            State::Opening => {
                let mut allowed = self.allowed();
                let first = allowed.next()?;
                allowed.all(|token| token == first).then_some(first)
            }
            State::Ending(left) => left.front().copied(),
            State::Arguments | State::Done => None,
        }
    }

    /// Takes the token that the model chose, and returns the one that the answer gets in its place. They are the
    /// same unless the model left the way to a call.
    ///
    /// # Errors
    ///
    /// Fails if the tokenizer does not know a token.
    pub fn admit(&mut self, chosen: u32) -> Result<u32, TokenizerError> {
        let token = match &mut self.state {
            State::Done => return Ok(chosen),
            State::Opening => self.closest(chosen),
            State::Arguments if chosen == ids::TOOL_CALL_CLOSE => self.end()?,
            State::Arguments if ids::STOP_TOKENS.contains(&chosen) => self.end()?,
            State::Arguments => chosen,
            State::Ending(left) => {
                let token = left.pop_front().unwrap_or(chosen);
                if left.is_empty() {
                    self.state = State::Done;
                }

                token
            }
        };
        self.written.push(token);
        if matches!(self.state, State::Opening) && self.openings.contains(&self.written) {
            self.state = State::Arguments;
        }

        Ok(token)
    }

    /// The allowed token that continues most like the chosen one, the first one if several do.
    fn closest(&self, chosen: u32) -> u32 {
        let bytes = |token| self.tokenizer.token_bytes(token).unwrap_or_default();
        let common = |token| {
            bytes(token)
                .iter()
                .zip(bytes(chosen))
                .take_while(|(left, right)| left == right)
                .count()
        };
        self.allowed()
            .map(|token| (token == chosen, common(token), token))
            .reduce(|best, next| {
                if (next.0, next.1) > (best.0, best.1) {
                    next
                } else {
                    best
                }
            })
            .map_or(chosen, |(_, _, token)| token)
    }

    /// Ends the call, and returns the first token of what is missing.
    fn end(&mut self) -> Result<u32, TokenizerError> {
        let mut missing: VecDeque<u32> = self.tokenizer.call_ending(&self.written[1..])?.into();
        let first = missing.pop_front().unwrap_or(ids::TOOL_CALL_CLOSE);
        self.state = if missing.is_empty() {
            State::Done
        } else {
            State::Ending(missing)
        };
        Ok(first)
    }
}
