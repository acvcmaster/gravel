//! The state of one sequence: what the card keeps of it, and what the host knows about it.

use gravel_kernels::gdn::{GdnState, HISTORY_BYTES, STATE_BYTES};
use gravel_kernels::ple::PleState;
use gravel_kernels::qsa;
use gravel_sys::cuda::Context;

use super::error::Result;
use super::weights::{Attention, Layer};
use crate::ngram::NgramContext;

/// One GDN layer's part of a sequence.
pub(super) struct GdnMemory {
    /// The committed state.
    pub state: GdnState,
}

/// A layer's attention state.
pub(super) enum AttentionMemory {
    /// Of a GDN layer.
    Gdn(GdnMemory),
    /// Of a QSA layer. Its cells after the committed position are whatever the last windows left there.
    Qsa(qsa::State),
}

/// Everything the card keeps of a sequence between windows. Only commits change what is committed.
pub(super) struct SequenceState {
    /// Each layer's attention state.
    pub attention: Vec<AttentionMemory>,
    /// The n-gram block's state.
    pub ple_state: PleState,
}

impl SequenceState {
    /// Allocates the state of an empty sequence of up to `capacity` tokens.
    pub fn new((context, layers, capacity): (&Context, &[Layer], usize)) -> Result<Self> {
        let attention = layers
            .iter()
            .map(|layer| match layer.attention {
                Attention::Gdn(_) => Ok(AttentionMemory::Gdn(GdnMemory {
                    state: GdnState::new(context)?,
                })),
                Attention::Qsa(_) => Ok(AttentionMemory::Qsa(qsa::State::alloc((
                    context, capacity,
                ))?)),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            attention,
            ple_state: PleState::new(context)?,
        })
    }

    /// Returns to the start of a sequence. No launch may be using the state.
    pub fn reset(&self) -> Result<()> {
        let zeros = vec![0u8; STATE_BYTES];
        for memory in &self.attention {
            let AttentionMemory::Gdn(memory) = memory else {
                continue;
            };
            memory.state.recurrent.write((0, zeros.as_slice()))?;
            memory.state.history.write((0, &zeros[..HISTORY_BYTES]))?;
        }

        Ok(self.ple_state.reset()?)
    }
}

/// What the host knows about a sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Sequence {
    /// Its number. No two sequences of an engine have the same.
    pub number: u64,
    /// Committed tokens.
    pub position: usize,
    /// The last committed tokens, for the n-gram hash.
    pub context: NgramContext,
    /// Whether a failure lost it, so that only a new one can follow.
    pub is_lost: bool,
}

impl Sequence {
    /// An empty sequence.
    pub const fn start(number: u64) -> Self {
        Self {
            number,
            position: 0,
            context: NgramContext::START,
            is_lost: false,
        }
    }

    /// Takes in tokens that were committed.
    pub fn advance(&mut self, tokens: &[u32]) {
        self.position += tokens.len();
        self.context = tokens
            .iter()
            .fold(self.context, |context, token| context.then(*token));
    }
}

#[cfg(test)]
mod tests {
    mod advance {
        use super::super::Sequence;
        use crate::ngram::NgramContext;

        #[test]
        fn counts_the_tokens_and_remembers_the_last() {
            let mut sequence = Sequence::start(3);
            sequence.advance(&[5, 6, 7]);
            sequence.advance(&[]);
            sequence.advance(&[8]);
            assert_eq!(sequence.position, 4);
            assert_eq!(sequence.context, NgramContext::after(&[5, 6, 7, 8]));
            assert_eq!(sequence.number, 3);
        }
    }
}
