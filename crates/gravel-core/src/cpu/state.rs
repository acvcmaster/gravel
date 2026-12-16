//! The state of the sequence in the CPU mode, and its snapshots for prefix reuse.
//!
//! The KV cells and the indexer's compressed keys can be cut back to any length, so a snapshot holds only what cannot: GDN's
//! recurrent state and convolution inputs, the n-gram block's convolution inputs and the indexer's incomplete group. It is
//! valid for as long as the cells before its position belong to the same tokens, which [`Sequence::resume`] checks.

use gravel_model::geometry::{
    CONV_KERNEL, GDN_HEAD_DIM, GDN_LAYERS, GDN_VALUE_HEADS, INDEXER_HEAD_DIM, LAYERS, QSA_LAYERS,
    STREAM_WIDTH,
};

use super::weights::{GDN_QKV, QSA_KV, is_qsa};

/// Tokens of an indexer group.
pub(super) const GROUP: usize = 4;
/// Rows of the n-gram block's convolution history: 3 taps back, 3 apart.
pub(super) const PLE_HISTORY: usize = 9;
/// Rows of GDN's convolution history.
pub(super) const GDN_HISTORY: usize = CONV_KERNEL - 1;
/// Values of one GDN layer's recurrent state.
pub(super) const GDN_STATE: usize = GDN_VALUE_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM;

/// What a snapshot copies.
#[derive(Clone)]
pub(super) struct Recurrent {
    /// `S` of each GDN layer, `[32, 128, 128]`.
    pub gdn: Vec<Vec<f32>>,
    /// The last projections of each GDN layer, `[3, 8192]`, oldest first.
    pub gdn_history: Vec<Vec<f32>>,
    /// The last normalized gates of the n-gram block, `[9, 8192]`, oldest first.
    pub ple_history: Vec<f32>,
    /// The raw indexer keys of each QSA layer's incomplete group, `[position % 4, 128]`.
    pub pending: Vec<Vec<f32>>,
}

impl Recurrent {
    /// The state before the first token.
    fn new() -> Self {
        Self {
            gdn: vec![vec![0.0; GDN_STATE]; GDN_LAYERS],
            gdn_history: vec![vec![0.0; GDN_HISTORY * GDN_QKV]; GDN_LAYERS],
            ple_history: vec![0.0; PLE_HISTORY * STREAM_WIDTH],
            pending: vec![Vec::new(); QSA_LAYERS],
        }
    }

    /// Back to the state before the first token, without new memory.
    fn clear(&mut self) {
        let lists = self.gdn.iter_mut().chain(&mut self.gdn_history);
        lists.for_each(|values| values.fill(0.0));
        self.ple_history.fill(0.0);
        self.pending.iter_mut().for_each(Vec::clear);
    }

    /// Bytes of a copy.
    pub const BYTES: u64 = ((GDN_LAYERS * (GDN_STATE + GDN_HISTORY * GDN_QKV)
        + PLE_HISTORY * STREAM_WIDTH
        + QSA_LAYERS * (GROUP - 1) * INDEXER_HEAD_DIM)
        * 4) as u64;
}

/// The KV cells and compressed keys of one QSA layer.
pub(super) struct Cells {
    /// Keys, BF16 `[context, 2, 256]`.
    pub keys: Vec<u16>,
    /// Values, BF16 `[context, 2, 256]`.
    pub values: Vec<u16>,
    /// The indexer's compressed keys, `[context / 4, 128]`; only complete groups.
    pub compressed: Vec<f32>,
}

/// One saved state.
struct Snapshot {
    /// The tokens before it.
    tokens: Vec<u32>,
    /// What cannot be cut back.
    recurrent: Recurrent,
    /// When it was used or made, for choosing which to drop.
    used: u64,
}

/// The sequence in the CPU mode's one slot.
pub(super) struct Sequence {
    /// Tokens of context that fit.
    context: usize,
    /// The tokens whose cells are in [`Self::cells`]: the committed ones, if [`Self::live`].
    pub tokens: Vec<u32>,
    /// Whether [`Self::recurrent`] belongs to the end of [`Self::tokens`]. A failed chunk leaves it unusable.
    pub live: bool,
    /// The state that cannot be cut back.
    pub recurrent: Recurrent,
    /// The cells of each QSA layer.
    pub cells: Vec<Cells>,
    /// The snapshots, at most [`Self::limit`].
    snapshots: Vec<Snapshot>,
    /// How many snapshots to keep.
    limit: usize,
    /// Counts uses of snapshots.
    clock: u64,
}

/// Where a prompt can start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Start {
    /// From the live state, which has this many tokens.
    Live(usize),
    /// From a snapshot, with this many tokens.
    Snapshot(usize, usize),
    /// From nothing.
    Cold,
}

impl Start {
    /// Tokens that it reuses.
    pub fn reused(self) -> usize {
        match self {
            Self::Live(tokens) | Self::Snapshot(_, tokens) => tokens,
            Self::Cold => 0,
        }
    }
}

/// The length of the common start of two token lists.
fn common((left, right): (&[u32], &[u32])) -> usize {
    left.iter().zip(right).take_while(|(a, b)| a == b).count()
}

impl Sequence {
    /// Bytes of RAM that the cells take for a context.
    #[must_use]
    pub const fn cell_bytes(context: usize) -> u64 {
        (QSA_LAYERS * (2 * context * QSA_KV * 2 + context.div_ceil(GROUP) * INDEXER_HEAD_DIM * 4))
            as u64
    }

    /// Takes the memory for a context and some snapshots.
    #[must_use]
    pub fn new((context, snapshots): (usize, usize)) -> Self {
        let cells = (0..LAYERS)
            .filter(|layer| is_qsa(*layer))
            .map(|_| Cells {
                keys: vec![0; context * QSA_KV],
                values: vec![0; context * QSA_KV],
                compressed: Vec::with_capacity(context.div_ceil(GROUP) * INDEXER_HEAD_DIM),
            })
            .collect();
        Self {
            context,
            tokens: Vec::with_capacity(context),
            live: true,
            recurrent: Recurrent::new(),
            cells,
            snapshots: Vec::with_capacity(snapshots),
            limit: snapshots,
            clock: 0,
        }
    }

    /// Tokens of context.
    pub fn context(&self) -> usize {
        self.context
    }

    /// Committed tokens.
    pub fn position(&self) -> usize {
        self.tokens.len()
    }

    /// Where a prompt would start. At least its last token always runs, because it gives the logits.
    pub fn start(&self, prompt: &[u32]) -> Start {
        let usable = common((&self.tokens, prompt)).min(prompt.len().saturating_sub(1));
        if self.live && self.tokens.len() <= usable && !self.tokens.is_empty() {
            return Start::Live(self.tokens.len());
        }

        self.snapshots
            .iter()
            .enumerate()
            .filter(|(_, snapshot)| {
                let length = snapshot.tokens.len();
                length > 0 && length <= usable && snapshot.tokens == prompt[..length]
            })
            .max_by_key(|(_, snapshot)| (snapshot.tokens.len(), snapshot.used))
            .map_or(Start::Cold, |(index, snapshot)| {
                Start::Snapshot(index, snapshot.tokens.len())
            })
    }

    /// Makes the state that of the start of a prompt, and returns how many of its tokens it reuses.
    pub fn resume(&mut self, prompt: &[u32]) -> usize {
        let start = self.start(prompt);
        match start {
            Start::Live(_) => {}
            Start::Snapshot(index, length) => {
                self.clock += 1;
                let snapshot = &mut self.snapshots[index];
                snapshot.used = self.clock;
                self.recurrent.clone_from(&snapshot.recurrent);
                self.cut(length);
                self.live = true;
            }
            Start::Cold => {
                self.recurrent.clear();
                self.cut(0);
                self.live = true;
            }
        }

        start.reused()
    }

    /// Cuts the cells back to some tokens.
    fn cut(&mut self, length: usize) {
        self.tokens.truncate(length);
        let groups = length / GROUP;
        self.cells
            .iter_mut()
            .for_each(|cells| cells.compressed.truncate(groups * INDEXER_HEAD_DIM));
    }

    /// Saves the state at the current position, in place of the one used least recently if all are taken. Does nothing
    /// without snapshots, at position 0 or if one is already there.
    pub fn snapshot(&mut self) {
        if self.limit == 0 || self.tokens.is_empty() || !self.live {
            return;
        }

        if self
            .snapshots
            .iter()
            .any(|snapshot| snapshot.tokens == self.tokens)
        {
            return;
        }

        self.clock += 1;
        let snapshot = Snapshot {
            tokens: self.tokens.clone(),
            recurrent: self.recurrent.clone(),
            used: self.clock,
        };
        if self.snapshots.len() < self.limit {
            self.snapshots.push(snapshot);
            return;
        }

        if let Some(oldest) = self
            .snapshots
            .iter_mut()
            .min_by_key(|snapshot| snapshot.used)
        {
            *oldest = snapshot;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Sequence, Start};

    /// A sequence with these tokens committed.
    fn with((tokens, snapshots): (&[u32], usize)) -> Sequence {
        let mut sequence = Sequence::new((64, snapshots));
        sequence.tokens.extend_from_slice(tokens);
        sequence
    }

    mod start {
        use super::*;

        #[test]
        fn continues_the_live_state_if_the_prompt_goes_on_from_it() {
            let sequence = with((&[1, 2, 3], 2));
            assert_eq!(sequence.start(&[1, 2, 3, 4]), Start::Live(3));
            // The same prompt again has to run its last token, which the live state has done.
            assert_eq!(sequence.start(&[1, 2, 3]), Start::Cold);
            assert_eq!(sequence.start(&[1, 2, 9, 4]), Start::Cold);
        }

        #[test]
        fn takes_the_longest_snapshot_that_the_prompt_begins_with() {
            let mut sequence = with((&[1, 2], 4));
            sequence.snapshot();
            sequence.tokens.extend([3, 4]);
            sequence.snapshot();
            sequence.tokens.push(5);
            assert_eq!(sequence.start(&[1, 2, 3, 4, 7]), Start::Snapshot(1, 4));
            assert_eq!(sequence.start(&[1, 2, 3, 4]), Start::Snapshot(0, 2));
            assert_eq!(sequence.start(&[1, 2, 8]), Start::Snapshot(0, 2));
            assert_eq!(sequence.start(&[2]), Start::Cold);
            sequence.live = false;
            assert_eq!(sequence.start(&[1, 2, 3, 4, 5, 6]), Start::Snapshot(1, 4));
        }
    }

    mod resume {
        use super::*;

        #[test]
        fn cuts_the_tokens_back_to_the_snapshot_and_keeps_the_newest_ones() {
            let mut sequence = with((&[1, 2, 3, 4, 5], 1));
            sequence.recurrent.ple_history[0] = 7.0;
            sequence.snapshot();
            sequence.tokens.extend([6, 7]);
            sequence.recurrent.ple_history[0] = 8.0;
            assert_eq!(sequence.resume(&[1, 2, 3, 4, 5, 9]), 5);
            assert_eq!(sequence.tokens, [1, 2, 3, 4, 5]);
            assert_eq!(sequence.recurrent.ple_history[0], 7.0);
            // A second snapshot replaces the first, as there is room for one.
            sequence.tokens.push(9);
            sequence.snapshot();
            assert_eq!(sequence.resume(&[1, 2, 3, 4, 5, 8]), 0);
            assert_eq!(sequence.recurrent.ple_history[0], 0.0);
        }
    }
}
