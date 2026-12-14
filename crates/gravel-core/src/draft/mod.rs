//! Speculative decoding: a small model drafts tokens, and one window of the engine verifies several at once. See
//! `docs/spec/drafting.md`.
//!
//! - [`Drafter`]: a drafter's weights and buffers on a card. [`Drafter::sequence`] makes what one sequence needs of its own,
//!   a [`DraftSequence`], so several sequences can share a drafter.
//! - [`WindowPolicy`]: how many drafts a window verifies.
//! - [`verify`]: which drafts are kept.
//! - [`Rounds`]: a sequence's loop, which [`crate::decode::Generation`] calls for every token.
//!
//! # A round
//!
//! ```text
//! follow   the drafter's state takes in the rows that the last window committed
//! propose  it drafts up to 7 tokens after the last one, the anchor
//! window   the engine runs the anchor and the drafts that the policy picked
//! verify   the tokens that follow are known, one more than the drafts that were kept
//! ```
//!
//! The window stays uncommitted until its tokens have been taken, because the caller may replace any of them. What is
//! committed is then exactly what would have run without drafting: everything but the last token.

mod dflash;
mod mtp;
pub mod policy;
mod rounds;
pub mod verify;

use gravel_kernels::dense::{Linear, WeightFormat};
use gravel_kernels::head::Sampling;
pub(crate) use gravel_kernels::mtp::InputRows;
use gravel_model::pack::Pack;
use gravel_model::vision::ImagePositions;
use gravel_sys::cuda::{Context, DevicePtr, Stream};
use std::time::Duration;

use crate::decode::{DecodeError, Result, WindowTiming};
pub(crate) use dflash::{PassRows, Taps};
pub use policy::WindowPolicy;
pub(crate) use rounds::{Limits, Rounds};
use verify::{Draft, Random};

/// The most drafts of a window: it has 8 rows, and the first is the anchor.
pub const MAX_DRAFTS: usize = crate::decode::WINDOW_ROWS - 1;

/// Which drafter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterKind {
    /// `DFlash` 2.
    Dflash2,
    /// The checkpoint's own MTP layer.
    Mtp,
}

/// How to draft.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftConfig {
    /// The drafter.
    pub kind: DrafterKind,
    /// Always verify this many drafts where the limits allow it, instead of asking the policy. For tests and measurements.
    pub drafts: Option<usize>,
}

impl DraftConfig {
    /// A drafter whose windows the policy sizes.
    #[must_use]
    pub const fn new(kind: DrafterKind) -> Self {
        Self { kind, drafts: None }
    }
}

/// What drafts and their verification did so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftCounters {
    /// Drafts that were verified, by position.
    pub proposed: [u64; MAX_DRAFTS],
    /// Those that were kept.
    pub kept: [u64; MAX_DRAFTS],
    /// Windows, those without drafts included.
    pub windows: u64,
    /// Tokens that came out of them.
    pub tokens: u64,
}

impl DraftCounters {
    /// Tokens per window, which others call the acceptance length.
    #[must_use]
    #[expect(clippy::cast_precision_loss, reason = "counts stay far below 2^53")]
    pub fn acceptance_length(&self) -> f64 {
        self.tokens as f64 / self.windows.max(1) as f64
    }
}

/// One round.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RoundRecord {
    /// Drafts that the window verified. It had one row more.
    pub drafts: usize,
    /// Those that were kept.
    pub kept: usize,
    /// Tokens that came out.
    pub tokens: usize,
    /// Whether the drafter ran, also if none of its drafts was verified.
    pub is_drafted: bool,
    /// The whole round.
    pub total: Duration,
    /// The part of it before the window: bringing the drafter up to date and drafting.
    pub drafter: Duration,
    /// The part of the window that the CPU spent on experts.
    pub experts: Duration,
    /// The margins of the verified drafts, in logits. See [`verify::Draft`].
    pub margins: [f32; MAX_DRAFTS],
    /// Where the window's time went.
    pub window: WindowTiming,
}

/// Bytes a drafter takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftBytes {
    /// On the card.
    pub card: usize,
    /// Pinned RAM.
    pub host: usize,
}

/// Sizes of the engine that a drafter's buffers depend on.
#[derive(Clone, Copy, Debug)]
pub struct DraftSizes {
    /// How its linear layers are stored.
    pub format: WeightFormat,
    /// Tokens of a pass of the prompt path, or 0 without one.
    pub pass: usize,
    /// Tokens of context.
    pub context: usize,
}

impl DrafterKind {
    /// The most drafts it makes in a round.
    #[must_use]
    pub fn most_drafts(self) -> usize {
        match self {
            Self::Dflash2 => MAX_DRAFTS,
            Self::Mtp => mtp::STEPS,
        }
    }

    /// What the drafter needs.
    #[must_use]
    pub fn bytes(self, sizes: DraftSizes) -> DraftBytes {
        match self {
            Self::Dflash2 => dflash::bytes(sizes),
            Self::Mtp => mtp::bytes(sizes),
        }
    }
}

/// What a drafter uses of the target, on the target's card.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Target<'a> {
    /// The card.
    pub context: &'a Context,
    /// The stream that the engine's launches go to.
    pub stream: &'a Stream,
    /// The embedding, BF16 `[248320, 2048]`.
    pub embedding: DevicePtr,
    /// The output head.
    pub head: Linear,
}

/// Rows that the target has committed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CommittedRows<'a> {
    /// The first row's position.
    pub position: usize,
    /// The tapped features of the rows, BF16 `[rows, 10240]`. A pass has only those of its last rows.
    pub features: DevicePtr,
    /// How many of the last rows have features.
    pub tapped: usize,
    /// The streams that the last layer left for the rows, BF16 `[rows, 4, 2048]`.
    pub streams: DevicePtr,
    /// The token after each row.
    pub next: &'a [u32],
    /// What the target's input had in place of the embeddings of some of those tokens: the rows of an image. Their `first`
    /// counts from the first row.
    pub inputs: &'a [InputRows<'a>],
    /// The rotary positions of the sequence.
    pub positions: &'a ImagePositions,
}

/// What to draft.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ask {
    /// The last token, which has not run.
    pub anchor: u32,
    /// Its position: the number of committed tokens.
    pub position: usize,
    /// How the target chooses.
    pub sampling: Sampling,
    /// The most drafts of use.
    pub limit: usize,
}

/// What a drafter says to a sequence that another kind of drafter made.
const OTHERS_SEQUENCE: DecodeError = DecodeError::Misuse("the sequence belongs to another drafter");

/// A drafter's weights and buffers on one card.
pub(crate) enum Drafter {
    /// `DFlash` 2.
    Dflash(Box<dflash::DflashDrafter>),
    /// The MTP layer.
    Mtp(Box<mtp::MtpDrafter>),
}

/// What a drafter keeps for one sequence.
pub(crate) enum DraftSequence {
    /// For `DFlash` 2.
    Dflash(dflash::DflashSequence),
    /// For the MTP layer.
    Mtp(mtp::MtpSequence),
}

impl Drafter {
    /// Loads a drafter.
    pub fn load(
        (kind, pack, target, sizes): (DrafterKind, &Pack, &Target<'_>, DraftSizes),
    ) -> Result<Self> {
        match kind {
            DrafterKind::Dflash2 => Ok(Self::Dflash(Box::new(dflash::DflashDrafter::load((
                pack, target, sizes,
            ))?))),
            DrafterKind::Mtp => Ok(Self::Mtp(Box::new(mtp::MtpDrafter::load((
                pack, target, sizes,
            ))?))),
        }
    }

    /// The kind.
    pub fn kind(&self) -> DrafterKind {
        match self {
            Self::Dflash(_) => DrafterKind::Dflash2,
            Self::Mtp(_) => DrafterKind::Mtp,
        }
    }

    /// The buffers that the target's hidden states are copied to while it runs, if the drafter reads any that are gone when
    /// the target is done.
    pub fn taps(&self, (context, sizes): (&Context, DraftSizes)) -> Result<Option<Taps>> {
        match self {
            Self::Dflash(drafter) => Taps::new((context, drafter.kernels(), sizes.pass)).map(Some),
            Self::Mtp(_) => Ok(None),
        }
    }

    /// Makes the memory of a sequence.
    pub fn sequence(&self, (target, sizes): (&Target<'_>, DraftSizes)) -> Result<DraftSequence> {
        match self {
            Self::Dflash(drafter) => Ok(DraftSequence::Dflash(drafter.sequence(target)?)),
            Self::Mtp(drafter) => Ok(DraftSequence::Mtp(
                drafter.sequence((target, sizes.context))?,
            )),
        }
    }

    /// Queues the update of a sequence's state with rows that the target committed. The rows must still be in the memory
    /// that the target left them in.
    pub fn follow(
        &self,
        (target, sequence, rows): (&Target<'_>, &mut DraftSequence, &CommittedRows<'_>),
    ) -> Result<()> {
        match (self, sequence) {
            (Self::Dflash(drafter), DraftSequence::Dflash(sequence)) => {
                drafter.follow((target, sequence, rows))
            }
            (Self::Mtp(drafter), DraftSequence::Mtp(sequence)) => {
                drafter.follow((target, sequence, rows))
            }
            _ => Err(OTHERS_SEQUENCE),
        }
    }

    /// Drafts the tokens after the anchor, in a sequence with these rotary positions. Everything that the target committed
    /// must have been followed, or the drafts are worse. Waits for the card.
    pub fn propose(
        &self,
        (target, sequence, (ask, random, positions)): (
            &Target<'_>,
            &mut DraftSequence,
            (&Ask, &mut Random, &ImagePositions),
        ),
    ) -> Result<Vec<Draft>> {
        match (self, sequence) {
            // `DFlash` 2 rotates by the token's index, as `SGLang` does, also after an image.
            (Self::Dflash(drafter), DraftSequence::Dflash(sequence)) => {
                drafter.propose((target, sequence, (ask, random)))
            }
            (Self::Mtp(drafter), DraftSequence::Mtp(sequence)) => {
                drafter.propose((target, sequence, (ask, random, positions)))
            }
            _ => Err(OTHERS_SEQUENCE),
        }
    }
}

impl DraftSequence {
    /// Makes the state that of a text whose first `position` tokens are the same as before, and forgets what came after. If
    /// the state does not reach that far, or no longer holds all of it, the drafter starts from what there is.
    pub fn rewind(&mut self, position: usize) {
        match self {
            Self::Dflash(sequence) => sequence.rewind(position),
            Self::Mtp(sequence) => sequence.rewind(position),
        }
    }
}

/// A position or count in the kernels' type.
fn word(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| DecodeError::Misuse("a position does not fit 32 bits"))
}
