//! The engine's side of drafting: what `crate::draft` needs of its card and its windows.

use gravel_kernels::head::SupportLayout;
use gravel_model::geometry::LAYERS;
use gravel_model::pack::Pack;
use gravel_sys::cuda::DevicePtr;

use super::engine::{Engine, EngineConfig};
use super::error::{DecodeError, Result};
use super::window::CardWindow;
use crate::draft::verify::{Distribution, Draft, Random};
use crate::draft::{
    Ask, CommittedRows, DraftBytes, DraftConfig, DraftCounters, DraftSequence, DraftSizes, Drafter,
    DrafterKind, RoundRecord, Taps, Target, WindowPolicy,
};

/// Rows that the engine just committed, and where their hidden states are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fed {
    /// The first rows of the last window.
    Window(usize),
    /// A pass of the prompt path, with all its rows.
    Pass(usize),
}

impl Fed {
    /// The rows.
    pub const fn rows(self) -> usize {
        match self {
            Self::Window(rows) | Self::Pass(rows) => rows,
        }
    }
}

/// A drafter and what it learned.
pub(super) struct Drafting {
    /// How to draft.
    config: DraftConfig,
    /// The drafter.
    drafter: Drafter,
    /// The current sequence's part.
    sequence: DraftSequence,
    /// Sizes the windows.
    policy: WindowPolicy,
    /// Counts.
    counters: DraftCounters,
    /// Rows that the drafter has not followed yet.
    waiting: Option<Waiting>,
    /// The rounds so far, if somebody wants to know.
    trace: Option<Vec<RoundRecord>>,
}

/// Committed rows whose hidden states are still where the last window or pass left them, and which the drafter follows once
/// the token after the last one is certain. They stay here from one generation to the next, because that token can be the
/// first of the next turn.
#[derive(Clone, Debug)]
struct Waiting {
    /// Where the rows are.
    fed: Fed,
    /// The token after each of them but the last.
    next: Vec<u32>,
    /// Committed tokens after them.
    end: usize,
    /// The number of the engine's last window then. A later one has overwritten the hidden states.
    window: u32,
}

/// What a drafter sees of the card.
fn target(card: &CardWindow) -> Target<'_> {
    Target {
        context: card.context(),
        stream: &card.stream,
        embedding: card.embedding,
        head: card.weights.head,
    }
}

/// The sizes that a configuration gives a drafter.
fn sizes(config: &EngineConfig) -> DraftSizes {
    DraftSizes {
        format: config.format,
        pass: config.prompt.map_or(0, |size| size.pass),
        context: config.context,
    }
}

/// What the configured drafter takes, or nothing.
pub(super) fn bytes(config: &EngineConfig) -> DraftBytes {
    config
        .drafter
        .map_or_else(DraftBytes::default, |draft| draft.kind.bytes(sizes(config)))
}

impl EngineConfig {
    /// What the configured drafter takes on the card and in pinned RAM, or nothing without one.
    #[must_use]
    pub fn drafter_bytes(&self) -> DraftBytes {
        bytes(self)
    }

    /// Refuses a drafter together with several sequences. [`Engine::load`] does it too, but only after the experts were read
    /// into RAM.
    ///
    /// # Errors
    ///
    /// Fails with the number of sequences.
    pub fn check_drafter(&self) -> Result<()> {
        if self.drafter.is_some() && self.sequences > 1 {
            return Err(DecodeError::DraftSlots(self.sequences));
        }

        Ok(())
    }
}

impl Drafting {
    /// Loads the configured drafter, if there is one, and connects the card's windows to it. Must come before the windows are
    /// captured.
    pub fn load(
        (pack, card, config): (&Pack, &mut CardWindow, &EngineConfig),
    ) -> Result<Option<Self>> {
        let Some(draft) = config.drafter else {
            return Ok(None);
        };
        if config.layers != LAYERS {
            return Err(DecodeError::Misuse(
                "a drafter needs all 40 layers of the target",
            ));
        }

        let sizes = sizes(config);
        let drafter = Drafter::load((draft.kind, pack, &target(card), sizes))?;
        let taps = drafter.taps((card.context(), sizes))?;
        card.observe(taps)?;
        let sequence = drafter.sequence((&target(card), sizes))?;
        Ok(Some(Self {
            config: draft,
            drafter,
            sequence,
            policy: WindowPolicy::new(draft.kind.most_drafts()),
            counters: DraftCounters::default(),
            waiting: None,
            trace: None,
        }))
    }

    /// Forgets the sequence.
    pub fn forget(&mut self) {
        self.waiting = None;
        self.sequence.rewind(0);
    }
}

impl Engine {
    /// The drafter, if one is configured.
    #[must_use]
    pub fn drafter(&self) -> Option<DrafterKind> {
        self.drafting
            .as_ref()
            .map(|drafting| drafting.drafter.kind())
    }

    /// What drafts and their verification did so far. All zero without a drafter.
    #[must_use]
    pub fn draft_counters(&self) -> DraftCounters {
        self.drafting
            .as_ref()
            .map_or_else(DraftCounters::default, |drafting| drafting.counters)
    }

    /// Brings the drafter to the position that the engine starts a generation from, where `next` is the first token to run.
    /// Returns how to draft, or `None` without a drafter.
    ///
    /// After an answer that goes on, the drafter knows everything. After a snapshot it knows what its state still holds of
    /// the tokens before, and otherwise nothing. What it lacks costs acceptance and never correctness.
    pub(crate) fn resume_drafting(&mut self, next: u32) -> Result<Option<DraftConfig>> {
        let position = self.position();
        let window = self.window;
        let Some(drafting) = &mut self.drafting else {
            return Ok(None);
        };
        let config = drafting.config;
        let is_current = |waiting: &Waiting| waiting.end == position && waiting.window == window;
        if position > 0 && drafting.waiting.as_ref().is_some_and(is_current) {
            self.complete_follow(next)?;
            return Ok(Some(config));
        }

        drafting.waiting = None;
        drafting.sequence.rewind(position);
        Ok(Some(config))
    }

    /// Lets the drafter take in rows that were just committed, with the token after each of them. The token after the last one
    /// may be missing because it can still change: [`Self::complete_follow`] then has to come before anything else runs. Does
    /// not wait for the card.
    pub(crate) fn follow(&mut self, (fed, next): (Fed, &[u32])) -> Result<()> {
        if next.len() + 1 == fed.rows() {
            let waiting = Waiting {
                fed,
                next: next.to_vec(),
                end: self.position(),
                window: self.window,
            };
            if let Some(drafting) = &mut self.drafting {
                drafting.waiting = Some(waiting);
            }

            return Ok(());
        }

        let result = self.follow_rows((fed, next));
        self.note_failure(result.as_ref().err());
        result
    }

    /// Lets the drafter take in the rows that still waited for the token after the last one, if there are any.
    pub(crate) fn complete_follow(&mut self, next: u32) -> Result<()> {
        let waiting = self
            .drafting
            .as_mut()
            .and_then(|drafting| drafting.waiting.take());
        let Some(Waiting {
            fed,
            next: mut known,
            ..
        }) = waiting
        else {
            return Ok(());
        };
        known.push(next);
        self.follow((fed, &known))
    }

    /// [`Self::follow`] without its bookkeeping.
    fn follow_rows(&mut self, (fed, next): (Fed, &[u32])) -> Result<()> {
        let position = self.position();
        let Some(drafting) = &mut self.drafting else {
            return Ok(());
        };
        if next.len() != fed.rows() || fed.rows() > position {
            return Err(DecodeError::Misuse(
                "the drafter follows committed rows, each with the token after it",
            ));
        }

        let taps = self.card.taps.as_ref();
        let untapped = (DevicePtr::NULL, 0);
        let ((features, tapped), streams) = match fed {
            Fed::Window(_) => (
                taps.map_or(untapped, Taps::window_features),
                self.card.streams_at(),
            ),
            Fed::Pass(rows) => (
                taps.map_or(untapped, |taps| taps.pass_features(rows)),
                self.prompt
                    .as_ref()
                    .map_or(DevicePtr::NULL, |prompt| prompt.streams_at(0)),
            ),
        };
        let first = position - fed.rows();
        let images = &self.images[self.slot];
        // The token after each row is the one at the next index. Where that is an image's, the target's input had the image's
        // row, and `SGLang`'s MTP takes that row too. The row after the last of a part of the prompt is only kept if its image
        // began in this part; otherwise the token's own embedding stands for it, as in `SGLang` after each part of a prompt.
        let inputs = images.inputs(&(first + 1..position + 1));
        let rows = CommittedRows {
            position: first,
            features,
            tapped,
            streams,
            next,
            inputs: &inputs,
            positions: images.images().positions(),
        };
        drafting
            .drafter
            .follow((&target(&self.card), &mut drafting.sequence, &rows))
    }

    /// Drafts tokens after the last one. Waits for the card.
    pub(crate) fn propose(&mut self, (ask, random): (&Ask, &mut Random)) -> Result<Vec<Draft>> {
        let Some(drafting) = &mut self.drafting else {
            return Ok(Vec::new());
        };
        let positions = self.images[self.slot].images().positions();
        let result = drafting.drafter.propose((
            &target(&self.card),
            &mut drafting.sequence,
            (ask, random, positions),
        ));
        self.note_failure(result.as_ref().err());
        result
    }

    /// Whether the next round should draft, if at most `limit` drafts are of use. Must be asked once for each round that the policy
    /// sizes, before anything is drawn.
    pub(crate) fn wants_drafts(&mut self, limit: usize) -> bool {
        self.drafting
            .as_mut()
            .is_some_and(|drafting| drafting.policy.wants_drafts(limit))
    }

    /// How many of these drafts to verify.
    pub(crate) fn pick_drafts(&mut self, (drafts, limit): (&[Draft], usize)) -> usize {
        self.drafting.as_mut().map_or(0, |drafting| {
            drafting
                .policy
                .drafts((drafts.iter().map(|draft| draft.margin), limit))
        })
    }

    /// Verifies this many drafts from the next generation on, or as many as the policy picks. For measurements. Does nothing
    /// without a drafter.
    pub fn set_drafts(&mut self, drafts: Option<usize>) {
        if let Some(drafting) = &mut self.drafting {
            drafting.config.drafts = drafts;
        }
    }

    /// Records every round from now on.
    pub fn record_rounds(&mut self) {
        if let Some(drafting) = &mut self.drafting {
            drafting.trace = Some(Vec::new());
        }
    }

    /// Takes the rounds recorded since the last call.
    pub fn take_rounds(&mut self) -> Vec<RoundRecord> {
        self.drafting
            .as_mut()
            .and_then(|drafting| drafting.trace.as_mut())
            .map_or_else(Vec::new, std::mem::take)
    }

    /// Takes note of a round and the drafts it verified.
    pub(crate) fn learn(&mut self, (drafts, round): (&[Draft], &RoundRecord)) {
        let Some(drafting) = &mut self.drafting else {
            return;
        };
        let margins = drafts.iter().map(|draft| draft.margin);
        drafting.policy.learn((margins, round));
        let RoundRecord { kept, tokens, .. } = *round;
        if let Some(trace) = &mut drafting.trace {
            trace.push(*round);
        }

        let counters = &mut drafting.counters;
        for proposed in &mut counters.proposed[..drafts.len()] {
            *proposed += 1;
        }

        for count in &mut counters.kept[..kept] {
            *count += 1;
        }

        counters.windows += 1;
        counters.tokens += tokens as u64;
    }

    /// What a row of the last window would be sampled from, after temperature, top-k and top-p.
    pub(crate) fn distribution(&self, row: usize) -> Result<Distribution> {
        let mut words = [0u32; SupportLayout::WORDS];
        self.card.support((row, &mut words))?;
        Distribution::from_support(&words).ok_or(DecodeError::NotFinite {
            row,
            position: self.position() + row,
        })
    }
}

#[cfg(test)]
mod tests {
    mod check_drafter {
        use super::super::{DraftConfig, DrafterKind, EngineConfig};

        /// What the check says about a drafter and a number of sequences.
        fn check((drafter, sequences): (Option<DrafterKind>, usize)) -> Option<String> {
            let config = EngineConfig {
                drafter: drafter.map(DraftConfig::new),
                sequences,
                ..EngineConfig::new(4096)
            };
            config.check_drafter().err().map(|error| error.to_string())
        }

        #[test]
        fn refuses_a_drafter_with_several_sequences() {
            assert_eq!(check((None, 8)), None);
            for kind in [DrafterKind::Dflash2, DrafterKind::Mtp] {
                assert_eq!(check((Some(kind), 1)), None);
                let error = check((Some(kind), 2)).unwrap();
                assert!(error.contains("one slot only, not with 2"), "{error}");
            }
        }
    }
}
