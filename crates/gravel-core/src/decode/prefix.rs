//! Which tokens are committed, where snapshots of them exist, and where a new prompt can start. This is the part
//! of prefix reuse that needs no card. See `docs/spec/prefix-reuse.md`.

use std::cmp::Ordering;

use crate::vision::PromptImages;

/// A snapshot and the committed tokens it was taken after.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Point {
    /// Committed tokens, at least 1.
    pub position: usize,
    /// Its slot.
    pub slot: usize,
}

/// Where a prompt can start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Start {
    /// At its first token.
    Cold,
    /// After everything that is committed.
    Live,
    /// At a snapshot.
    Point(Point),
}

/// The committed tokens of a sequence and its snapshots.
///
/// A snapshot leaves out the KV cells, which stay on the card, so it is only worth something while the cells before
/// its position are those it was taken with. New tokens are always written after the committed ones, so it is enough
/// to forget the later snapshots whenever the sequence goes back.
///
/// Nothing here grows with use: the tokens are bounded by the context and the snapshots by the slots.
#[derive(Debug)]
pub(super) struct History {
    /// The committed tokens.
    tokens: Vec<u32>,
    /// The snapshots, the earliest first, each at another position.
    points: Vec<Point>,
    /// How many slots there are, at least 1.
    slots: usize,
}

/// What removing the snapshot at `this` would cost, from the positions around it: the tokens that would have to run
/// again, times how likely a prompt is to need them.
///
/// It is needed by prompts that leave the committed tokens between it and the next snapshot. Such prompts are
/// assumed to leave them near the end (the last answer comes back changed, or the last question is asked again) or
/// near the start (another conversation with the same system prompt), and rarely in between. So the density is taken
/// as one over the distance from either end, of which this is the integral. That is an assumption, not a measurement.
#[expect(clippy::cast_precision_loss, reason = "positions are far below 2^52")]
fn loss((before, this, next, end): (usize, usize, usize, usize)) -> f64 {
    let ratio = |larger: usize, smaller: usize| ((larger + 1) as f64 / (smaller + 1) as f64).ln();
    let likely = ratio(next, this) + ratio(end - this, end - next);
    likely * (this - before) as f64
}

impl History {
    /// An empty sequence, with the number of slots for snapshots and the most tokens there can be.
    pub fn new((slots, context): (usize, usize)) -> Self {
        Self {
            tokens: Vec::with_capacity(context),
            points: Vec::with_capacity(slots),
            slots,
        }
    }

    /// Adds tokens that were committed.
    pub fn commit(&mut self, tokens: &[u32]) {
        self.tokens.extend_from_slice(tokens);
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.points.clear();
    }

    /// The latest place a prompt can start at. One token is always left to run, because the first new token is
    /// chosen from its row. The images are those that the committed tokens ran with and those of the prompt: equal
    /// tokens are not enough where an image is.
    pub fn start(
        &self,
        (prompt, (ours, theirs)): (&[u32], (&PromptImages, &PromptImages)),
    ) -> Start {
        let pairs = self.tokens.iter().zip(prompt);
        let common = pairs.take_while(|(left, right)| left == right).count();
        let common = PromptImages::shared_prefix((ours, theirs, common));
        let most = common.min(prompt.len().saturating_sub(1));
        if most > 0 && most == self.tokens.len() {
            return Start::Live;
        }

        let usable = |point: &&Point| point.position <= most;
        let latest = self.points.iter().rev().find(usable);
        latest.map_or(Start::Cold, |point| Start::Point(*point))
    }

    /// Goes back to a snapshot. The later ones are lost, because the cells they need are about to be overwritten.
    pub fn rewind(&mut self, point: Point) {
        self.tokens.truncate(point.position);
        self.points.retain(|kept| kept.position <= point.position);
    }

    /// Whether a snapshot of the committed tokens would be new.
    pub fn is_new_point(&self) -> bool {
        let position = self.tokens.len();
        position > 0
            && self
                .points
                .last()
                .is_none_or(|last| last.position < position)
    }

    /// Finds a slot for a new snapshot after all the others: a free one, or that of the least useful snapshot, which
    /// is then gone. The latest one stays if there is another, because it is where the last turn began.
    fn claim(&mut self) -> usize {
        let used = |slot: &usize| self.points.iter().any(|point| point.slot == *slot);
        if let Some(free) = (0..self.slots).find(|slot| !used(slot)) {
            return free;
        }

        let end = self.tokens.len();
        let position = |index: usize| self.points.get(index).map_or(end, |point| point.position);
        let candidates = self.points.len().saturating_sub(1).max(1);
        let losses = (0..candidates).map(|index| {
            let before = index.checked_sub(1).map_or(0, position);
            (
                index,
                loss((before, position(index), position(index + 1), end)),
            )
        });
        let least = losses.min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let index = least.map_or(0, |(index, _)| index);
        self.points.remove(index).slot
    }

    /// Records a snapshot of the committed tokens, which the caller then has to take. [`Self::is_new_point`] must
    /// hold.
    pub fn add_point(&mut self) -> Point {
        let slot = self.claim();
        let point = Point {
            position: self.tokens.len(),
            slot,
        };
        self.points.push(point);
        point
    }
}

#[cfg(test)]
mod tests {
    use super::{History, Point, Start};
    use crate::vision::PromptImages;

    /// Where a prompt without images can start.
    fn start((history, prompt): (&History, &[u32])) -> Start {
        let none = PromptImages::default();
        history.start((prompt, (&none, &none)))
    }

    /// A history of tokens 0, 1, 2 and so on, with snapshots at these positions and no free slots.
    fn history((length, positions): (u32, &[usize])) -> History {
        let mut history = History::new((positions.len().max(1), length as usize));
        let tokens: Vec<u32> = (0..length).collect();
        let mut done = 0;
        for position in positions {
            history.commit(&tokens[done..*position]);
            done = *position;
            take(&mut history);
        }

        history.commit(&tokens[done..]);
        history
    }

    /// Takes a snapshot, as the engine does.
    fn take(history: &mut History) {
        if history.is_new_point() {
            history.add_point();
        }
    }

    /// The positions of the snapshots.
    fn positions(history: &History) -> Vec<usize> {
        history.points.iter().map(|point| point.position).collect()
    }

    /// How many tokens a prompt reuses, and whether from the live state.
    fn reused((history, prompt): (&History, &[u32])) -> (usize, bool) {
        match start((history, prompt)) {
            Start::Cold => (0, false),
            Start::Live => (history.tokens.len(), true),
            Start::Point(point) => (point.position, false),
        }
    }

    /// The first tokens of the history, and then others.
    fn leaving((at, length): (u32, u32)) -> Vec<u32> {
        (0..at)
            .chain((at..length).map(|token| token + 1000))
            .collect()
    }

    mod start {
        use super::*;

        #[test]
        fn continues_only_after_every_committed_token() {
            let history = history((100, &[40, 80]));
            assert_eq!(reused((&history, &leaving((100, 101)))), (100, true));
            assert_eq!(reused((&history, &leaving((100, 500)))), (100, true));
            assert_eq!(reused((&history, &leaving((99, 500)))), (80, false));
        }

        #[test]
        fn leaves_a_token_to_run() {
            let history = history((100, &[40, 80]));
            // Equal to the committed tokens, shorter, and exactly as long as a snapshot.
            assert_eq!(reused((&history, &leaving((100, 100)))), (80, false));
            assert_eq!(reused((&history, &leaving((81, 81)))), (80, false));
            assert_eq!(reused((&history, &leaving((80, 80)))), (40, false));
            assert_eq!(reused((&history, &leaving((40, 40)))), (0, false));
            assert_eq!(reused((&history, &[])), (0, false));
        }

        #[test]
        fn takes_the_latest_snapshot_of_the_common_tokens() {
            let history = history((100, &[40, 80]));
            assert_eq!(reused((&history, &leaving((80, 90)))), (80, false));
            assert_eq!(reused((&history, &leaving((79, 90)))), (40, false));
            assert_eq!(reused((&history, &leaving((40, 90)))), (40, false));
            assert_eq!(reused((&history, &leaving((39, 90)))), (0, false));
            assert_eq!(reused((&history, &leaving((0, 90)))), (0, false));
        }

        /// Two prompts that differ only in an image have the same tokens. They share what is before it and nothing after.
        #[test]
        fn does_not_take_one_image_for_another() {
            // 10 tokens of text, 4 of an image, and text.
            let tokens: Vec<u32> = (0..10)
                .chain([gravel_tokenizer::ids::IMAGE_PAD; 4])
                .chain(20..40)
                .collect();
            let mut history = History::new((4, 100));
            for piece in [&tokens[..8], &tokens[8..12], &tokens[12..20], &tokens[20..]] {
                take(&mut history);
                history.commit(piece);
            }

            assert_eq!(positions(&history), [8, 12, 20]);
            let images = |level| PromptImages::flat((&tokens, &[level]));
            let longer = [&tokens[..], &[99]].concat();
            let with = |prompt: &[u32], theirs: &PromptImages| match history
                .start((prompt, (&images(1), theirs)))
            {
                Start::Cold => 0,
                Start::Live => usize::MAX,
                Start::Point(point) => point.position,
            };
            assert_eq!(with(&longer, &images(1)), usize::MAX);
            assert_eq!(with(&tokens, &images(1)), 20);
            assert_eq!(with(&longer, &images(2)), 8);
            assert_eq!(with(&longer, &PromptImages::default()), 8);
            // A snapshot inside the image serves a prompt that leaves the tokens right after it.
            let leaves = [&tokens[..14], &[99, 98]].concat();
            assert_eq!(with(&leaves, &images(1)), 12);
            assert_eq!(with(&leaves, &images(2)), 8);
        }

        #[test]
        fn is_cold_without_tokens() {
            let mut history = history((100, &[40]));
            history.clear();
            assert_eq!(start((&history, &[0, 1, 2])), Start::Cold);
            assert_eq!(history.points.len(), 0);
        }
    }

    mod rewind {
        use super::*;

        #[test]
        fn forgets_the_snapshots_after_it_and_keeps_those_before() {
            let mut history = history((100, &[20, 40, 80]));
            let point = history.points[1];
            history.rewind(point);
            assert_eq!(history.tokens.len(), 40);
            assert_eq!(positions(&history), [20, 40]);
            // The same snapshot serves again, after other tokens.
            history.commit(&[7; 50]);
            assert_eq!(start((&history, &leaving((90, 95)))), Start::Point(point));
        }
    }

    mod is_new_point {
        use super::*;

        #[test]
        fn refuses_an_empty_sequence_and_a_second_one_at_a_position() {
            let mut history = History::new((4, 100));
            assert!(!history.is_new_point());
            history.commit(&[1, 2]);
            assert!(history.is_new_point());
            history.add_point();
            assert!(!history.is_new_point());
            history.commit(&[3]);
            assert!(history.is_new_point());
        }
    }

    mod add_point {
        use super::*;

        #[test]
        fn keeps_the_last_two_turns_and_a_spread_of_the_rest() {
            let mut history = History::new((4, 20_000));
            for turn in 1..=40 {
                history.commit(&[0; 500]);
                history.add_point();
                let found = positions(&history);
                assert_eq!(found.len(), turn.min(4));
                assert_eq!(found[found.len() - 1], turn * 500);
                assert!(turn < 2 || found[found.len() - 2] == (turn - 1) * 500);
            }

            let found = positions(&history);
            assert!(found[0] < 15_000, "{found:?}");
        }

        #[test]
        fn gives_up_one_that_saves_little_before_one_that_saves_much() {
            let mut history = history((3001, &[40, 1500, 2500, 3000]));
            history.add_point();
            assert_eq!(positions(&history), [1500, 2500, 3000, 3001]);
        }

        #[test]
        fn reuses_the_slot_of_the_snapshot_it_gives_up() {
            let mut history = history((200, &[50, 100]));
            let freed = history.points[0].slot;
            let want = Point {
                position: 200,
                slot: freed,
            };
            assert_eq!(history.add_point(), want);
            assert_eq!(positions(&history), [100, 200]);
        }

        #[test]
        fn works_with_a_single_slot() {
            let mut history = history((20, &[10]));
            history.add_point();
            assert_eq!(positions(&history), [20]);
        }

        #[test]
        fn never_takes_more_memory_over_many_turns() {
            const CONTEXT: usize = 4096;
            let mut history = History::new((4, CONTEXT));
            let memory = |history: &History| {
                let (tokens, points) = (&history.tokens, &history.points);
                (
                    (tokens.as_ptr(), tokens.capacity()),
                    (points.as_ptr(), points.capacity()),
                )
            };
            let before = memory(&history);
            for turn in 0..10_000_usize {
                // Turns that continue, go back by different amounts, and start anew.
                let kept = history.tokens.len() * (turn % 5) / 4;
                let mut prompt = history.tokens[..kept].to_vec();
                prompt.extend((0..=turn % 600).map(|_| u32::try_from(turn).unwrap()));
                prompt.truncate(CONTEXT);
                let reused = match start((&history, &prompt)) {
                    Start::Cold => {
                        history.clear();
                        0
                    }
                    Start::Live => history.tokens.len(),
                    Start::Point(point) => {
                        history.rewind(point);
                        point.position
                    }
                };
                assert!(reused < prompt.len());
                for piece in prompt[reused..].chunks(200) {
                    take(&mut history);
                    history.commit(piece);
                }

                assert!(history.tokens == prompt, "turn {turn}");
                let mut slots: Vec<usize> = history.points.iter().map(|point| point.slot).collect();
                slots.sort_unstable();
                slots.dedup();
                assert_eq!(slots.len(), history.points.len(), "a slot is used twice");
                assert!(slots.iter().all(|slot| *slot < 4));
                assert!(positions(&history).is_sorted_by(|a, b| a < b));
                assert_eq!(memory(&history), before, "turn {turn}");
            }
        }
    }
}
