//! The images of the sequences. See `docs/spec/vision-engine.md`.
//!
//! Each slot has its own images, and the rotary positions that follow from them, so two slots with different images do not
//! know of each other. Only the vision tower is shared, and it keeps nothing between two runs.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use gravel_kernels::qsa::NO_PLACE;
use gravel_model::geometry::HIDDEN;

use super::Engine;
use crate::decode::error::{DecodeError, Result};
use crate::decode::window::{ImageRun, PLACES_BEFORE};
use crate::draft::InputRows;
use crate::vision::{CardVision, PreparedImage, PromptImages, Region};

/// Rows of one sequence in a window or a pass.
#[derive(Clone, Debug)]
pub(super) struct Placed {
    /// The slot of the sequence.
    pub slot: usize,
    /// Their indexes in the sequence.
    pub range: Range<usize>,
    /// The first of them in the window or the pass.
    pub first: usize,
}

/// The images of the sequence in a slot.
#[derive(Debug, Default)]
pub(in crate::decode) struct SequenceImages {
    /// The images. After the sequence has ended, they are without their pixels.
    images: Arc<PromptImages>,
    /// The rows of images whose tokens have not all run, by their index.
    encoded: BTreeMap<usize, Vec<u16>>,
}

impl SequenceImages {
    /// Those of a new sequence.
    pub fn new(images: Arc<PromptImages>) -> Self {
        Self {
            images,
            encoded: BTreeMap::new(),
        }
    }

    /// What the sequence's tokens are, beside their ids.
    pub fn images(&self) -> &PromptImages {
        &self.images
    }

    /// The rotary positions of these tokens, after those of the [`PLACES_BEFORE`] tokens before them.
    pub fn places(&self, range: &Range<usize>) -> Vec<[u32; 3]> {
        (range.start..range.end + PLACES_BEFORE)
            .map(|shifted| match shifted.checked_sub(PLACES_BEFORE) {
                None => [NO_PLACE; 3],
                Some(index) => self
                    .images
                    .positions()
                    .at(index)
                    .map(|place| u32::try_from(place).unwrap_or(NO_PLACE)),
            })
            .collect()
    }

    /// The rows that images had in place of the embeddings of these tokens, as far as they are still kept, with `first`
    /// counted from the range's start. Those of an image are kept from its encoding until a window or pass runs after its
    /// last token, and an image is encoded when its first tokens run.
    pub(in crate::decode) fn inputs(&self, range: &Range<usize>) -> Vec<InputRows<'_>> {
        let placed = Placed {
            slot: 0,
            range: range.clone(),
            first: 0,
        };
        self.runs(&placed)
            .into_iter()
            .map(|run| InputRows {
                first: run.first,
                rows: run.rows,
            })
            .collect()
    }

    /// The rows that images have in place of the embeddings of these tokens.
    fn runs(&self, placed: &Placed) -> Vec<ImageRun<'_>> {
        let range = &placed.range;
        self.encoded
            .iter()
            .filter_map(|(index, rows)| {
                let span = self.images.images().get(*index)?.span;
                let (first, end) = (span.first.max(range.start), span.end().min(range.end));
                let rows = rows.get(
                    first.checked_sub(span.first)? * HIDDEN..end.checked_sub(span.first)? * HIDDEN,
                )?;
                (!rows.is_empty()).then_some(ImageRun {
                    first: placed.first + first - range.start,
                    rows,
                })
            })
            .collect()
    }
}

/// The rows that the images of every slot have in a window or a pass.
pub(super) fn image_runs<'a>(
    (images, placed): (&'a [SequenceImages], &[Placed]),
) -> Vec<ImageRun<'a>> {
    placed
        .iter()
        .flat_map(|placed| images[placed.slot].runs(placed))
        .collect()
}

impl Engine {
    /// Gives the current sequence the images of its prompt. Starting a sequence forgets them.
    ///
    /// This has to come before any token, reused ones included. The same tokens with other images are another prompt, so whatever
    /// decides what can be reused has to see the images too, as [`Self::resume`] does.
    ///
    /// # Errors
    ///
    /// Fails if the sequence has tokens already, or there are images and they are not configured.
    pub fn set_images(&mut self, images: Arc<PromptImages>) -> Result<()> {
        if self.open.is_some() || self.position() > 0 {
            return Err(DecodeError::Misuse(
                "the images of a prompt come before its first token",
            ));
        }

        self.check_images(&images)?;
        self.images[self.slot] = SequenceImages::new(images);
        Ok(())
    }

    /// Refuses images that nothing could encode.
    pub(super) fn check_images(&self, images: &PromptImages) -> Result<()> {
        if self.vision.is_none() && !images.is_empty() {
            return Err(DecodeError::Misuse("images are not configured"));
        }

        Ok(())
    }

    /// Frees the pixels of a slot's images, once nothing of its sequence is going to run any more. What tells the images
    /// apart is kept, so that the next prompt can still reuse the sequence.
    ///
    /// Without this, a slot that nobody uses would keep its share of the memory for images from everybody else.
    pub fn release_images(&mut self, slot: usize) {
        if let Some(own) = self.images.get_mut(slot) {
            *own = SequenceImages::new(Arc::new(own.images.without_pixels()));
        }
    }

    /// Runs the images that have tokens among these rows and are not encoded yet through the vision tower. It works in the ring, so
    /// no pass may be under way.
    pub(super) fn encode_images(&mut self, placed: &Placed) -> Result<()> {
        let range = &placed.range;
        let own = &mut self.images[placed.slot];
        own.encoded
            .retain(|index, _| own.images.images()[*index].span.end() > range.start);
        let images = Arc::clone(&own.images);
        let mut waiting: Vec<(usize, &PreparedImage)> = images
            .images()
            .iter()
            .enumerate()
            .filter(|(_, image)| image.span.first < range.end && image.span.end() > range.start)
            .filter(|(index, _)| !own.encoded.contains_key(index))
            .map(|(index, image)| match &image.image {
                Some(image) => Ok((index, &**image)),
                None => Err(DecodeError::Misuse("the pixels of an image were released")),
            })
            .collect::<Result<_>>()?;
        while !waiting.is_empty() {
            let (Some(vision), Some(prompt)) = (&self.vision, &self.prompt) else {
                return Err(DecodeError::Misuse("images are not configured"));
            };
            let (buffer, offset, bytes) = prompt.ring_region(self.experts.main());
            let region = Region {
                buffer,
                offset,
                bytes,
            };
            let all: Vec<&PreparedImage> = waiting.iter().map(|(_, image)| *image).collect();
            let count = CardVision::batch((&all, bytes))?;
            let rows = vision
                .encode((region, &self.card.stream, (&all[..count], self.image_limit)))?
                .ok_or(DecodeError::Stuck(self.image_limit))?;
            let indexes = waiting.drain(..count).map(|(index, _)| index);
            own.encoded.extend(indexes.zip(rows));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Placed, SequenceImages, image_runs};
    use crate::vision::PromptImages;
    use gravel_model::geometry::HIDDEN;
    use gravel_tokenizer::ids::IMAGE_PAD;
    use std::sync::Arc;

    /// A sequence with text, an encoded image of 4 tokens from token `first` on, whose rows have this value, and text.
    fn sequence((first, value): (usize, u16)) -> SequenceImages {
        let tokens = [vec![1; first], vec![IMAGE_PAD; 4], vec![1; 5]].concat();
        let mut images = SequenceImages::new(Arc::new(PromptImages::flat((&tokens, &[7]))));
        images.encoded.insert(0, vec![value; 4 * HIDDEN]);
        images
    }

    mod runs {
        use super::{HIDDEN, Placed, image_runs, sequence};

        #[test]
        fn belong_to_the_slot_of_the_rows() {
            let images = [sequence((2, 10)), sequence((6, 20))];
            let placed = |slot, range, first| Placed { slot, range, first };
            // The same indexes in both slots, with an image only in one of them, and one that is cut.
            let runs = image_runs((&images, &[placed(0, 5..9, 0), placed(1, 5..9, 4)]));
            let found: Vec<(usize, usize, u16)> = runs
                .iter()
                .map(|run| (run.first, run.rows.len() / HIDDEN, run.rows[0]))
                .collect();
            assert_eq!(found, [(0, 1, 10), (5, 3, 20)]);
            assert!(image_runs((&images, &[placed(0, 6..9, 0)])).is_empty());
        }
    }

    mod places {
        use super::{SequenceImages, sequence};
        use crate::decode::window::ControlWords;

        #[test]
        fn of_a_draft_window_of_text_are_the_indexes_of_all_its_rows() {
            // An anchor and up to 7 drafts, also where the 3 tokens before them do not exist.
            for rows in 1..=8usize {
                for position in [0, 1, 2, 3, 4095] {
                    let places = SequenceImages::default().places(&(position..position + rows));
                    let committed = u32::try_from(position).unwrap();
                    let tokens = vec![7; rows];
                    let words = ControlWords::new((1, committed, &tokens, &places));
                    for (at, place) in words.places.iter().enumerate() {
                        let index = (position + at).checked_sub(3).filter(|_| at < rows + 3);
                        let want = index.map_or(u32::MAX, |index| u32::try_from(index).unwrap());
                        assert_eq!(*place, [want; 3], "{rows} rows at {position}, place {at}");
                    }
                }
            }
        }

        #[test]
        fn follow_from_the_slots_own_images() {
            let with = sequence((2, 0));
            let without = SequenceImages::default();
            assert_eq!(without.places(&(6..7)), [[3; 3], [4; 3], [5; 3], [6; 3]]);
            // The image of 2x2 tokens takes 2 positions, so text after it is 2 behind.
            assert_eq!(
                with.places(&(6..7)),
                [[2, 2, 3], [2, 3, 2], [2, 3, 3], [4; 3]]
            );
            assert_eq!(with.places(&(0..1))[..3], [[u32::MAX; 3]; 3]);
        }
    }
}
