//! Positions: of patches in the tower, and of tokens in the text model once a prompt has images.

use super::{Grid, HEAD_DIM, POSITION_SIDE, SizeError};

/// Converts a coordinate, far below 2^24.
#[expect(clippy::cast_precision_loss, reason = "coordinates are far below 2^24")]
const fn float(value: usize) -> f32 {
    value as f32
}

/// The two learned positions that a patch mixes along one axis, as their index and weight: `index` of `size` patches.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a whole number from 0 to 47"
)]
pub fn position_taps((index, size): (usize, usize)) -> [(usize, f32); 2] {
    let last = POSITION_SIDE - 1;
    let source = float(index) * float(last) / float((size - 1).max(1));
    let floor = source.floor();
    let fraction = source - floor;
    let first = floor as usize;
    [
        (first.min(last), 1.0 - fraction),
        ((first + 1).min(last), fraction),
    ]
}

/// The angles of a patch's rotary embedding: those of its row, then those of its column. Each turns a pair of
/// dimensions half a head apart.
#[must_use]
pub fn axial_angles((row, column): (usize, usize)) -> [f32; HEAD_DIM / 2] {
    const AXIS: usize = HEAD_DIM / 4;
    std::array::from_fn(|index| {
        let place = if index < AXIS { row } else { column };
        let exponent = float(2 * (index % AXIS)) / float(HEAD_DIM / 2);
        float(place) * (1.0 / 10_000f32.powf(exponent))
    })
}

/// Where an image is in a prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    /// The index of its first token.
    pub first: usize,
    /// Its patches.
    pub grid: Grid,
}

impl ImageSpan {
    /// One past the index of its last token.
    #[must_use]
    pub const fn end(&self) -> usize {
        self.first + self.grid.tokens()
    }
}

/// The rotary positions of a prompt and of everything generated after it, per `get_rope_index`. They are a function
/// of the token's index, so nothing has to be kept when a sequence goes back to an earlier token.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImagePositions {
    /// The images in order, each with how far positions are behind the index before it and after it.
    spans: Vec<(ImageSpan, usize, usize)>,
}

impl ImagePositions {
    /// Lays out the images of a prompt, which must be in order.
    ///
    /// # Errors
    ///
    /// Fails if two images overlap.
    pub fn new(images: &[ImageSpan]) -> Result<Self, SizeError> {
        let mut spans: Vec<(ImageSpan, usize, usize)> = Vec::with_capacity(images.len());
        for image in images {
            let before = spans.last().map_or(0, |(_, _, after)| *after);
            let end = spans.last().map_or(0, |(span, _, _)| span.end());
            if image.first < end {
                return Err(SizeError::Tokens(end - image.first));
            }

            let (rows, columns) = image.grid.token_sides();
            let after = before + image.grid.tokens() - rows.max(columns);
            spans.push((*image, before, after));
        }

        Ok(Self { spans })
    }

    /// The position of the token at `index` in time, rows and columns. They are equal for text.
    #[must_use]
    pub fn at(&self, index: usize) -> [usize; 3] {
        let following = self
            .spans
            .partition_point(|(span, _, _)| span.first <= index);
        let Some((span, before, after)) = following.checked_sub(1).map(|last| self.spans[last])
        else {
            return [index; 3];
        };
        if index >= span.end() {
            return [index - after; 3];
        }

        let start = span.first - before;
        let (_, columns) = span.grid.token_sides();
        let token = index - span.first;
        [start, start + token / columns, start + token % columns]
    }

    /// Whether any image has a token in this range.
    #[must_use]
    pub fn has_images((positions, range): (&Self, &std::ops::Range<usize>)) -> bool {
        positions
            .spans
            .iter()
            .any(|(span, _, _)| span.first < range.end && span.end() > range.start)
    }
}

#[cfg(test)]
mod tests {
    use super::{Grid, ImagePositions, ImageSpan, position_taps};

    /// An image of `(rows, columns)` tokens.
    fn span((first, rows, columns): (usize, u32, u32)) -> ImageSpan {
        ImageSpan {
            first,
            grid: Grid::new((rows, columns)).unwrap(),
        }
    }

    mod position_taps_of {
        use super::position_taps;

        #[test]
        fn reaches_both_ends_and_copes_with_one_patch() {
            assert_eq!(position_taps((0, 20)), [(0, 1.0), (1, 0.0)]);
            assert_eq!(position_taps((19, 20)), [(47, 1.0), (47, 0.0)]);
            assert_eq!(position_taps((0, 1)), [(0, 1.0), (1, 0.0)]);
            assert_eq!(position_taps((1, 3)), [(23, 0.5), (24, 0.5)]);
        }
    }

    mod at {
        use super::{ImagePositions, span};

        #[test]
        fn text_without_images_counts_tokens() {
            let none = ImagePositions::default();
            assert_eq!(none.at(0), [0; 3]);
            assert_eq!(none.at(12_345), [12_345; 3]);
        }

        #[test]
        fn text_after_an_image_goes_on_from_its_longer_side() {
            let positions = ImagePositions::new(&[span((2, 2, 4))]).unwrap();
            assert_eq!(positions.at(1), [1; 3]);
            assert_eq!(positions.at(2), [2; 3]);
            assert_eq!(positions.at(5), [2, 2, 5]);
            assert_eq!(positions.at(6), [2, 3, 2]);
            assert_eq!(positions.at(9), [2, 3, 5]);
            assert_eq!(positions.at(10), [6; 3]);
        }
    }

    mod new {
        use super::{ImagePositions, span};

        #[test]
        fn refuses_images_that_overlap() {
            assert!(ImagePositions::new(&[span((0, 2, 4)), span((8, 1, 1))]).is_ok());
            assert!(ImagePositions::new(&[span((0, 2, 4)), span((7, 1, 1))]).is_err());
        }
    }

    mod has_images {
        use super::{ImagePositions, span};

        #[test]
        fn looks_at_the_range_only() {
            let positions = ImagePositions::new(&[span((4, 2, 2))]).unwrap();
            let in_range = |range| ImagePositions::has_images((&positions, &range));
            assert!(!in_range(0..4));
            assert!(in_range(0..5));
            assert!(in_range(7..20));
            assert!(!in_range(8..20));
        }
    }
}
