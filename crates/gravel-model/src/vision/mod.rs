//! The image path's arithmetic: sizes, patch order and positions, which the engine uses too, and a CPU reference of
//! the vision tower. See `docs/spec/vision.md`.

mod positions;
mod tower;

#[cfg(test)]
mod golden_tests;

pub use positions::{ImagePositions, ImageSpan, axial_angles, position_taps};
pub use tower::{Attention, Block, Linear, Norm, Tower, TowerError, relative_error};

/// Width of the tower.
pub const WIDTH: usize = 1152;
/// Blocks of the tower.
pub const BLOCKS: usize = 27;
/// Attention heads.
pub const HEADS: usize = 16;
/// Width of a head.
pub const HEAD_DIM: usize = WIDTH / HEADS;
/// Width of the hidden layer of a block.
pub const MLP: usize = 4304;
/// Patches on a side of what becomes one token.
pub const MERGE: usize = 2;
/// Width of the merger's input: the patches of one token.
pub const MERGED: usize = WIDTH * MERGE * MERGE;
/// Pixels on a side of a patch.
pub const PATCH: usize = 16;
/// Images in a patch. A single image stands for both.
pub const TIMES: usize = 2;
/// Values of a patch: `[channel 3][time 2][y 16][x 16]`.
pub const PATCH_VALUES: usize = 3 * TIMES * PATCH * PATCH;
/// Rows and columns of the learned positions.
pub const POSITION_SIDE: usize = 48;
/// The epsilon of every layer norm.
pub const NORM_EPSILON: f32 = 1e-6;
/// The most tokens of an image.
pub const MAX_IMAGE_TOKENS: usize = 16_384;
/// The prefix of the tower's tensors.
pub const PREFIX: &str = "model.visual.";
/// Pixels on a side of a token.
const TOKEN_PIXELS: u32 = 32;
/// The fewest pixels of a resized image.
const MIN_PIXELS: u64 = 65_536;
/// The most pixels of a resized image.
const MAX_PIXELS: u64 = 16_777_216;
/// The largest ratio of the sides.
const MAX_RATIO: u32 = 200;

/// An image whose shape the model does not take.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SizeError {
    /// A side is 0.
    #[error("the image is empty")]
    Empty,
    /// One side is too long for the other.
    #[error("an image of {0}x{1} pixels has sides that differ by more than {MAX_RATIO} times")]
    Ratio(u32, u32),
    /// It has more tokens than any image may.
    #[error("an image of {0} tokens has more than {MAX_IMAGE_TOKENS}")]
    Tokens(usize),
}

/// The patches of an image: how many rows and columns, both even.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Grid {
    /// Rows of patches.
    rows: u32,
    /// Columns of patches.
    columns: u32,
}

/// Converts a number of tokens on a side. The caller has bounded it.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a whole number that is not negative and far below 2^32"
)]
const fn whole(value: f64) -> u32 {
    value as u32
}

/// The square root of a ratio of pixels.
#[expect(
    clippy::cast_precision_loss,
    reason = "Python converts the same integers to doubles"
)]
fn root((numerator, denominator): (u64, u64)) -> f64 {
    (numerator as f64 / denominator as f64).sqrt()
}

impl Grid {
    /// The grid that an image of `(height, width)` pixels is resized to, per `smart_resize`.
    ///
    /// # Errors
    ///
    /// Fails on an empty image, and on sides that are too different.
    pub fn fit((height, width): (u32, u32)) -> Result<Self, SizeError> {
        let (short, long) = (height.min(width), height.max(width));
        if short == 0 {
            return Err(SizeError::Empty);
        }

        if u64::from(long) > u64::from(short) * u64::from(MAX_RATIO) {
            return Err(SizeError::Ratio(height, width));
        }

        let factor = f64::from(TOKEN_PIXELS);
        let pixels = u64::from(height) * u64::from(width);
        let nearest = |value: u32| whole((f64::from(value) / factor).round_ties_even());
        let (rows, columns) = (nearest(height), nearest(width));
        let area = u64::from(rows) * u64::from(columns) * u64::from(TOKEN_PIXELS * TOKEN_PIXELS);
        Self::new(match area {
            area if area > MAX_PIXELS => {
                let shrink = root((pixels, MAX_PIXELS));
                let fit = |value: u32| whole((f64::from(value) / shrink / factor).floor()).max(1);
                (fit(height), fit(width))
            }
            area if area < MIN_PIXELS => {
                let grow = root((MIN_PIXELS, pixels));
                let fit = |value: u32| whole((f64::from(value) * grow / factor).ceil());
                (fit(height), fit(width))
            }
            _ => (rows, columns),
        })
    }

    /// The grid of `(rows, columns)` of tokens.
    ///
    /// # Errors
    ///
    /// Fails if it has no tokens or more than an image may.
    pub fn new((rows, columns): (u32, u32)) -> Result<Self, SizeError> {
        let count = (rows as usize).saturating_mul(columns as usize);
        if count == 0 {
            return Err(SizeError::Empty);
        }

        if count > MAX_IMAGE_TOKENS {
            return Err(SizeError::Tokens(count));
        }

        Ok(Self {
            rows: rows * 2,
            columns: columns * 2,
        })
    }

    /// Rows and columns of patches.
    #[must_use]
    pub const fn patch_sides(self) -> (usize, usize) {
        (self.rows as usize, self.columns as usize)
    }

    /// Rows and columns of tokens.
    #[must_use]
    pub const fn token_sides(self) -> (usize, usize) {
        (self.rows as usize / MERGE, self.columns as usize / MERGE)
    }

    /// Height and width of the resized image in pixels.
    #[must_use]
    pub const fn pixels(self) -> (usize, usize) {
        (self.rows as usize * PATCH, self.columns as usize * PATCH)
    }

    /// Patches.
    #[must_use]
    pub const fn patches(self) -> usize {
        self.rows as usize * self.columns as usize
    }

    /// Tokens.
    #[must_use]
    pub const fn tokens(self) -> usize {
        self.patches() / (MERGE * MERGE)
    }

    /// `image_grid_thw`.
    #[must_use]
    pub const fn thw(self) -> [u32; 3] {
        [1, self.rows, self.columns]
    }

    /// The row and column of the patch at `index` in the tower's order: by token, then within it.
    #[must_use]
    pub const fn place(self, index: usize) -> (usize, usize) {
        let (_, token_columns) = self.token_sides();
        let token = index / (MERGE * MERGE);
        (
            token / token_columns * MERGE + index / MERGE % MERGE,
            token % token_columns * MERGE + index % MERGE,
        )
    }
}

/// The value that an 8-bit channel becomes: `(level - 127.5) / 127.5`.
#[must_use]
pub fn normalized(level: u8) -> f32 {
    (f32::from(level) - 127.5) / 127.5
}

#[cfg(test)]
mod tests {
    use super::{Grid, SizeError};

    mod fit {
        use super::{Grid, SizeError};

        #[test]
        fn agrees_with_the_official_function() {
            // Outputs of `smart_resize(h, w, 32, 65536, 16777216)`.
            for (size, want) in [
                ((1080, 1920), (1088, 1920)),
                ((24, 40), (224, 352)),
                ((5000, 7000), (3456, 4832)),
                ((90, 620), (128, 672)),
                ((48, 2000), (64, 1984)),
                ((1, 200), (32, 3648)),
                ((16, 3200), (32, 3648)),
                ((256, 256), (256, 256)),
                ((20_000, 100), (20_000, 96)),
                ((4096, 4128), (4064, 4096)),
                ((65_535, 65_535), (4096, 4096)),
                // Both round 8.5 and 7.5 to the even 8.
                ((272, 240), (256, 256)),
                ((304, 304), (320, 320)),
            ] {
                assert_eq!(Grid::fit(size).unwrap().pixels(), want, "{size:?}");
            }
        }

        #[test]
        fn refuses_shapes_that_the_model_does_not_take() {
            assert_eq!(Grid::fit((0, 10)), Err(SizeError::Empty));
            assert_eq!(Grid::fit((1, 201)), Err(SizeError::Ratio(1, 201)));
            assert!(Grid::fit((200, 1)).is_ok());
        }

        #[test]
        fn never_gives_more_tokens_than_the_limit() {
            for height in [1u32, 31, 33, 100, 4095, 4097, 16_385, 65_535] {
                for width in [1u32, 17, 48, 999, 4096, 8191, 32_769, 65_535] {
                    let Ok(grid) = Grid::fit((height, width)) else {
                        assert!(height.max(width) > 200 * height.min(width));
                        continue;
                    };
                    assert!((64..=16_384).contains(&grid.tokens()), "{height}x{width}");
                }
            }
        }
    }

    mod new {
        use super::{Grid, SizeError};

        #[test]
        fn refuses_none_and_too_many() {
            assert_eq!(Grid::new((0, 5)), Err(SizeError::Empty));
            assert_eq!(Grid::new((128, 129)), Err(SizeError::Tokens(16_512)));
            assert_eq!(Grid::new((128, 128)).unwrap().tokens(), 16_384);
        }
    }

    mod place {
        use super::Grid;

        #[test]
        fn goes_token_by_token() {
            let grid = Grid::new((2, 3)).unwrap();
            let places: Vec<_> = (0..grid.patches()).map(|index| grid.place(index)).collect();
            assert_eq!(places[..5], [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2)]);
            assert_eq!(places[12..14], [(2, 0), (2, 1)]);
            assert_eq!(places[23], (3, 5));
        }
    }
}
