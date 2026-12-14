//! Images as the tower reads them, and the images of a prompt with their places in it.

use std::hash::{BuildHasher, Hasher as _, RandomState};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};

use gravel_kernels::params::vision::VisionTap;
use gravel_model::vision::{
    Grid, ImagePositions, ImageSpan, PATCH, PATCH_VALUES, POSITION_SIDE, TIMES, normalized,
    position_taps,
};
use gravel_tokenizer::ids;

use super::decode::{ImageError, ImageFile, Result};
use super::resize::CHANNELS;

/// The bytes taken now.
static HELD: AtomicUsize = AtomicUsize::new(0);

/// A part of [`super::ImageLimits::held_bytes`], given back on drop.
#[derive(Debug)]
struct Held(usize);

impl Held {
    /// Takes a part of `limit` bytes.
    fn take((bytes, limit): (usize, usize)) -> Result<Self> {
        HELD.try_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
            held.checked_add(bytes).filter(|total| *total <= limit)
        })
        .map(|_| Self(bytes))
        .map_err(|_| ImageError::Busy)
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        HELD.fetch_sub(self.0, Ordering::Relaxed);
    }
}

/// What tells images apart. Two images have the same identity if and only if the tower sees the same pixels in the same
/// shape, up to collisions of a 128-bit hash whose key is random for every process, so that no client can make one. It
/// means nothing outside the process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageId([u64; 2]);

impl ImageId {
    /// The identity of resized pixels.
    fn new((grid, pixels): (Grid, &[u8])) -> Self {
        /// Two keys, for twice the bits.
        static KEYS: LazyLock<[RandomState; 2]> =
            LazyLock::new(|| [RandomState::new(), RandomState::new()]);
        Self([0, 1].map(|half| {
            let mut hasher = KEYS[half].build_hasher();
            for side in grid.thw() {
                hasher.write_u32(side);
            }

            hasher.write(pixels);
            hasher.finish()
        }))
    }
}

/// An image, decoded and resized.
#[derive(Debug)]
pub struct PreparedImage {
    /// Its patches.
    grid: Grid,
    /// RGB, row by row.
    pixels: Vec<u8>,
    /// What tells it apart.
    id: ImageId,
    /// Its share of the memory.
    _held: Held,
}

/// Rounds to BF16, to nearest with ties to even.
fn bf16(value: f32) -> u16 {
    gravel_kernels::fixture::f32_to_bf16_bits(value)
}

impl PreparedImage {
    /// Decodes and resizes a file.
    ///
    /// # Errors
    ///
    /// Fails if the decoder refuses it or other requests hold too much memory.
    pub fn new(file: &ImageFile) -> Result<Self> {
        let grid = file.grid();
        let (height, width) = grid.pixels();
        let held = Held::take((height * width * CHANNELS, file.limits().held_bytes))?;
        let pixels = file.resized()?;
        Ok(Self {
            id: ImageId::new((grid, &pixels)),
            grid,
            pixels,
            _held: held,
        })
    }

    /// Its patches.
    #[must_use]
    pub const fn grid(&self) -> Grid {
        self.grid
    }

    /// What tells it apart.
    #[must_use]
    pub const fn id(&self) -> ImageId {
        self.id
    }

    /// The 8-bit values of some patches in the tower's order, `[patches][channel][y][x]`.
    pub(super) fn levels(&self, patches: Range<usize>) -> Vec<u8> {
        let (_, width) = self.grid.pixels();
        let mut levels = Vec::with_capacity(patches.len() * PATCH_VALUES / TIMES);
        for patch in patches {
            let (row, column) = self.grid.place(patch);
            for channel in 0..CHANNELS {
                for y in 0..PATCH {
                    let start = (row * PATCH + y) * width + column * PATCH;
                    levels
                        .extend((0..PATCH).map(|x| self.pixels[(start + x) * CHANNELS + channel]));
                }
            }
        }

        levels
    }

    /// The values of some patches, BF16 `[patches, 1536]`. The image stands for both times.
    pub(super) fn patches(&self, patches: Range<usize>) -> Vec<u16> {
        let table: [u16; 256] =
            std::array::from_fn(|level| bf16(normalized(u8::try_from(level).unwrap_or(0))));
        let levels = self.levels(patches);
        let mut values = Vec::with_capacity(levels.len() * TIMES);
        for channel in levels.as_chunks::<{ PATCH * PATCH }>().0 {
            for _ in 0..TIMES {
                values.extend(channel.iter().map(|level| table[usize::from(*level)]));
            }
        }

        values
    }

    /// What some patches take from the learned positions, `[patches, 4]`.
    pub(super) fn taps(&self, patches: Range<usize>) -> Vec<VisionTap> {
        let (height, width) = self.grid.patch_sides();
        patches
            .flat_map(|patch| {
                let (row, column) = self.grid.place(patch);
                let columns = position_taps((column, width));
                position_taps((row, height))
                    .into_iter()
                    .flat_map(move |(above, vertical)| {
                        columns.map(|(left, horizontal)| VisionTap {
                            index: u32::try_from(above * POSITION_SIDE + left).unwrap_or(0),
                            weight: vertical * horizontal,
                        })
                    })
            })
            .collect()
    }
}

/// An image and the tokens that stand for it.
#[derive(Clone, Debug)]
pub struct PlacedImage {
    /// Where its tokens are.
    pub span: ImageSpan,
    /// What tells it apart.
    pub id: ImageId,
    /// The image, or `None` after [`PromptImages::without_pixels`].
    pub image: Option<Arc<PreparedImage>>,
}

/// The images of a prompt. Together with the tokens they say what the prompt is: the tokens alone do not, because the
/// tokens of any two images of the same shape are equal.
#[derive(Clone, Debug, Default)]
pub struct PromptImages {
    /// The images, in order.
    images: Vec<PlacedImage>,
    /// The rotary positions that follow from them.
    positions: ImagePositions,
}

impl PartialEq for PromptImages {
    /// Whether both have the same images in the same places.
    fn eq(&self, other: &Self) -> bool {
        let same = |(left, right): (&PlacedImage, &PlacedImage)| {
            left.span == right.span && left.id == right.id
        };
        self.images.len() == other.images.len() && self.images.iter().zip(&other.images).all(same)
    }
}

impl PromptImages {
    /// Finds the tokens of images in an expanded prompt. The images are in the order of their tokens.
    ///
    /// # Errors
    ///
    /// Fails if the tokens are not those of these images.
    pub fn new((tokens, images): (&[u32], Vec<Arc<PreparedImage>>)) -> Result<Self> {
        let mut from = 0;
        let placed = images
            .into_iter()
            .map(|image| {
                let grid = image.grid();
                let first = tokens[from..]
                    .iter()
                    .position(|token| *token == ids::IMAGE_PAD)
                    .map(|offset| from + offset);
                let span = first.map(|first| ImageSpan { first, grid });
                let is_there = |span: &ImageSpan| {
                    tokens
                        .get(span.first..span.end())
                        .is_some_and(|run| run.iter().all(|token| *token == ids::IMAGE_PAD))
                };
                let span = span.filter(is_there).ok_or(ImageError::Tokens)?;
                from = span.end();
                Ok(PlacedImage {
                    span,
                    id: image.id(),
                    image: Some(image),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if tokens[from..].contains(&ids::IMAGE_PAD) {
            return Err(ImageError::Tokens);
        }

        let spans: Vec<ImageSpan> = placed.iter().map(|placed| placed.span).collect();
        Ok(Self {
            positions: ImagePositions::new(&spans)?,
            images: placed,
        })
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    /// The images, in order.
    #[must_use]
    pub fn images(&self) -> &[PlacedImage] {
        &self.images
    }

    /// The rotary positions.
    #[must_use]
    pub fn positions(&self) -> &ImagePositions {
        &self.positions
    }

    /// The same images without their pixels, so that their memory is free. They still tell prompts apart and give the rotary
    /// positions, but cannot run through the tower.
    #[must_use]
    pub fn without_pixels(&self) -> Self {
        let images = self.images.iter().map(|placed| PlacedImage {
            image: None,
            ..*placed
        });
        Self {
            images: images.collect(),
            positions: self.positions.clone(),
        }
    }

    /// Whether any token of this range is an image's.
    #[must_use]
    pub fn touches(&self, range: &Range<usize>) -> bool {
        ImagePositions::has_images((&self.positions, range))
    }

    /// How many of the first `tokens` tokens, which are equal in both prompts, really are the same content. This is what a
    /// reused prefix has to be cut to. An image that differs, or that only one of them has there, ends it at the image's first
    /// token. It may end inside an image that both have, since an [`ImageId`] is that of the whole image.
    #[must_use]
    pub fn shared_prefix((left, right, tokens): (&Self, &Self, usize)) -> usize {
        let within = |images: &Self, index: usize| {
            images
                .images
                .get(index)
                .filter(|placed| placed.span.first < tokens)
                .map(|placed| (placed.span, placed.id))
        };
        (0..=left.images.len().max(right.images.len()))
            .find_map(|index| match (within(left, index), within(right, index)) {
                (None, None) => Some(tokens),
                (Some(a), Some(b)) if a == b => None,
                (a, b) => [a, b]
                    .into_iter()
                    .flatten()
                    .map(|(span, _)| span.first)
                    .min(),
            })
            .unwrap_or(tokens)
    }
}

#[cfg(test)]
impl PreparedImage {
    /// An image of 2x2 tokens with one colour.
    fn flat(level: u8) -> Arc<Self> {
        let grid = Grid::new((2, 2)).unwrap();
        let pixels = vec![level; 64 * 64 * 3];
        Arc::new(Self {
            id: ImageId::new((grid, &pixels)),
            grid,
            pixels,
            // Not taken from the budget: other tests may hold some of it, which would make even 0 bytes over a limit of 0 fail.
            _held: Held(0),
        })
    }
}

#[cfg(test)]
impl PromptImages {
    /// The images of a prompt for tests without files: each has 2x2 tokens of one colour.
    pub(crate) fn flat((tokens, levels): (&[u32], &[u8])) -> Self {
        let images = levels.iter().map(|level| PreparedImage::flat(*level));
        Self::new((tokens, images.collect())).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::super::golden::{bytes, file, fnv, integers};
    use super::*;

    /// A test image.
    fn prepared(name: &str) -> PreparedImage {
        PreparedImage::new(&ImageFile::new(file(name)).unwrap()).unwrap()
    }

    /// Its levels in patch order, each time once.
    fn levels(image: &PreparedImage) -> Vec<u8> {
        image.levels(0..image.grid().patches())
    }

    mod new {
        use super::*;

        #[test]
        fn gives_the_official_patches_to_the_bit() {
            for name in [
                "small.png",
                "wide.png",
                "tall.png",
                "grey.png",
                "alpha.png",
                "lossless.webp",
                "indexed.gif",
            ] {
                let image = prepared(name);
                let grid: Vec<i64> = image.grid().thw().map(i64::from).to_vec();
                assert_eq!(grid, integers(&format!("{name}.grid")), "{name}");
                let want = integers(&format!("{name}.patches"))[0].cast_unsigned();
                assert_eq!(fnv(&levels(&image)), want, "{name}");
            }
        }

        #[test]
        fn decodes_jpeg_within_a_few_levels_of_the_official_decoder() {
            let got = levels(&prepared("photo.jpg"));
            let want = bytes("photo.jpg.levels");
            assert_eq!(got.len(), want.len());
            let gaps: Vec<u8> = got.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).collect();
            let worst = gaps.iter().max().unwrap();
            let total: u64 = gaps.iter().map(|gap| u64::from(*gap)).sum();
            println!("worst {worst}, {total} over {} values", gaps.len());
            assert!(*worst <= 8 && total < gaps.len() as u64, "worst {worst}");
        }

        #[test]
        fn turns_an_image_upright() {
            // 80 wide and 48 high in the file, turned by a quarter.
            let grid = prepared("turned.jpg").grid();
            let (rows, columns) = grid.token_sides();
            assert!(rows > columns, "{rows}x{columns}");
            // The file's red grows to the right, so upright it grows downwards.
            let image = prepared("turned.jpg");
            let (height, width) = grid.pixels();
            let red = |y: usize, x: usize| image.pixels[(y * width + x) * 3];
            assert!(red(5, 5) < 60 && red(height - 5, 5) > 190);
        }
    }

    mod patches {
        use super::*;

        #[test]
        fn repeats_each_channel_for_both_times() {
            let image = prepared("small.png");
            let values = image.patches(5..6);
            assert_eq!(values.len(), 1536);
            for channel in values.chunks(512) {
                assert_eq!(channel[..256], channel[256..]);
            }

            let expected: Vec<u16> = levels(&image)[5 * 768..6 * 768]
                .iter()
                .map(|level| bf16(normalized(*level)))
                .collect();
            let once: Vec<u16> = values.chunks(512).flat_map(|c| c[..256].to_vec()).collect();
            assert_eq!(once, expected);
        }
    }

    mod id {
        use super::*;

        #[test]
        fn tells_images_apart_by_their_pixels() {
            assert_eq!(prepared("small.png").id(), prepared("small.png").id());
            assert_ne!(prepared("alpha.png").id(), prepared("grey.png").id());
        }
    }

    mod held {
        use super::*;

        #[test]
        fn refuses_more_than_the_limit() {
            assert!(Held::take((1001, 1000)).is_err());
            assert!(Held::take((usize::MAX, 1000)).is_err());
        }
    }

    mod prompt_images {
        use super::*;

        #[test]
        fn tells_prompts_apart_without_the_pixels() {
            let (one, other) = (prompt((1, 2)), prompt((1, 9)));
            let bare = one.without_pixels();
            assert!(bare.images().iter().all(|placed| placed.image.is_none()));
            assert_eq!(bare, one);
            assert_eq!(PromptImages::shared_prefix((&bare, &one, 13)), 13);
            assert_eq!(PromptImages::shared_prefix((&bare, &other, 13)), 8);
            assert_eq!(bare.positions().at(12), one.positions().at(12));
        }

        /// Two images: tokens 2 to 5 and 8 to 11.
        fn prompt((first, second): (u8, u8)) -> PromptImages {
            let pad = ids::IMAGE_PAD;
            let tokens = [1, 2, pad, pad, pad, pad, 3, 4, pad, pad, pad, pad, 5];
            PromptImages::flat((&tokens, &[first, second]))
        }

        #[test]
        fn finds_the_tokens_of_each_image() {
            let images = prompt((1, 2));
            let firsts: Vec<usize> = images.images().iter().map(|i| i.span.first).collect();
            assert_eq!(firsts, [2, 8]);
            assert!(images.touches(&(5..6)) && !images.touches(&(6..8)));
        }

        #[test]
        fn refuses_tokens_that_are_not_those_of_the_images() {
            let pad = ids::IMAGE_PAD;
            for (tokens, count) in [
                (vec![1, pad, pad, pad, 2, pad], 1),
                (vec![pad, pad, pad, pad], 2),
                (vec![pad; 5], 1),
                (vec![1, 2, 3], 1),
            ] {
                let images = vec![PreparedImage::flat(1); count];
                assert!(PromptImages::new((&tokens, images)).is_err(), "{tokens:?}");
            }
        }

        #[test]
        fn a_shared_prefix_ends_before_the_first_image_that_differs() {
            let shared = |left: &PromptImages, right: &PromptImages, tokens: usize| {
                PromptImages::shared_prefix((left, right, tokens))
            };
            let one = prompt((1, 2));
            assert_eq!(shared(&one, &prompt((1, 2)), 13), 13);
            assert_eq!(shared(&one, &prompt((9, 2)), 13), 2);
            assert_eq!(shared(&one, &prompt((1, 9)), 13), 8);
            assert_eq!(shared(&one, &prompt((1, 9)), 7), 7);
            // It may end inside an image that is the same, but not inside another one.
            assert_eq!(shared(&one, &prompt((1, 2)), 10), 10);
            assert_eq!(shared(&one, &prompt((1, 9)), 10), 8);
            assert_eq!(shared(&one, &PromptImages::default(), 13), 2);
            assert_eq!(shared(&one, &PromptImages::default(), 2), 2);
            let none = PromptImages::default();
            assert_eq!(shared(&none, &none, 50), 50);
        }
    }
}
