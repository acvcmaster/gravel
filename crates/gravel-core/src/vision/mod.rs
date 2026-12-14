//! Images: from a client's file to rows of the text model. See `docs/spec/vision.md`.
//!
//! - [`ImageFile`]: a file whose header was checked. It is enough for counting tokens.
//! - [`PreparedImage`]: its pixels as the tower takes them, and their [`ImageId`].
//! - [`PromptImages`]: the images of a prompt and where they are. Whatever compares prompts has to compare these too.
//! - [`CardVision`]: the tower, which turns images into rows on a card.

mod decode;
#[cfg(test)]
mod golden;
mod prepared;
mod resize;
mod tower;

pub use decode::{ImageError, ImageFile, MAX_SIDE};
pub use prepared::{ImageId, PlacedImage, PreparedImage, PromptImages};
pub use tower::{CardVision, Region, TowerError, TowerRun};

/// What the images of requests may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageLimits {
    /// Images of a request.
    pub images: usize,
    /// Bytes of an image file.
    pub file_bytes: usize,
    /// Pixels of an image.
    pub pixels: u64,
    /// Bytes of the resized pixels of all requests, waiting ones included.
    pub held_bytes: usize,
}

impl ImageLimits {
    /// 100 images of up to 64 MiB and 50 million pixels, some more than a phone's camera has, and 512 MiB of pixels, which are
    /// about 170,000 image tokens. Reasoned, not measured.
    pub const DEFAULT: Self = Self {
        images: 100,
        file_bytes: 64 << 20,
        pixels: 50_000_000,
        held_bytes: 512 << 20,
    };

    /// The most memory that decoding may take beside the file. It grows with the pixels and is 256 MiB by default, which is a
    /// little over 5 bytes for each, because a file with wide pixels takes more than one with the usual 3 or 4.
    #[must_use]
    pub const fn decoded_bytes(&self) -> u64 {
        self.pixels * (256 << 20) / Self::DEFAULT.pixels
    }

    /// The most RAM that all of it takes together. One image is decoded at a time.
    #[must_use]
    pub const fn ram_bytes(&self) -> u64 {
        self.held_bytes as u64 + self.decoded_bytes()
    }
}
