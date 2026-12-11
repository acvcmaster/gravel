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

pub use decode::{ImageError, ImageFile, MAX_FILE_BYTES, MAX_PIXELS, MAX_SIDE};
pub use prepared::{ImageId, PlacedImage, PreparedImage, PromptImages};
pub use tower::{CardVision, Region, TowerError, TowerRun};

/// The most images of a request.
pub const MAX_IMAGES: usize = 100;
