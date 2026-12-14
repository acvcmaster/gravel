//! Decodes the images of clients. Everything here is hostile input: sizes are checked from the header before anything
//! of that size is allocated, and only one image is decoded at a time.

use std::io::Cursor;
use std::sync::{Mutex, PoisonError};

use gravel_metrics::units;
use gravel_model::vision::{Grid, SizeError};
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};

use super::ImageLimits;
use super::resize::resize;

/// The most pixels on a side.
pub const MAX_SIDE: u32 = 20_000;

/// Held while an image is decoded and resized, so that the memory above is taken once and not once per client.
static DECODING: Mutex<()> = Mutex::new(());

/// An image that cannot be used.
#[derive(Debug, thiserror::Error)]
pub enum ImageError {
    /// The base64 is not valid.
    #[error("its base64 data is not valid")]
    Base64,
    /// The file is too large.
    #[error("its file has {}, more than {}", units::bytes(*.0 as u64), units::bytes(*.1 as u64))]
    File(usize, usize),
    /// The file is none of the formats.
    #[error("it is not a PNG, JPEG, GIF or WebP image")]
    Format,
    /// It has too many pixels.
    #[error(
        "it has {}x{} pixels, but at most {} on a side and {} in all are accepted",
        units::count(u64::from(*.0)),
        units::count(u64::from(*.1)),
        units::count(u64::from(MAX_SIDE)),
        units::count(*.2)
    )]
    Pixels(u32, u32, u64),
    /// It would take too much memory, because its pixels are wider than usual.
    #[error("decoding it takes {}, more than {}", units::bytes(*.0), units::bytes(*.1))]
    Memory(u64, u64),
    /// Its shape does not suit the model.
    #[error(transparent)]
    Shape(#[from] SizeError),
    /// The decoder refused it.
    #[error("it cannot be decoded: {0}")]
    Broken(#[from] image::ImageError),
    /// The file was cut off.
    #[error("its file ends before the image does")]
    CutOff,
    /// The prompt has other image tokens than its images.
    #[error("the prompt's image tokens are not those of its images")]
    Tokens,
    /// Too much memory is taken by the images of other requests.
    #[error("the images of the requests that are waiting take too much memory")]
    Busy,
}

/// The result of an image operation.
pub type Result<T> = std::result::Result<T, ImageError>;

/// The value of a base64 digit.
const fn digit(byte: u8) -> Option<u32> {
    Some(match byte {
        b'A'..=b'Z' => byte - b'A',
        b'a'..=b'z' => byte - b'a' + 26,
        b'0'..=b'9' => byte - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => return None,
    } as u32)
}

/// Decodes base64 with the standard alphabet. Padding is optional and line breaks are skipped.
fn base64(text: &str) -> Result<Vec<u8>> {
    let is_break = |byte: &u8| matches!(byte, b'\r' | b'\n');
    let mut bytes = Vec::with_capacity(text.len() / 4 * 3 + 3);
    let (mut group, mut digits) = (0u32, 0u32);
    let unpadded = text.trim_end_matches(['=', '\r', '\n']);
    for byte in unpadded.bytes().filter(|byte| !is_break(byte)) {
        group = group << 6 | digit(byte).ok_or(ImageError::Base64)?;
        digits += 1;
        if digits == 4 {
            bytes.extend_from_slice(&group.to_be_bytes()[1..]);
            (group, digits) = (0, 0);
        }
    }

    match digits {
        0 => {}
        2 => bytes.push(group.to_be_bytes()[3] >> 4 | group.to_be_bytes()[2] << 4),
        3 => bytes.extend_from_slice(&(group << 6).to_be_bytes()[1..3]),
        _ => return Err(ImageError::Base64),
    }

    Ok(bytes)
}

/// An image file whose header was read and whose sizes are acceptable.
#[derive(Clone, Debug)]
pub struct ImageFile {
    /// The file.
    bytes: Vec<u8>,
    /// The format, from its first bytes.
    format: ImageFormat,
    /// How it has to be turned.
    orientation: Orientation,
    /// Its patches.
    grid: Grid,
    /// The limits it was checked against.
    limits: ImageLimits,
}

impl ImageFile {
    /// Reads the header of an image in base64.
    ///
    /// # Errors
    ///
    /// Fails on invalid base64, another format, a broken header, and sizes over the limits.
    pub fn from_base64((data, limits): (&str, &ImageLimits)) -> Result<Self> {
        // Before the decoded copy is made.
        let length = data.len() / 4 * 3;
        if length > limits.file_bytes + 3 {
            return Err(ImageError::File(length, limits.file_bytes));
        }

        Self::with_limits((base64(data)?, limits))
    }

    /// Reads the header of an image, with the default limits.
    ///
    /// # Errors
    ///
    /// As [`Self::from_base64`].
    pub fn new(bytes: Vec<u8>) -> Result<Self> {
        Self::with_limits((bytes, &ImageLimits::DEFAULT))
    }

    /// Reads the header of an image.
    ///
    /// # Errors
    ///
    /// As [`Self::from_base64`].
    pub fn with_limits((bytes, limits): (Vec<u8>, &ImageLimits)) -> Result<Self> {
        if bytes.len() > limits.file_bytes {
            return Err(ImageError::File(bytes.len(), limits.file_bytes));
        }

        let accepted = [
            ImageFormat::Png,
            ImageFormat::Jpeg,
            ImageFormat::Gif,
            ImageFormat::WebP,
        ];
        let format = image::guess_format(&bytes)
            .ok()
            .filter(|format| accepted.contains(format))
            .ok_or(ImageError::Format)?;
        if format == ImageFormat::Jpeg && !is_whole_jpeg(&bytes) {
            return Err(ImageError::CutOff);
        }

        let mut decoder = reader((&bytes, format, limits)).into_decoder()?;
        let (width, height) = decoder.dimensions();
        if width.max(height) > MAX_SIDE || u64::from(width) * u64::from(height) > limits.pixels {
            return Err(ImageError::Pixels(width, height, limits.pixels));
        }

        if decoder.total_bytes() > limits.decoded_bytes() {
            return Err(ImageError::Memory(
                decoder.total_bytes(),
                limits.decoded_bytes(),
            ));
        }

        let orientation = decoder.orientation()?;
        let turned = matches!(
            orientation,
            Orientation::Rotate90
                | Orientation::Rotate270
                | Orientation::Rotate90FlipH
                | Orientation::Rotate270FlipH
        );
        let upright = if turned {
            (width, height)
        } else {
            (height, width)
        };
        let grid = Grid::fit(upright)?;
        drop(decoder);
        Ok(Self {
            bytes,
            format,
            orientation,
            grid,
            limits: *limits,
        })
    }

    /// The limits it was checked against.
    pub(super) const fn limits(&self) -> &ImageLimits {
        &self.limits
    }

    /// The patches it will have.
    #[must_use]
    pub const fn grid(&self) -> Grid {
        self.grid
    }

    /// Decodes it and gives it the size of its patches.
    pub(super) fn resized(&self) -> Result<Vec<u8>> {
        let _turn = DECODING.lock().unwrap_or_else(PoisonError::into_inner);
        let (pixels, size) = self.pixels()?;
        Ok(resize((pixels, size, self.grid.pixels())))
    }

    /// Decodes it to upright RGB pixels, with transparency over white. Returns them with the height and width.
    fn pixels(&self) -> Result<(Vec<u8>, (usize, usize))> {
        let decoder = reader((&self.bytes, self.format, &self.limits)).into_decoder()?;
        let mut picture = DynamicImage::from_decoder(decoder)?;
        picture.apply_orientation(self.orientation);
        let size = (picture.height() as usize, picture.width() as usize);
        if !picture.color().has_alpha() {
            return Ok((picture.into_rgb8().into_raw(), size));
        }

        let pixels = picture.into_rgba8().into_raw();
        let rgb = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|[red, green, blue, alpha]| {
                [red, green, blue].map(|level| over_white((*level, *alpha)))
            })
            .collect();
        Ok((rgb, size))
    }
}

/// Whether a JPEG has an end after its last scan. Its decoder fills what is missing with grey and reports nothing, and the model
/// would then describe a picture that nobody sent. Neither marker occurs in the data of a scan.
fn is_whole_jpeg(bytes: &[u8]) -> bool {
    /// Starts a scan.
    const SCAN: [u8; 2] = [0xff, 0xda];
    /// Ends the image.
    const END: [u8; 2] = [0xff, 0xd9];
    let last_scan = bytes.windows(2).rposition(|marker| marker == SCAN);
    last_scan.is_some_and(|at| bytes[at..].windows(2).any(|marker| marker == END))
}

/// A reader with the limits.
fn reader<'a>(
    (bytes, format, accepted): (&'a [u8], ImageFormat, &ImageLimits),
) -> ImageReader<Cursor<&'a [u8]>> {
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(accepted.decoded_bytes());
    reader.limits(limits);
    reader
}

/// A channel of a pixel with this opacity on white, in the fixed-point arithmetic of Pillow's `alpha_composite`.
fn over_white((level, alpha): (u8, u8)) -> u8 {
    /// Extra bits of a blend's weights.
    const BITS: u32 = 7;
    let (level, alpha) = (u32::from(level), u32::from(alpha));
    let weight = alpha * 255 * 255 * (1 << BITS) / (255 * 255);
    let sum = level * weight + 255 * (255 * (1 << BITS) - weight) + (0x80 << BITS);
    let scaled = ((sum >> 8) + sum) >> 8 >> BITS;
    u8::try_from(scaled).unwrap_or(u8::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    mod base64 {
        use super::super::base64;

        #[test]
        fn decodes_the_rfc_4648_vectors_with_and_without_padding() {
            for (text, want) in [
                ("", ""),
                ("Zg==", "f"),
                ("Zg", "f"),
                ("Zm8=", "fo"),
                ("Zm9v", "foo"),
                ("Zm9vYg==", "foob"),
                ("Zm9v\r\nYmE=\n", "fooba"),
            ] {
                assert_eq!(base64(text).unwrap(), want.as_bytes(), "{text:?}");
            }

            assert_eq!(base64("+//+").unwrap(), [0xfb, 0xff, 0xfe]);
        }

        #[test]
        fn refuses_what_is_not_base64() {
            for text in ["A", "Zm9vY", "Zm9-", "Zg==Zg==", "é"] {
                assert!(base64(text).is_err(), "{text:?}");
            }
        }
    }

    mod new {
        use super::*;

        /// A chunk of a PNG file. The decoder checks its sum.
        fn chunk((kind, data): (&[u8; 4], &[u8])) -> Vec<u8> {
            let body = [kind.as_slice(), data].concat();
            let sum = body.iter().fold(u32::MAX, |sum, byte| {
                (0..8).fold(sum ^ u32::from(*byte), |sum, _| {
                    (sum >> 1) ^ (0xedb8_8320 * (sum & 1))
                })
            });
            let length = u32::try_from(data.len()).unwrap().to_be_bytes();
            [&length, body.as_slice(), &(!sum).to_be_bytes()].concat()
        }

        /// A PNG that claims a size and has next to no data.
        fn claiming((width, height, bits): (u32, u32, u8)) -> Vec<u8> {
            let header = [
                width.to_be_bytes().as_slice(),
                &height.to_be_bytes(),
                &[bits, 6, 0, 0, 0],
            ]
            .concat();
            [
                b"\x89PNG\r\n\x1a\n".as_slice(),
                &chunk((b"IHDR", &header)),
                &chunk((b"IDAT", &[0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01])),
                &chunk((b"IEND", &[])),
            ]
            .concat()
        }

        #[test]
        fn refuses_sizes_from_the_header_alone() {
            let refused = |size| ImageFile::new(claiming(size)).unwrap_err();
            assert!(matches!(
                refused((19_999, 19_999, 8)),
                ImageError::Pixels(19_999, 19_999, 50_000_000)
            ));
            assert!(matches!(
                refused((7000, 7000, 16)),
                ImageError::Memory(_, 268_435_456)
            ));
            assert!(matches!(refused((10, 9000, 8)), ImageError::Shape(_)));
            assert!(ImageFile::new(claiming((u32::MAX >> 1, 2, 8))).is_err());
        }

        #[test]
        fn a_file_without_its_pixels_is_an_error_and_not_a_panic() {
            let file = ImageFile::new(claiming((300, 300, 8))).unwrap();
            assert!(matches!(file.resized(), Err(ImageError::Broken(_))));
        }

        #[test]
        fn refuses_other_formats() {
            for bytes in [b"BM".as_slice(), b"", b"<svg/>", b"%PDF-1.4"] {
                let error = ImageFile::new(bytes.to_vec()).unwrap_err();
                assert!(matches!(error, ImageError::Format), "{error}");
            }
        }

        #[test]
        fn survives_files_cut_off_or_changed_anywhere() {
            for name in ["small.png", "turned.jpg", "indexed.gif", "lossless.webp"] {
                let whole = crate::vision::golden::file(name);
                let step = (whole.len() / 60).max(1);
                for at in (0..whole.len()).step_by(step) {
                    let mut changed = whole.clone();
                    changed[at] ^= 0x55;
                    for bytes in [whole[..at].to_vec(), changed] {
                        // Any outcome but a panic.
                        let _ = ImageFile::new(bytes).and_then(|file| file.resized());
                    }
                }
            }
        }
    }

    mod resized {
        use super::*;

        #[test]
        fn refuses_files_that_end_early() {
            for name in [
                "small.png",
                "alpha.png",
                "photo.jpg",
                "turned.jpg",
                "indexed.gif",
                "lossless.webp",
            ] {
                let whole = crate::vision::golden::file(name);
                assert!(ImageFile::new(whole.clone()).unwrap().resized().is_ok());
                for percent in [5, 30, 50, 70, 90, 98] {
                    let part = whole[..whole.len() * percent / 100].to_vec();
                    let result = ImageFile::new(part).and_then(|file| file.resized());
                    assert!(
                        result.is_err(),
                        "{percent}% of {name} is taken for all of it"
                    );
                }
            }
        }

        /// The quick version of this is `survives_files_cut_off_or_changed_anywhere`. A release build ends the process on
        /// a panic, so this one looks at many more damaged files.
        #[test]
        #[ignore = "slow in a debug build"]
        fn survives_random_damage() {
            let mut random = 0x9e37_79b9_7f4a_7c15u64;
            let mut below = |limit: usize| {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                usize::try_from(random % u64::try_from(limit).unwrap()).unwrap()
            };
            let (mut tried, mut decoded) = (0, 0);
            for name in [
                "small.png",
                "alpha.png",
                "photo.jpg",
                "turned.jpg",
                "indexed.gif",
                "lossless.webp",
            ] {
                let whole = crate::vision::golden::file(name);
                for _ in 0..40_000 {
                    let mut bytes = whole.clone();
                    for _ in 0..=below(6) {
                        // Mostly near the start, where the headers and tables are.
                        let near = if below(3) == 0 { bytes.len() } else { 200 };
                        let at = below(near.min(bytes.len()));
                        match below(4) {
                            0 => drop(bytes.drain(at..(at + 1 + below(40)).min(bytes.len()))),
                            1 => bytes.insert(at, 0xff),
                            _ => bytes[at] = u8::try_from(below(256)).unwrap(),
                        }
                    }

                    tried += 1;
                    let result = ImageFile::new(bytes).and_then(|file| file.resized());
                    decoded += usize::from(result.is_ok());
                }
            }

            println!("{decoded} of {tried} damaged files were still decoded");
            assert!(decoded > 0 && decoded < tried);
        }
    }

    mod over_white {
        use super::super::over_white;

        #[test]
        fn is_the_rounded_blend() {
            for level in 0..=255u8 {
                assert_eq!(over_white((level, 255)), level);
                assert_eq!(over_white((level, 0)), 255);
            }

            assert_eq!(over_white((0, 128)), 127);
        }
    }
}
