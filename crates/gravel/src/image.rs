//! Reads the images that a user names.

use std::io::Read as _;
use std::path::Path;

use anyhow::{Context as _, bail, ensure};
use gravel_server::ImageSource;

/// The most bytes of an image file. In base64 this already passes the server's default limit on a
/// request, 64 MiB.
const MAX_IMAGE_BYTES: u64 = 64 * 1024 * 1024;

/// The base64 alphabet.
const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encodes bytes as padded base64.
fn base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let byte = |index: usize| u32::from(chunk.get(index).copied().unwrap_or(0));
        let group = byte(0) << 16 | byte(1) << 8 | byte(2);
        for position in 0..4 {
            if position > chunk.len() {
                out.push('=');
                continue;
            }

            let index = (group >> (18 - 6 * position)) & 63;
            out.push(char::from(ALPHABET[index as usize]));
        }
    }

    out
}

/// Tells the media type from the first bytes, as file names can lie.
fn media_type(bytes: &[u8]) -> Option<&'static str> {
    let starts = |magic: &[u8]| bytes.starts_with(magic);
    match () {
        () if starts(b"\x89PNG\r\n\x1a\n") => Some("image/png"),
        () if starts(b"\xff\xd8\xff") => Some("image/jpeg"),
        () if starts(b"GIF87a") || starts(b"GIF89a") => Some("image/gif"),
        () if starts(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") => Some("image/webp"),
        () => None,
    }
}

/// Whether the text is an `http` or `https` URL.
fn is_url(text: &str) -> bool {
    let scheme = text.split_once("://").map_or("", |(scheme, _)| scheme);
    scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")
}

/// Loads a local image, or passes on a URL for the server to fetch.
pub fn load(source: &str) -> anyhow::Result<ImageSource> {
    if is_url(source) {
        return Ok(ImageSource::Url(source.to_owned()));
    }

    let path = Path::new(source);
    let about = || format!("cannot read the image {}", path.display());
    // Checked before opening, since opening a FIFO would wait for a writer.
    let metadata = std::fs::metadata(path).with_context(about)?;
    ensure!(
        metadata.is_file(),
        "the image {} is not a regular file",
        path.display()
    );
    let file = std::fs::File::open(path).with_context(about)?;
    let mut bytes = Vec::new();
    file.take(MAX_IMAGE_BYTES + 1)
        .read_to_end(&mut bytes)
        .with_context(about)?;
    ensure!(
        bytes.len() as u64 <= MAX_IMAGE_BYTES,
        "the image {} is over the limit of {}",
        path.display(),
        gravel_metrics::units::bytes(MAX_IMAGE_BYTES)
    );
    let Some(media_type) = media_type(&bytes) else {
        bail!("{} is not a PNG, JPEG, GIF or WebP image", path.display());
    };
    Ok(ImageSource::Base64 {
        media_type: media_type.to_owned(),
        data: base64(&bytes),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    mod base64 {
        #[test]
        fn matches_the_rfc_4648_vectors() {
            for (input, want) in [
                ("", ""),
                ("f", "Zg=="),
                ("fo", "Zm8="),
                ("foo", "Zm9v"),
                ("foob", "Zm9vYg=="),
                ("fooba", "Zm9vYmE="),
                ("foobar", "Zm9vYmFy"),
            ] {
                assert_eq!(super::super::base64(input.as_bytes()), want);
            }
            assert_eq!(super::super::base64(&[0xfb, 0xff, 0xfe]), "+//+");
        }
    }

    mod media_type {
        #[test]
        fn looks_at_the_content() {
            let of = super::super::media_type;
            assert_eq!(of(b"\x89PNG\r\n\x1a\nrest"), Some("image/png"));
            assert_eq!(of(b"\xff\xd8\xff\xe0"), Some("image/jpeg"));
            assert_eq!(of(b"GIF89a.."), Some("image/gif"));
            assert_eq!(of(b"RIFF\0\0\0\0WEBPVP8 "), Some("image/webp"));
            assert_eq!(of(b"RIFF\0\0\0\0WAVE"), None);
            assert_eq!(of(b""), None);
        }
    }

    mod load {
        use super::*;

        #[test]
        fn passes_urls_on() {
            for url in ["http://h/a.png", "HTTPS://h/a.png"] {
                assert_eq!(load(url).unwrap(), ImageSource::Url(url.to_owned()));
            }
        }

        #[test]
        #[cfg_attr(
            not(target_os = "linux"),
            ignore = "reads /dev/zero, which only Linux has"
        )]
        fn refuses_what_is_not_an_image_file() {
            let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
            assert!(
                load(manifest)
                    .unwrap_err()
                    .to_string()
                    .contains("not a PNG")
            );
            let missing = format!("{:#}", load("/nonexistent/x.png").unwrap_err());
            assert!(missing.contains("/nonexistent/x.png"), "{missing}");
            let device = load("/dev/zero").unwrap_err().to_string();
            assert!(device.contains("not a regular file"), "{device}");
        }
    }
}
