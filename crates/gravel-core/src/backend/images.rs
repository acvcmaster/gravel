//! The images of a request: from its messages to what the engine takes.
//!
//! URLs are refused. The engine makes no outgoing connections, and fetching an address that a client names would let the
//! client reach whatever this machine can, such as services on its own network.

use std::sync::Arc;

use gravel_server::{BackendError, ContentPart, ImageSource, Message};
use gravel_tokenizer::{MediaGrids, Tokenizer};

use crate::vision::{ImageError, ImageFile, ImageLimits, PreparedImage, PromptImages};

/// Refuses the images of a request.
fn refuse(message: String) -> BackendError {
    BackendError::InvalidRequest {
        message,
        param: Some("messages".to_owned()),
    }
}

/// Says which image is meant and what is wrong with it.
fn fault((index, error): (usize, &ImageError)) -> BackendError {
    match error {
        ImageError::Busy => BackendError::Overloaded(format!("{error}: try again later")),
        _ => refuse(format!("image {} cannot be used: {error}", index + 1)),
    }
}

/// Reads the headers of a request's images, in the order in which the prompt has them: `order` lists the messages as they
/// are rendered. Without limits, the engine was loaded without images.
///
/// # Errors
///
/// Refuses URLs, too many images, and images that the model or the limits do not take.
pub fn files(
    (messages, order): (&[Message], &[usize]),
    limits: Option<&ImageLimits>,
) -> Result<Vec<ImageFile>, BackendError> {
    let sources: Vec<&ImageSource> = order
        .iter()
        .filter_map(|index| messages.get(*index))
        .flat_map(|message| &message.content)
        .filter_map(|part| match part {
            ContentPart::Image(source) => Some(source),
            ContentPart::Text(_) => None,
        })
        .collect();
    let Some(limits) = limits else {
        return match sources.len() {
            0 => Ok(Vec::new()),
            _ => Err(refuse(
                "this server was started without images: with --vision off, or in the CPU mode (--gpu none), which \
                 takes none"
                    .to_owned(),
            )),
        };
    };
    if sources.len() > limits.images {
        return Err(refuse(format!(
            "{} images are more than the {} that a request may have",
            sources.len(),
            limits.images
        )));
    }

    sources
        .into_iter()
        .enumerate()
        .map(|(index, source)| match source {
            ImageSource::Url(_) => Err(refuse(format!(
                "image {} is a URL, and this server does not fetch URLs: send the image itself as base64",
                index + 1
            ))),
            // The media type is only the client's word for what the file says itself.
            ImageSource::Base64 { data, .. } => {
                ImageFile::from_base64((data, limits)).map_err(|error| fault((index, &error)))
            }
        })
        .collect()
}

/// Gives each image the tokens it takes in the prompt.
///
/// # Errors
///
/// Fails if the prompt does not have one placeholder for each image.
pub fn expand(
    (tokenizer, tokens, files): (&Tokenizer, Vec<u32>, &[ImageFile]),
) -> Result<Vec<u32>, BackendError> {
    if files.is_empty() {
        return Ok(tokens);
    }

    let grids: Vec<[u32; 3]> = files.iter().map(|file| file.grid().thw()).collect();
    let media = MediaGrids {
        images: &grids,
        videos: &[],
    };
    tokenizer
        .expand_media((&tokens, media))
        .map_err(|error| refuse(error.to_string()))
}

/// Decodes the images and finds their places among the tokens. This is the costly part, so the caller checks first that the
/// prompt fits.
///
/// # Errors
///
/// Refuses images that cannot be decoded, and all of them while other requests hold too much memory.
pub fn prepare((tokens, files): (&[u32], &[ImageFile])) -> Result<Arc<PromptImages>, BackendError> {
    let images = files
        .iter()
        .enumerate()
        .map(|(index, file)| {
            PreparedImage::new(file)
                .map(Arc::new)
                .map_err(|error| fault((index, &error)))
        })
        .collect::<Result<Vec<_>, _>>()?;
    PromptImages::new((tokens, images))
        .map(Arc::new)
        .map_err(|error| BackendError::Internal(error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gravel_server::Role;

    /// A message with images.
    fn message(sources: Vec<ImageSource>) -> Message {
        Message::new(
            Role::User,
            sources.into_iter().map(ContentPart::Image).collect(),
        )
    }

    /// An image that claims to be a PNG.
    fn inline(data: &str) -> ImageSource {
        ImageSource::Base64 {
            media_type: "image/png".to_owned(),
            data: data.to_owned(),
        }
    }

    mod files {
        use super::*;

        /// The default limits.
        const LIMITS: Option<&ImageLimits> = Some(&ImageLimits::DEFAULT);

        /// The message of the refusal.
        fn refusal(sources: Vec<ImageSource>) -> String {
            match super::super::files((&[message(sources)], &[0]), LIMITS).unwrap_err() {
                BackendError::InvalidRequest { message, param } => {
                    assert_eq!(param.as_deref(), Some("messages"));
                    message
                }
                other => panic!("{other:?}"),
            }
        }

        #[test]
        fn refuses_urls_and_says_what_to_send() {
            let url = ImageSource::Url("http://169.254.169.254/latest".to_owned());
            let message = refusal(vec![url]);
            assert!(message.contains("does not fetch URLs"), "{message}");
            assert!(message.contains("base64"), "{message}");
        }

        #[test]
        fn names_the_image_that_is_at_fault() {
            let message = refusal(vec![inline("AAAA")]);
            assert!(message.starts_with("image 1 cannot be used"), "{message}");
        }

        #[test]
        fn refuses_too_many_before_decoding_any() {
            let message = refusal(vec![inline("AAAA"); 101]);
            assert!(message.contains("101 images"), "{message}");
        }

        #[test]
        fn refuses_every_image_without_images_and_lets_text_pass() {
            let images = [message(vec![inline("AAAA")])];
            let refused = super::super::files((&images, &[0]), None).unwrap_err();
            assert!(format!("{refused:?}").contains("without images"));
            let text = [message(Vec::new())];
            assert_eq!(super::super::files((&text, &[0]), None).unwrap().len(), 0);
        }

        #[test]
        fn applies_the_limits_that_were_set() {
            let file = |limits: &ImageLimits| {
                let images = [message(vec![inline("AAAAAAAAAAAA")])];
                let error = super::super::files((&images, &[0]), Some(limits)).unwrap_err();
                format!("{error:?}")
            };
            let small = ImageLimits {
                file_bytes: 4,
                ..ImageLimits::DEFAULT
            };
            assert!(
                file(&small).contains("9 B, more than 4 B"),
                "{}",
                file(&small)
            );
        }
    }
}
