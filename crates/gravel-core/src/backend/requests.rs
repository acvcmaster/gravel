//! What requests get that do not say, and what they may take.

use gravel_server::ReasoningEffort;
use gravel_tokenizer::SamplingDefaults;

use crate::vision::ImageLimits;

/// How requests are treated.
#[derive(Clone, Debug, PartialEq)]
pub struct RequestSettings {
    /// How tokens are chosen. A request can set each value for itself.
    pub sampling: SamplingDefaults,
    /// The most tokens to generate for a request without a limit, as far as they fit. `None` is what fits.
    pub max_tokens: Option<usize>,
    /// How much the model reasons.
    pub effort: ReasoningEffort,
    /// What images may take, or `None` if the engine runs without images.
    pub images: Option<ImageLimits>,
    /// Requests that may wait for a slot, at least 1. Further ones are refused as overload.
    pub queue: usize,
    /// The model id that the APIs report instead of the pack's, or `None` for the pack's.
    pub model_id: Option<String>,
}

impl Default for RequestSettings {
    /// What the checkpoint says, high effort as in the official encoder, images, and a queue of 32.
    fn default() -> Self {
        Self {
            sampling: SamplingDefaults::OFFICIAL,
            max_tokens: None,
            effort: ReasoningEffort::High,
            images: Some(ImageLimits::DEFAULT),
            queue: 32,
            model_id: None,
        }
    }
}
