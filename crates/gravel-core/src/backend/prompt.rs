//! Translates the server's requests into prompts and engine options.
//!
//! What the engine cannot honour is refused by name. Nothing is dropped or adjusted on the way.

use std::hash::{BuildHasher as _, Hasher as _};
use std::sync::Arc;

use gravel_kernels::head::{MAX_TOP_K, Sampling as Choice};
use gravel_server::{
    BackendError, ChatRequest, ContentPart, Message as ApiMessage, ReasoningEffort as ApiEffort,
    ResponseFormat, Role as ApiRole, Sampling, ToolChoice,
};
use gravel_tokenizer::{
    Content, ContentPart as Part, Conversation, JsonValue, Message, ParserConfig, ReasoningEffort,
    Role, SamplingDefaults, Tokenizer, ToolCall, ids, message_order,
};

use super::RequestSettings;
use super::images;
use crate::decode::GenerationOptions;
use crate::vision::ImageFile;

/// A chat prompt and how to read its answer.
#[derive(Clone, Debug)]
pub struct ChatPrompt {
    /// The prompt.
    pub tokens: Vec<u32>,
    /// How to parse the answer.
    pub parser: ParserConfig,
    /// The images, in the order of their tokens.
    pub images: Vec<ImageFile>,
    /// See [`super::AnswerOptions::required_call`].
    pub required_call: Vec<Vec<u32>>,
    /// Whether the answer ends after its first tool call.
    pub single_call: bool,
}

/// Refuses a field of the request.
fn refuse((param, message): (&str, impl Into<String>)) -> BackendError {
    BackendError::InvalidRequest {
        message: message.into(),
        param: Some(param.to_owned()),
    }
}

/// Refuses what the engine cannot do.
fn check(request: &ChatRequest) -> Result<(), BackendError> {
    if request.response_format != ResponseFormat::Text {
        return Err(refuse((
            "response_format",
            "only the text format is supported",
        )));
    }

    Ok(())
}

/// Whether the request asks to go on writing the last message.
fn continues(request: &ChatRequest) -> Result<bool, BackendError> {
    let Some(last) = request
        .messages
        .last()
        .filter(|message| message.role == ApiRole::Assistant)
    else {
        return Ok(false);
    };
    let thinks = !matches!(request.reasoning, None | Some(ApiEffort::Off));
    let has_reasoning = last.reasoning.as_ref().is_some_and(|text| !text.is_empty());
    if thinks && !has_reasoning {
        return Err(refuse((
            "messages",
            "the last message is an answer to go on with, but reasoning comes before the answer: send the \
             reasoning that led to it, or ask for none",
        )));
    }

    Ok(true)
}

/// How the tool call may open that the request requires. Empty if it requires none.
fn required_call(
    tokenizer: &Tokenizer,
    request: &ChatRequest,
) -> Result<Vec<Vec<u32>>, BackendError> {
    let opening = |name: &String| {
        tokenizer.call_opening(name).ok_or_else(|| {
            let message = format!("the model cannot be made to call a tool named {name:?}");
            refuse(("tool_choice", message))
        })
    };
    match &request.tool_choice {
        ToolChoice::Auto | ToolChoice::None => Ok(Vec::new()),
        ToolChoice::Named(name) => Ok(vec![opening(name)?]),
        ToolChoice::Required if request.tools.is_empty() => Err(refuse((
            "tool_choice",
            "a tool is required but the request has no tools",
        ))),
        ToolChoice::Required => request
            .tools
            .iter()
            .map(|tool| opening(&tool.name))
            .collect(),
    }
}

/// Translates a message's content. Parts stay apart, because each is tokenized on its own.
fn content(parts: &[ContentPart]) -> Content {
    match parts {
        [] => Content::None,
        [ContentPart::Text(text)] => Content::Text(text.clone()),
        _ => Content::Parts(
            parts
                .iter()
                .map(|part| match part {
                    ContentPart::Text(text) => Part::Text(text.clone()),
                    ContentPart::Image(_) => Part::Image,
                })
                .collect(),
        ),
    }
}

/// Translates a message. The model's format has no mark for a failed tool result, so that only its
/// content tells.
fn message(message: &ApiMessage) -> Message {
    let calls = message.tool_calls.iter().map(|call| ToolCall {
        id: Some(call.id.clone()),
        name: call.name.clone(),
        arguments: JsonValue::String(call.arguments.clone()),
    });
    Message {
        role: match message.role {
            ApiRole::System => Role::System,
            ApiRole::User => Role::User,
            ApiRole::Assistant => Role::Assistant,
            ApiRole::Tool => Role::Tool,
        },
        content: content(&message.content),
        reasoning: message.reasoning.clone(),
        tool_calls: calls.collect(),
        tool_call_id: message.tool_call_id.clone(),
    }
}

/// Translates the effort. The model has no medium level, and uses high for it.
fn effort(effort: ApiEffort) -> ReasoningEffort {
    match effort {
        ApiEffort::Off => ReasoningEffort::Off,
        ApiEffort::Low => ReasoningEffort::Low,
        ApiEffort::Medium | ApiEffort::High => ReasoningEffort::High,
        ApiEffort::XHigh => ReasoningEffort::XHigh,
    }
}

/// Renders a chat request.
///
/// # Errors
///
/// Refuses what the engine cannot honour and what the model's format cannot express.
pub fn chat(
    (tokenizer, settings): (&Tokenizer, &RequestSettings),
    request: &ChatRequest,
) -> Result<ChatPrompt, BackendError> {
    check(request)?;
    // A model that does not see the tools does not call them.
    let offered = match request.tool_choice {
        ToolChoice::None => &[][..],
        _ => &request.tools,
    };
    let tools = offered
        .iter()
        .map(|tool| JsonValue::parse(&tool.raw.to_string()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| refuse(("tools", error.to_string())))?;
    let conversation = Conversation {
        messages: request.messages.iter().map(message).collect(),
        tools,
        reasoning_effort: Some(effort(request.reasoning.unwrap_or(settings.effort))),
        continue_final: continues(request)?,
        ..Conversation::default()
    };
    let rendered = tokenizer
        .render_prompt(&conversation)
        .map_err(|error| refuse(("messages", error.to_string())))?;
    let order = message_order(&conversation.messages);
    let files = images::files((&request.messages, &order), settings.images.as_ref())?;
    Ok(ChatPrompt {
        tokens: images::expand((tokenizer, rendered.ids, &files))?,
        images: files,
        parser: ParserConfig {
            start: rendered.start,
            tools: Arc::from(conversation.tools),
        },
        required_call: required_call(tokenizer, request)?,
        // A named tool is asked for once. What the model would call after it is not in the choice.
        single_call: !request.parallel_tool_calls
            || matches!(request.tool_choice, ToolChoice::Named(_)),
    })
}

/// A seed for a request that brings none.
fn fresh_seed() -> u64 {
    std::hash::RandomState::new().build_hasher().finish()
}

/// Translates the sampling parameters, with defaults for those not set.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the kernel samples with FP32 parameters"
)]
fn choice(sampling: &Sampling, defaults: &SamplingDefaults) -> Result<Choice, BackendError> {
    let top_k = sampling.top_k.unwrap_or(defaults.top_k);
    if !(1..=MAX_TOP_K).contains(&top_k) {
        return Err(refuse((
            "top_k",
            format!("top_k must be from 1 to {MAX_TOP_K}, not {top_k}"),
        )));
    }

    let temperature = sampling
        .temperature
        .map_or(defaults.temperature, |value| value as f32);
    let top_p = sampling.top_p.map_or(defaults.top_p, |value| value as f32);
    // Keeping no probability leaves the best token, as at temperature 0.
    if temperature == 0.0 || top_p == 0.0 {
        return Ok(Choice::GREEDY);
    }

    let choice = Choice {
        temperature,
        top_k,
        top_p,
    };
    choice
        .check()
        .map_err(|error| refuse(("temperature", error.to_string())))?;
    Ok(choice)
}

/// The room of a request.
#[derive(Clone, Copy, Debug)]
pub struct Room {
    /// The prompt's tokens.
    pub prompt: usize,
    /// The most tokens to generate, if the client set it.
    pub max_tokens: Option<u32>,
    /// The engine's context.
    pub context: usize,
    /// The most tokens to generate if the client set no limit, as far as they fit.
    pub default: Option<usize>,
}

impl Room {
    /// The most tokens to generate. Without a limit it is what fits, which is one more than the free
    /// cells, because the last token is never run.
    fn limit(self) -> Result<usize, BackendError> {
        let Self {
            prompt, context, ..
        } = self;
        if prompt == 0 {
            return Err(BackendError::InvalidRequest {
                message: "the prompt is empty".to_owned(),
                param: None,
            });
        }

        if prompt > context {
            return Err(BackendError::ContextLengthExceeded(format!(
                "the prompt has {prompt} tokens, but the context is {context}"
            )));
        }

        let fits = context - prompt + 1;
        let Some(wanted) = self.max_tokens else {
            return Ok(self.default.map_or(fits, |most| most.min(fits)));
        };
        let wanted = usize::try_from(wanted).unwrap_or(usize::MAX);
        if wanted > fits {
            return Err(BackendError::ContextLengthExceeded(format!(
                "{prompt} prompt tokens and up to {wanted} generated ones do not fit the context of \
                 {context}: lower the token limit to {fits} or less"
            )));
        }

        Ok(wanted)
    }
}

/// Translates how to generate.
///
/// # Errors
///
/// Refuses sampling parameters the kernels cannot apply, and requests that do not fit the context.
pub fn options(
    (sampling, defaults): (&Sampling, &SamplingDefaults),
    room: Room,
) -> Result<GenerationOptions, BackendError> {
    Ok(GenerationOptions {
        sampling: choice(sampling, defaults)?,
        seed: sampling.seed.unwrap_or_else(fresh_seed),
        max_tokens: room.limit()?,
        stop: ids::STOP_TOKENS.to_vec(),
        images: Arc::default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    mod choice {
        use super::*;

        /// Chooses with the checkpoint's defaults.
        fn choice(sampling: &Sampling) -> Result<Choice, BackendError> {
            super::super::choice(sampling, &SamplingDefaults::OFFICIAL)
        }

        #[test]
        fn takes_other_defaults_only_where_the_request_is_silent() {
            let defaults = SamplingDefaults {
                temperature: 0.5,
                top_k: 7,
                top_p: 0.25,
                ..SamplingDefaults::OFFICIAL
            };
            let request = Sampling {
                top_k: Some(9),
                ..Sampling::default()
            };
            let found = super::super::choice(&request, &defaults).unwrap();
            let want = Choice {
                temperature: 0.5,
                top_k: 9,
                top_p: 0.25,
            };
            assert_eq!(found, want);
        }

        #[test]
        fn uses_the_checkpoints_defaults() {
            let found = choice(&Sampling::default()).unwrap();
            let want = SamplingDefaults::OFFICIAL;
            assert_eq!((found.top_k, found.top_p), (want.top_k, want.top_p));
            assert_eq!(found.temperature, want.temperature);
        }

        #[test]
        fn is_greedy_at_temperature_or_probability_zero() {
            for sampling in [
                Sampling {
                    temperature: Some(0.0),
                    ..Sampling::default()
                },
                Sampling {
                    top_p: Some(0.0),
                    ..Sampling::default()
                },
            ] {
                assert_eq!(choice(&sampling).unwrap(), Choice::GREEDY);
            }
        }

        #[test]
        fn refuses_a_top_k_the_kernel_does_not_have() {
            for top_k in [0, MAX_TOP_K + 1] {
                let sampling = Sampling {
                    top_k: Some(top_k),
                    ..Sampling::default()
                };
                let error = choice(&sampling).unwrap_err();
                assert!(matches!(
                    error,
                    BackendError::InvalidRequest { param: Some(param), .. } if param == "top_k"
                ));
            }
        }
    }

    mod limit {
        use super::*;

        /// The limit of a request in a context of 100.
        fn limit(prompt: usize, max_tokens: Option<u32>) -> Result<usize, BackendError> {
            Room {
                prompt,
                max_tokens,
                context: 100,
                default: None,
            }
            .limit()
        }

        #[test]
        fn takes_the_default_as_far_as_it_fits() {
            let limit = |prompt, max_tokens| {
                let room = Room {
                    prompt,
                    max_tokens,
                    context: 100,
                    default: Some(30),
                };
                room.limit().unwrap()
            };
            assert_eq!((limit(40, None), limit(90, None)), (30, 11));
            assert_eq!(limit(40, Some(50)), 50, "a request's own limit wins");
        }

        #[test]
        fn fills_the_context_when_none_is_set() {
            assert_eq!(limit(40, None), Ok(61));
            assert_eq!(limit(100, None), Ok(1));
            assert_eq!(limit(40, Some(61)), Ok(61));
        }

        #[test]
        fn refuses_what_does_not_fit_instead_of_shortening_it() {
            for (prompt, max_tokens) in [(101, None), (40, Some(62)), (101, Some(1))] {
                let error = limit(prompt, max_tokens).unwrap_err();
                assert!(matches!(error, BackendError::ContextLengthExceeded(_)));
            }

            assert!(matches!(
                limit(0, None),
                Err(BackendError::InvalidRequest { .. })
            ));
        }
    }
}
