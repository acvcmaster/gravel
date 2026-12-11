//! Turns generated token ids into the server's events, in the form the request asked for.
//!
//! This is the only route from generated tokens to [`BackendEvent`]s, so the two forms cannot be
//! mixed up. A stream sends what it knows at once, and has to void a call whose sent fragments turn
//! out wrong. A complete response has no such limit: a call that repeats a key with another value is
//! valid, and [`ParsedResponse`] keeps it. Building a complete response from stream events would
//! silently lose that call.

use std::sync::Arc;

use gravel_server::{BackendEvent, ToolCallAbortReason};
use gravel_tokenizer::{
    ParseEvent, ParseIssue, ParsedResponse, ParserConfig, ResponseParser, StreamDecoder, Tokenizer,
    TokenizerError, ids,
};

/// What goes wrong turning tokens into events.
#[derive(Debug, thiserror::Error)]
pub enum ResponseError {
    /// The tokenizer rejected a token id.
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
}

/// A form of response, with the state it needs.
enum Form {
    /// Events are sent as tokens arrive.
    Stream(Box<ResponseParser>),
    /// Tokens are held until the end, then parsed whole.
    Complete {
        /// The tokenizer the parse needs.
        tokenizer: Arc<Tokenizer>,
        /// The configuration the parse needs.
        config: ParserConfig,
        /// The tokens so far.
        tokens: Vec<u32>,
    },
    /// Every token is text, sent as it arrives.
    Plain {
        /// The tokenizer that decodes.
        tokenizer: Arc<Tokenizer>,
        /// Holds incomplete characters.
        decoder: StreamDecoder,
    },
}

/// Turns one generation's tokens into server events.
pub struct ResponseEvents {
    /// The form of the response.
    form: Form,
    /// Whether a valid tool call has been completed, which decides the finish reason.
    has_tool_calls: bool,
}

impl ResponseEvents {
    /// Starts a response, streaming when the request asked for a stream.
    #[must_use]
    pub fn new(tokenizer: Arc<Tokenizer>, (config, stream): (ParserConfig, bool)) -> Self {
        let form = if stream {
            Form::Stream(Box::new(ResponseParser::new(tokenizer, config)))
        } else {
            Form::Complete {
                tokenizer,
                config,
                tokens: Vec::new(),
            }
        };
        Self {
            form,
            has_tool_calls: false,
        }
    }

    /// Starts a raw completion, whose tokens are all text: no reasoning and no tool calls. Both forms of
    /// response can take its events as they come, because text is never revised.
    #[must_use]
    pub fn plain(tokenizer: Arc<Tokenizer>) -> Self {
        Self {
            form: Form::Plain {
                tokenizer,
                decoder: StreamDecoder::new(),
            },
            has_tool_calls: false,
        }
    }

    /// Takes one generated token, returning the events it makes available.
    ///
    /// # Errors
    ///
    /// Returns an error if the tokenizer rejects the token.
    pub fn push(&mut self, id: u32) -> Result<Vec<BackendEvent>, ResponseError> {
        match &mut self.form {
            Form::Stream(parser) => {
                let parsed = parser.feed(id)?;
                Ok(self.convert(parsed))
            }
            Form::Complete { tokens, .. } => {
                tokens.push(id);
                Ok(Vec::new())
            }
            Form::Plain { .. } if ids::STOP_TOKENS.contains(&id) => Ok(Vec::new()),
            Form::Plain { tokenizer, decoder } => {
                Ok(text_event(decoder.push_token((tokenizer, id))?))
            }
        }
    }

    /// Ends the response, returning the remaining events.
    ///
    /// # Errors
    ///
    /// Returns an error if the tokenizer rejects a held token.
    pub fn finish(&mut self) -> Result<Vec<BackendEvent>, ResponseError> {
        match &mut self.form {
            Form::Stream(parser) => {
                let parsed = parser.finish();
                Ok(self.convert(parsed))
            }
            Form::Complete {
                tokenizer,
                config,
                tokens,
            } => {
                let held = std::mem::take(tokens);
                let parsed = ParsedResponse::parse(Arc::clone(tokenizer), (&held, config.clone()))?;
                self.has_tool_calls = !parsed.tool_calls.is_empty();
                Ok(complete_events(parsed))
            }
            Form::Plain { decoder, .. } => Ok(text_event(decoder.finish())),
        }
    }

    /// Whether the response holds a valid tool call so far.
    #[must_use]
    pub fn has_tool_calls(&self) -> bool {
        self.has_tool_calls
    }

    /// Converts parser events, noting completed tool calls.
    fn convert(&mut self, parsed: Vec<ParseEvent>) -> Vec<BackendEvent> {
        parsed
            .into_iter()
            .filter_map(|event| {
                self.has_tool_calls |= matches!(event, ParseEvent::ToolCallEnd(_));
                stream_event(event)
            })
            .collect()
    }
}

/// Wraps text in an event, if there is any.
fn text_event(text: &str) -> Vec<BackendEvent> {
    if text.is_empty() {
        return Vec::new();
    }

    vec![BackendEvent::TextDelta(text.to_owned())]
}

/// Converts an index, which is far below the limit of `u32` for any real response.
fn wire_index(index: usize) -> u32 {
    u32::try_from(index).unwrap_or(u32::MAX)
}

/// Why a call is void. The text an issue carries is model output and stays out of the result.
fn abort_reason(issue: &ParseIssue) -> Option<ToolCallAbortReason> {
    match issue {
        ParseIssue::UnterminatedToolCall(_) => Some(ToolCallAbortReason::Unterminated),
        ParseIssue::MalformedToolCall(_) | ParseIssue::StreamedArgumentsRevised(_) => {
            Some(ToolCallAbortReason::Malformed)
        }
        ParseIssue::UnterminatedThinking => None,
    }
}

/// Converts one event of a stream. A malformed call that never started has nothing to void.
fn stream_event(event: ParseEvent) -> Option<BackendEvent> {
    match event {
        ParseEvent::Reasoning(text) => Some(BackendEvent::ReasoningDelta(text)),
        ParseEvent::Content(text) => Some(BackendEvent::TextDelta(text)),
        ParseEvent::ToolCallStart { index, name } => Some(BackendEvent::ToolCallStart {
            index: wire_index(index),
            id: None,
            name,
        }),
        ParseEvent::ToolCallDelta { index, json } => Some(BackendEvent::ToolCallDelta {
            index: wire_index(index),
            arguments: json,
        }),
        ParseEvent::ToolCallEnd(call) => Some(BackendEvent::ToolCallEnd {
            index: wire_index(call.index),
        }),
        ParseEvent::ToolCallAborted { index, issue } => {
            abort_reason(&issue).map(|reason| BackendEvent::ToolCallAbort {
                index: wire_index(index),
                reason,
            })
        }
        ParseEvent::Issue(_) | ParseEvent::End(_) => None,
    }
}

/// Lists the events of a complete response. Each dropped call gets an abort past the valid indexes,
/// which voids nothing but keeps it counted in the metrics.
fn complete_events(parsed: ParsedResponse) -> Vec<BackendEvent> {
    let reasoning = parsed.reasoning.map(BackendEvent::ReasoningDelta);
    let content = parsed.content.map(BackendEvent::TextDelta);
    let first_dropped = parsed.tool_calls.len();
    let calls = parsed.tool_calls.into_iter().flat_map(|call| {
        let index = wire_index(call.index);
        [
            BackendEvent::ToolCallStart {
                index,
                id: None,
                name: call.name,
            },
            BackendEvent::ToolCallDelta {
                index,
                arguments: call.arguments_json,
            },
            BackendEvent::ToolCallEnd { index },
        ]
    });
    let dropped = parsed
        .issues
        .iter()
        .filter_map(abort_reason)
        .enumerate()
        .map(|(position, reason)| BackendEvent::ToolCallAbort {
            index: wire_index(first_dropped + position),
            reason,
        });
    reasoning
        .into_iter()
        .chain(content)
        .chain(calls)
        .chain(dropped)
        .collect()
}
