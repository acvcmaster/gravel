//! Puts one answer together: tokens in, server events out, with the limits that only the text or the
//! structure of the answer can tell.

use std::sync::Arc;
use std::time::Duration;

use gravel_server::{BackendEvent, FinishReason, Usage};
use gravel_tokenizer::{ParserConfig, ResponseStart, Tokenizer, ids};

use super::forced_call::ForcedCall;
use super::stop::StopFilter;
use crate::decode::Finish;
use crate::response::{ResponseError, ResponseEvents};

/// What an answer is made of.
#[derive(Clone, Debug)]
pub struct AnswerOptions {
    /// How to parse a chat answer. `None` takes the tokens as plain text.
    pub parser: Option<ParserConfig>,
    /// Whether the client streams.
    pub stream: bool,
    /// Sequences that end the answer.
    pub stop: Vec<String>,
    /// Whether the answer ends after its first tool call.
    pub single_call: bool,
    /// The most reasoning tokens, without the one that ends the reasoning.
    pub reasoning_budget: Option<u32>,
    /// How the tool call may open that the answer has to make, one sequence of tokens for each function it may
    /// call. Empty if the model decides. See [`Tokenizer::call_opening`].
    pub required_call: Vec<Vec<u32>>,
    /// The prompt's tokens.
    pub prompt_tokens: u64,
}

/// What to do after a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    /// Generate on.
    Continue,
    /// Generate on, with this as the next token.
    Force(u32),
    /// Put this token in the place of the one just taken, as if the model had chosen it. Then generate on, with the
    /// second as the next token if there is one.
    Replace(u32, Option<u32>),
    /// The answer is complete.
    End,
}

/// Looks for stop sequences while the events of a complete response are still held.
struct Watch {
    /// The same answer as a stream.
    response: ResponseEvents,
    /// The same sequences.
    stops: StopFilter,
}

/// One answer being generated.
pub struct Answer {
    /// Makes the events.
    response: ResponseEvents,
    /// Ends the text.
    stops: StopFilter,
    /// For a complete response with stop sequences.
    watch: Option<Watch>,
    /// Whether the answer is still in its reasoning.
    thinking: bool,
    /// See [`AnswerOptions::single_call`].
    single_call: bool,
    /// See [`AnswerOptions::reasoning_budget`].
    reasoning_budget: Option<u64>,
    /// The call that the answer has to make, once the reasoning is over.
    call: Option<ForcedCall>,
    /// Whether events carry the counts that belong to them.
    stream: bool,
    /// The counts so far.
    usage: Usage,
    /// How long the engine has worked on the prompt so far.
    prompt_time: Duration,
}

impl Answer {
    /// Starts an answer.
    #[must_use]
    pub fn new(tokenizer: &Arc<Tokenizer>, options: AnswerOptions) -> Self {
        let response = |stream| match &options.parser {
            Some(parser) => ResponseEvents::new(Arc::clone(tokenizer), (parser.clone(), stream)),
            None => ResponseEvents::plain(Arc::clone(tokenizer)),
        };
        let stops = StopFilter::new(options.stop);
        let holds = options.parser.is_some() && !options.stream;
        Self {
            response: response(options.stream),
            watch: (holds && !stops.is_empty()).then(|| Watch {
                response: response(true),
                stops: stops.clone(),
            }),
            stops,
            thinking: options
                .parser
                .as_ref()
                .is_some_and(|parser| parser.start == ResponseStart::InThinking),
            single_call: options.single_call,
            reasoning_budget: options.reasoning_budget.map(u64::from),
            call: ForcedCall::new(tokenizer, options.required_call),
            stream: options.stream,
            usage: Usage {
                prompt_tokens: options.prompt_tokens,
                ..Usage::default()
            },
            prompt_time: Duration::ZERO,
        }
    }

    /// The token counts so far.
    #[must_use]
    pub fn usage(&self) -> Usage {
        self.usage
    }

    /// Sets how many of the prompt's tokens did not have to run.
    pub fn set_cached(&mut self, tokens: u64) {
        self.usage.cached_prompt_tokens = tokens;
    }

    /// Adds to the time that the engine worked on the prompt. The first token ends the prompt, and the counts have the
    /// time from then on.
    pub fn add_prompt_time(&mut self, time: Duration) {
        self.prompt_time += time;
    }

    /// What the first token has to be, if it is not the model's to choose.
    #[must_use]
    pub fn first(&self) -> Option<u32> {
        self.forced()
    }

    /// What the next token has to be, if it is not the model's to choose.
    fn forced(&self) -> Option<u32> {
        if self.thinking {
            let spent = self
                .reasoning_budget
                .is_some_and(|budget| self.usage.reasoning_tokens >= budget);
            return spent.then_some(ids::THINK_CLOSE);
        }

        self.call.as_ref().and_then(ForcedCall::next)
    }

    /// The token that the answer gets for the one that the model chose.
    fn admit(&mut self, chosen: u32) -> Result<u32, ResponseError> {
        let Some(call) = &mut self.call else {
            return Ok(chosen);
        };
        if !self.thinking {
            return Ok(call.admit(chosen)?);
        }

        // The turn may not end before the call, so this only ends the reasoning.
        if ids::STOP_TOKENS.contains(&chosen) {
            return Ok(ids::THINK_CLOSE);
        }

        Ok(chosen)
    }

    /// Takes a generated token. Returns the events it makes available and what to do next.
    ///
    /// # Errors
    ///
    /// Fails if the tokenizer does not know the token.
    pub fn push(&mut self, chosen: u32) -> Result<(Vec<BackendEvent>, Next), ResponseError> {
        let token = self.admit(chosen)?;
        self.usage.completion_tokens += 1;
        self.usage.prompt_time.get_or_insert(self.prompt_time);
        let closes_call = !self.thinking && token == ids::TOOL_CALL_CLOSE;
        if self.thinking {
            self.usage.reasoning_tokens += 1;
            self.thinking = token != ids::THINK_CLOSE;
        }

        let events = self.response.push(token)?;
        let mut events = self.stops.apply(events);
        if self.stream && !events.is_empty() {
            events.insert(0, BackendEvent::Usage(self.usage));
        }

        let mut stopped = self.stops.matched().is_some();
        if let Some(watch) = &mut self.watch {
            let events = watch.response.push(token)?;
            watch.stops.apply(events);
            stopped |= watch.stops.matched().is_some();
        }

        let next = match self.forced() {
            _ if stopped || (self.single_call && closes_call) => Next::End,
            forced if token != chosen => Next::Replace(token, forced),
            Some(forced) => Next::Force(forced),
            None => Next::Continue,
        };
        Ok((events, next))
    }

    /// Ends the answer and returns its last events. `finish` is why the engine ended it, or `None` if
    /// [`Next::End`] did.
    ///
    /// # Errors
    ///
    /// Fails if the tokenizer does not know a token.
    pub fn finish(&mut self, finish: Option<Finish>) -> Result<Vec<BackendEvent>, ResponseError> {
        let events = self.response.finish()?;
        let mut events = self.stops.apply(events);
        events.extend(self.stops.flush());
        let reason = match (self.stops.matched(), finish) {
            (Some(stop), _) => FinishReason::StopSequence(stop.to_owned()),
            (None, Some(Finish::Length)) => FinishReason::Length,
            (None, _) if self.response.has_tool_calls() => FinishReason::ToolCalls,
            (None, _) => FinishReason::Stop,
        };
        events.push(BackendEvent::Usage(self.usage));
        events.push(BackendEvent::Finish(reason));
        Ok(events)
    }
}
