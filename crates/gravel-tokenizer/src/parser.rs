//! Streaming parser of generated tokens, by token id.
//!
//! Only control token ids are structural. The same characters produced as ordinary tokens stay
//! text, so model output that quotes `</think>` or `<tool_call>` cannot change the structure.
//!
//! The regions follow `parse_assistant_response_ids`, and the content of a tool call follows
//! `qwen4_detector.py`. Where they differ on a call (schema typing, stripping the name, malformed
//! calls), the detector decides: a malformed call is dropped and parsing goes on.
//!
//! Adapted from `encoding_qwen4.py` and `qwen4_detector.py` of `RadixArk/Qwen4-35B-A3B-NVFP4`,
//! Apache-2.0: rewritten in Rust, with the changes listed in `notices/gravel-tokenizer.md`.

use std::sync::Arc;

use crate::chat::ResponseStart;
use crate::json::{JsonValue, is_python_space, unique_entries};
use crate::tokenizer::{StreamDecoder, Tokenizer, TokenizerError, ids};

/// Why the response ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndReason {
    /// A stop token was generated.
    StopToken(u32),
    /// [`ResponseParser::finish`] was called without a stop token, as at a length limit.
    EndOfInput,
}

/// A condition the official parser rejects but a stream cannot undo.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseIssue {
    /// The response ended inside reasoning. The reasoning has already been emitted.
    UnterminatedThinking,
    /// The response ended inside a tool call, which is dropped. This is the raw text of it.
    UnterminatedToolCall(String),
    /// The text between two tool call tokens is not a valid call, or has an empty name. It is
    /// dropped, and takes no tool index. This is the raw text.
    MalformedToolCall(String),
}

/// A complete tool call.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedToolCall {
    /// Position among the valid calls of this response, from zero.
    pub index: usize,
    /// The function name, stripped.
    pub name: String,
    /// The arguments, always an object, with values typed per the schema of the tool.
    pub arguments: JsonValue,
    /// The arguments as `json.dumps(arguments, ensure_ascii=False)`.
    pub arguments_json: String,
}

/// One step of the parsed output.
#[derive(Clone, Debug, PartialEq)]
pub enum ParseEvent {
    /// More reasoning text.
    Reasoning(String),
    /// More final text.
    Content(String),
    /// A complete tool call. Calls are emitted whole, as by the official detector: a value can be
    /// typed only when complete, and a call that turns out malformed cannot be taken back.
    ToolCall(ParsedToolCall),
    /// A problem in the output.
    Issue(ParseIssue),
    /// The end of the response. Nothing follows.
    End(EndReason),
}

/// The parser settings.
#[derive(Clone, Debug)]
pub struct ParserConfig {
    /// Where generation starts, from [`crate::RenderedPrompt::start`].
    pub start: ResponseStart,
    /// The tool schemas of the request, used to type the arguments.
    pub tools: Arc<[JsonValue]>,
}

/// The parser state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Nothing generated yet, and `<think>` may open reasoning.
    BodyStart,
    /// In reasoning.
    Thinking,
    /// In the final text, before the first tool call.
    Content,
    /// After a tool call. As in the official code, text here is dropped.
    BetweenCalls,
    /// In a tool call.
    InCall,
    /// Ended.
    Done,
}

/// Separates reasoning, final text and tool calls, one token id at a time.
pub struct ResponseParser {
    /// The tokenizer.
    tokenizer: Arc<Tokenizer>,
    /// The tool schemas.
    tools: Arc<[JsonValue]>,
    /// The state.
    state: State,
    /// The decoder of the current text region. Each region decodes on its own, so a sequence
    /// split by a control token becomes U+FFFD, as in the official code.
    decoder: StreamDecoder,
    /// The raw bytes of the current tool call.
    call: Vec<u8>,
    /// The index of the next valid call.
    next_index: usize,
}

impl ResponseParser {
    /// Creates a parser for one response.
    #[must_use]
    pub fn new(tokenizer: Arc<Tokenizer>, config: ParserConfig) -> Self {
        let state = match config.start {
            ResponseStart::InThinking => State::Thinking,
            ResponseStart::AfterThinking => State::Content,
            ResponseStart::BodyStart => State::BodyStart,
        };
        Self {
            tokenizer,
            tools: config.tools,
            state,
            decoder: StreamDecoder::new(),
            call: Vec::new(),
            next_index: 0,
        }
    }

    /// Consumes one generated token id and returns the resulting events, usually none or one.
    /// After the end, further tokens are ignored.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::UnknownToken`] for an id outside the vocabulary.
    pub fn feed(&mut self, id: u32) -> Result<Vec<ParseEvent>, TokenizerError> {
        if self.state == State::Done {
            return Ok(Vec::new());
        }

        if ids::STOP_TOKENS.contains(&id) {
            return Ok(self.end(EndReason::StopToken(id)));
        }

        match self.state {
            State::BodyStart if id == ids::THINK_OPEN => {
                self.state = State::Thinking;
                Ok(Vec::new())
            }
            State::BodyStart => {
                self.state = State::Content;
                self.feed_content(id)
            }
            State::Thinking if id == ids::THINK_CLOSE => {
                let events = self.flush_text(State::Thinking);
                self.state = State::Content;
                Ok(events)
            }
            State::Thinking => {
                let text = self.decoder.push_token((&self.tokenizer, id))?;
                Ok(text_event(State::Thinking, text))
            }
            State::Content => self.feed_content(id),
            State::BetweenCalls => {
                if id == ids::TOOL_CALL_OPEN {
                    self.open_call();
                }

                Ok(Vec::new())
            }
            State::InCall if id == ids::TOOL_CALL_CLOSE => Ok(self.close_call()),
            State::InCall => {
                let bytes = self.tokenizer.token_bytes(id);
                self.call
                    .extend_from_slice(bytes.ok_or(TokenizerError::UnknownToken(id))?);
                Ok(Vec::new())
            }
            State::Done => Ok(Vec::new()),
        }
    }

    /// Ends a response that had no stop token. Harmless after the end.
    pub fn finish(&mut self) -> Vec<ParseEvent> {
        if self.state == State::Done {
            return Vec::new();
        }

        self.end(EndReason::EndOfInput)
    }

    /// Handles a token in the final text.
    fn feed_content(&mut self, id: u32) -> Result<Vec<ParseEvent>, TokenizerError> {
        if id == ids::TOOL_CALL_OPEN {
            let events = self.flush_text(State::Content);
            self.open_call();
            return Ok(events);
        }

        let text = self.decoder.push_token((&self.tokenizer, id))?;
        Ok(text_event(State::Content, text))
    }

    /// Starts collecting a tool call.
    fn open_call(&mut self) {
        self.call.clear();
        self.state = State::InCall;
    }

    /// Finishes a tool call at its closing token.
    fn close_call(&mut self) -> Vec<ParseEvent> {
        self.state = State::BetweenCalls;
        let raw = String::from_utf8_lossy(&self.call);
        let call = split_call(&raw)
            .and_then(|(name, body)| decode_call((name, body), (&self.tools, self.next_index)));
        let Some(call) = call else {
            return vec![ParseEvent::Issue(ParseIssue::MalformedToolCall(
                raw.into_owned(),
            ))];
        };
        self.next_index += 1;
        vec![ParseEvent::ToolCall(call)]
    }

    /// Emits what the decoder still holds for the region that ends.
    fn flush_text(&mut self, region: State) -> Vec<ParseEvent> {
        text_event(region, self.decoder.finish())
    }

    /// Ends the response.
    fn end(&mut self, reason: EndReason) -> Vec<ParseEvent> {
        let state = self.state;
        self.state = State::Done;
        let mut events = self.flush_text(state);
        match state {
            State::Thinking => events.push(ParseEvent::Issue(ParseIssue::UnterminatedThinking)),
            State::InCall => {
                let raw = String::from_utf8_lossy(&self.call).into_owned();
                events.push(ParseEvent::Issue(ParseIssue::UnterminatedToolCall(raw)));
            }
            State::BodyStart | State::Content | State::BetweenCalls | State::Done => {}
        }

        events.push(ParseEvent::End(reason));
        events
    }
}

/// Wraps text of a region in its event, if there is any.
fn text_event(region: State, text: &str) -> Vec<ParseEvent> {
    if text.is_empty() {
        return Vec::new();
    }

    match region {
        State::Thinking => vec![ParseEvent::Reasoning(text.to_owned())],
        State::Content => vec![ParseEvent::Content(text.to_owned())],
        State::BodyStart | State::BetweenCalls | State::InCall | State::Done => Vec::new(),
    }
}

/// The whole result of a response, for non-streaming requests.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct ParsedResponse {
    /// The reasoning, if a think block exists; empty for the pre-filled `<think></think>`.
    pub reasoning: Option<String>,
    /// The final text, if there was any.
    pub content: Option<String>,
    /// The valid tool calls.
    pub tool_calls: Vec<ParsedToolCall>,
    /// The problems found.
    pub issues: Vec<ParseIssue>,
    /// Why it ended.
    pub end: Option<EndReason>,
}

impl ParsedResponse {
    /// Parses a complete response.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::UnknownToken`] for an id outside the vocabulary.
    pub fn parse(
        tokenizer: Arc<Tokenizer>,
        (tokens, config): (&[u32], ParserConfig),
    ) -> Result<Self, TokenizerError> {
        let thinks =
            config.start != ResponseStart::BodyStart || tokens.first() == Some(&ids::THINK_OPEN);
        let mut parser = ResponseParser::new(tokenizer, config);
        let mut out = Self {
            reasoning: thinks.then(String::new),
            ..Self::default()
        };
        for &id in tokens {
            parser
                .feed(id)?
                .into_iter()
                .for_each(|event| out.apply(event));
        }

        parser
            .finish()
            .into_iter()
            .for_each(|event| out.apply(event));
        Ok(out)
    }

    /// Adds an event to the result.
    fn apply(&mut self, event: ParseEvent) {
        match event {
            ParseEvent::Reasoning(text) => {
                self.reasoning.get_or_insert_default().push_str(&text);
            }
            ParseEvent::Content(text) => self.content.get_or_insert_default().push_str(&text),
            ParseEvent::ToolCall(call) => self.tool_calls.push(call),
            ParseEvent::Issue(issue) => self.issues.push(issue),
            ParseEvent::End(reason) => self.end = Some(reason),
        }
    }
}

/// Strips `\r?\n` from the start.
fn strip_leading_newline(text: &str) -> Option<&str> {
    text.strip_prefix('\n')
        .or_else(|| text.strip_prefix("\r\n"))
}

/// Splits the text between the tool call tokens into name and body.
///
/// Equivalent to a full match of `\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n` with `DOTALL`.
fn split_call(block: &str) -> Option<(&str, &str)> {
    let rest = strip_leading_newline(block)?.strip_prefix("<function=")?;
    let rest = rest.strip_suffix('\n')?;
    let rest = rest.strip_suffix('\r').unwrap_or(rest);
    let middle = rest.strip_suffix("</function>")?;
    let mut search = 0;
    while let Some(found) = middle[search..].find('>') {
        let at = search + found;
        if let Some(body) = strip_leading_newline(&middle[at + 1..]) {
            return Some((&middle[..at], body));
        }

        search = at + 1;
    }

    None
}

/// Finds the first `\r?\n</parameter>` at or after `from`. Returns where the value ends and where
/// the match ends.
fn find_parameter_close(body: &str, from: usize) -> Option<(usize, usize)> {
    /// The closing marker after its line break.
    const CLOSE: &str = "\n</parameter>";
    let newline = from + body[from..].find(CLOSE)?;
    let end = newline + CLOSE.len();
    if newline > from && body.as_bytes()[newline - 1] == b'\r' {
        return Some((newline - 1, end));
    }

    Some((newline, end))
}

/// Finds the end of the first key: the first `>\r?\n` at or after `from`. Returns where the key
/// ends and where the value starts.
fn find_key_end(body: &str, from: usize) -> Option<(usize, usize)> {
    let mut search = from;
    while let Some(found) = body[search..].find('>') {
        let at = search + found;
        if let Some(rest) = strip_leading_newline(&body[at + 1..]) {
            return Some((at, body.len() - rest.len()));
        }

        search = at + 1;
    }

    None
}

/// Finds the next `(?:^|\r?\n)<parameter=` at or after `from`, and returns where its key starts.
fn find_parameter_open(body: &str, from: usize) -> Option<usize> {
    /// The opening marker after its line break.
    const OPEN: &str = "<parameter=";
    if from == 0 && body.starts_with(OPEN) {
        return Some(OPEN.len());
    }

    let mut search = from;
    while let Some(found) = body[search..].find(OPEN) {
        let at = search + found;
        let before = &body.as_bytes()[from..at];
        if before.last() == Some(&b'\n') {
            return Some(at + OPEN.len());
        }

        search = at + OPEN.len();
    }

    None
}

/// Finds the parameters, as `_ARG_RE.finditer` on the body. Yields key and raw value.
fn parameters(body: &str) -> Vec<(&str, &str)> {
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(key_start) = find_parameter_open(body, pos) {
        let Some((key_end, value_start)) = find_key_end(body, key_start) else {
            break;
        };
        let Some((value_end, match_end)) = find_parameter_close(body, value_start) else {
            break;
        };
        out.push((&body[key_start..key_end], &body[value_start..value_end]));
        pos = match_end;
    }

    out
}

/// Builds a call from its name and body, or `None` if the stripped name is empty.
fn decode_call(
    (name, body): (&str, &str),
    (tools, index): (&[JsonValue], usize),
) -> Option<ParsedToolCall> {
    let name = name.trim_matches(is_python_space);
    if name.is_empty() {
        return None;
    }

    let body = body.replace("\r\n", "\n");
    let schemas = tool_properties(tools, name);
    let entries = parameters(&body)
        .into_iter()
        .map(|(key, raw)| {
            let schema = schemas.and_then(|properties| properties.get(key));
            (key.to_owned(), decode_value(raw, schema))
        })
        .collect();
    let arguments = JsonValue::Object(unique_entries(entries));
    let arguments_json = arguments.dumps();
    Some(ParsedToolCall {
        index,
        name: name.to_owned(),
        arguments,
        arguments_json,
    })
}

/// Finds the `properties` object of the first tool of this name, per `_properties`.
fn tool_properties<'a>(tools: &'a [JsonValue], name: &str) -> Option<&'a JsonValue> {
    let function = tools
        .iter()
        .filter(|tool| tool.get("type").and_then(JsonValue::as_str) == Some("function"))
        .filter_map(|tool| tool.get("function"))
        .find(|function| function.get("name").and_then(JsonValue::as_str) == Some(name))?;
    function
        .get("parameters")?
        .get("properties")
        .filter(|properties| matches!(properties, JsonValue::Object(_)))
}

/// The type a JSON schema implies, per `_schema_type`. Unknown names stay as they are.
fn schema_type(schema: &JsonValue) -> Option<String> {
    let JsonValue::Object(_) = schema else {
        return None;
    };
    match schema.get("type") {
        Some(JsonValue::String(direct)) => return Some(direct.to_lowercase()),
        Some(JsonValue::Array(choices)) => {
            let first = choices.iter().find(|item| item.as_str() != Some("null"));
            let name = first.map_or_else(
                || "null".to_owned(),
                |item| item.as_str().map_or_else(|| item.dumps(), str::to_owned),
            );
            return Some(name.to_lowercase());
        }
        _ => {}
    }

    for key in ["anyOf", "oneOf"] {
        if let Some(JsonValue::Array(choices)) = schema.get(key) {
            return choices
                .iter()
                .filter_map(schema_type)
                .find(|name| !name.is_empty() && name != "null");
        }
    }

    if schema.get("properties").is_some() {
        return Some("object".to_owned());
    }

    if schema.get("items").is_some() {
        return Some("array".to_owned());
    }

    match schema.get("enum") {
        Some(JsonValue::Array(values)) => enum_type(values),
        _ => None,
    }
}

/// The type of the values of a schema `enum`.
fn enum_type(values: &[JsonValue]) -> Option<String> {
    let values: Vec<&JsonValue> = values
        .iter()
        .filter(|value| **value != JsonValue::Null)
        .collect();
    let all = |test: fn(&JsonValue) -> bool| values.iter().all(|value| test(value));
    let name = match () {
        () if values.is_empty() => "null",
        () if all(|v| matches!(v, JsonValue::String(_))) => "string",
        () if all(|v| matches!(v, JsonValue::Bool(_))) => "boolean",
        () if all(|v| matches!(v, JsonValue::Int(_))) => "integer",
        () if all(|v| matches!(v, JsonValue::Int(_) | JsonValue::Float(_))) => "number",
        () => return None,
    };
    Some(name.to_owned())
}

/// Decodes a raw parameter value, per `_decode_value`: the schema type decides, and a value that
/// does not fit stays the raw string.
fn decode_value(raw: &str, schema: Option<&JsonValue>) -> JsonValue {
    let kind = schema.and_then(schema_type);
    let text = || JsonValue::String(raw.to_owned());
    if kind.as_deref() == Some("string") {
        return text();
    }

    let Ok(value) = JsonValue::parse(raw) else {
        return text();
    };
    let keep = match kind.as_deref() {
        Some("integer") => match value {
            JsonValue::Float(float) if float.is_finite() && float.fract() == 0.0 => {
                let digits = format!("{float:.0}");
                return JsonValue::Int(if digits == "-0" {
                    "0".to_owned()
                } else {
                    digits
                });
            }
            JsonValue::Int(_) => true,
            _ => false,
        },
        Some("number") => matches!(value, JsonValue::Int(_) | JsonValue::Float(_)),
        Some("boolean") => matches!(value, JsonValue::Bool(_)),
        Some("object") => matches!(value, JsonValue::Object(_)),
        Some("array") => matches!(value, JsonValue::Array(_)),
        Some("null") => value == JsonValue::Null,
        _ => true,
    };
    if keep { value } else { text() }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod split_call {
        use super::super::split_call;

        #[test]
        fn takes_the_first_marker_for_the_name() {
            assert_eq!(
                split_call("\n<function=a>\nx>\ny</function>\n"),
                Some(("a", "x>\ny"))
            );
        }

        #[test]
        fn accepts_crlf() {
            assert_eq!(
                split_call("\r\n<function=a>\r\n</function>\r\n"),
                Some(("a", ""))
            );
        }

        #[test]
        fn rejects_broken_frames() {
            for block in [
                "",
                "\n",
                "<function=a>\n</function>\n",
                "\n<function=a>\n</function>",
                "\n<function=a</function>\n",
                "\n<function=a>x</function>\n",
                "\n<fn=a>\n</function>\n",
            ] {
                assert_eq!(split_call(block), None, "{block:?}");
            }
        }
    }

    mod parameters {
        use super::super::parameters;

        #[test]
        fn finds_each_block() {
            let body = "<parameter=a>\n1\n</parameter>\n<parameter=b>\nx\ny\n</parameter>\n";
            assert_eq!(parameters(body), [("a", "1"), ("b", "x\ny")]);
        }

        #[test]
        fn skips_garbage_between_blocks() {
            let body = "junk\n<parameter=a>\n1\n</parameter>\nmore\n<parameter=b>\n2\n</parameter>";
            assert_eq!(parameters(body), [("a", "1"), ("b", "2")]);
        }

        #[test]
        fn a_block_that_is_not_at_a_line_start_does_not_count() {
            assert_eq!(parameters("x<parameter=a>\n1\n</parameter>"), []);
        }

        #[test]
        fn an_unclosed_block_ends_the_search() {
            assert_eq!(parameters("<parameter=a>\n1\n"), []);
        }
    }

    mod decode_value {
        use super::super::decode_value;
        use super::*;

        /// Decodes with a schema given as JSON text.
        fn run(raw: &str, schema: &str) -> String {
            decode_value(raw, Some(&JsonValue::parse(schema).unwrap())).dumps()
        }

        #[test]
        fn string_schema_keeps_the_text() {
            assert_eq!(run("75001", r#"{"type":"string"}"#), "\"75001\"");
        }

        #[test]
        fn integer_schema_converts_whole_floats() {
            assert_eq!(run("5", r#"{"type":"integer"}"#), "5");
            assert_eq!(run("5.0", r#"{"type":"integer"}"#), "5");
            assert_eq!(run("-0.0", r#"{"type":"integer"}"#), "0");
            assert_eq!(
                run("1e30", r#"{"type":"integer"}"#),
                "1000000000000000019884624838656"
            );
            assert_eq!(run("5.5", r#"{"type":"integer"}"#), "\"5.5\"");
            assert_eq!(run("true", r#"{"type":"integer"}"#), "\"true\"");
            assert_eq!(run("Infinity", r#"{"type":"integer"}"#), "\"Infinity\"");
        }

        #[test]
        fn no_schema_parses_json_or_keeps_the_text() {
            assert_eq!(decode_value("[1]", None).dumps(), "[1]");
            assert_eq!(decode_value("words", None).dumps(), "\"words\"");
        }
    }
}
