//! Incremental view of one tool call: emits a prefix of its final arguments JSON as text arrives.
//!
//! This is the online form of the official function and parameter patterns. The whole-call parse
//! in `parser.rs` stays the authority at the closing token, and this module only has to emit text
//! that the parse will confirm. Values of schema type `string` stream, holding back what could
//! start the closing marker. Any other value is typed only when complete, so it waits for its end.
//!
//! The rules are from `qwen4_detector.py` of `RadixArk/Qwen4-35B-A3B-NVFP4`, Apache-2.0; see
//! `notices/gravel-tokenizer.md`.

use std::collections::HashSet;

use crate::json::{JsonValue, is_python_space, write_string, write_string_body};
use crate::parser::{
    ParseEvent, decode_value, schema_type, strip_leading_newline, tool_properties,
};
use crate::tokenizer::StreamDecoder;

/// What opens a call, after its line break.
const FUNCTION_OPEN: &str = "<function=";

/// What opens a parameter at the start of the body.
const PARAMETER_OPEN: &str = "<parameter=";

/// What opens a parameter anywhere else in the body. A `\r` before it does not matter.
const PARAMETER_OPEN_LINE: &str = "\n<parameter=";

/// What closes a parameter value. A `\r` before it is not part of the value.
const PARAMETER_CLOSE: &str = "\n</parameter>";

/// The closing marker with its optional `\r`.
const PARAMETER_CLOSE_CR: &str = "\r\n</parameter>";

/// How far the parse of the normalized body has come.
#[derive(Clone, Debug)]
enum Phase {
    /// Looking for the next parameter, whose marker starts at `from` or later.
    Seek {
        /// Where the marker may start.
        from: usize,
        /// Where the search goes on.
        scan: usize,
    },
    /// Looking for the end of a key.
    Key {
        /// Where the key starts.
        start: usize,
        /// Where the search goes on.
        scan: usize,
    },
    /// Copying a string value as it arrives.
    StreamedValue {
        /// The first byte not yet emitted.
        emitted: usize,
    },
    /// Waiting for the end of a value that can be typed only when complete.
    BufferedValue {
        /// The key.
        key: String,
        /// Where the value starts.
        start: usize,
        /// Where the search goes on.
        scan: usize,
    },
    /// Nothing more can be emitted before the closing token.
    Frozen,
}

/// The state of the function header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Header {
    /// The name is not complete yet.
    Pending,
    /// The name is complete and valid: the normalized body is being parsed.
    Started,
    /// The call cannot be valid, whatever comes next.
    Doomed,
}

/// One tool call in progress.
#[derive(Debug)]
pub(crate) struct CallStream {
    /// The index this call has, or would have, among the started calls.
    index: usize,
    /// Whether to emit events; false only accumulates the text for the whole-response parse.
    streaming: bool,
    /// Decodes the bytes of the call.
    decoder: StreamDecoder,
    /// All decoded text of the call.
    raw: String,
    /// Where the search for the end of the name goes on.
    name_scan: usize,
    /// The state of the header.
    header: Header,
    /// The stripped function name.
    name: String,
    /// The body after replacing `\r\n` with `\n`, as the detector does.
    normalized: String,
    /// A `\r` that is not in `normalized` yet, since the next character decides.
    pending_cr: bool,
    /// The parse position in `normalized`.
    phase: Phase,
    /// The keys seen so far.
    keys: HashSet<String>,
    /// All arguments JSON emitted so far.
    emitted: String,
}

impl CallStream {
    /// Starts a call.
    pub(crate) fn new(index: usize, streaming: bool) -> Self {
        Self {
            index,
            streaming,
            decoder: StreamDecoder::new(),
            raw: String::new(),
            name_scan: 0,
            header: Header::Pending,
            name: String::new(),
            normalized: String::new(),
            pending_cr: false,
            phase: Phase::Seek { from: 0, scan: 0 },
            keys: HashSet::new(),
            emitted: String::new(),
        }
    }

    /// Returns the index of this call.
    pub(crate) fn index(&self) -> usize {
        self.index
    }

    /// Tells whether `ToolCallStart` has been emitted.
    pub(crate) fn started(&self) -> bool {
        self.header == Header::Started
    }

    /// Returns all arguments JSON emitted so far.
    pub(crate) fn emitted(&self) -> &str {
        &self.emitted
    }

    /// Ends the text, and returns all of it, as a whole decode gives it.
    pub(crate) fn finish(&mut self) -> String {
        let tail = self.decoder.finish().to_owned();
        self.raw.push_str(&tail);
        std::mem::take(&mut self.raw)
    }

    /// Adds bytes of the call and returns the events they allow.
    pub(crate) fn push(&mut self, (bytes, tools): (&[u8], &[JsonValue])) -> Vec<ParseEvent> {
        let chunk = self.decoder.push_bytes(bytes);
        self.raw.push_str(chunk);
        if !self.streaming {
            return Vec::new();
        }

        let chunk_start = self.raw.len() - chunk.len();
        let mut events = Vec::new();
        match self.header {
            Header::Doomed => return events,
            Header::Started => self.normalize_from(chunk_start),
            Header::Pending => {
                let Some(body_start) = self.read_header() else {
                    return events;
                };
                events.push(ParseEvent::ToolCallStart {
                    index: self.index,
                    name: self.name.clone(),
                });
                self.normalize_from(body_start);
            }
        }

        let mut json = String::new();
        self.advance((tools, &mut json));
        if !json.is_empty() {
            self.emitted.push_str(&json);
            events.push(ParseEvent::ToolCallDelta {
                index: self.index,
                json,
            });
        }

        events
    }

    /// Looks for the complete name, and returns where the body starts once it is known valid.
    fn read_header(&mut self) -> Option<usize> {
        let text = self.raw.as_str();
        let rest = match strip_leading_newline(text) {
            Some(rest) => rest,
            None if text.is_empty() || text == "\r" => return None,
            None => {
                self.header = Header::Doomed;
                return None;
            }
        };
        if !rest.starts_with(FUNCTION_OPEN) {
            if !FUNCTION_OPEN.starts_with(rest) {
                self.header = Header::Doomed;
            }

            return None;
        }

        let name_start = text.len() - rest.len() + FUNCTION_OPEN.len();
        let scan = self.name_scan.max(name_start);
        let Some((name_end, body_start)) = find_marker_end(text, scan) else {
            // A marker is at most three bytes, so only that much of the text can still match.
            self.name_scan = text.floor_char_boundary(text.len().saturating_sub(2));
            return None;
        };
        let name = text[name_start..name_end].trim_matches(is_python_space);
        if name.is_empty() {
            self.header = Header::Doomed;
            return None;
        }

        self.name = name.to_owned();
        self.header = Header::Started;
        Some(body_start)
    }

    /// Adds the raw text from `start` on to the normalized body.
    ///
    /// Matches one left-to-right pass of `replace("\r\n", "\n")`, so `\r\r\n` gives `\r\n`.
    fn normalize_from(&mut self, start: usize) {
        for c in self.raw[start..].chars() {
            match (self.pending_cr, c) {
                (true, '\n') => {
                    self.normalized.push('\n');
                    self.pending_cr = false;
                }
                (true, '\r') => self.normalized.push('\r'),
                (true, other) => {
                    self.normalized.push('\r');
                    self.normalized.push(other);
                    self.pending_cr = false;
                }
                (false, '\r') => self.pending_cr = true,
                (false, other) => self.normalized.push(other),
            }
        }
    }

    /// Moves the parse as far as the normalized body allows, adding what is safe to `json`.
    fn advance(&mut self, (tools, json): (&[JsonValue], &mut String)) {
        loop {
            let moved = match self.phase.clone() {
                Phase::Seek { from, scan } => self.seek((from, scan)),
                Phase::Key { start, scan } => self.read_key((start, scan, tools, json)),
                Phase::StreamedValue { emitted } => self.stream_value((emitted, json)),
                Phase::BufferedValue { key, start, scan } => {
                    self.finish_buffered((&key, start, scan, tools, json))
                }
                Phase::Frozen => false,
            };
            if !moved {
                return;
            }
        }
    }

    /// Returns where a search for `pattern` can go on, given that this text did not match.
    fn rescan_from(&self, (floor, pattern): (usize, &str)) -> usize {
        let keep = self.normalized.len().saturating_sub(pattern.len() - 1);
        self.normalized.floor_char_boundary(keep).max(floor)
    }

    /// Looks for the next parameter marker. Returns whether the phase changed.
    fn seek(&mut self, (from, scan): (usize, usize)) -> bool {
        if from == 0 && self.normalized.starts_with(PARAMETER_OPEN) {
            let start = PARAMETER_OPEN.len();
            self.phase = Phase::Key { start, scan: start };
            return true;
        }

        let Some(found) = self.normalized[scan..].find(PARAMETER_OPEN_LINE) else {
            let scan = self.rescan_from((from, PARAMETER_OPEN_LINE));
            self.phase = Phase::Seek { from, scan };
            return false;
        };
        let start = scan + found + PARAMETER_OPEN_LINE.len();
        self.phase = Phase::Key { start, scan: start };
        true
    }

    /// Looks for the end of a key. Returns whether the phase changed.
    fn read_key(
        &mut self,
        (start, scan, tools, json): (usize, usize, &[JsonValue], &mut String),
    ) -> bool {
        let Some((key_end, value_start)) = find_marker_end(&self.normalized, scan) else {
            let scan = self
                .normalized
                .floor_char_boundary(self.normalized.len().saturating_sub(2));
            self.phase = Phase::Key {
                start,
                scan: scan.max(start),
            };
            return false;
        };
        let key = self.normalized[start..key_end].to_owned();
        // A repeated key rewrites a value already emitted, if the value differs. Whether it does
        // is left to the check at the closing token.
        if !self.keys.insert(key.clone()) {
            self.phase = Phase::Frozen;
            return false;
        }

        if value_kind((tools, &self.name, &key)).as_deref() != Some("string") {
            self.phase = Phase::BufferedValue {
                key,
                start: value_start,
                scan: value_start,
            };
            return true;
        }

        self.write_entry_start((&key, json));
        json.push('"');
        self.phase = Phase::StreamedValue {
            emitted: value_start,
        };
        true
    }

    /// Writes the separator, if needed, the key and the colon.
    fn write_entry_start(&self, (key, json): (&str, &mut String)) {
        json.push_str(if self.keys.len() == 1 { "{" } else { ", " });
        write_string(json, key);
        json.push_str(": ");
    }

    /// Copies what is safe of a string value. Returns whether the value ended.
    fn stream_value(&mut self, (emitted, json): (usize, &mut String)) -> bool {
        let Some((value_end, match_end)) = find_value_end(&self.normalized, emitted) else {
            let safe = safe_value_end(&self.normalized, emitted);
            write_string_body(json, &self.normalized[emitted..safe]);
            self.phase = Phase::StreamedValue { emitted: safe };
            return false;
        };
        write_string_body(json, &self.normalized[emitted..value_end]);
        json.push('"');
        self.phase = Phase::Seek {
            from: match_end,
            scan: match_end,
        };
        true
    }

    /// Emits a buffered value once it is complete. Returns whether it was.
    fn finish_buffered(
        &mut self,
        (key, start, scan, tools, json): (&str, usize, usize, &[JsonValue], &mut String),
    ) -> bool {
        let Some((value_end, match_end)) = find_value_end(&self.normalized, scan) else {
            let scan = self.rescan_from((start, PARAMETER_CLOSE_CR));
            self.phase = Phase::BufferedValue {
                key: key.to_owned(),
                start,
                scan,
            };
            return false;
        };
        let schema = tool_properties(tools, &self.name).and_then(|schemas| schemas.get(key));
        let value = decode_value(&self.normalized[start..value_end], schema);
        self.write_entry_start((key, json));
        value.write_to(json);
        self.phase = Phase::Seek {
            from: match_end,
            scan: match_end,
        };
        true
    }
}

/// Returns the type the schema of this parameter implies.
fn value_kind((tools, name, key): (&[JsonValue], &str, &str)) -> Option<String> {
    tool_properties(tools, name)
        .and_then(|schemas| schemas.get(key))
        .and_then(schema_type)
}

/// Finds the first `>\r?\n` at or after `from`. Returns where the `>` is and where the marker ends.
fn find_marker_end(text: &str, from: usize) -> Option<(usize, usize)> {
    let mut search = from;
    while let Some(found) = text[search..].find('>') {
        let at = search + found;
        if let Some(rest) = strip_leading_newline(&text[at + 1..]) {
            return Some((at, text.len() - rest.len()));
        }

        search = at + 1;
    }

    None
}

/// Finds the first `\r?\n</parameter>` at or after `from`. Returns where the value ends and where
/// the match ends.
fn find_value_end(text: &str, from: usize) -> Option<(usize, usize)> {
    let newline = from + text[from..].find(PARAMETER_CLOSE)?;
    let end = newline + PARAMETER_CLOSE.len();
    if newline > from && text.as_bytes()[newline - 1] == b'\r' {
        return Some((newline - 1, end));
    }

    Some((newline, end))
}

/// Returns how far a value is known to go on: up to the longest tail of `text[from..]` that could
/// still become the closing marker.
fn safe_value_end(text: &str, from: usize) -> usize {
    let tail = &text.as_bytes()[from..];
    let longest = tail.len().min(PARAMETER_CLOSE_CR.len() - 1);
    let held = (1..=longest).rev().find(|&size| {
        let suffix = &tail[tail.len() - size..];
        PARAMETER_CLOSE.as_bytes().starts_with(suffix)
            || PARAMETER_CLOSE_CR.as_bytes().starts_with(suffix)
    });
    text.len() - held.unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    mod safe_value_end {
        use super::super::safe_value_end;

        #[test]
        fn plain_text_is_all_safe() {
            assert_eq!(safe_value_end("abc", 0), 3);
            assert_eq!(safe_value_end("a中", 0), 4);
        }

        #[test]
        fn holds_any_partial_close() {
            for (text, safe) in [
                ("ab\n", 2),
                ("ab\r", 2),
                ("ab\r\n", 2),
                ("ab\n<", 2),
                ("ab\n</paramete", 2),
                ("ab\r\n</parameter", 2),
                ("\n", 0),
            ] {
                assert_eq!(safe_value_end(text, 0), safe, "{text:?}");
            }
        }

        #[test]
        fn releases_what_can_no_longer_close() {
            assert_eq!(safe_value_end("ab\nx", 0), 4);
            assert_eq!(safe_value_end("ab\n</x", 0), 6);
            assert_eq!(safe_value_end("a\r\r", 0), 2);
        }

        #[test]
        fn never_looks_before_the_start() {
            assert_eq!(safe_value_end("ab\n", 3), 3);
        }
    }

    mod find_value_end {
        use super::super::find_value_end;

        #[test]
        fn leaves_a_carriage_return_out_of_the_value() {
            assert_eq!(find_value_end("a\r\n</parameter>x", 0), Some((1, 15)));
            assert_eq!(find_value_end("a\n</parameter>", 0), Some((1, 14)));
        }

        #[test]
        fn a_carriage_return_before_the_start_does_not_count() {
            assert_eq!(find_value_end("\r\n</parameter>", 1), Some((1, 14)));
        }

        #[test]
        fn a_close_without_a_line_break_is_data() {
            assert_eq!(find_value_end("a</parameter>", 0), None);
        }
    }

    mod normalize_from {
        use super::*;

        /// Feeds text one character at a time.
        fn run(text: &str) -> String {
            let mut call = CallStream::new(0, true);
            for c in text.chars() {
                let start = call.raw.len();
                call.raw.push(c);
                call.normalize_from(start);
            }

            call.normalized
        }

        #[test]
        fn equals_one_replace_pass_with_the_last_carriage_return_held() {
            assert_eq!(run("a\r\nb"), "a\nb");
            assert_eq!(run("a\r\r\nb"), "a\r\nb");
            assert_eq!(run("a\rb"), "a\rb");
            assert_eq!(run("a\r"), "a");
        }
    }
}
