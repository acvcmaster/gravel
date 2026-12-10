//! JSON with the exact semantics of Python's `json.loads` and `json.dumps(ensure_ascii=False)`.
//!
//! The official encoder renders tool schemas and arguments through these functions, so the token
//! ids depend on details such as key order, `1.0` staying a float, and integers of any size.

use std::collections::HashMap;
use std::fmt::Write as _;

/// Nesting depth at which [`JsonValue::parse`] gives up, to protect the stack.
const MAX_DEPTH: usize = 512;

/// Most digits Python converts to an integer by default (`sys.int_info.default_max_str_digits`).
const MAX_INT_DIGITS: usize = 4300;

/// A JSON value that keeps what Python would keep.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    /// `null`.
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// An integer of any size, as canonical decimal digits.
    Int(String),
    /// A float, which may be `NaN` or infinite as in Python.
    Float(f64),
    /// A string. A lone surrogate escape becomes U+FFFD, as it does when `tiktoken` encodes it.
    String(String),
    /// An array.
    Array(Vec<JsonValue>),
    /// An object in insertion order. Keys are unique: a repeated key keeps its first position and
    /// its last value.
    Object(Vec<(String, JsonValue)>),
}

/// Why a text is not valid JSON.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid JSON at byte {offset}: {reason}")]
pub struct JsonError {
    /// Byte offset of the problem.
    pub offset: usize,
    /// What is wrong.
    pub reason: &'static str,
}

impl JsonValue {
    /// Parses a text as Python's `json.loads` does, including `NaN`, `Infinity` and `-Infinity`.
    ///
    /// # Errors
    ///
    /// Returns [`JsonError`] where `json.loads` raises, and for nesting deeper than 512 levels.
    pub fn parse(text: &str) -> Result<Self, JsonError> {
        let mut parser = Parser {
            bytes: text.as_bytes(),
            text,
            pos: 0,
        };
        parser.skip_whitespace();
        let value = parser.value(0)?;
        parser.skip_whitespace();
        if parser.pos != text.len() {
            return Err(parser.error("extra data"));
        }

        Ok(value)
    }

    /// Serializes as `json.dumps(value, ensure_ascii=False)`.
    #[must_use]
    pub fn dumps(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    /// Returns the value of a key, if this is an object that has it.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Returns the text, if this is a string.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(text) => Some(text),
            _ => None,
        }
    }

    /// Appends the serialized value to `out`.
    pub(crate) fn write_to(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Int(digits) => out.push_str(digits),
            Self::Float(value) => write_float(out, *value),
            Self::String(text) => write_string(out, text),
            Self::Array(items) => {
                out.push('[');
                items.iter().enumerate().for_each(|(at, item)| {
                    if at > 0 {
                        out.push_str(", ");
                    }

                    item.write_to(out);
                });
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                entries.iter().enumerate().for_each(|(at, (key, value))| {
                    if at > 0 {
                        out.push_str(", ");
                    }

                    write_string(out, key);
                    out.push_str(": ");
                    value.write_to(out);
                });
                out.push('}');
            }
        }
    }
}

/// Tells whether Python's `str.isspace` holds, which is what `str.strip` removes.
pub(crate) fn is_python_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// Writes a string with the escapes of `json.dumps(ensure_ascii=False)`.
pub(crate) fn write_string(out: &mut String, text: &str) {
    out.push('"');
    write_string_body(out, text);
    out.push('"');
}

/// Writes text with the escapes of a JSON string, without the quotes. Each character escapes on
/// its own, so a string can be written in any number of pieces.
pub(crate) fn write_string_body(out: &mut String, text: &str) {
    let mut rest = text;
    while let Some(at) = rest.find(|c: char| c < ' ' || c == '"' || c == '\\') {
        out.push_str(&rest[..at]);
        let byte = rest.as_bytes()[at];
        match byte {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x0C => out.push_str("\\f"),
            0x08 => out.push_str("\\b"),
            _ => {
                let _ = write!(out, "\\u{byte:04x}");
            }
        }

        rest = &rest[at + 1..];
    }

    out.push_str(rest);
}

/// Writes a float as Python's `float.__repr__` does, with the names `json.dumps` uses.
fn write_float(out: &mut String, value: f64) {
    if value.is_nan() {
        out.push_str("NaN");
        return;
    }

    if value.is_infinite() {
        out.push_str(if value > 0.0 { "Infinity" } else { "-Infinity" });
        return;
    }

    // `{:e}` gives the shortest digits that round-trip, as `repr` does.
    let formatted = format!("{value:e}");
    let (mantissa, exponent) = formatted.split_once('e').unwrap_or((&formatted, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    out.push_str(sign);
    if !(-4..16).contains(&exponent) {
        let (head, tail) = digits.split_at(1);
        out.push_str(head);
        if !tail.is_empty() {
            out.push('.');
            out.push_str(tail);
        }

        let exp_sign = if exponent < 0 { '-' } else { '+' };
        let _ = write!(out, "e{exp_sign}{:02}", exponent.abs());
        return;
    }

    if exponent < 0 {
        out.push_str("0.");
        (1..exponent.unsigned_abs()).for_each(|_| out.push('0'));
        out.push_str(&digits);
        return;
    }

    let whole = exponent.unsigned_abs() as usize + 1;
    if digits.len() <= whole {
        out.push_str(&digits);
        (digits.len()..whole).for_each(|_| out.push('0'));
        out.push_str(".0");
        return;
    }

    out.push_str(&digits[..whole]);
    out.push('.');
    out.push_str(&digits[whole..]);
}

/// Recursive-descent parser over a text.
struct Parser<'a> {
    /// The text as bytes.
    bytes: &'a [u8],
    /// The text.
    text: &'a str,
    /// The current byte offset.
    pos: usize,
}

impl Parser<'_> {
    /// Builds an error at the current position.
    fn error(&self, reason: &'static str) -> JsonError {
        JsonError {
            offset: self.pos,
            reason,
        }
    }

    /// Skips the whitespace JSON allows.
    fn skip_whitespace(&mut self) {
        while matches!(self.bytes.get(self.pos), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    /// Consumes `literal` if it comes next.
    fn eat(&mut self, literal: &str) -> bool {
        let found = self.text[self.pos..].starts_with(literal);
        if found {
            self.pos += literal.len();
        }

        found
    }

    /// Parses the value at the current position.
    fn value(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > MAX_DEPTH {
            return Err(self.error("nesting too deep"));
        }

        match self.bytes.get(self.pos) {
            Some(b'"') => self.string().map(JsonValue::String),
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => self.literal(),
        }
    }

    /// Parses one of the named constants.
    fn literal(&mut self) -> Result<JsonValue, JsonError> {
        const LITERALS: [(&str, JsonValue); 5] = [
            ("null", JsonValue::Null),
            ("true", JsonValue::Bool(true)),
            ("false", JsonValue::Bool(false)),
            ("NaN", JsonValue::Float(f64::NAN)),
            ("Infinity", JsonValue::Float(f64::INFINITY)),
        ];
        LITERALS
            .into_iter()
            .find(|(name, _)| self.eat(name))
            .map(|(_, value)| value)
            .ok_or_else(|| self.error("expecting value"))
    }

    /// Consumes a run of digits and returns how many there were.
    fn digits(&mut self) -> usize {
        let start = self.pos;
        while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
            self.pos += 1;
        }

        self.pos - start
    }

    /// Consumes `.digits` if it is complete, and tells whether it did.
    fn fraction(&mut self) -> bool {
        if self.bytes.get(self.pos) != Some(&b'.') {
            return false;
        }

        self.pos += 1;
        if self.digits() == 0 {
            self.pos -= 1;
            return false;
        }

        true
    }

    /// Consumes an exponent if it is complete, and tells whether it did.
    fn exponent(&mut self) -> bool {
        if !matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            return false;
        }

        let start = self.pos;
        self.pos += 1;
        if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
            self.pos += 1;
        }

        if self.digits() == 0 {
            self.pos = start;
            return false;
        }

        true
    }

    /// Parses a number. As in Python, an incomplete tail stays unread and fails as extra data.
    fn number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        if self.bytes[self.pos] == b'-' {
            self.pos += 1;
            if self.eat("Infinity") {
                return Ok(JsonValue::Float(f64::NEG_INFINITY));
            }
        }

        match self.bytes.get(self.pos) {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.digits();
            }
            _ => return Err(self.error("expecting value")),
        }

        let has_fraction = self.fraction();
        let has_exponent = self.exponent();
        let text = &self.text[start..self.pos];
        if has_fraction || has_exponent {
            return text
                .parse()
                .map(JsonValue::Float)
                .map_err(|_| self.error("bad float"));
        }

        if text.len() > MAX_INT_DIGITS + usize::from(text.starts_with('-')) {
            return Err(self.error("integer too long"));
        }

        Ok(JsonValue::Int(if text == "-0" {
            "0".to_owned()
        } else {
            text.to_owned()
        }))
    }

    /// Reads the four hex digits of a `\u` escape at the current position.
    fn hex4(&mut self) -> Result<u32, JsonError> {
        let digits = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| self.error("bad escape"))?;
        let value = digits.iter().try_fold(0_u32, |acc, &b| {
            char::from(b).to_digit(16).map(|digit| acc * 16 + digit)
        });
        let value = value.ok_or_else(|| self.error("bad escape"))?;
        self.pos += 4;
        Ok(value)
    }

    /// Decodes a `\u` escape, whose four digits come next, joining surrogate pairs.
    fn unicode_escape(&mut self) -> Result<char, JsonError> {
        let first = self.hex4()?;
        if (0xD800..0xDC00).contains(&first) && self.text[self.pos..].starts_with("\\u") {
            let after = self.pos;
            self.pos += 2;
            let second = self.hex4()?;
            if (0xDC00..0xE000).contains(&second) {
                let cp = 0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00);
                return Ok(char::from_u32(cp).unwrap_or(char::REPLACEMENT_CHARACTER));
            }

            self.pos = after;
        }

        Ok(char::from_u32(first).unwrap_or(char::REPLACEMENT_CHARACTER))
    }

    /// Parses a string.
    fn string(&mut self) -> Result<String, JsonError> {
        self.pos += 1;
        let mut out = String::new();
        loop {
            let start = self.pos;
            while !matches!(
                self.bytes.get(self.pos),
                None | Some(b'"' | b'\\' | 0..0x20)
            ) {
                self.pos += 1;
            }

            out.push_str(&self.text[start..self.pos]);
            let Some(&byte) = self.bytes.get(self.pos) else {
                return Err(self.error("unterminated string"));
            };
            if byte < 0x20 {
                return Err(self.error("control character in string"));
            }

            self.pos += 1;
            if byte == b'"' {
                return Ok(out);
            }

            let escape = self.bytes.get(self.pos).copied();
            self.pos += 1;
            out.push(match escape {
                Some(b'"') => '"',
                Some(b'\\') => '\\',
                Some(b'/') => '/',
                Some(b'b') => '\x08',
                Some(b'f') => '\x0C',
                Some(b'n') => '\n',
                Some(b'r') => '\r',
                Some(b't') => '\t',
                Some(b'u') => self.unicode_escape()?,
                _ => {
                    self.pos -= 1;
                    return Err(self.error("bad escape"));
                }
            });
        }
    }

    /// Parses an array.
    fn array(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        self.pos += 1;
        self.skip_whitespace();
        let mut items = Vec::new();
        if self.eat("]") {
            return Ok(JsonValue::Array(items));
        }

        loop {
            items.push(self.value(depth + 1)?);
            self.skip_whitespace();
            if self.eat("]") {
                return Ok(JsonValue::Array(items));
            }

            if !self.eat(",") {
                return Err(self.error("expecting , or ]"));
            }

            self.skip_whitespace();
        }
    }

    /// Parses an object.
    fn object(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        self.pos += 1;
        self.skip_whitespace();
        let mut entries = Vec::new();
        if self.eat("}") {
            return Ok(JsonValue::Object(entries));
        }

        loop {
            if self.bytes.get(self.pos) != Some(&b'"') {
                return Err(self.error("expecting property name"));
            }

            let key = self.string()?;
            self.skip_whitespace();
            if !self.eat(":") {
                return Err(self.error("expecting :"));
            }

            self.skip_whitespace();
            entries.push((key, self.value(depth + 1)?));
            self.skip_whitespace();
            if self.eat("}") {
                return Ok(JsonValue::Object(unique_entries(entries)));
            }

            if !self.eat(",") {
                return Err(self.error("expecting , or }"));
            }

            self.skip_whitespace();
        }
    }
}

/// Applies the rule of a Python `dict`: first position, last value.
pub(crate) fn unique_entries(entries: Vec<(String, JsonValue)>) -> Vec<(String, JsonValue)> {
    let mut positions: HashMap<String, usize> = HashMap::with_capacity(entries.len());
    let mut out: Vec<(String, JsonValue)> = Vec::with_capacity(entries.len());
    for (key, value) in entries {
        if let Some(&at) = positions.get(&key) {
            out[at].1 = value;
            continue;
        }

        positions.insert(key.clone(), out.len());
        out.push((key, value));
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parses and serializes again.
    fn round(text: &str) -> String {
        JsonValue::parse(text).unwrap().dumps()
    }

    mod parse {
        use super::*;

        #[test]
        fn repeated_key_keeps_first_position_and_last_value() {
            assert_eq!(round(r#"{"a":1,"b":2,"a":3}"#), r#"{"a": 3, "b": 2}"#);
        }

        #[test]
        fn accepts_the_python_constants() {
            assert_eq!(
                round("[NaN, Infinity, -Infinity]"),
                "[NaN, Infinity, -Infinity]"
            );
        }

        #[test]
        fn keeps_big_integers_and_normalizes_negative_zero() {
            assert_eq!(
                round("123456789012345678901234567890"),
                "123456789012345678901234567890"
            );
            assert_eq!(round("-0"), "0");
            assert_eq!(round("-0.0"), "-0.0");
        }

        #[test]
        fn joins_surrogate_pairs_and_replaces_lone_ones() {
            assert_eq!(round(r#""\ud83d\ude00""#), "\"😀\"");
            assert_eq!(round(r#""\ud83dx""#), "\"\u{fffd}x\"");
            assert_eq!(round(r#""\ud83d\u0041""#), "\"\u{fffd}A\"");
        }

        #[test]
        fn rejects_what_python_rejects() {
            for text in [
                "",
                "01",
                "1.",
                "1e",
                "-",
                "+1",
                "[1,]",
                "{\"a\":1,}",
                "{a:1}",
                "\"a\nb\"",
                "\"\\x\"",
                "\"\\u12\"",
                "nul",
                "1 2",
                "\u{feff}1",
                "'a'",
                "\"abc",
            ] {
                assert!(JsonValue::parse(text).is_err(), "{text:?}");
            }
        }

        #[test]
        fn rejects_integers_beyond_the_python_digit_limit() {
            assert!(JsonValue::parse(&"1".repeat(4300)).is_ok());
            assert!(JsonValue::parse(&"1".repeat(4301)).is_err());
        }

        #[test]
        fn deep_nesting_is_an_error_not_a_crash() {
            assert!(JsonValue::parse(&"[".repeat(1_000_000)).is_err());
        }
    }

    mod dumps {
        use super::*;

        #[test]
        fn floats_match_python_repr() {
            for (input, want) in [
                ("1.0", "1.0"),
                ("1.50", "1.5"),
                ("100.0", "100.0"),
                ("1e2", "100.0"),
                ("1E5", "100000.0"),
                ("1e15", "1000000000000000.0"),
                ("1e16", "1e+16"),
                ("1.5e16", "1.5e+16"),
                ("1e22", "1e+22"),
                ("0.0001", "0.0001"),
                ("0.00001", "1e-05"),
                ("1.5e-7", "1.5e-07"),
                ("1.5e300", "1.5e+300"),
                ("5e-324", "5e-324"),
                ("1e999", "Infinity"),
                ("-1e999", "-Infinity"),
                ("0.0", "0.0"),
                ("123.456", "123.456"),
            ] {
                assert_eq!(round(input), want);
            }
        }

        #[test]
        fn strings_use_python_escapes() {
            let value = JsonValue::String("é\"\\\n\r\t\x08\x0c\x01\x7f\u{2028}😀".to_owned());
            assert_eq!(
                value.dumps(),
                "\"é\\\"\\\\\\n\\r\\t\\b\\f\\u0001\x7f\u{2028}😀\""
            );
        }

        #[test]
        fn separators_have_a_space() {
            assert_eq!(round(r#"{"a":[1,2],"b":{}}"#), r#"{"a": [1, 2], "b": {}}"#);
        }
    }

    mod is_python_space {
        use super::super::is_python_space;

        #[test]
        fn includes_the_separator_controls() {
            assert!(
                ['\x1c', '\x1f', ' ', '\n', '\u{85}', '\u{a0}', '\u{3000}']
                    .into_iter()
                    .all(is_python_space)
            );
            assert!(
                !['\x1b', 'a', '\u{200b}', '\u{feff}']
                    .into_iter()
                    .any(is_python_space)
            );
        }
    }
}
