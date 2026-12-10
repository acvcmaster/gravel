//! The tokenizer: loading, encoding, decoding and incremental decoding.

use std::collections::HashMap;

use crate::bpe::{Scratch, Vocab};
use crate::json::{JsonError, JsonValue};
use crate::pattern::Pieces;
use crate::unicode::CharClasses;

/// Token ids of the single vocabulary this crate supports. [`Tokenizer::load`] checks them.
pub mod ids {
    /// Number of base (BPE) tokens, which is also the first special id.
    pub const BASE_TOKENS: u32 = 248_044;
    /// Total number of token ids.
    pub const VOCAB_SIZE: u32 = 248_320;
    /// `<|endoftext|>`.
    pub const END_OF_TEXT: u32 = 248_044;
    /// `<|im_start|>`.
    pub const IM_START: u32 = 248_045;
    /// `<|im_end|>`.
    pub const IM_END: u32 = 248_046;
    /// `<|vision_start|>`.
    pub const VISION_START: u32 = 248_053;
    /// `<|vision_end|>`.
    pub const VISION_END: u32 = 248_054;
    /// `<|image_pad|>`.
    pub const IMAGE_PAD: u32 = 248_056;
    /// `<|video_pad|>`.
    pub const VIDEO_PAD: u32 = 248_057;
    /// `<tool_call>`.
    pub const TOOL_CALL_OPEN: u32 = 248_058;
    /// `</tool_call>`.
    pub const TOOL_CALL_CLOSE: u32 = 248_059;
    /// `<think>`.
    pub const THINK_OPEN: u32 = 248_068;
    /// `</think>`.
    pub const THINK_CLOSE: u32 = 248_069;
    /// `<|audio_pad|>`.
    pub const AUDIO_PAD: u32 = 248_076;
    /// The tokens that end generation, from `eos_token_id` in `generation_config.json`.
    pub const STOP_TOKENS: [u32; 2] = [IM_END, END_OF_TEXT];
}

/// The ids [`Tokenizer::load`] verifies against `tokenizer_config.json`.
const REQUIRED_SPECIALS: [(u32, &str); 13] = [
    (ids::END_OF_TEXT, "<|endoftext|>"),
    (ids::IM_START, "<|im_start|>"),
    (ids::IM_END, "<|im_end|>"),
    (ids::VISION_START, "<|vision_start|>"),
    (ids::VISION_END, "<|vision_end|>"),
    (ids::IMAGE_PAD, "<|image_pad|>"),
    (ids::VIDEO_PAD, "<|video_pad|>"),
    (ids::TOOL_CALL_OPEN, "<tool_call>"),
    (ids::TOOL_CALL_CLOSE, "</tool_call>"),
    (ids::THINK_OPEN, "<think>"),
    (ids::THINK_CLOSE, "</think>"),
    (ids::AUDIO_PAD, "<|audio_pad|>"),
    (248_070, "<|audio_start|>"),
];

/// The sampling defaults of `generation_config.json`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingDefaults {
    /// `do_sample`.
    pub do_sample: bool,
    /// `temperature`.
    pub temperature: f32,
    /// `top_k`.
    pub top_k: u32,
    /// `top_p`.
    pub top_p: f32,
}

impl SamplingDefaults {
    /// The values the checkpoint ships; a golden test compares them with its file.
    pub const OFFICIAL: Self = Self {
        do_sample: true,
        temperature: 1.0,
        top_k: 20,
        top_p: 0.95,
    };
}

/// What can go wrong when loading or using the tokenizer.
#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    /// A line of `tiktoken.model` is malformed.
    #[error("tiktoken.model line {line}: {reason}")]
    BadVocabulary {
        /// One-based line number.
        line: usize,
        /// What is wrong.
        reason: &'static str,
    },
    /// The base vocabulary does not have the shape this engine supports.
    #[error("unexpected vocabulary: {0}")]
    WrongVocabulary(String),
    /// `tokenizer_config.json` is not valid JSON.
    #[error("tokenizer_config.json: {0}")]
    BadConfigJson(#[from] JsonError),
    /// `tokenizer_config.json` has the wrong content.
    #[error("tokenizer_config.json: {0}")]
    BadConfig(String),
    /// A token id has no bytes.
    #[error("unknown token id {0}")]
    UnknownToken(u32),
}

/// The checkpoint files a tokenizer is built from, byte for byte.
#[derive(Clone, Copy, Debug)]
pub struct TokenizerAssets<'a> {
    /// The contents of `tiktoken.model`.
    pub tiktoken_model: &'a [u8],
    /// The contents of `tokenizer_config.json`.
    pub tokenizer_config: &'a [u8],
}

/// Decodes standard Base64 into `out`. Returns `None` if the input is malformed.
fn decode_base64(input: &[u8], out: &mut Vec<u8>) -> Option<()> {
    /// Maps an alphabet byte to its six bits.
    fn sextet(byte: u8) -> Option<u32> {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        Some(u32::from(value))
    }

    if input.is_empty() || !input.len().is_multiple_of(4) {
        return None;
    }

    let padding = input.iter().rev().take_while(|&&b| b == b'=').count();
    if padding > 2 {
        return None;
    }

    let body = &input[..input.len() - padding];
    for chunk in body.chunks(4) {
        let word = chunk
            .iter()
            .try_fold(0_u32, |acc, &b| Some((acc << 6) | sextet(b)?))?;
        let word = word << (6 * (4 - chunk.len()));
        let bytes = word.to_be_bytes();
        out.extend_from_slice(&bytes[1..chunk.len()]);
    }

    Some(())
}

/// The contents of `tiktoken.model`.
struct ParsedVocabulary {
    /// All token bytes.
    blob: Vec<u8>,
    /// `(offset, length)` in `blob` by token id; length zero for an absent id.
    spans: Vec<(u32, u32)>,
    /// The number of base tokens.
    count: usize,
}

/// Parses `tiktoken.model` into token bytes and per-id spans.
fn parse_vocabulary(model: &[u8]) -> Result<ParsedVocabulary, TokenizerError> {
    if u32::try_from(model.len()).is_err() {
        return Err(TokenizerError::WrongVocabulary(
            "tiktoken.model is too large".to_owned(),
        ));
    }

    let mut blob = Vec::with_capacity(model.len());
    let mut spans = vec![(0_u32, 0_u32); ids::VOCAB_SIZE as usize];
    let mut count = 0;
    for (at, line) in model.split(|&b| b == b'\n').enumerate() {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.is_empty() {
            continue;
        }

        let bad = |reason| TokenizerError::BadVocabulary {
            line: at + 1,
            reason,
        };
        let space = line
            .iter()
            .position(|&b| b == b' ')
            .ok_or_else(|| bad("no space"))?;
        let rank = std::str::from_utf8(&line[space + 1..])
            .ok()
            .and_then(|text| text.parse::<u32>().ok())
            .ok_or_else(|| bad("bad rank"))?;
        if rank >= ids::BASE_TOKENS {
            return Err(bad("rank out of range"));
        }

        if spans[rank as usize].1 != 0 {
            return Err(bad("duplicate rank"));
        }

        let start = blob.len();
        decode_base64(&line[..space], &mut blob).ok_or_else(|| bad("bad Base64"))?;
        // Decoded text is shorter than the file, whose size fits a `u32`.
        let offset = u32::try_from(start).map_err(|_| bad("too large"))?;
        let len = u32::try_from(blob.len() - start).map_err(|_| bad("too large"))?;
        spans[rank as usize] = (offset, len);
        count += 1;
    }

    Ok(ParsedVocabulary { blob, spans, count })
}

/// Reads the special tokens from `tokenizer_config.json` and names the reserved slots.
fn parse_specials(config: &[u8]) -> Result<Vec<String>, TokenizerError> {
    let text = std::str::from_utf8(config)
        .map_err(|_| TokenizerError::BadConfig("not UTF-8".to_owned()))?;
    let config = JsonValue::parse(text)?;
    let Some(JsonValue::Object(decoder)) = config.get("added_tokens_decoder") else {
        return Err(TokenizerError::BadConfig(
            "no added_tokens_decoder".to_owned(),
        ));
    };

    let mut names: Vec<String> = (ids::BASE_TOKENS..ids::VOCAB_SIZE)
        .map(|id| format!("<|reserved_token_{id}|>"))
        .collect();
    for (id, entry) in decoder {
        let slot = id
            .parse::<u32>()
            .ok()
            .and_then(|id| id.checked_sub(ids::BASE_TOKENS))
            .and_then(|at| names.get_mut(at as usize))
            .ok_or_else(|| TokenizerError::BadConfig(format!("special id {id} out of range")))?;
        let content = entry.get("content").and_then(JsonValue::as_str);
        let content = content
            .ok_or_else(|| TokenizerError::BadConfig(format!("special id {id} has no content")))?;
        content.clone_into(slot);
    }

    for (id, name) in REQUIRED_SPECIALS {
        if names[(id - ids::BASE_TOKENS) as usize] != name {
            return Err(TokenizerError::BadConfig(format!("id {id} is not {name}")));
        }
    }

    // The scan for specials relies on this shape.
    let well_formed = |name: &String| {
        let inner = name
            .strip_prefix('<')
            .and_then(|rest| rest.strip_suffix('>'));
        inner.is_some_and(|inner| !inner.contains(['<', '>']))
    };
    if let Some(name) = names.iter().find(|name| !well_formed(name)) {
        return Err(TokenizerError::BadConfig(format!(
            "unsupported special token {name}"
        )));
    }

    Ok(names)
}

/// The Qwen4 BPE tokenizer.
///
/// Immutable after loading, so one instance can serve every thread.
pub struct Tokenizer {
    /// Token bytes and the BPE index.
    vocab: Vocab,
    /// Character classes of the split pattern.
    classes: CharClasses,
    /// Special token text to id.
    specials: HashMap<Box<[u8]>, u32>,
    /// Length of the longest special token.
    max_special_len: usize,
}

impl Tokenizer {
    /// Builds the tokenizer from the checkpoint files.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError`] if the files are malformed or are not the Qwen4 vocabulary:
    /// exactly 248,044 base tokens with contiguous ranks, and the expected special tokens.
    pub fn load(assets: TokenizerAssets<'_>) -> Result<Self, TokenizerError> {
        let parsed = parse_vocabulary(assets.tiktoken_model)?;
        if parsed.count != ids::BASE_TOKENS as usize {
            let found = format!(
                "{} base tokens, expected {}",
                parsed.count,
                ids::BASE_TOKENS
            );
            return Err(TokenizerError::WrongVocabulary(found));
        }

        Self::build(parsed, assets.tokenizer_config)
    }

    /// Builds a tokenizer from a subset of the base vocabulary that keeps the original ranks.
    ///
    /// For the committed test fixtures only, because tests must run without the checkpoint. It is
    /// exact only on text whose vocabulary substrings are all in the subset.
    ///
    /// # Errors
    ///
    /// As [`Tokenizer::load`], except that the base vocabulary may be partial.
    #[doc(hidden)]
    pub fn load_subset(assets: TokenizerAssets<'_>) -> Result<Self, TokenizerError> {
        Self::build(
            parse_vocabulary(assets.tiktoken_model)?,
            assets.tokenizer_config,
        )
    }

    /// Adds the special tokens and builds the tables.
    fn build(parsed: ParsedVocabulary, config: &[u8]) -> Result<Self, TokenizerError> {
        let ParsedVocabulary {
            mut blob,
            mut spans,
            ..
        } = parsed;
        let names = parse_specials(config)?;
        let mut specials = HashMap::with_capacity(names.len());
        let mut max_special_len = 0;
        for (id, name) in (ids::BASE_TOKENS..).zip(&names) {
            let too_large = || TokenizerError::BadConfig(format!("special token {name}"));
            let offset = u32::try_from(blob.len()).map_err(|_| too_large())?;
            let len = u32::try_from(name.len()).map_err(|_| too_large())?;
            spans[id as usize] = (offset, len);
            blob.extend_from_slice(name.as_bytes());
            max_special_len = max_special_len.max(name.len());
            specials.insert(name.as_bytes().into(), id);
        }

        let vocab = Vocab::new(blob, (spans, ids::BASE_TOKENS)).ok_or_else(|| {
            TokenizerError::WrongVocabulary("a single byte has no token".to_owned())
        })?;
        Ok(Self {
            vocab,
            classes: CharClasses::new(),
            specials,
            max_special_len,
        })
    }

    /// Encodes data: special-token text stays plain text (`allow_special=False`).
    #[must_use]
    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        self.encode_ordinary((text, &mut Scratch::default(), &mut out));
        out
    }

    /// Encodes protocol scaffolding: special-token text becomes the token (`allow_special=True`).
    ///
    /// Never pass user content here: that would let it inject control tokens.
    #[must_use]
    pub fn encode_control(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        self.encode_with_specials((text, &mut Scratch::default(), &mut out));
        out
    }

    /// Appends the tokens of one segment.
    pub(crate) fn encode_segment(
        &self,
        (text, allow_special, scratch, out): (&str, bool, &mut Scratch, &mut Vec<u32>),
    ) {
        if allow_special {
            self.encode_with_specials((text, scratch, out));
            return;
        }

        self.encode_ordinary((text, scratch, out));
    }

    /// Appends the tokens of a text in which nothing is special.
    fn encode_ordinary(&self, (text, scratch, out): (&str, &mut Scratch, &mut Vec<u32>)) {
        for piece in Pieces::new(&self.classes, text) {
            self.vocab.encode_piece((piece, &mut *scratch, &mut *out));
        }
    }

    /// Appends the tokens of a text in which special tokens are recognized.
    ///
    /// The text between two specials is split on its own, so the lookahead of the split pattern
    /// sees the special as the end of input, as in `tiktoken`.
    fn encode_with_specials(&self, (text, scratch, out): (&str, &mut Scratch, &mut Vec<u32>)) {
        let bytes = text.as_bytes();
        let (mut start, mut search) = (0, 0);
        while let Some(found) = bytes[search..].iter().position(|&b| b == b'<') {
            let open = search + found;
            search = open + 1;
            let window = &bytes[open..bytes.len().min(open + self.max_special_len)];
            let Some(close) = window.iter().position(|&b| b == b'>') else {
                continue;
            };
            let Some(&id) = self.specials.get(&window[..=close]) else {
                continue;
            };
            self.encode_ordinary((&text[start..open], &mut *scratch, &mut *out));
            out.push(id);
            start = open + close + 1;
            search = start;
        }

        self.encode_ordinary((&text[start..], scratch, out));
    }

    /// Returns the bytes of a token, which may be a part of a UTF-8 sequence.
    #[must_use]
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        let bytes = self.vocab.token_bytes(id);
        (!bytes.is_empty()).then_some(bytes)
    }

    /// Returns the raw bytes of a token sequence.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::UnknownToken`] for an id outside the vocabulary.
    pub fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        let mut out = Vec::with_capacity(tokens.len() * 4);
        for &id in tokens {
            out.extend_from_slice(
                self.token_bytes(id)
                    .ok_or(TokenizerError::UnknownToken(id))?,
            );
        }

        Ok(out)
    }

    /// Decodes a token sequence. Special tokens decode to their text, and invalid UTF-8 to U+FFFD,
    /// as in `tiktoken` with `errors="replace"`.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::UnknownToken`] for an id outside the vocabulary.
    pub fn decode(&self, tokens: &[u32]) -> Result<String, TokenizerError> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(tokens)?).into_owned())
    }

    /// Returns the id of a special token from its text.
    #[must_use]
    pub fn special_id(&self, text: &str) -> Option<u32> {
        self.specials.get(text.as_bytes()).copied()
    }

    /// Tells whether an id is a special token.
    #[must_use]
    pub fn is_special(&self, id: u32) -> bool {
        (ids::BASE_TOKENS..ids::VOCAB_SIZE).contains(&id)
    }

    /// Returns the number of token ids.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.id_count()
    }
}

/// Incremental decoder that never emits a split UTF-8 sequence.
///
/// The concatenated output equals [`Tokenizer::decode`] of all the tokens.
#[derive(Default, Debug, Clone)]
pub struct StreamDecoder {
    /// Bytes of a sequence that is not complete yet; at most three between calls.
    pending: Vec<u8>,
    /// The text of the last call.
    output: String,
}

impl StreamDecoder {
    /// Creates an empty decoder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a token, and returns the text that became complete, which may be empty.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::UnknownToken`] for an id outside the vocabulary.
    pub fn push_token(
        &mut self,
        (tokenizer, id): (&Tokenizer, u32),
    ) -> Result<&str, TokenizerError> {
        let bytes = tokenizer
            .token_bytes(id)
            .ok_or(TokenizerError::UnknownToken(id))?;
        Ok(self.push_bytes(bytes))
    }

    /// Adds raw bytes, and returns the text that became complete, which may be empty.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> &str {
        self.output.clear();
        self.pending.extend_from_slice(bytes);
        let total = self.pending.len();
        let mut rest = self.pending.as_slice();
        loop {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    self.output.push_str(text);
                    rest = &[];
                    break;
                }
                Err(error) => {
                    let (valid, tail) = rest.split_at(error.valid_up_to());
                    self.output.push_str(&String::from_utf8_lossy(valid));
                    rest = tail;
                    let Some(invalid) = error.error_len() else {
                        break;
                    };
                    self.output.push(char::REPLACEMENT_CHARACTER);
                    rest = &rest[invalid..];
                }
            }
        }

        let consumed = total - rest.len();
        self.pending.drain(..consumed);
        &self.output
    }

    /// Ends the stream, and returns U+FFFD if a sequence was left unfinished.
    pub fn finish(&mut self) -> &str {
        self.output.clear();
        if !self.pending.is_empty() {
            self.output.push(char::REPLACEMENT_CHARACTER);
            self.pending.clear();
        }

        &self.output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod decode_base64 {
        use super::super::decode_base64;

        /// Decodes to a vector.
        fn run(input: &[u8]) -> Option<Vec<u8>> {
            let mut out = Vec::new();
            decode_base64(input, &mut out).map(|()| out)
        }

        #[test]
        fn decodes_all_paddings() {
            assert_eq!(run(b"IQ==").unwrap(), b"!");
            assert_eq!(run(b"IUE=").unwrap(), b"!A");
            assert_eq!(run(b"IUFC").unwrap(), b"!AB");
            assert_eq!(run(b"IUFCQw==").unwrap(), b"!ABC");
        }

        #[test]
        fn rejects_malformed_input() {
            for input in [&b""[..], b"I", b"IQ=", b"I===", b"I*==", b"I=Q="] {
                assert!(run(input).is_none(), "{input:?}");
            }
        }
    }

    mod push_bytes {
        use super::*;

        #[test]
        fn holds_back_split_sequences() {
            let mut decoder = StreamDecoder::new();
            assert_eq!(decoder.push_bytes(&[0xF0, 0x9F]), "");
            assert_eq!(decoder.push_bytes(&[0x98]), "");
            assert_eq!(decoder.push_bytes(&[0x80, b'a']), "😀a");
            assert_eq!(decoder.finish(), "");
        }

        #[test]
        fn replaces_invalid_bytes_like_a_whole_decode() {
            for input in [
                &[0xFF, b'a'][..],
                &[0xE4, 0xB8, b'a'],
                &[0xC0, 0x80],
                &[0xED, 0xA0, 0x80],
                &[0xF0, 0x9F, 0xE4, 0xB8, 0xAD],
            ] {
                let mut decoder = StreamDecoder::new();
                let mut text = String::new();
                for byte in input {
                    text.push_str(decoder.push_bytes(&[*byte]));
                }

                text.push_str(decoder.finish());
                assert_eq!(text, String::from_utf8_lossy(input), "{input:?}");
            }
        }
    }

    mod finish {
        use super::*;

        #[test]
        fn an_unfinished_sequence_becomes_one_replacement() {
            let mut decoder = StreamDecoder::new();
            assert_eq!(decoder.push_bytes(&[0xF0, 0x9F, 0x98]), "");
            assert_eq!(decoder.finish(), "\u{fffd}");
            assert_eq!(decoder.finish(), "");
        }
    }
}
