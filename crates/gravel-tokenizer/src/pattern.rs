//! Hand-written equivalent of the official pre-tokenization pattern.
//!
//! The pattern, tried at each position in this order with Perl semantics, is:
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d)
//! |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//! |\p{N}
//! | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//! |\s*[\r\n]+
//! |\s+(?!\S)
//! |\s+
//! ```
//!
//! Each alternative needs at most one scan here, so splitting is linear in the input.
//!
//! The pattern is from `tokenization_qwen4.py` of `RadixArk/Qwen4-35B-A3B-NVFP4`, Apache-2.0; see
//! `notices/gravel-tokenizer.md`.

use crate::unicode::{CharClass, CharClasses};

/// Splits UTF-8 text into the pieces the official pattern finds.
pub(crate) struct Pieces<'a> {
    /// The character classes.
    classes: &'a CharClasses,
    /// The text, which is valid UTF-8.
    text: &'a [u8],
    /// Where the next piece starts.
    pos: usize,
}

impl<'a> Pieces<'a> {
    /// Starts splitting `text`. Its end acts as the end of input for the `(?!\S)` lookahead.
    pub(crate) fn new(classes: &'a CharClasses, text: &'a str) -> Self {
        Self {
            classes,
            text: text.as_bytes(),
            pos: 0,
        }
    }

    /// Returns the class and the encoded length of the character at `pos`, which is in bounds.
    #[inline]
    fn char_at(&self, pos: usize) -> (CharClass, usize) {
        let first = self.text[pos];
        if first < 0x80 {
            return (self.classes.classify(u32::from(first)), 1);
        }

        let tail = |at: usize| u32::from(self.text[pos + at] & 0x3F);
        let (cp, len) = match first {
            0xC0..=0xDF => ((u32::from(first & 0x1F) << 6) | tail(1), 2),
            0xE0..=0xEF => (
                (u32::from(first & 0x0F) << 12) | (tail(1) << 6) | tail(2),
                3,
            ),
            _ => {
                let high = u32::from(first & 0x07) << 18;
                (high | (tail(1) << 12) | (tail(2) << 6) | tail(3), 4)
            }
        };
        (self.classes.classify(cp), len)
    }

    /// Returns the class of the character at `pos`, or `None` at the end of the text.
    #[inline]
    fn class_at(&self, pos: usize) -> Option<CharClass> {
        (pos < self.text.len()).then(|| self.char_at(pos).0)
    }

    /// Returns the end of the contraction at `start`, where the text has an apostrophe.
    fn contraction_end(&self, start: usize) -> Option<usize> {
        let rest = &self.text[start + 1..];
        let lower = |at: usize| rest.get(at).map(u8::to_ascii_lowercase);
        match (lower(0)?, lower(1)) {
            (b's' | b't' | b'm' | b'd', _) => Some(start + 2),
            (b'r' | b'v', Some(b'e')) | (b'l', Some(b'l')) => Some(start + 3),
            // U+017F folds to `s`, and the official pattern is case-insensitive here.
            (0xC5, _) if rest.get(1) == Some(&0xBF) => Some(start + 3),
            _ => None,
        }
    }

    /// Returns the end of the run of letters and marks that starts at `pos`.
    #[inline]
    fn letter_run_end(&self, mut pos: usize) -> usize {
        while pos < self.text.len() {
            let (class, len) = self.char_at(pos);
            if !matches!(class, CharClass::Letter | CharClass::Mark) {
                break;
            }

            pos += len;
        }

        pos
    }

    /// Finishes `[^\s\p{L}\p{M}\p{N}]+[\r\n]*` from `pos`, inside the run.
    fn punctuation_end(&self, mut pos: usize) -> usize {
        while pos < self.text.len() {
            let (class, len) = self.char_at(pos);
            if class != CharClass::Other {
                break;
            }

            pos += len;
        }

        while matches!(self.text.get(pos), Some(b'\r' | b'\n')) {
            pos += 1;
        }

        pos
    }

    /// Resolves `\s*[\r\n]+|\s+(?!\S)|\s+` from `start`, on whitespace.
    fn whitespace_end(&self, start: usize) -> usize {
        let mut pos = start;
        let mut last_start = start;
        let mut newline_end = None;
        while pos < self.text.len() {
            let (class, len) = self.char_at(pos);
            if class != CharClass::Space {
                break;
            }

            if matches!(self.text[pos], b'\r' | b'\n') {
                newline_end = Some(pos + 1);
            }

            last_start = pos;
            pos += len;
        }

        if let Some(end) = newline_end {
            return end;
        }

        // At the end of the text the lookahead holds for the whole run. Otherwise it backs off one
        // character, which needs at least two; a single character falls through to `\s+`.
        if pos == self.text.len() || last_start == start {
            return pos;
        }

        last_start
    }

    /// Returns the end of the piece at `start`, which is in bounds.
    #[inline]
    fn piece_end(&self, start: usize) -> usize {
        let first = self.text[start];
        if first == b'\''
            && let Some(end) = self.contraction_end(start)
        {
            return end;
        }

        let (class, len) = self.char_at(start);
        let next = start + len;
        let next_is_letter = || {
            matches!(
                self.class_at(next),
                Some(CharClass::Letter | CharClass::Mark)
            )
        };
        match class {
            CharClass::Letter | CharClass::Mark => self.letter_run_end(next),
            CharClass::Number => next,
            CharClass::Other if next_is_letter() => self.letter_run_end(next),
            CharClass::Other => self.punctuation_end(next),
            CharClass::Space if !matches!(first, b'\r' | b'\n') && next_is_letter() => {
                self.letter_run_end(next)
            }
            CharClass::Space if first == b' ' && self.class_at(next) == Some(CharClass::Other) => {
                self.punctuation_end(next)
            }
            CharClass::Space => self.whitespace_end(start),
        }
    }
}

impl<'a> Iterator for Pieces<'a> {
    type Item = &'a [u8];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.text.len() {
            return None;
        }

        let end = self.piece_end(self.pos);
        let piece = &self.text[self.pos..end];
        self.pos = end;
        Some(piece)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Splits `text` into strings.
    fn split(text: &str) -> Vec<String> {
        let classes = CharClasses::new();
        Pieces::new(&classes, text)
            .map(|p| String::from_utf8(p.to_vec()).unwrap())
            .collect()
    }

    mod next {
        use super::*;

        #[test]
        fn splits_words_with_their_leading_space() {
            assert_eq!(split("Hello big world"), ["Hello", " big", " world"]);
        }

        #[test]
        fn contractions_win_over_words() {
            assert_eq!(
                split("it's 'some 'RE 'ſ 'x"),
                ["it", "'s", " '", "some", " '", "RE", " '", "ſ", " '", "x"]
            );
        }

        #[test]
        fn digits_are_single() {
            assert_eq!(split("a12"), ["a", "1", "2"]);
        }

        #[test]
        fn punctuation_takes_following_newlines() {
            assert_eq!(split(" !!\n\nx"), [" !!\n\n", "x"]);
        }

        #[test]
        fn one_punctuation_char_joins_a_word_but_two_do_not() {
            assert_eq!(split(".word ..word"), [".word", " ..", "word"]);
        }

        #[test]
        fn whitespace_before_a_word_keeps_one_space_for_it() {
            assert_eq!(split("a   b"), ["a", "  ", " b"]);
        }

        #[test]
        fn trailing_whitespace_stays_whole() {
            assert_eq!(split("a   "), ["a", "   "]);
        }

        #[test]
        fn whitespace_ends_after_the_last_newline() {
            assert_eq!(split(" \n \n  x"), [" \n \n", " ", " x"]);
        }

        #[test]
        fn newline_never_joins_a_word() {
            assert_eq!(split("\nword"), ["\n", "word"]);
        }

        #[test]
        fn mark_can_lead_a_word() {
            assert_eq!(split("\u{301}a"), ["\u{301}a"]);
        }

        #[test]
        fn empty_text_has_no_pieces() {
            assert_eq!(split(""), Vec::<String>::new());
        }
    }
}
