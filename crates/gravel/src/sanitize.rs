//! Removes control and escape sequences from text that is not trusted, such as the model's output,
//! before it reaches a terminal.

/// Where the filter is in an escape sequence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum State {
    /// In plain text.
    #[default]
    Text,
    /// After an ESC.
    Escape,
    /// After an ESC and an intermediate byte.
    EscapeIntermediate,
    /// In a control sequence (CSI), such as a colour or a cursor movement.
    Control,
    /// In a string sequence, such as a title or clipboard write (OSC) or a device string (DCS).
    /// A line end also ends it, so that a stray introducer cannot hide the rest of a text.
    Payload,
    /// After an ESC in a string sequence, which may start its terminator.
    PayloadEscape,
}

/// A filter for text that arrives in pieces: a sequence split between pieces is still removed.
#[derive(Clone, Debug, Default)]
pub struct Sanitizer(State);

impl Sanitizer {
    /// Creates a filter.
    pub fn new() -> Self {
        Self::default()
    }

    /// Filters the next piece.
    pub fn push(&mut self, text: &str) -> String {
        text.chars().filter(|c| self.keeps(*c)).collect()
    }

    /// Advances over a character and tells whether to keep it.
    fn keeps(&mut self, c: char) -> bool {
        let (next, keep) = match self.0 {
            State::Text => Self::plain(c),
            State::Escape => match c {
                '[' => (State::Control, false),
                ']' | 'P' | 'X' | '^' | '_' => (State::Payload, false),
                ' '..='/' => (State::EscapeIntermediate, false),
                '0'..='~' => (State::Text, false),
                _ => Self::plain(c),
            },
            State::EscapeIntermediate => match c {
                ' '..='/' => (State::EscapeIntermediate, false),
                '0'..='~' => (State::Text, false),
                _ => Self::plain(c),
            },
            State::Control => match c {
                ' '..='?' => (State::Control, false),
                '@'..='~' => (State::Text, false),
                _ => Self::plain(c),
            },
            State::Payload => match c {
                '\u{7}' | '\u{9c}' => (State::Text, false),
                '\n' => (State::Text, true),
                '\u{1b}' => (State::PayloadEscape, false),
                _ => (State::Payload, false),
            },
            State::PayloadEscape => match c {
                '\\' => (State::Text, false),
                '\n' => (State::Text, true),
                '\u{1b}' => (State::PayloadEscape, false),
                _ => (State::Payload, false),
            },
        };
        self.0 = next;
        keep
    }

    /// The state after a character in plain text, and whether to keep it.
    fn plain(c: char) -> (State, bool) {
        match c {
            '\n' | '\t' => (State::Text, true),
            '\u{1b}' => (State::Escape, false),
            '\u{9b}' => (State::Control, false),
            '\u{90}' | '\u{98}' | '\u{9d}' | '\u{9e}' | '\u{9f}' => (State::Payload, false),
            c => (State::Text, !c.is_control() && !is_direction_control(c)),
        }
    }
}

/// Whether a character changes the direction of the text after it, which can disguise what a
/// terminal shows.
fn is_direction_control(c: char) -> bool {
    matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
}

/// Filters a whole text.
pub fn sanitize(text: &str) -> String {
    Sanitizer::new().push(text)
}

/// Filters a whole text and puts it on one line, for messages.
pub fn sanitize_line(text: &str) -> String {
    let clean = sanitize(text);
    clean.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    mod push {
        use super::*;

        /// Texts and what must remain of them.
        const CASES: [(&str, &str); 17] = [
            ("plain\ttext\nend", "plain\ttext\nend"),
            ("日本語 👩‍👩‍👧 é e\u{301}", "日本語 👩‍👩‍👧 é e\u{301}"),
            ("\u{1b}[31mred\u{1b}[0m", "red"),
            ("a\u{1b}[2J\u{1b}[1;1Hb", "ab"),
            ("\u{1b}]0;title\u{7}x", "x"),
            ("\u{1b}]52;c;ZXZpbA==\u{1b}\\x", "x"),
            (
                "\u{1b}]8;;http://evil\u{1b}\\link\u{1b}]8;;\u{1b}\\",
                "link",
            ),
            ("\u{1b}Pq#0\u{1b}\\x", "x"),
            ("\u{1b}(Bx\u{1b}cy", "xy"),
            ("\u{9b}31mred\u{9d}0;t\u{9c}x", "redx"),
            ("\u{1b}]unterminated\nnext line", "\nnext line"),
            ("\u{1b}[31\nnot hidden", "\nnot hidden"),
            ("\u{1b}日", "日"),
            ("\u{1b}\u{1b}[31mx", "x"),
            ("a\rb\u{8}c\u{7}d\u{7f}e\u{0}", "abcde"),
            ("a\u{202e}b\u{2066}c", "abc"),
            ("\u{1b}", ""),
        ];

        #[test]
        fn removes_sequences_and_keeps_text() {
            for (input, want) in CASES {
                assert_eq!(sanitize(input), want, "{input:?}");
            }
        }

        #[test]
        fn gives_the_same_result_split_anywhere() {
            for (input, want) in CASES {
                for (at, _) in input.char_indices() {
                    let mut filter = Sanitizer::new();
                    let got = filter.push(&input[..at]) + &filter.push(&input[at..]);
                    assert_eq!(got, want, "{input:?} split at {at}");
                }
            }
        }
    }

    mod sanitize_line {
        use super::*;

        #[test]
        fn joins_lines() {
            assert_eq!(sanitize_line("a\n\u{1b}[1mb\r\n  c\n"), "a b c");
        }
    }
}
