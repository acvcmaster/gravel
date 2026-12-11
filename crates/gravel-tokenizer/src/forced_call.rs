//! The fixed parts of a tool call, for an engine that makes the model write one.
//!
//! The encoder renders a call as `<tool_call>` and a line break, then everything up to `</tool_call>` as one
//! piece of text, so `<function=bash>` is tokenized as a whole and not its name on its own. The text after the
//! line break that ends `<function=NAME>` always starts with `<`, which begins a new token, so the tokens up to
//! there are the same whatever the arguments are.

use crate::parser::{
    find_key_end, find_parameter_close, find_parameter_open, split_call, strip_leading_newline,
};
use crate::tokenizer::{Tokenizer, TokenizerError, ids};

/// What ends a call outside a parameter's value.
const END: &str = "\n</function>\n";
/// What ends a call inside a parameter's value.
const END_VALUE: &str = "\n</parameter>\n</function>\n";
/// What ends a call right after the `>` of a parameter's name. A line break alone would open the value.
const END_KEY: &str = "\n\n</parameter>\n</function>\n";

/// Finds the parameter that the text of an unfinished call stops in, if it does. Returns where its value starts and
/// what ends the call from there.
fn open_parameter(text: &str) -> Option<(usize, &'static str)> {
    let rest = strip_leading_newline(text)?.strip_prefix("<function=")?;
    let (_, start) = find_key_end(text, text.len() - rest.len())?;
    let body = &text[start..];
    let mut from = 0;
    loop {
        let key = find_parameter_open(body, from)?;
        let Some((_, value)) = find_key_end(body, key) else {
            return body.ends_with('>').then_some((text.len(), END_KEY));
        };
        let Some((_, end)) = find_parameter_close(body, value) else {
            return Some((start + value, END_VALUE));
        };
        from = end;
    }
}

/// What is missing at the end of a call to make it valid, with every parameter closed. A parser would accept a call
/// whose last value is open and drop that parameter, but a stream has already sent the value.
fn missing(text: &str) -> &'static str {
    let open = open_parameter(text);
    if open.is_none() && split_call(text).is_some() {
        return "";
    }

    let (start, end) = open.unwrap_or((0, END));
    let written = &text[start..];
    let overlap = (0..=end.len())
        .rev()
        .find(|length| written.ends_with(&end[..*length]))
        .unwrap_or(0);
    &end[overlap..]
}

impl Tokenizer {
    /// The tokens from `<tool_call>` to the line break after `<function=NAME>`, as the official encoder gives
    /// them. `None` if the model's format cannot carry the name, because a parser would read another one.
    #[must_use]
    pub fn call_opening(&self, name: &str) -> Option<Vec<u32>> {
        let header = format!("<function={name}>\n");
        let call = format!("\n{header}</function>\n");
        let (read, _) = split_call(&call)?;
        if read != name || name.is_empty() || name.trim() != name {
            return None;
        }

        let mut tokens = self.encode_control("<tool_call>\n");
        tokens.extend(self.encode_text(&header));
        Some(tokens)
    }

    /// The tokens that make a valid call of an unfinished one, up to and with `</tool_call>`. `body` is what
    /// was generated after `<tool_call>`.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::UnknownToken`] for an id outside the vocabulary.
    pub fn call_ending(&self, body: &[u32]) -> Result<Vec<u32>, TokenizerError> {
        // The marks are ASCII, so an incomplete character at the end changes nothing.
        let mut tokens = self.encode_text(missing(&self.decode(body)?));
        tokens.push(ids::TOOL_CALL_CLOSE);
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    mod missing {
        use super::super::{END_VALUE, missing, split_call};

        /// A whole call.
        const CALL: &str = "\n<function=f>\n<parameter=a>\nx\n</parameter>\n<parameter=b>\n\n\
                            </parameter>\n</function>\n";

        #[test]
        fn completes_a_call_cut_anywhere_after_its_name() {
            let header = "\n<function=f>\n".len();
            for cut in header..=CALL.len() {
                let whole = format!("{}{}", &CALL[..cut], missing(&CALL[..cut]));
                assert!(split_call(&whole).is_some(), "{cut}: {whole:?}");
            }

            assert_eq!(missing(CALL), "");
        }

        #[test]
        fn keeps_the_value_it_is_cut_in() {
            let value = "\n<function=f>\n<parameter=a>\n";
            for (text, kept) in [
                ("", ""),
                ("x", "x"),
                ("x\n", "x"),
                ("x\n</", "x"),
                ("x\n</parameter", "x"),
                ("x\n\n", "x\n"),
            ] {
                let cut = format!("{value}{text}");
                let whole = format!("{cut}{}", missing(&cut));
                assert_eq!(whole, format!("{value}{kept}{END_VALUE}"), "{text:?}");
            }
        }

        #[test]
        fn adds_the_line_break_that_a_close_needs() {
            assert_eq!(missing("\n<function=f>\n</function>"), "\n");
            assert_eq!(missing("\n<function=f>\n"), "</function>\n");
        }
    }
}
