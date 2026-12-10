//! Breaks text into terminal rows, by grapheme clusters and their width in cells.

use std::borrow::Cow;

use unicode_segmentation::UnicodeSegmentation as _;
use unicode_width::UnicodeWidthStr as _;

/// The distance between tab stops.
const TAB: usize = 4;

/// One row of text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WrappedRow {
    /// Where the row starts in the source, in bytes.
    pub start: usize,
    /// What to show, with tabs expanded.
    pub text: String,
}

/// How a grapheme cluster looks at a column: its text and its width in cells.
pub fn cells(grapheme: &str, column: usize) -> (Cow<'_, str>, usize) {
    if grapheme == "\t" {
        let width = TAB - column % TAB;
        return (Cow::Owned(" ".repeat(width)), width);
    }

    (Cow::Borrowed(grapheme), grapheme.width())
}

/// A row being filled.
#[derive(Default)]
struct Filler {
    /// The width of the rows in cells.
    width: usize,
    /// The finished rows.
    rows: Vec<WrappedRow>,
    /// The current row.
    row: WrappedRow,
    /// Its width in cells.
    column: usize,
    /// The last place where the row can break: the bytes of `row.text` before it, and the source
    /// offset of what follows.
    break_at: Option<(usize, usize)>,
}

impl Filler {
    /// Ends the current row and starts another at a source offset.
    fn end_row(&mut self, start: usize) {
        let next = WrappedRow {
            start,
            text: String::new(),
        };
        self.rows.push(std::mem::replace(&mut self.row, next));
        self.column = 0;
        self.break_at = None;
    }

    /// Breaks the current row: at its last opportunity if it has one, else right here.
    fn break_row(&mut self, offset: usize) {
        let Some((length, start)) = self.break_at else {
            return self.end_row(offset);
        };
        let tail = self.row.text.split_off(length);
        self.row.text.truncate(self.row.text.trim_end().len());
        self.end_row(start);
        self.column = tail.width();
        self.row.text = tail;
    }

    /// Adds a grapheme cluster found at a source offset.
    fn add(&mut self, (offset, grapheme): (usize, &str)) {
        let width = self.width;
        let is_space = grapheme == " " || grapheme == "\t";
        let (_, needed) = cells(grapheme, self.column);
        if self.column + needed > width && is_space && !self.row.text.is_empty() {
            // The space falls on the break, which stands for it.
            return self.end_row(offset + grapheme.len());
        }

        while self.column + cells(grapheme, self.column).1 > width && !self.row.text.is_empty() {
            self.break_row(offset);
        }

        let (text, cells) = cells(grapheme, self.column);
        // Scripts with wide characters have no spaces, and can break around any character.
        let is_wide = cells == 2 && !is_space;
        if is_wide && !self.row.text.is_empty() {
            self.break_at = Some((self.row.text.len(), offset));
        }

        self.row.text.push_str(&text);
        self.column += cells;
        let after_word = is_space && !self.row.text.trim_start().is_empty();
        if is_wide || after_word {
            self.break_at = Some((self.row.text.len(), offset + grapheme.len()));
        }
    }
}

/// Wraps text to a width in cells, at words where possible. There is at least one row. A character
/// wider than the whole width gets a row of its own.
pub fn wrap(text: &str, width: usize) -> Vec<WrappedRow> {
    let mut filler = Filler {
        width: width.max(1),
        ..Filler::default()
    };
    for (offset, grapheme) in text.grapheme_indices(true) {
        if grapheme == "\n" || grapheme == "\r\n" {
            filler.end_row(offset + grapheme.len());
        } else {
            filler.add((offset, grapheme));
        }
    }

    filler.rows.push(filler.row);
    filler.rows
}

/// Cuts text to a width in cells.
pub fn clip(text: &str, width: usize) -> String {
    let mut column = 0;
    text.graphemes(true)
        .take_while(|grapheme| {
            column += cells(grapheme, column).1;
            column <= width
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The texts of the rows.
    fn rows(text: &str, width: usize) -> Vec<String> {
        wrap(text, width).into_iter().map(|row| row.text).collect()
    }

    mod wrap {
        use super::*;

        #[test]
        fn breaks_at_words() {
            assert_eq!(rows("the quick brown fox", 10), ["the quick", "brown fox"]);
            assert_eq!(rows("the quick brown fox", 9), ["the quick", "brown fox"]);
            assert_eq!(rows("", 5), [""]);
            assert_eq!(rows("a\n\nb\n", 5), ["a", "", "b", ""]);
        }

        #[test]
        fn breaks_long_words_anywhere() {
            assert_eq!(rows("abcdefgh", 3), ["abc", "def", "gh"]);
            assert_eq!(rows("x abcdefgh", 4), ["x", "abcd", "efgh"]);
        }

        #[test]
        fn keeps_indentation() {
            assert_eq!(rows("    let x;", 20), ["    let x;"]);
            assert_eq!(rows("    abcdefgh", 8), ["    abcd", "efgh"]);
            assert_eq!(rows("\tx\ta", 20), ["    x   a"]);
        }

        #[test]
        fn counts_wide_characters_as_two_cells() {
            assert_eq!(rows("日本語です", 4), ["日本", "語で", "す"]);
            assert_eq!(rows("日本語です", 5), ["日本", "語で", "す"]);
            assert_eq!(rows("ab 日本語", 5), ["ab 日", "本語"]);
            assert_eq!(rows("日", 1), ["日"]);
        }

        #[test]
        fn never_splits_a_cluster() {
            let family = "👩‍👩‍👧";
            assert_eq!(
                rows(&family.repeat(3), 4),
                [family.repeat(2), family.into()]
            );
            let accented = "e\u{301}";
            assert_eq!(
                rows(&accented.repeat(3), 2),
                [accented.repeat(2), accented.into()]
            );
        }

        #[test]
        fn fits_every_width_and_loses_only_spaces() {
            let text = "One 日本語 twothree\tfour 👩‍👩‍👧👍🏽 e\u{301}nd\n  indented    gap\n\nlast";
            let solid = |text: &str| text.split_whitespace().collect::<String>();
            for width in 2..60 {
                let wrapped = wrap(text, width);
                assert!(
                    wrapped.iter().all(|row| row.text.width() <= width),
                    "{width}"
                );
                let joined: String = wrapped.iter().map(|row| row.text.as_str()).collect();
                assert_eq!(solid(&joined), solid(text), "{width}");
                assert!(wrapped.is_sorted_by_key(|row| row.start), "{width}");
                assert!(wrapped.iter().all(|row| text.is_char_boundary(row.start)));
            }
        }
    }

    mod clip {
        #[test]
        fn cuts_by_cells() {
            assert_eq!(super::super::clip("日本語", 5), "日本");
            assert_eq!(super::super::clip("abc", 5), "abc");
        }
    }
}
