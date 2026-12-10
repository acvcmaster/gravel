//! The message editor: text, cursor and their layout. It knows nothing of the terminal.

use std::ops::Range;

use unicode_segmentation::UnicodeSegmentation as _;

use super::wrap::cells;
use crate::sanitize::sanitize;

/// A movement of the cursor, or the extent of a deletion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motion {
    /// One character back.
    Left,
    /// One character on.
    Right,
    /// To the start of the word.
    WordLeft,
    /// To the end of the word.
    WordRight,
    /// To the start of the line.
    LineStart,
    /// To the end of the line.
    LineEnd,
}

/// A multi-line text with a cursor.
#[derive(Debug, Default)]
pub struct Editor {
    /// The text.
    text: String,
    /// The cursor, as a byte offset between grapheme clusters.
    cursor: usize,
    /// The width of the rows in cells.
    width: usize,
}

/// The editor's text in rows.
#[derive(Debug, PartialEq, Eq)]
pub struct EditorRows {
    /// The bytes of each row, without its line end.
    pub rows: Vec<Range<usize>>,
    /// The row of the cursor.
    pub cursor_row: usize,
    /// The cells before the cursor in its row.
    pub cursor_column: usize,
}

impl Editor {
    /// The text.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Empties the editor and returns its text.
    pub fn take(&mut self) -> String {
        self.cursor = 0;
        std::mem::take(&mut self.text)
    }

    /// Sets the width of the rows.
    pub fn set_width(&mut self, width: usize) {
        self.width = width;
    }

    /// Inserts text at the cursor. Line ends become line feeds, as terminals paste carriage returns,
    /// and control sequences are removed.
    pub fn insert(&mut self, text: &str) {
        let clean = sanitize(&text.replace("\r\n", "\n").replace('\r', "\n"));
        self.text.insert_str(self.cursor, &clean);
        self.cursor += clean.len();
        // The new text can join a cluster with what follows it.
        while !self.is_boundary(self.cursor) {
            self.cursor += 1;
        }
    }

    /// Whether an offset is between grapheme clusters.
    fn is_boundary(&self, offset: usize) -> bool {
        offset == self.text.len()
            || self
                .text
                .grapheme_indices(true)
                .take_while(|(start, _)| *start <= offset)
                .last()
                .is_none_or(|(start, _)| start == offset)
    }

    /// Where a motion leads.
    fn target(&self, motion: Motion) -> usize {
        let (before, after) = self.text.split_at(self.cursor);
        let is_space = |c: char| c.is_whitespace();
        match motion {
            Motion::Left => before
                .grapheme_indices(true)
                .next_back()
                .map_or(0, |(start, _)| start),
            Motion::Right => self.cursor + after.graphemes(true).next().map_or(0, str::len),
            Motion::WordLeft => before.trim_end().rfind(is_space).map_or(0, |at| {
                at + before[at..].chars().next().map_or(0, char::len_utf8)
            }),
            Motion::WordRight => {
                let spaces = after.len() - after.trim_start().len();
                let word = after[spaces..].find(is_space);
                self.cursor + word.map_or(after.len(), |word| spaces + word)
            }
            Motion::LineStart => before.rfind('\n').map_or(0, |at| at + 1),
            Motion::LineEnd => self.cursor + after.find('\n').unwrap_or(after.len()),
        }
    }

    /// Moves the cursor.
    pub fn go(&mut self, motion: Motion) {
        self.cursor = self.target(motion);
    }

    /// Deletes from the cursor to where a motion leads.
    pub fn delete(&mut self, motion: Motion) {
        let target = self.target(motion);
        let range = target.min(self.cursor)..target.max(self.cursor);
        self.cursor = range.start;
        self.text.replace_range(range, "");
    }

    /// Moves the cursor by a row, down or up. Returns false if there is no such row.
    pub fn go_row(&mut self, down: bool) -> bool {
        let layout = self.layout();
        let row = if down {
            layout.cursor_row.checked_add(1)
        } else {
            layout.cursor_row.checked_sub(1)
        };
        let Some(range) = row.and_then(|row| layout.rows.get(row)) else {
            return false;
        };
        let mut column = 0;
        let mut offset = range.start;
        for grapheme in self.text[range.clone()].graphemes(true) {
            column += cells(grapheme, column).1;
            let at_end = offset + grapheme.len() == range.end;
            let wraps = at_end && self.text.as_bytes().get(range.end) != Some(&b'\n');
            let is_last = wraps && range.end != self.text.len();
            if column > layout.cursor_column || is_last {
                break;
            }

            offset += grapheme.len();
        }

        self.cursor = offset;
        true
    }

    /// Lays the text out, breaking rows at any character. The last cell of each row stays free, so
    /// that the cursor always has a place.
    pub fn layout(&self) -> EditorRows {
        let width = self.width.saturating_sub(1).max(1);
        let mut rows = Vec::new();
        let (mut start, mut column) = (0, 0);
        let mut cursor = (0, 0);
        for (offset, grapheme) in self.text.grapheme_indices(true) {
            let is_line_end = grapheme == "\n";
            let needed = cells(grapheme, column).1;
            if !is_line_end && column + needed > width && offset > start {
                rows.push(start..offset);
                (start, column) = (offset, 0);
            }

            if offset == self.cursor {
                cursor = (rows.len(), column);
            }

            if is_line_end {
                rows.push(start..offset);
                (start, column) = (offset + 1, 0);
            } else {
                column += cells(grapheme, column).1;
            }
        }

        if self.cursor == self.text.len() {
            cursor = (rows.len(), column);
        }

        rows.push(start..self.text.len());
        EditorRows {
            rows,
            cursor_row: cursor.0,
            cursor_column: cursor.1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An editor of a width with text, the cursor at its end.
    fn editor((text, width): (&str, usize)) -> Editor {
        let mut editor = Editor::default();
        editor.set_width(width);
        editor.insert(text);
        editor
    }

    /// The text with a bar at the cursor.
    fn marked(editor: &Editor) -> String {
        let (before, after) = editor.text.split_at(editor.cursor);
        format!("{before}|{after}")
    }

    mod insert {
        use super::*;

        #[test]
        fn normalizes_a_paste() {
            let editor = editor(("a\rb\r\nc\n\td\u{1b}[31m\u{1b}[201~e\u{7}", 20));
            assert_eq!(editor.text(), "a\nb\nc\n\tde");
        }

        #[test]
        fn keeps_the_cursor_between_clusters() {
            let mut editor = editor(("👩👧", 20));
            editor.go(Motion::Left);
            editor.insert("\u{200d}");
            assert!(editor.is_boundary(editor.cursor));
            editor.insert("x");
            assert_eq!(editor.text(), "👩\u{200d}👧x");
        }
    }

    mod go {
        use super::*;

        #[test]
        fn moves_by_clusters_words_and_lines() {
            let mut editor = editor(("one e\u{301}\ntwo 👩‍👩‍👧", 20));
            for (motion, want) in [
                (Motion::Left, "one e\u{301}\ntwo |👩‍👩‍👧"),
                (Motion::WordLeft, "one e\u{301}\n|two 👩‍👩‍👧"),
                (Motion::Left, "one e\u{301}|\ntwo 👩‍👩‍👧"),
                (Motion::Left, "one |e\u{301}\ntwo 👩‍👩‍👧"),
                (Motion::LineStart, "|one e\u{301}\ntwo 👩‍👩‍👧"),
                (Motion::Left, "|one e\u{301}\ntwo 👩‍👩‍👧"),
                (Motion::WordRight, "one| e\u{301}\ntwo 👩‍👩‍👧"),
                (Motion::LineEnd, "one e\u{301}|\ntwo 👩‍👩‍👧"),
                (Motion::Right, "one e\u{301}\n|two 👩‍👩‍👧"),
            ] {
                editor.go(motion);
                assert_eq!(marked(&editor), want, "{motion:?}");
            }
        }
    }

    mod delete {
        use super::*;

        #[test]
        fn removes_whole_clusters_and_words() {
            let mut editor = editor(("one two 👩‍👩‍👧", 20));
            editor.delete(Motion::Left);
            assert_eq!(marked(&editor), "one two |");
            editor.delete(Motion::WordLeft);
            assert_eq!(marked(&editor), "one |");
            editor.delete(Motion::LineStart);
            editor.delete(Motion::Left);
            editor.delete(Motion::Right);
            assert_eq!(marked(&editor), "|");
        }
    }

    mod layout {
        use super::*;

        #[test]
        fn wraps_by_cells_and_places_the_cursor() {
            let editor = editor(("ab日本c\nd", 5));
            let layout = editor.layout();
            let rows: Vec<_> = layout
                .rows
                .iter()
                .map(|row| &editor.text[row.clone()])
                .collect();
            assert_eq!(rows, ["ab日", "本c", "d"]);
            assert_eq!((layout.cursor_row, layout.cursor_column), (2, 1));
        }

        #[test]
        fn has_a_row_after_a_final_line_end() {
            let layout = editor(("a\n", 10)).layout();
            assert_eq!(layout.rows.len(), 2);
            assert_eq!((layout.cursor_row, layout.cursor_column), (1, 0));
        }

        #[test]
        fn never_puts_the_cursor_outside() {
            for width in 0..12 {
                let mut editor = editor(("one 日本語\n\t👩‍👩‍👧 four five", width));
                editor.go(Motion::LineStart);
                for _ in 0..40 {
                    let layout = editor.layout();
                    assert!(layout.cursor_row < layout.rows.len());
                    assert!(width < 6 || layout.cursor_column < width, "width {width}");
                    editor.go(Motion::Right);
                }
            }
        }
    }

    mod go_row {
        use super::*;

        #[test]
        fn keeps_the_column_and_stops_at_the_ends() {
            let mut editor = editor(("abcd\nx\nefgh", 20));
            editor.go(Motion::Left);
            assert!(editor.go_row(false));
            assert_eq!(marked(&editor), "abcd\nx|\nefgh");
            assert!(editor.go_row(false));
            assert_eq!(marked(&editor), "a|bcd\nx\nefgh");
            assert!(!editor.go_row(false));
            assert!(editor.go_row(true) && editor.go_row(true));
            assert!(!editor.go_row(true));
            assert_eq!(marked(&editor), "abcd\nx\ne|fgh");
        }

        #[test]
        fn always_reaches_the_other_end_of_wrapped_text() {
            let text = "a".repeat(50);
            let mut editor = editor((&text, 8));
            let rows = editor.layout().rows.len();
            for _ in 1..rows {
                assert!(editor.go_row(false));
            }
            assert_eq!(editor.layout().cursor_row, 0);
            for row in 1..rows {
                assert!(editor.go_row(true));
                assert_eq!(editor.layout().cursor_row, row);
            }
        }
    }
}
