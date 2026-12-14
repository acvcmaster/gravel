//! A small table under a one-line heading, for the statistics logged at start.
//!
//! Each line is logged as a record of its own, so that every row has the log's prefix and lines up with the heading
//! whatever that prefix is, and a row still reads on its own when lines are filtered.

use std::fmt;

/// How the cells of a column line up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    /// On the left, for names and notes.
    Left,
    /// On the right, for numbers.
    Right,
}

/// What the rows are indented by, under the heading.
const INDENT: &str = "  ";

/// What lies between two columns.
const GAP: &str = "  ";

/// A heading and rows of cells, in columns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    /// The line above the rows.
    heading: String,
    /// How each column lines up.
    columns: Vec<Align>,
    /// The cells of each row. A row may leave its last columns out.
    rows: Vec<Vec<String>>,
}

impl Table {
    /// A table without rows yet.
    #[must_use]
    pub fn new((heading, columns): (String, &[Align])) -> Self {
        Self {
            heading,
            columns: columns.to_vec(),
            rows: Vec::new(),
        }
    }

    /// Adds a row. Cells beyond the columns are dropped.
    pub fn row<S: Into<String>>(&mut self, cells: impl IntoIterator<Item = S>) {
        let row = cells
            .into_iter()
            .take(self.columns.len())
            .map(Into::into)
            .collect();
        self.rows.push(row);
    }

    /// The heading, then each row indented, its columns lined up and without trailing spaces.
    #[must_use]
    pub fn lines(&self) -> Vec<String> {
        let widths: Vec<usize> = (0..self.columns.len())
            .map(|column| {
                self.rows
                    .iter()
                    .filter_map(|row| row.get(column))
                    .map(|cell| cell.chars().count())
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        let row = |cells: &Vec<String>| {
            let padded: Vec<String> = cells
                .iter()
                .zip(self.columns.iter().zip(&widths))
                .map(|(cell, (align, width))| match align {
                    Align::Left => format!("{cell:<width$}"),
                    Align::Right => format!("{cell:>width$}"),
                })
                .collect();
            format!("{INDENT}{}", padded.join(GAP))
                .trim_end()
                .to_owned()
        };
        std::iter::once(self.heading.clone())
            .chain(self.rows.iter().map(row))
            .collect()
    }
}

impl fmt::Display for Table {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.lines().join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::{Align, Table};

    mod lines {
        use super::{Align, Table};

        #[test]
        fn lines_up_columns_under_the_heading() {
            let mut table = Table::new((
                "Heading".to_owned(),
                &[Align::Left, Align::Right, Align::Left],
            ));
            table.row(["a", "1.0 MiB", "note"]);
            table.row(["longer name", "1,234.5 MiB"]);
            table.row(["b", "0 B", "", "dropped"]);
            assert_eq!(
                table.lines(),
                [
                    "Heading",
                    "  a                1.0 MiB  note",
                    "  longer name  1,234.5 MiB",
                    "  b                    0 B",
                ]
            );
        }

        #[test]
        fn a_table_without_rows_is_its_heading() {
            let table = Table::new(("Alone".to_owned(), &[Align::Left]));
            assert_eq!(table.lines(), ["Alone"]);
            assert_eq!(table.to_string(), "Alone");
        }
    }
}
