//! Character classes of the official split pattern, in a two-stage lookup table.

use std::collections::HashMap;

use crate::unicode_data::CLASS_RANGES;

/// Number of code points per table page.
const PAGE_SIZE: usize = 256;

/// Number of pages that cover all of Unicode.
const PAGE_COUNT: usize = 0x11_0000 / PAGE_SIZE;

/// The class of a character as the official pattern sees it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum CharClass {
    /// None of the other classes: `[^\s\p{L}\p{M}\p{N}]`.
    Other,
    /// `\p{L}`.
    Letter,
    /// `\p{M}`.
    Mark,
    /// `\p{N}`.
    Number,
    /// `\s`.
    Space,
}

/// Maps a table value of the generated data to its class.
fn class_from_code(code: u8) -> CharClass {
    match code {
        1 => CharClass::Letter,
        2 => CharClass::Mark,
        3 => CharClass::Number,
        4 => CharClass::Space,
        _ => CharClass::Other,
    }
}

/// Two-stage table from code point to [`CharClass`], with identical pages shared.
pub(crate) struct CharClasses {
    /// Page number for each high part of a code point.
    index: Vec<u16>,
    /// The distinct pages.
    pages: Vec<[CharClass; PAGE_SIZE]>,
}

impl CharClasses {
    /// Builds the table from the generated ranges.
    pub(crate) fn new() -> Self {
        let mut flat = vec![[CharClass::Other; PAGE_SIZE]; PAGE_COUNT];
        for &(first, last, code) in CLASS_RANGES {
            for cp in first as usize..=last as usize {
                flat[cp / PAGE_SIZE][cp % PAGE_SIZE] = class_from_code(code);
            }
        }

        let mut seen: HashMap<[CharClass; PAGE_SIZE], u16> = HashMap::new();
        let mut pages = Vec::new();
        let index = flat
            .into_iter()
            .map(|page| {
                *seen.entry(page).or_insert_with(|| {
                    pages.push(page);
                    u16::try_from(pages.len() - 1).unwrap_or(u16::MAX)
                })
            })
            .collect();
        Self { index, pages }
    }

    /// Returns the class of a code point, which must be at most `U+10FFFF`.
    #[inline]
    pub(crate) fn classify(&self, cp: u32) -> CharClass {
        let cp = cp as usize;
        self.pages[usize::from(self.index[cp / PAGE_SIZE])][cp % PAGE_SIZE]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod classify {
        use super::*;

        #[test]
        fn knows_each_class() {
            let classes = CharClasses::new();
            assert_eq!(classes.classify('a' as u32), CharClass::Letter);
            assert_eq!(classes.classify('中' as u32), CharClass::Letter);
            assert_eq!(classes.classify(0x301), CharClass::Mark);
            assert_eq!(classes.classify('7' as u32), CharClass::Number);
            assert_eq!(classes.classify('½' as u32), CharClass::Number);
            assert_eq!(classes.classify(0x3000), CharClass::Space);
            assert_eq!(classes.classify('\n' as u32), CharClass::Space);
            assert_eq!(classes.classify('!' as u32), CharClass::Other);
            assert_eq!(classes.classify(0x1F600), CharClass::Other);
            assert_eq!(classes.classify(0x10_FFFF), CharClass::Other);
        }

        #[test]
        fn pages_are_shared() {
            assert!(CharClasses::new().pages.len() < PAGE_COUNT / 4);
        }
    }
}
