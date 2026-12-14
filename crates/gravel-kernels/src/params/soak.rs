//! The parameter struct of the kernels that look for damaged memory.

use super::{FieldLayout, StructLayout};

param_structs! {
    /// A region of device memory that holds a pattern.
    struct SoakParams {
        /// The region.
        data: u64 => "unsigned *",
        /// Receives the number of words that differ, and from word 4 on the place, the value found and the one expected
        /// of the first 63. See `soak::Report`.
        report: u64 => "unsigned *",
        /// Words of the region.
        words: u64 => "unsigned long long",
        /// Changes the pattern.
        seed: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }
}
