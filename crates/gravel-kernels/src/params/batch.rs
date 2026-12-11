//! What the kernels of mixed windows share. See `docs/spec/batching.md`.

use super::{FieldLayout, StructLayout};

/// The most rows of a mixed window.
pub const BATCH_ROWS: usize = 16;
/// The most segments of one, and so the most slots.
pub const BATCH_SEGMENTS: usize = 8;

param_structs! {
    /// Consecutive rows of one sequence in a window.
    struct BatchSegment {
        /// The sequence's slot.
        slot: u32 => "unsigned",
        /// The first window row.
        first: u32 => "unsigned",
        /// Rows, 1 to 8. In the table of a commit, the rows to keep.
        rows: u32 => "unsigned",
        /// The sequence's committed tokens.
        position: u32 => "unsigned",
    }

    /// What the rows of a mixed window belong to, in device memory.
    struct BatchWindow {
        /// Segments.
        count: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
        /// The segment of each row.
        segment_of: [u32; BATCH_ROWS] => "unsigned[16]",
        /// The segments. Their rows follow each other without gaps.
        segments: [BatchSegment; BATCH_SEGMENTS] => "BatchSegment[8]",
    }
}
