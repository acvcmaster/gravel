//! The parameter structs of the MTP drafter's input.

use super::{FieldLayout, StructLayout};

param_structs! {
    /// Normalizing embeddings or streams.
    struct MtpNormParams {
        /// BF16 rows of 2048: the streams, or the embedding table, in device or mapped host memory.
        input: u64 => "const unsigned short *",
        /// The table row of each block, or 0 to take the rows in order.
        ids: u64 => "const unsigned *",
        /// BF16 norm weights, `[groups, 2048]`. Row `r` has those of group `r % groups`.
        weight: u64 => "const unsigned short *",
        /// Receives BF16 rows.
        output: u64 => "unsigned short *",
        /// Groups of weights, 1 or 4.
        groups: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// Adding the projected tokens to the projected streams.
    struct MtpFuseParams {
        /// BF16 projected tokens, `[rows, 2048]`.
        tokens: u64 => "const unsigned short *",
        /// BF16 projected streams, `[rows, 4, 2048]`, which the sums replace.
        streams: u64 => "unsigned short *",
    }

    /// Copying one row's streams.
    struct MtpKeepParams {
        /// BF16 `[4, 2048]`.
        from: u64 => "const unsigned short *",
        /// Receives them.
        to: u64 => "unsigned short *",
    }
}
