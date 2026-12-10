//! The parameter structs of hyper-connections.

use super::{FieldLayout, StructLayout};

param_structs! {
    /// Reading the streams into a block input, after applying the previous block's residual if any.
    struct HyperReadParams {
        /// BF16 streams, `[tokens, 4, 2048]`, updated in place if a residual is pending.
        streams: u64 => "unsigned short *",
        /// BF16 output of the previous block, `[tokens, 2048]`, or 0 if no residual is pending.
        block_output: u64 => "const unsigned short *",
        /// BF16 injection weights of the previous block, `[tokens, 4]`.
        block_injection: u64 => "const unsigned short *",
        /// BF16 norm weights, `[8192]`.
        norm: u64 => "const unsigned short *",
        /// Tile-major `down`, with `inject` stacked below it: `[256 or 260, 8192]`.
        down: u64 => "const unsigned char *",
        /// Row scales of `down` in int8, or 0.
        down_scales: u64 => "const float *",
        /// Tile-major `up`, `[8192, 256]`.
        up: u64 => "const unsigned char *",
        /// Row scales of `up` in int8, or 0.
        up_scales: u64 => "const float *",
        /// BF16 scratch: the normalized streams, `[tokens, 8192]`.
        normed: u64 => "unsigned short *",
        /// BF16 scratch: the activations of `up`, `[tokens, 256]`.
        low: u64 => "unsigned short *",
        /// BF16 block input, `[tokens, 2048]`.
        mixed: u64 => "unsigned short *",
        /// BF16 injection weights, `[tokens, 4]`, unused if `down` has 256 rows.
        injection: u64 => "unsigned short *",
        /// Rows of `down`.
        down_rows: u32 => "unsigned",
        /// Tokens in the batch.
        tokens: u32 => "unsigned",
    }

    /// A residual on its own.
    struct HyperInjectParams {
        /// BF16 streams, `[tokens, 4, 2048]`, updated in place.
        streams: u64 => "unsigned short *",
        /// BF16 block output, `[tokens, 2048]`.
        block_output: u64 => "const unsigned short *",
        /// BF16 injection weights, `[tokens, 4]`.
        block_injection: u64 => "const unsigned short *",
        /// Tokens in the batch.
        tokens: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }
}
