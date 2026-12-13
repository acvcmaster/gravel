//! The parameter structs of the n-gram embedding.

use super::{FieldLayout, StructLayout};

param_structs! {
    /// Waits for a window's rows and decodes them.
    struct PleRowsParams {
        /// FP8 E4M3 rows in mapped host memory, `[tokens, 16, 128]`.
        rows: u64 => "const unsigned char *",
        /// The host's word: 0 while the rows are on their way, 1 when they are there, else failed.
        ready: u64 => "const volatile unsigned *",
        /// Set to 1 if the rows failed or did not come in time; never cleared by a kernel.
        fault: u64 => "unsigned *",
        /// BF16 output, `[tokens, 2048]`, without the table's scale. NaN after a fault.
        embedding: u64 => "unsigned short *",
        /// How long to wait, in nanoseconds.
        limit_ns: u64 => "unsigned long long",
        /// Tokens in the window.
        tokens: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// The norms of keys and queries, the gate, and the norm before the convolution.
    struct PleGateParams {
        /// BF16 streams, `[tokens, 4, 2048]`.
        streams: u64 => "const unsigned short *",
        /// FP32 projections without the table's scale, `[tokens, 10240]`: the keys, `[4, 2048]`, then the
        /// values, `[2048]`.
        projected: u64 => "const float *",
        /// BF16 weight of `norm_key`, `[4, 2048]`.
        norm_key: u64 => "const unsigned short *",
        /// BF16 weight of `norm_query`, `[4, 2048]`.
        norm_query: u64 => "const unsigned short *",
        /// BF16 weight of `norm_conv`, `[4, 2048]`.
        norm_conv: u64 => "const unsigned short *",
        /// BF16 gated values `G`, `[tokens, 4, 2048]`.
        gated: u64 => "unsigned short *",
        /// BF16 normalized `G`, `[tokens, 4, 2048]`.
        normed: u64 => "unsigned short *",
        /// The table's scale.
        scale: f32 => "float",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// The dilated causal convolution and the addition to the streams.
    struct PleConvParams {
        /// BF16 streams, `[tokens, 8192]`.
        streams: u64 => "const unsigned short *",
        /// BF16 output, `[tokens, 8192]`; may be `streams`.
        output: u64 => "unsigned short *",
        /// BF16 gated values `G`, `[tokens, 8192]`.
        gated: u64 => "const unsigned short *",
        /// BF16 normalized `G` of the window, `[tokens, 8192]`.
        normed: u64 => "const unsigned short *",
        /// BF16 normalized `G` of the 9 committed positions before the window, oldest first, `[9, 8192]`.
        history: u64 => "const unsigned short *",
        /// BF16 convolution weights, `[8192, 4]`; the last of each channel multiplies the current input.
        weights: u64 => "const unsigned short *",
    }

    /// Appends the first rows of a window to the history.
    struct PleCommitParams {
        /// BF16 normalized `G` of the window, `[tokens, 8192]`.
        normed: u64 => "const unsigned short *",
        /// The history, `[9, 8192]`, updated in place.
        history: u64 => "unsigned short *",
        /// Rows to append.
        rows: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// [`PleConvParams`] for a mixed window.
    struct PleBatchConvParams {
        /// The whole window. Its history is not read.
        window: PleConvParams => "PleConvParams",
        /// The history of each slot, a device table of addresses.
        histories: u64 => "unsigned short *const *",
        /// The segments.
        batch: u64 => "const BatchWindow *",
    }

    /// [`PleCommitParams`] for a mixed window.
    struct PleBatchCommitParams {
        /// BF16 normalized `G` of the window, `[tokens, 8192]`.
        normed: u64 => "const unsigned short *",
        /// The history of each slot, a device table of addresses.
        histories: u64 => "unsigned short *const *",
        /// The segments that keep rows, with how many.
        batch: u64 => "const BatchWindow *",
    }
}
