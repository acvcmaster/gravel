//! The parameter structs of linear layers.

use super::{FieldLayout, StructLayout};

param_structs! {
    /// A linear layer over tile-major weights.
    struct DenseParams {
        /// Tile-major weights, laid out as in `dense_tile.cuh`.
        weights: u64 => "const unsigned char *",
        /// One FP32 scale per row for int8 weights, 0 for BF16.
        scales: u64 => "const float *",
        /// BF16 or FP16 activations by kernel, `[tokens, cols]`.
        inputs: u64 => "const unsigned short *",
        /// FP32 output, `[tokens, rows]`, or 0 to write BF16.
        output_f32: u64 => "float *",
        /// BF16 output, `[tokens, rows]`, used if `output_f32` is 0.
        output_bf16: u64 => "unsigned short *",
        /// Rows of the weight matrix.
        rows: u32 => "unsigned",
        /// Columns of the weight matrix.
        cols: u32 => "unsigned",
        /// Tokens in the batch.
        tokens: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// Building tile-major weights from row-major BF16.
    struct DensePackParams {
        /// Row-major BF16, `[rows, cols]`.
        source: u64 => "const unsigned short *",
        /// Tile-major target, starting at a tile.
        target: u64 => "unsigned char *",
        /// Scales of these rows, for int8.
        scales: u64 => "float *",
        /// Rows to build.
        rows: u32 => "unsigned",
        /// Columns.
        cols: u32 => "unsigned",
    }
}
