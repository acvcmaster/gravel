//! The parameter structs of the vision tower.

use super::{FieldLayout, StructLayout};

param_structs! {
    /// One learned position that a patch mixes in. A patch has 4.
    struct VisionTap {
        /// The row of the table.
        index: u32 => "unsigned",
        /// Its weight.
        weight: f32 => "float",
    }

    /// Embedded patches with their bias and positions.
    struct VisionEmbedParams {
        /// FP32 sums of the patch embedding, `[rows, 1152]`.
        sums: u64 => "const float *",
        /// Its BF16 bias, `[1152]`.
        bias: u64 => "const unsigned short *",
        /// The BF16 learned positions, `[2304, 1152]`.
        learned: u64 => "const unsigned short *",
        /// `[rows, 4]`.
        taps: u64 => "const VisionTap *",
        /// Output, `[rows, 1152]`, BF16 or FP32.
        rows_out: u64 => "void *",
        /// Whether the output is FP32.
        wide: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// A layer norm.
    struct VisionNormParams {
        /// Input, `[rows, 1152]`, BF16 or FP32.
        inputs: u64 => "const void *",
        /// BF16 weight, `[1152]`.
        weight: u64 => "const unsigned short *",
        /// BF16 bias, `[1152]`.
        bias: u64 => "const unsigned short *",
        /// BF16 output, `[rows, 1152]`.
        outputs: u64 => "unsigned short *",
        /// Whether the input is FP32.
        wide: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// What follows a linear layer's sums.
    struct VisionFinishParams {
        /// FP32 sums, `[rows, width]`.
        sums: u64 => "const float *",
        /// BF16 bias, `[biased]`.
        bias: u64 => "const unsigned short *",
        /// Output, `[rows, width]`, which also holds the residual if there is one. BF16, or FP32 for a wide residual.
        outputs: u64 => "void *",
        /// Values of a row.
        width: u32 => "unsigned",
        /// Values that have a bias. The others are padding.
        biased: u32 => "unsigned",
        /// `VISION_PLAIN`, `VISION_GELU_TANH`, `VISION_GELU_EXACT` or `VISION_RESIDUAL`.
        kind: u32 => "unsigned",
        /// Whether a residual is FP32.
        wide: u32 => "unsigned",
    }

    /// Rotated queries, or rotated keys with their values.
    struct VisionPrepareParams {
        /// FP32 sums of the projection, `[rows, width]`: queries, or keys then values.
        sums: u64 => "const float *",
        /// Its BF16 bias, `[width]`.
        bias: u64 => "const unsigned short *",
        /// FP32 inverse frequencies of one axis, `[18]`.
        frequencies: u64 => "const float *",
        /// BF16 output: queries `[rows, 16, 72]`, or keys `[16, stride, 72]`.
        rotated: u64 => "unsigned short *",
        /// BF16 values, `[16, stride / 16, 72, 16]`, or 0 for queries.
        values: u64 => "unsigned short *",
        /// The patch of the first row.
        first: u32 => "unsigned",
        /// Patches of the image.
        patches: u32 => "unsigned",
        /// Patches rounded up to whole groups.
        stride: u32 => "unsigned",
        /// Tokens in a row of the image.
        token_columns: u32 => "unsigned",
        /// Values of a projected row: 1152 or 2304.
        width: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// Attention of some queries over every patch of their image.
    struct VisionAttendParams {
        /// BF16 queries, `[rows, 16, 72]`.
        queries: u64 => "const unsigned short *",
        /// BF16 keys, `[16, stride, 72]`.
        keys: u64 => "const unsigned short *",
        /// BF16 values, `[16, stride / 16, 72, 16]`.
        values: u64 => "const unsigned short *",
        /// BF16 output, `[rows, 1152]`.
        attended: u64 => "unsigned short *",
        /// Queries.
        rows: u32 => "unsigned",
        /// Patches of the image.
        patches: u32 => "unsigned",
        /// Patches rounded up to whole groups.
        stride: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }
}
