//! The parameter structs of the `DFlash` 2 drafter.

use super::{FieldLayout, StructLayout};

param_structs! {
    /// Copying a layer's attention inputs into the features of their positions.
    struct DflashTapParams {
        /// BF16 block input, `[rows, 2048]`.
        input: u64 => "const unsigned short *",
        /// Receives them: the tap's first value of the first row. Rows are 10,240 values apart.
        features: u64 => "unsigned short *",
    }

    /// What changes from block to block, in device memory.
    struct DflashControl {
        /// Committed tokens, which is also the anchor's position.
        position: u32 => "unsigned",
        /// The first position that the ring has cells for.
        floor: u32 => "unsigned",
        /// The anchor.
        anchor: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// The embeddings of a block.
    struct DflashEmbedParams {
        /// BF16 embedding, `[248320, 2048]`.
        table: u64 => "const unsigned short *",
        /// The control words.
        control: u64 => "const DflashControl *",
        /// Receives BF16 `[rows, 2048]`.
        rows: u64 => "unsigned short *",
        /// The token of every row but the first.
        mask: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// The end of a sublayer and the norm of the next one.
    struct DflashFinishParams {
        /// The sublayer's BF16 output, `[rows, 2048]`, or 0 if there is none.
        outputs: u64 => "const unsigned short *",
        /// Its corrections, BF16 `[rows, 2, 2, 128]`.
        corrections: u64 => "const unsigned short *",
        /// Its base kernel, BF16 `[2, 2, 2048]`.
        base: u64 => "const unsigned short *",
        /// The BF16 rows, `[rows, 2048]`. The output is added to them in place.
        residual: u64 => "unsigned short *",
        /// The next norm's BF16 weight, `[2048]`.
        weight: u64 => "const unsigned short *",
        /// Receives the normalized BF16 rows.
        normed: u64 => "unsigned short *",
    }

    /// The convolution of a sublayer's input.
    struct DflashConvolveParams {
        /// The normalized BF16 input, `[rows, 2048]`.
        input: u64 => "const unsigned short *",
        /// BF16 corrections, `[rows, 2, 2, 128]`.
        corrections: u64 => "const unsigned short *",
        /// The base kernel, BF16 `[2, 2, 2048]`.
        base: u64 => "const unsigned short *",
        /// Receives BF16 `[rows, 2048]`.
        output: u64 => "unsigned short *",
    }

    /// Queries and cells of a block, or cells of committed positions.
    struct DflashRotateParams {
        /// BF16 projections. Of a block: queries 2048, keys 256, values 256. Of committed positions, for each layer:
        /// keys 256, values 256.
        projected: u64 => "const unsigned short *",
        /// BF16 norm weights. For each layer: queries 128, keys 128.
        norms: u64 => "const unsigned short *",
        /// FP32 inverse frequencies, `[64]`.
        frequencies: u64 => "const float *",
        /// Of a block, the control words. Otherwise 0, and `position` is used.
        control: u64 => "const DflashControl *",
        /// Receives a block's BF16 queries, `[rows, 16, 128]`.
        queries: u64 => "unsigned short *",
        /// Receives BF16 keys, of a block `[rows, 2, 128]`, or the ring's, `[5, 2, 2048, 128]`.
        keys: u64 => "unsigned short *",
        /// Receives values in the same layout.
        values: u64 => "unsigned short *",
        /// The position of the first row, without control words.
        position: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// The attention of a block in one layer.
    struct DflashAttendParams {
        /// The control words.
        control: u64 => "const DflashControl *",
        /// BF16 queries, `[rows, 16, 128]`.
        queries: u64 => "const unsigned short *",
        /// The block's BF16 keys, `[rows, 2, 128]`.
        block_keys: u64 => "const unsigned short *",
        /// The block's BF16 values, `[rows, 2, 128]`.
        block_values: u64 => "const unsigned short *",
        /// The layer's ring of BF16 keys, `[2, 2048, 128]`.
        ring_keys: u64 => "const unsigned short *",
        /// The layer's ring of BF16 values, `[2, 2048, 128]`.
        ring_values: u64 => "const unsigned short *",
        /// Receives BF16 `[rows, 2048]`.
        output: u64 => "unsigned short *",
    }

    /// The gated unit of the feed-forward layer.
    struct DflashGateParams {
        /// BF16 gate and up, `[rows, 12288]`.
        projected: u64 => "const unsigned short *",
        /// Receives BF16 `silu(gate) * up`, `[rows, 6144]`.
        output: u64 => "unsigned short *",
    }

    /// The selector's scores.
    struct DflashLatticeParams {
        /// The proposals' best logits as `head_sample` reports them, see `head::SupportLayout`.
        support: u64 => "const unsigned *",
        /// BF16 projected hidden rows, `[7, 256]`.
        projected: u64 => "const unsigned short *",
        /// BF16 `predecessor_codebook`, `[248320, 256]`.
        predecessors: u64 => "const unsigned short *",
        /// BF16 `successor_codebook`, `[248320, 256]`.
        successors: u64 => "const unsigned short *",
        /// The control words.
        control: u64 => "const DflashControl *",
        /// Receives the candidates' ids, `[7, 16]`.
        ids: u64 => "unsigned *",
        /// Receives FP32 scores, `[7, 16 before, 16 candidates]`. The rows of the first proposal are all the same.
        scores: u64 => "float *",
    }
}
