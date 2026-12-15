//! The parameter structs of sparse attention.

use super::{FieldLayout, StructLayout};

param_structs! {
    /// One QSA layer over one window. Every kernel of the family takes this struct and reads the
    /// fields it needs. Layouts are described in `kernels/nvidia/sm_120/qsa.cuh`.
    struct QsaParams {
        /// The committed token count, one word.
        position: u64 => "const unsigned *",
        /// FP32 inverse frequencies, `[32]`.
        frequencies: u64 => "const float *",
        /// BF16 norm weights: `q_norm` 256, `k_norm` 256, indexer query 128, indexer key 128.
        norms: u64 => "const unsigned short *",
        /// Key cells.
        keys: u64 => "unsigned short *",
        /// Value cells.
        values: u64 => "unsigned short *",
        /// Compressed indexer keys, tile-major.
        compressed: u64 => "unsigned short *",
        /// Raw indexer keys of recent positions, `[2048, 128]`.
        raw_keys: u64 => "unsigned short *",
        /// BF16 output of the stacked input projection, `[rows, 9856]`.
        projected: u64 => "const unsigned short *",
        /// BF16 cosines and sines, `[rows + 3, 64]`, starting 3 positions before the window.
        rotations: u64 => "unsigned short *",
        /// BF16 queries, `[rows, 16, 256]`.
        queries: u64 => "unsigned short *",
        /// BF16 indexer queries, `[rows, 4, 128]`.
        index_queries: u64 => "unsigned short *",
        /// FP32 group scores, `[batch, score_stride]`.
        scores: u64 => "float *",
        /// Selected groups in ascending order, `[rows, 512]`.
        selected: u64 => "unsigned *",
        /// Selected groups per row, `[rows]`.
        selected_count: u64 => "unsigned *",
        /// FP32 partial attention results.
        partial: u64 => "float *",
        /// BF16 gated attention output, `[rows, 4096]`.
        gated: u64 => "unsigned short *",
        /// Rows of the window.
        rows: u32 => "unsigned",
        /// First row of the batch that scoring, selection and attention work on.
        first_row: u32 => "unsigned",
        /// Rows of the batch.
        batch_rows: u32 => "unsigned",
        /// Groups between the scores of two rows.
        score_stride: u32 => "unsigned",
        /// Warps that share one row and KV head.
        lanes: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// The rotations of rows whose positions are given.
    struct QsaPlaceParams {
        /// The positions in time, rows and columns, `[rows + 3, 3]`, starting 3 rows before the window.
        places: u64 => "const unsigned *",
        /// FP32 inverse frequencies, `[32]`.
        frequencies: u64 => "const float *",
        /// BF16 cosines and sines, `[rows + 3, 64]`.
        rotations: u64 => "unsigned short *",
    }

    /// One sequence's state of one layer.
    struct QsaSlotMemory {
        /// Key cells.
        keys: u64 => "unsigned short *",
        /// Value cells.
        values: u64 => "unsigned short *",
        /// Compressed indexer keys, tile-major.
        compressed: u64 => "unsigned short *",
        /// Raw indexer keys of recent positions, `[2048, 128]`.
        raw_keys: u64 => "unsigned short *",
    }

    /// [`QsaParams`] for a mixed window. Every batch kernel of the family takes this struct.
    struct QsaBatchParams {
        /// The whole window. Its position, its state and its first and batch rows are not read. Its
        /// rotations are `[segments, 11, 64]`.
        window: QsaParams => "QsaParams",
        /// The state of each slot, in device memory.
        slots: u64 => "const QsaSlotMemory *",
        /// The segments.
        batch: u64 => "const BatchWindow *",
        /// Segments the grid has room for.
        segments: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }
}
