//! The parameter structs of Gated `DeltaNet`.

use super::{FieldLayout, StructLayout};

param_structs! {
    /// Where one layer's state is, and what a window leaves behind for its commit. All device memory.
    struct GdnLayerMemory {
        /// `S`, FP32, `[32, 128, 128]` (head, key, value). Only a commit writes it.
        state: u64 => "float *",
        /// The last 3 rows of the projection, oldest first, BF16, `[3, 8192]`. Only a commit writes it.
        history: u64 => "unsigned short *",
        /// The window's projections, BF16, `[tokens, 12352]`: q 2048, k 2048, v 4096, z 4096, b 32, a 32.
        projected: u64 => "unsigned short *",
        /// The window's normalized keys, FP32, `[tokens, 16, 128]`.
        keys: u64 => "float *",
        /// The window's corrections `(v - m) * beta`, FP32, `[tokens, 32, 128]`.
        changes: u64 => "float *",
        /// The window's decays `exp(g)`, FP32, `[tokens, 32]`.
        decays: u64 => "float *",
    }

    /// The convolution, the delta rule and the gated norm of one window.
    struct GdnDeltaParams {
        /// The layer's memory.
        memory: GdnLayerMemory => "GdnLayerMemory",
        /// BF16 convolution weights, `[8192, 4]`; the last one multiplies the current row.
        conv: u64 => "const unsigned short *",
        /// BF16 `A_log`, `[32]`.
        a_log: u64 => "const unsigned short *",
        /// BF16 `dt_bias`, `[32]`.
        dt_bias: u64 => "const unsigned short *",
        /// BF16 weight of the gated norm, `[128]`.
        norm: u64 => "const unsigned short *",
        /// BF16 output, the input of `out_proj`, `[tokens, 4096]`.
        gated: u64 => "unsigned short *",
        /// Rows in the window.
        tokens: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// Applying the first rows of a window to the state of many layers.
    struct GdnCommitParams {
        /// A device table with one entry per layer.
        layers: u64 => "const GdnLayerMemory *",
        /// Rows to apply, at least 1.
        rows: u32 => "unsigned",
        /// Padding.
        reserved: u32 => "unsigned",
    }

    /// One sequence's state of one layer.
    struct GdnSlotMemory {
        /// `S`, as in [`GdnLayerMemory`].
        state: u64 => "float *",
        /// The last 3 rows of the projection, as in [`GdnLayerMemory`].
        history: u64 => "unsigned short *",
    }

    /// [`GdnDeltaParams`] for a mixed window.
    struct GdnBatchParams {
        /// The whole window. Its state, history and tokens are not read.
        window: GdnDeltaParams => "GdnDeltaParams",
        /// The state of each slot, in device memory.
        slots: u64 => "const GdnSlotMemory *",
        /// The segments.
        batch: u64 => "const BatchWindow *",
    }

    /// [`GdnCommitParams`] for a mixed window.
    struct GdnBatchCommitParams {
        /// A device table with one entry per layer. Their state and history are not read.
        layers: u64 => "const GdnLayerMemory *",
        /// The state of each slot for each layer, `[layers, slots]`.
        slots: u64 => "const GdnSlotMemory *",
        /// The segments that keep rows, with how many.
        batch: u64 => "const BatchWindow *",
        /// Layers in the table.
        layer_count: u32 => "unsigned",
        /// Slots of each layer.
        slot_count: u32 => "unsigned",
    }
}
