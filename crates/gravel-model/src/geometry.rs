//! The compile-time shape of Qwen4-35B-A3B, from the checkpoint's `config.json` and headers.

/// Hidden size of the text decoder.
pub const HIDDEN: usize = 2048;
/// Number of hyper-connection streams.
pub const HC_STREAMS: usize = 4;
/// Width of the stream vector carried between layers.
pub const STREAM_WIDTH: usize = HIDDEN * HC_STREAMS;
/// Number of decoder layers.
pub const LAYERS: usize = 40;
/// Number of Gated `DeltaNet` layers.
pub const GDN_LAYERS: usize = 30;
/// Number of Qwen Sparse Attention layers (layer indexes 3, 7, ..., 39).
pub const QSA_LAYERS: usize = 10;
/// Routed experts per layer.
pub const EXPERTS_PER_LAYER: usize = 256;
/// Routed experts across the model.
pub const EXPERTS_TOTAL: usize = LAYERS * EXPERTS_PER_LAYER;
/// Routed experts selected per token.
pub const EXPERTS_PER_TOKEN: usize = 8;
/// Width of the routed and shared experts' intermediate layer.
pub const EXPERT_INTERMEDIATE: usize = 512;
/// Vocabulary size, also the height of the embedding and output head.
pub const VOCAB: usize = 248_320;
/// The end-of-sequence token, which is also the n-gram padding token.
pub const EOS_TOKEN: u32 = 248_044;
/// The layer index holding the n-gram embedding (`ple_layer_ids = [2]` is one-indexed).
pub const PLE_LAYER: usize = 1;
/// Number of n-gram heads, each contributing one table row per token.
pub const NGRAM_HEADS: usize = 16;
/// Values in one n-gram table row.
pub const NGRAM_ROW_VALUES: usize = 128;
/// Rows in the n-gram table.
pub const NGRAM_ROWS: usize = 160_003_584;
/// Native maximum context in tokens.
pub const MAX_CONTEXT: usize = 1_048_576;
