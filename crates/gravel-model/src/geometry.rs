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
/// Shards the checkpoint splits the n-gram table into (`split_ngram_parts`).
pub const NGRAM_SHARDS: usize = 128;
/// Rows in each n-gram shard.
pub const NGRAM_SHARD_ROWS: usize = NGRAM_ROWS / NGRAM_SHARDS;
/// The n-gram hash multipliers, for the current token and the tokens one and two back.
pub const NGRAM_MULTIPLIERS: [u64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];
/// The prime size of each n-gram head.
pub const NGRAM_HEAD_SIZES: [u64; NGRAM_HEADS] = [
    10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169, 10_000_189,
    10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271, 10_000_303, 10_000_339,
];
/// Rank of the hyper-connection gates.
pub const HC_RANK: usize = 256;
/// A layer is QSA when `(index + 1)` is a multiple of this; all others are GDN.
pub const QSA_INTERVAL: usize = 4;
/// Kernel size of the GDN and PLE causal convolutions.
pub const CONV_KERNEL: usize = 4;
/// GDN key heads.
pub const GDN_KEY_HEADS: usize = 16;
/// GDN value heads.
pub const GDN_VALUE_HEADS: usize = 32;
/// Width of one GDN head, and of one n-gram head.
pub const GDN_HEAD_DIM: usize = 128;
/// QSA query heads.
pub const QSA_QUERY_HEADS: usize = 16;
/// QSA key and value heads.
pub const QSA_KV_HEADS: usize = 2;
/// Width of one QSA head.
pub const QSA_HEAD_DIM: usize = 256;
/// Query heads of the QSA indexer.
pub const INDEXER_QUERY_HEADS: usize = 4;
/// Key heads of the QSA indexer.
pub const INDEXER_KEY_HEADS: usize = 1;
/// Width of one QSA indexer head.
pub const INDEXER_HEAD_DIM: usize = 128;

const _: () = {
    assert!(NGRAM_SHARD_ROWS * NGRAM_SHARDS == NGRAM_ROWS);
    assert!(GDN_LAYERS + QSA_LAYERS == LAYERS);
    assert!(LAYERS / QSA_INTERVAL == QSA_LAYERS);
};
