//! Converts the NVFP4 and `DFlash` 2 checkpoints into one `.gravel` pack.
//!
//! The checkpoint is validated before any output exists, against a manifest fixed at compile time
//! and never read from the checkpoint, so a different model cannot validate against itself. Text
//! tensors come from `geometry`; vision, MTP and `DFlash` 2 are pinned as explicit tables copied
//! from the real headers. Validation reads headers, the two `config.json` files compared against
//! those constants, and the four small n-gram tensors (three `I64` hash buffers and the F32 scale)
//! whose values are part of the model.
//!
//! [`validate`] stays that fast header check. Conversion then streams through one fixed buffer,
//! hashing as it writes and scanning every expert scale and n-gram value, into a temporary file
//! renamed only on success. [`scan_checkpoint`] runs the same scan without writing, and
//! [`Pack::scan_values`](crate::pack::Pack::scan_values) runs it on an existing pack.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::geometry::{
    CONV_KERNEL, EOS_TOKEN, EXPERT_INTERMEDIATE, EXPERTS_PER_LAYER, EXPERTS_PER_TOKEN,
    GDN_HEAD_DIM, GDN_KEY_HEADS, GDN_LAYERS, GDN_VALUE_HEADS, HC_RANK, HC_STREAMS, HIDDEN,
    INDEXER_HEAD_DIM, INDEXER_KEY_HEADS, INDEXER_QUERY_HEADS, LAYERS, NGRAM_HEAD_SIZES,
    NGRAM_HEADS, NGRAM_MULTIPLIERS, NGRAM_ROW_VALUES, NGRAM_SHARD_ROWS, NGRAM_SHARDS, PLE_LAYER,
    QSA_HEAD_DIM, QSA_INTERVAL, QSA_KV_HEADS, QSA_QUERY_HEADS, STREAM_WIDTH, VOCAB,
};
use crate::identity::{MODEL_BLOB, ModelName};
use crate::pack::{
    EXPERT_STRIDE, EXPERT_VALUES_BYTES, EXPERT_VALUES_OFFSET, FinishedPack, MAX_REPORTED_PROBLEMS,
    NGRAM_ROW_BYTES, PackSizer, PackWriter, Projection, STREAM_BYTES, Section, SectionKind,
    TensorSpec, ValidationRecord, ValueScan, ValueScanner, Xxh64,
};
use crate::partial::{PartialFile, free_bytes};
use crate::safetensors::{Dtype, Error, SafetensorsIndex, io_error};

mod mlx;
mod tiktoken;

pub(crate) use mlx::MLX_RECORD;
pub use mlx::{MlxConvertParams, MlxConvertReport, convert_mlx, validate_mlx};

/// The largest opaque file accepted. The largest real one is about 13 MiB.
const MAX_BLOB_BYTES: u64 = 64 * 1024 * 1024;
/// The size of the n-gram scale, an F32.
const NGRAM_SCALE_BYTES: usize = 4;
/// The prefix of the n-gram tensors.
const NGRAM_PREFIX: &str = "ple.ple_embedding";
/// The pack-name prefix of opaque files from the `DFlash` 2 checkpoint.
const DFLASH_BLOB_PREFIX: &str = "dflash2/";
/// Opaque files taken from the NVFP4 checkpoint: configuration, tokenizer and chat protocol.
const QWEN_BLOBS: [&str; 18] = [
    "LICENSE",
    "config.json",
    "encoding_qwen4.py",
    "generation_config.json",
    "hf_quant_config.json",
    "preprocessor_config.json",
    "processing_qwen4.py",
    "processor_config.json",
    "qwen4_detector.py",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "tokenizer-compat/chat_template.jinja",
    "tokenizer-compat/merges.txt",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/vocab.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
];
/// Opaque files taken from the `DFlash` 2 checkpoint.
const DFLASH_BLOBS: [&str; 2] = ["LICENSE", "config.json"];
/// MTP tensors and shapes, as the real headers hold them. All are BF16.
const MTP_TABLE: [(&str, &[usize]); 31] = [
    ("mtp.fc_embedding.weight", &[2048, 2048]),
    ("mtp.fc_hidden.weight", &[2048, 2048]),
    ("mtp.hyper_connection_mixer.hc_norm.weight", &[8192]),
    (
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        &[256, 8192],
    ),
    (
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        &[8192, 256],
    ),
    (
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
        &[4, 8192],
    ),
    ("mtp.layers.0.attn_hyper_connection.hc_norm.weight", &[8192]),
    (
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        &[256, 8192],
    ),
    (
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        &[8192, 256],
    ),
    ("mtp.layers.0.mlp.experts.down_proj", &[256, 2048, 512]),
    ("mtp.layers.0.mlp.experts.gate_up_proj", &[256, 1024, 2048]),
    ("mtp.layers.0.mlp.gate.weight", &[256, 2048]),
    (
        "mtp.layers.0.mlp.shared_expert.down_proj.weight",
        &[2048, 512],
    ),
    (
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
        &[512, 2048],
    ),
    (
        "mtp.layers.0.mlp.shared_expert.up_proj.weight",
        &[512, 2048],
    ),
    ("mtp.layers.0.mlp.shared_expert_gate.weight", &[1, 2048]),
    (
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
        &[4, 8192],
    ),
    ("mtp.layers.0.mlp_hyper_connection.hc_norm.weight", &[8192]),
    (
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
        &[256, 8192],
    ),
    (
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        &[8192, 256],
    ),
    (
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
        &[640, 2048],
    ),
    ("mtp.layers.0.self_attn.indexer.k_layernorm.weight", &[128]),
    ("mtp.layers.0.self_attn.indexer.q_layernorm.weight", &[128]),
    ("mtp.layers.0.self_attn.k_norm.weight", &[256]),
    ("mtp.layers.0.self_attn.k_proj.weight", &[512, 2048]),
    ("mtp.layers.0.self_attn.o_proj.weight", &[2048, 4096]),
    ("mtp.layers.0.self_attn.q_norm.weight", &[256]),
    ("mtp.layers.0.self_attn.q_proj.weight", &[8192, 2048]),
    ("mtp.layers.0.self_attn.v_proj.weight", &[512, 2048]),
    ("mtp.pre_fc_norm_embedding.weight", &[2048]),
    ("mtp.pre_fc_norm_hidden.weight", &[8192]),
];
/// Vision blocks in the real headers.
const VISION_BLOCKS: usize = 27;
/// Vision tensors per block, as the real headers hold them. All are BF16.
const VISION_BLOCK_TABLE: [(&str, &[usize]); 12] = [
    ("attn.proj.bias", &[1152]),
    ("attn.proj.weight", &[1152, 1152]),
    ("attn.qkv.bias", &[3456]),
    ("attn.qkv.weight", &[3456, 1152]),
    ("mlp.linear_fc1.bias", &[4304]),
    ("mlp.linear_fc1.weight", &[4304, 1152]),
    ("mlp.linear_fc2.bias", &[1152]),
    ("mlp.linear_fc2.weight", &[1152, 4304]),
    ("norm1.bias", &[1152]),
    ("norm1.weight", &[1152]),
    ("norm2.bias", &[1152]),
    ("norm2.weight", &[1152]),
];
/// Vision tensors outside the blocks, as the real headers hold them. All are BF16.
const VISION_TABLE: [(&str, &[usize]); 9] = [
    ("model.visual.merger.linear_fc1.bias", &[4608]),
    ("model.visual.merger.linear_fc1.weight", &[4608, 4608]),
    ("model.visual.merger.linear_fc2.bias", &[2048]),
    ("model.visual.merger.linear_fc2.weight", &[2048, 4608]),
    ("model.visual.merger.norm.bias", &[1152]),
    ("model.visual.merger.norm.weight", &[1152]),
    ("model.visual.patch_embed.proj.bias", &[1152]),
    (
        "model.visual.patch_embed.proj.weight",
        &[1152, 3, 2, 16, 16],
    ),
    ("model.visual.pos_embed.weight", &[2304, 1152]),
];
/// `DFlash` 2 layers in the real headers.
const DFLASH_LAYERS: usize = 5;
/// `DFlash` 2 tensors per layer, as the real headers hold them. All are BF16.
const DFLASH_LAYER_TABLE: [(&str, &[usize]); 15] = [
    ("attention_conv.base_kernel", &[2, 2, 2048]),
    ("attention_conv.kernel_projection.weight", &[512, 2048]),
    ("input_layernorm.weight", &[2048]),
    ("mlp.down_proj.weight", &[2048, 6144]),
    ("mlp.gate_proj.weight", &[6144, 2048]),
    ("mlp.up_proj.weight", &[6144, 2048]),
    ("mlp_conv.base_kernel", &[2, 2, 2048]),
    ("mlp_conv.kernel_projection.weight", &[512, 2048]),
    ("post_attention_layernorm.weight", &[2048]),
    ("self_attn.k_norm.weight", &[128]),
    ("self_attn.k_proj.weight", &[256, 2048]),
    ("self_attn.o_proj.weight", &[2048, 2048]),
    ("self_attn.q_norm.weight", &[128]),
    ("self_attn.q_proj.weight", &[2048, 2048]),
    ("self_attn.v_proj.weight", &[256, 2048]),
];
/// `DFlash` 2 tensors outside the layers, as the real headers hold them. All are BF16.
const DFLASH_TABLE: [(&str, &[usize]); 6] = [
    ("candidate_selector.hidden_projection.weight", &[256, 2048]),
    ("candidate_selector.predecessor_codebook", &[248_320, 256]),
    ("candidate_selector.successor_codebook", &[248_320, 256]),
    ("fc.weight", &[2048, 10240]),
    ("hidden_norm.weight", &[2048]),
    ("norm.weight", &[2048]),
];
/// The scalar suffixes of an expert projection, in blob order.
const SCALAR_SUFFIXES: [&str; 2] = ["weight_scale_2", "input_scale"];

/// The two checkpoint directories.
#[derive(Debug, Clone, Copy)]
pub struct CheckpointDirs<'a> {
    /// The `RadixArk/Qwen4-35B-A3B-NVFP4` checkpoint.
    pub checkpoint: &'a Path,
    /// The `RadixArk/Qwen4-35B-A3B-Dflash2` checkpoint.
    pub dflash: &'a Path,
}

/// What a conversion is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Checking the checkpoint. No output exists yet.
    Validating,
    /// Copying a section.
    Copying(SectionKind),
    /// Writing the directory and header and flushing to disk.
    Finishing,
}

/// A progress report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    /// The current stage.
    pub stage: Stage,
    /// Source bytes copied so far.
    pub bytes_done: u64,
    /// Source bytes to copy in total.
    pub bytes_total: u64,
}

/// The input to [`convert`].
pub struct ConvertParams<'a> {
    /// The checkpoints to read.
    pub dirs: CheckpointDirs<'a>,
    /// The pack to create, which must not exist.
    pub output: &'a Path,
    /// The model's name, which the pack stores as [`MODEL_BLOB`].
    pub model: &'a ModelName,
    /// Called at each stage and after each copied chunk.
    pub progress: &'a mut dyn FnMut(&Progress),
}

/// The result of [`convert`].
#[derive(Debug, Clone)]
pub struct ConvertReport {
    /// The pack's size in bytes.
    pub file_bytes: u64,
    /// The source bytes copied.
    pub source_bytes: u64,
    /// The validation record stored in the header.
    pub validated: ValidationRecord,
    /// All sections, in file order.
    pub sections: Vec<Section>,
    /// What the scan of expert scales and n-gram values found, which was clean.
    pub scan: ValueScan,
    /// The wall-clock time, including validation and the final flush to disk.
    pub elapsed: Duration,
}

/// A tensor the manifest expects.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Expected {
    /// Its full name.
    name: String,
    /// Its element type.
    dtype: Dtype,
    /// Its shape.
    shape: Vec<usize>,
}

impl Expected {
    /// Its size in bytes.
    fn byte_len(&self) -> u64 {
        self.shape
            .iter()
            .fold(self.dtype.size() as u64, |size, &dim| size * dim as u64)
    }

    /// How a pack describes it.
    fn spec(&self) -> TensorSpec<'_> {
        TensorSpec {
            name: &self.name,
            dtype: self.dtype,
            shape: &self.shape,
        }
    }
}

/// Builds an expected BF16 tensor.
fn bf16(name: impl Into<String>, shape: &[usize]) -> Expected {
    Expected {
        name: name.into(),
        dtype: Dtype::Bf16,
        shape: shape.to_vec(),
    }
}

/// Expands a BF16 table, placing each entry's name after a prefix.
fn from_table(prefix: &str, table: &[(&str, &[usize])]) -> Vec<Expected> {
    table
        .iter()
        .map(|(name, shape)| bf16(format!("{prefix}{name}"), shape))
        .collect()
}

/// An opaque file to copy.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Blob {
    /// The name it gets in the pack.
    name: String,
    /// Whether it comes from the `DFlash` 2 checkpoint.
    from_dflash: bool,
    /// Its path relative to its checkpoint.
    file: &'static str,
}

/// Everything a conversion expects. Production code only uses [`Plan::qwen4`]; tests shrink the
/// fields that would otherwise make them write tens of gigabytes.
#[derive(Debug, Clone)]
struct Plan {
    /// Decoder layers holding routed experts.
    layers: usize,
    /// Routed experts per layer.
    experts_per_layer: usize,
    /// N-gram table shards.
    ngram_shards: usize,
    /// Rows per n-gram shard.
    ngram_shard_rows: usize,
    /// Named tensors of the text decoder.
    dense: Vec<Expected>,
    /// Named tensors of MTP.
    mtp: Vec<Expected>,
    /// Named tensors of the vision tower.
    vision: Vec<Expected>,
    /// Named tensors of `DFlash` 2.
    dflash: Vec<Expected>,
    /// Opaque files.
    blobs: Vec<Blob>,
}

impl Plan {
    /// The one model Gravel runs.
    fn qwen4() -> Self {
        Self {
            layers: LAYERS,
            experts_per_layer: EXPERTS_PER_LAYER,
            ngram_shards: NGRAM_SHARDS,
            ngram_shard_rows: NGRAM_SHARD_ROWS,
            dense: text_tensors(),
            mtp: from_table("", &MTP_TABLE),
            vision: vision_tensors(),
            dflash: dflash_tensors(),
            blobs: blob_list(),
        }
    }

    /// Every routed-expert tensor, in copy order.
    fn expert_tensors(&self) -> Vec<Expected> {
        let mut out = Vec::with_capacity(self.layers * self.experts_per_layer * 12);
        for layer in 0..self.layers {
            for expert in 0..self.experts_per_layer {
                for projection in Projection::ALL {
                    out.extend(expert_projection_tensors((layer, expert, projection)));
                }
            }
        }

        out
    }

    /// The n-gram shards and scale.
    fn ngram_tensors(&self) -> Vec<Expected> {
        let mut out: Vec<Expected> = (0..self.ngram_shards)
            .map(|shard| Expected {
                name: ngram_shard_name(shard),
                dtype: Dtype::F8E4M3,
                shape: vec![self.ngram_shard_rows, NGRAM_ROW_VALUES],
            })
            .collect();
        out.push(Expected {
            name: ngram_scale_name(),
            dtype: Dtype::F32,
            shape: vec![1],
        });
        out
    }

    /// Everything expected from the NVFP4 checkpoint.
    fn checkpoint_tensors(&self) -> Vec<Expected> {
        let mut out = self.expert_tensors();
        out.extend(self.ngram_tensors());
        out.extend(self.dense.iter().cloned());
        out.extend(self.mtp.iter().cloned());
        out.extend(self.vision.iter().cloned());
        out
    }

    /// The digest and counts recorded in the header of a pack made from this plan.
    fn record(&self) -> ValidationRecord {
        let checkpoint = self.checkpoint_tensors();
        let mut hasher = Xxh64::new();
        for tensor in checkpoint.iter().chain(&self.dflash) {
            hasher.update(tensor.name.as_bytes());
            hasher.update(&[0]);
            hasher.update(tensor.dtype.name().as_bytes());
            hasher.update(&[0]);
            tensor
                .shape
                .iter()
                .for_each(|&dim| hasher.update(&(dim as u64).to_le_bytes()));
        }

        ValidationRecord {
            manifest_digest: hasher.digest(),
            checkpoint_tensors: checkpoint.len() as u64,
            dflash_tensors: self.dflash.len() as u64,
        }
    }

    /// The dimensions the pack reader checks a pack from this plan against.
    #[cfg(test)]
    fn pack_shape(&self) -> crate::pack::PackShape {
        crate::pack::PackShape {
            recipe: crate::recipe::Recipe::Nvfp4,
            layers: self.layers,
            experts_per_layer: self.experts_per_layer,
            ngram_rows: self.ngram_shards * self.ngram_shard_rows,
            validated: self.record(),
        }
    }
}

/// The name of a routed-expert tensor.
fn expert_name((layer, expert, projection, suffix): (usize, usize, Projection, &str)) -> String {
    let projection = projection.name();
    format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{projection}.{suffix}")
}

/// The four tensors of one projection of one expert.
fn expert_projection_tensors(
    (layer, expert, projection): (usize, usize, Projection),
) -> [Expected; 4] {
    let name = |suffix| expert_name((layer, expert, projection, suffix));
    [
        Expected {
            name: name("weight"),
            dtype: Dtype::U8,
            shape: projection.codes_shape().to_vec(),
        },
        Expected {
            name: name("weight_scale"),
            dtype: Dtype::F8E4M3,
            shape: projection.scales_shape().to_vec(),
        },
        Expected {
            name: name(SCALAR_SUFFIXES[0]),
            dtype: Dtype::F32,
            shape: Vec::new(),
        },
        Expected {
            name: name(SCALAR_SUFFIXES[1]),
            dtype: Dtype::F32,
            shape: Vec::new(),
        },
    ]
}

/// The name of an n-gram tensor below the embedding.
fn ple_embedding_name(suffix: &str) -> String {
    format!("model.language_model.layers.{PLE_LAYER}.{NGRAM_PREFIX}.{suffix}")
}

/// The name of an n-gram table shard.
fn ngram_shard_name(shard: usize) -> String {
    ple_embedding_name(&format!("ngram_embedding.shard_{shard}.weight"))
}

/// The name of the n-gram table's scale.
fn ngram_scale_name() -> String {
    ple_embedding_name("ngram_embedding.weight_scale")
}

/// The n-gram hash buffers: multipliers, head sizes and head offsets.
fn ple_buffers() -> [Expected; 3] {
    let buffer = |suffix, len| Expected {
        name: ple_embedding_name(suffix),
        dtype: Dtype::I64,
        shape: vec![len],
    };
    [
        buffer("layer_multipliers", NGRAM_MULTIPLIERS.len()),
        buffer("ngram_heads_offsets", NGRAM_HEADS),
        buffer("ngram_heads_vocab_sizes", NGRAM_HEADS),
    ]
}

/// A hyper-connection's tensors; the final mixer has no injection weight.
fn hyper_connection(prefix: &str, inject: bool) -> Vec<Expected> {
    let mut out = vec![
        bf16(format!("{prefix}.hc_norm.weight"), &[STREAM_WIDTH]),
        bf16(
            format!("{prefix}.input_mix_weight_down.weight"),
            &[HC_RANK, STREAM_WIDTH],
        ),
        bf16(
            format!("{prefix}.input_mix_weight_up.weight"),
            &[STREAM_WIDTH, HC_RANK],
        ),
    ];
    if inject {
        out.push(bf16(
            format!("{prefix}.block_inject_weight.weight"),
            &[HC_STREAMS, STREAM_WIDTH],
        ));
    }

    out
}

/// The tensors of one Gated `DeltaNet` layer.
fn gdn_tensors(prefix: &str) -> Vec<Expected> {
    let key_width = GDN_KEY_HEADS * GDN_HEAD_DIM;
    let value_width = GDN_VALUE_HEADS * GDN_HEAD_DIM;
    let qkv_width = 2 * key_width + value_width;
    vec![
        bf16(format!("{prefix}.A_log"), &[GDN_VALUE_HEADS]),
        bf16(
            format!("{prefix}.conv1d.weight"),
            &[qkv_width, 1, CONV_KERNEL],
        ),
        bf16(format!("{prefix}.dt_bias"), &[GDN_VALUE_HEADS]),
        bf16(
            format!("{prefix}.in_proj_a.weight"),
            &[GDN_VALUE_HEADS, HIDDEN],
        ),
        bf16(
            format!("{prefix}.in_proj_b.weight"),
            &[GDN_VALUE_HEADS, HIDDEN],
        ),
        bf16(format!("{prefix}.in_proj_qkv.weight"), &[qkv_width, HIDDEN]),
        bf16(format!("{prefix}.in_proj_z.weight"), &[value_width, HIDDEN]),
        bf16(format!("{prefix}.norm.weight"), &[GDN_HEAD_DIM]),
        bf16(format!("{prefix}.out_proj.weight"), &[HIDDEN, value_width]),
    ]
}

/// The tensors of one QSA layer.
fn qsa_tensors(prefix: &str) -> Vec<Expected> {
    let kv_width = QSA_KV_HEADS * QSA_HEAD_DIM;
    let index_width = (INDEXER_QUERY_HEADS + INDEXER_KEY_HEADS) * INDEXER_HEAD_DIM;
    vec![
        bf16(
            format!("{prefix}.indexer.index_qk_proj.weight"),
            &[index_width, HIDDEN],
        ),
        bf16(
            format!("{prefix}.indexer.k_layernorm.weight"),
            &[INDEXER_HEAD_DIM],
        ),
        bf16(
            format!("{prefix}.indexer.q_layernorm.weight"),
            &[INDEXER_HEAD_DIM],
        ),
        bf16(format!("{prefix}.k_norm.weight"), &[QSA_HEAD_DIM]),
        bf16(format!("{prefix}.k_proj.weight"), &[kv_width, HIDDEN]),
        bf16(
            format!("{prefix}.o_proj.weight"),
            &[HIDDEN, QSA_QUERY_HEADS * QSA_HEAD_DIM],
        ),
        bf16(format!("{prefix}.q_norm.weight"), &[QSA_HEAD_DIM]),
        bf16(
            format!("{prefix}.q_proj.weight"),
            &[2 * QSA_QUERY_HEADS * QSA_HEAD_DIM, HIDDEN],
        ),
        bf16(format!("{prefix}.v_proj.weight"), &[kv_width, HIDDEN]),
    ]
}

/// The non-table PLE tensors, and the n-gram hash buffers.
fn ple_tensors(prefix: &str) -> Vec<Expected> {
    let mut out = vec![
        bf16(
            format!("{prefix}.conv1d.weight"),
            &[STREAM_WIDTH, 1, CONV_KERNEL],
        ),
        bf16(format!("{prefix}.key_proj.weight"), &[STREAM_WIDTH, HIDDEN]),
        bf16(format!("{prefix}.norm_conv.weight"), &[STREAM_WIDTH]),
        bf16(format!("{prefix}.norm_key.weight"), &[STREAM_WIDTH]),
        bf16(format!("{prefix}.norm_query.weight"), &[STREAM_WIDTH]),
        bf16(format!("{prefix}.value_proj.weight"), &[HIDDEN, HIDDEN]),
    ];
    out.extend(ple_buffers());
    out
}

/// The router and shared expert of one decoder layer.
fn moe_dense_tensors(prefix: &str) -> Vec<Expected> {
    vec![
        bf16(
            format!("{prefix}.gate.weight"),
            &[EXPERTS_PER_LAYER, HIDDEN],
        ),
        bf16(
            format!("{prefix}.shared_expert.down_proj.weight"),
            &[HIDDEN, EXPERT_INTERMEDIATE],
        ),
        bf16(
            format!("{prefix}.shared_expert.gate_proj.weight"),
            &[EXPERT_INTERMEDIATE, HIDDEN],
        ),
        bf16(
            format!("{prefix}.shared_expert.up_proj.weight"),
            &[EXPERT_INTERMEDIATE, HIDDEN],
        ),
        bf16(format!("{prefix}.shared_expert_gate.weight"), &[1, HIDDEN]),
    ]
}

/// Every text-decoder tensor outside the routed experts and n-gram table, from `geometry`.
fn text_tensors() -> Vec<Expected> {
    const ROOT: &str = "model.language_model";
    let mut out = vec![
        bf16("lm_head.weight", &[VOCAB, HIDDEN]),
        bf16(format!("{ROOT}.embed_tokens.weight"), &[VOCAB, HIDDEN]),
    ];
    out.extend(hyper_connection(
        &format!("{ROOT}.hyper_connection_mixer"),
        false,
    ));
    for layer in 0..LAYERS {
        let prefix = format!("{ROOT}.layers.{layer}");
        out.extend(hyper_connection(
            &format!("{prefix}.attn_hyper_connection"),
            true,
        ));
        out.extend(hyper_connection(
            &format!("{prefix}.mlp_hyper_connection"),
            true,
        ));
        out.extend(moe_dense_tensors(&format!("{prefix}.mlp")));
        if (layer + 1).is_multiple_of(QSA_INTERVAL) {
            out.extend(qsa_tensors(&format!("{prefix}.self_attn")));
        } else {
            out.extend(gdn_tensors(&format!("{prefix}.linear_attn")));
        }

        if layer == PLE_LAYER {
            out.extend(ple_tensors(&format!("{prefix}.ple")));
        }
    }

    out
}

/// Every vision tensor.
fn vision_tensors() -> Vec<Expected> {
    let mut out = Vec::new();
    for block in 0..VISION_BLOCKS {
        out.extend(from_table(
            &format!("model.visual.blocks.{block}."),
            &VISION_BLOCK_TABLE,
        ));
    }

    out.extend(from_table("", &VISION_TABLE));
    out
}

/// Every `DFlash` 2 tensor.
fn dflash_tensors() -> Vec<Expected> {
    let mut out = from_table("", &DFLASH_TABLE);
    for layer in 0..DFLASH_LAYERS {
        out.extend(from_table(&format!("layers.{layer}."), &DFLASH_LAYER_TABLE));
    }

    out
}

/// Every opaque file.
fn blob_list() -> Vec<Blob> {
    let qwen = QWEN_BLOBS.into_iter().map(|file| Blob {
        name: file.to_owned(),
        from_dflash: false,
        file,
    });
    let dflash = DFLASH_BLOBS.into_iter().map(|file| Blob {
        name: format!("{DFLASH_BLOB_PREFIX}{file}"),
        from_dflash: true,
        file,
    });
    qwen.chain(dflash).collect()
}

/// The open checkpoints.
#[derive(Debug)]
struct Sources<'a> {
    /// Where they are.
    dirs: CheckpointDirs<'a>,
    /// The NVFP4 checkpoint.
    qwen: SafetensorsIndex,
    /// The `DFlash` 2 checkpoint.
    dflash: SafetensorsIndex,
}

impl<'a> Sources<'a> {
    /// Opens both checkpoints, reading only their headers.
    fn open(dirs: CheckpointDirs<'a>) -> Result<Self, Error> {
        Ok(Self {
            dirs,
            qwen: SafetensorsIndex::open(dirs.checkpoint)?,
            dflash: SafetensorsIndex::open(dirs.dflash)?,
        })
    }

    /// The path of an opaque file.
    fn blob_path(&self, blob: &Blob) -> PathBuf {
        let root = if blob.from_dflash {
            self.dirs.dflash
        } else {
            self.dirs.checkpoint
        };
        root.join(blob.file)
    }

    /// The source bytes a plan will copy, given files that passed validation.
    fn source_bytes(&self, plan: &Plan) -> u64 {
        let tensors: u64 = plan
            .checkpoint_tensors()
            .iter()
            .chain(&plan.dflash)
            .map(Expected::byte_len)
            .sum();
        let blobs: u64 = plan
            .blobs
            .iter()
            .filter_map(|blob| std::fs::metadata(self.blob_path(blob)).ok())
            .map(|metadata| metadata.len())
            .sum();
        tensors + blobs
    }

    /// The exact size of the pack a plan makes, given files that passed validation. It adds the
    /// sections in the order [`Copier::copy_all`] writes them.
    fn pack_bytes(&self, (plan, model): (&Plan, &ModelName)) -> Result<u64, Error> {
        let mut sizer = PackSizer::new();
        let experts = plan.layers * plan.experts_per_layer;
        sizer.add_aligned((experts * EXPERT_STRIDE) as u64);
        let rows = plan.ngram_shards * plan.ngram_shard_rows;
        sizer.add_aligned((rows * NGRAM_ROW_BYTES) as u64);
        sizer.add_aligned(NGRAM_SCALE_BYTES as u64);
        for (kind, tensors) in [
            (SectionKind::Dense, &plan.dense),
            (SectionKind::Mtp, &plan.mtp),
            (SectionKind::Vision, &plan.vision),
            (SectionKind::Dflash, &plan.dflash),
        ] {
            for tensor in tensors {
                sizer.add_tensor((kind, tensor.spec()));
            }
        }

        for blob in &plan.blobs {
            let path = self.blob_path(blob);
            let bytes = std::fs::metadata(&path).map_err(io_error(&path))?.len();
            let spec = TensorSpec {
                name: &blob.name,
                dtype: Dtype::U8,
                shape: &[usize::try_from(bytes).unwrap_or(usize::MAX)],
            };
            sizer.add_tensor((SectionKind::Blobs, spec));
        }

        let shape = [model.to_json().len()];
        sizer.add_tensor((SectionKind::Blobs, model_spec(&shape)));
        Ok(sizer.finish())
    }
}

/// How the model's name is stored: its JSON bytes, of this shape, as a `U8` tensor named [`MODEL_BLOB`].
fn model_spec(shape: &[usize; 1]) -> TensorSpec<'_> {
    TensorSpec {
        name: MODEL_BLOB,
        dtype: Dtype::U8,
        shape,
    }
}

/// Compares a checkpoint's tensors to the expected ones, in both directions.
fn check_tensors(index: &SafetensorsIndex, (expected, problems): (&[Expected], &mut Vec<String>)) {
    let mut names: std::collections::HashSet<&str> = std::collections::HashSet::new();
    names.reserve(expected.len());
    for tensor in expected {
        names.insert(&tensor.name);
        let want = describe((tensor.dtype, &tensor.shape));
        let Some(info) = index.tensor(&tensor.name) else {
            problems.push(format!(
                "{}: expected {want}, found nothing (missing)",
                tensor.name
            ));
            continue;
        };
        if info.dtype != tensor.dtype || !shape_matches((tensor, &info.shape)) {
            let found = describe((info.dtype, &info.shape));
            problems.push(format!("{}: expected {want}, found {found}", tensor.name));
        }
    }

    for name in index.names().filter(|name| !names.contains(name)) {
        let found = index
            .tensor(name)
            .map_or_else(String::new, |info| describe((info.dtype, &info.shape)));
        problems.push(format!(
            "{name}: expected nothing (unexpected), found {found}"
        ));
    }
}

/// Whether a found shape is the expected one. The n-gram table's scale is one F32, stored as `[1]` by
/// `RadixArk/Qwen4-35B-A3B-NVFP4` and as a scalar `[]` by other `ModelOpt` exports of the same model, such as
/// `TheUnderscore/Swift-Qwen4-35B-A3B-NVFP4`. Both hold the same 4 bytes, and the pack stores only those.
fn shape_matches((tensor, found): (&Expected, &[usize])) -> bool {
    found == tensor.shape.as_slice() || (found.is_empty() && tensor.name == ngram_scale_name())
}

/// Formats a dtype and shape for a problem report.
fn describe((dtype, shape): (Dtype, &[usize])) -> String {
    format!("{} {shape:?}", dtype.name())
}

/// Reads a small tensor if the header says it has the expected dtype and length in bytes.
///
/// A wrong dtype or size returns `None` because `check_tensors` reports it; a failed read is a
/// problem of its own, so values that could not be read never pass as valid.
fn read_small(
    index: &SafetensorsIndex,
    (name, dtype, byte_len, problems): (&str, Dtype, usize, &mut Vec<String>),
) -> Option<Vec<u8>> {
    let info = index.tensor(name)?;
    if info.dtype != dtype || info.byte_len != byte_len {
        return None;
    }

    let mut bytes = vec![0u8; byte_len];
    match index.read((name, &mut bytes)) {
        Ok(()) => Some(bytes),
        Err(error) => {
            problems.push(format!("{name}: expected readable values, found {error}"));
            None
        }
    }
}

/// Checks the values of the n-gram hash buffers and scale against the model's constants.
fn check_ngram_values(index: &SafetensorsIndex, problems: &mut Vec<String>) {
    let offsets: Vec<u64> = NGRAM_HEAD_SIZES
        .iter()
        .scan(0, |sum, &size| {
            let offset = *sum;
            *sum += size;
            Some(offset)
        })
        .collect();
    let [multipliers, heads_offsets, vocab_sizes] = ple_buffers();
    let checks = [
        (multipliers.name, NGRAM_MULTIPLIERS.to_vec()),
        (heads_offsets.name, offsets),
        (vocab_sizes.name, NGRAM_HEAD_SIZES.to_vec()),
    ];
    for (name, expected) in checks {
        let byte_len = expected.len() * Dtype::I64.size();
        let Some(bytes) = read_small(index, (&name, Dtype::I64, byte_len, &mut *problems)) else {
            continue;
        };
        let (words, _) = bytes.as_chunks::<8>();
        let actual: Vec<u64> = words.iter().map(|word| u64::from_le_bytes(*word)).collect();
        if actual != expected {
            problems.push(format!(
                "{name}: expected values {expected:?}, found {actual:?}"
            ));
        }
    }

    let name = ngram_scale_name();
    if let Some(bytes) = read_small(index, (&name, Dtype::F32, 4, &mut *problems)) {
        let value = bytes
            .first_chunk::<4>()
            .map_or(f32::NAN, |word| f32::from_le_bytes(*word));
        if !value.is_finite() || value <= 0.0 {
            problems.push(format!(
                "{name}: expected a finite positive scale, found {value}"
            ));
        }
    }
}

/// Checks that the n-gram shards present add up to the table's size.
fn check_ngram_rows((index, plan): (&SafetensorsIndex, &Plan), problems: &mut Vec<String>) {
    let rows: usize = (0..plan.ngram_shards)
        .filter_map(|shard| index.tensor(&ngram_shard_name(shard)))
        .filter_map(|info| info.shape.first())
        .sum();
    let expected = plan.ngram_shards * plan.ngram_shard_rows;
    if rows != expected {
        problems.push(format!(
            "n-gram table: expected {expected} rows in total, found {rows}"
        ));
    }
}

/// Reads a `config.json` and compares its entries to the model's constants.
fn check_config(
    (path, checks): (&Path, &[(&str, u64)]),
    problems: &mut Vec<String>,
) -> Option<Value> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) => {
            problems.push(format!("{}: unreadable: {error}", path.display()));
            return None;
        }
    };
    let root: Value = match serde_json::from_str(&text) {
        Ok(root) => root,
        Err(error) => {
            problems.push(format!("{}: not valid JSON: {error}", path.display()));
            return None;
        }
    };
    for (pointer, expected) in checks {
        let actual = root.pointer(pointer);
        if actual.and_then(Value::as_u64) != Some(*expected) {
            let path = path.display();
            problems.push(format!(
                "{path} {pointer}: expected {expected}, found {actual:?}"
            ));
        }
    }

    Some(root)
}

/// Checks both `config.json` files against the constants. Nothing is derived from them.
fn check_configs(dirs: CheckpointDirs<'_>, problems: &mut Vec<String>) {
    let qwen_path = dirs.checkpoint.join("config.json");
    let qwen_checks = [
        ("/text_config/hidden_size", HIDDEN as u64),
        ("/text_config/num_hidden_layers", LAYERS as u64),
        ("/text_config/hc_count", HC_STREAMS as u64),
        ("/text_config/vocab_size", VOCAB as u64),
        ("/text_config/eos_token_id", u64::from(EOS_TOKEN)),
        ("/text_config/num_experts", EXPERTS_PER_LAYER as u64),
        ("/text_config/num_experts_per_tok", EXPERTS_PER_TOKEN as u64),
        (
            "/text_config/moe_intermediate_size",
            EXPERT_INTERMEDIATE as u64,
        ),
        ("/text_config/split_ngram_parts", NGRAM_SHARDS as u64),
    ];
    let root = check_config((&qwen_path, &qwen_checks), problems);
    let layer_types = root
        .as_ref()
        .and_then(|root| root.pointer("/text_config/layer_types"));
    let actual = layer_types.and_then(Value::as_array).map(|types| {
        types
            .iter()
            .filter(|kind| kind.as_str() == Some("linear_attention"))
            .count()
    });
    if actual != Some(GDN_LAYERS) && root.is_some() {
        let path = qwen_path.display();
        problems.push(format!(
            "{path} /text_config/layer_types: expected {GDN_LAYERS} linear_attention, found {actual:?}"
        ));
    }

    let dflash_checks = [
        ("/hidden_size", HIDDEN as u64),
        ("/vocab_size", VOCAB as u64),
        ("/num_hidden_layers", DFLASH_LAYERS as u64),
    ];
    check_config((&dirs.dflash.join("config.json"), &dflash_checks), problems);
}

/// Checks that every opaque file exists and has a sensible size.
fn check_blobs((sources, blobs): (&Sources<'_>, &[Blob]), problems: &mut Vec<String>) {
    for blob in blobs {
        let path = sources.blob_path(blob);
        match std::fs::metadata(&path) {
            Ok(metadata) if metadata.is_file() && metadata.len() <= MAX_BLOB_BYTES => {}
            Ok(metadata) => problems.push(format!(
                "{}: expected a file of at most {MAX_BLOB_BYTES} bytes, found {} bytes",
                path.display(),
                metadata.len()
            )),
            Err(error) => problems.push(format!(
                "{}: expected a file, found nothing (missing): {error}",
                path.display()
            )),
        }
    }
}

/// Runs every check and reports all problems at once, without writing anything.
fn validate_sources(sources: &Sources<'_>, plan: &Plan) -> Result<ValidationRecord, Error> {
    let mut problems = Vec::new();
    check_configs(sources.dirs, &mut problems);
    check_blobs((sources, &plan.blobs), &mut problems);
    check_ngram_values(&sources.qwen, &mut problems);
    check_ngram_rows((&sources.qwen, plan), &mut problems);
    check_tensors(&sources.qwen, (&plan.checkpoint_tensors(), &mut problems));
    check_tensors(&sources.dflash, (&plan.dflash, &mut problems));
    if problems.is_empty() {
        return Ok(plan.record());
    }

    let total = problems.len();
    problems.truncate(MAX_REPORTED_PROBLEMS);
    Err(Error::Validation { total, problems })
}

/// Validates the checkpoints without writing anything, returning what a pack would record.
///
/// # Errors
///
/// Fails if a file is unreadable or a header malformed, or with [`Error::Validation`], which lists
/// every mismatch with the compile-time manifest up to a cap and gives the total.
pub fn validate(dirs: CheckpointDirs<'_>) -> Result<ValidationRecord, Error> {
    validate_sources(&Sources::open(dirs)?, &Plan::qwen4())
}

/// Validates the checkpoints, then scans every expert scale and n-gram value, without writing.
///
/// This reads about 23 GB, so unlike [`validate`] it is not fast. Finding bad values is not an
/// error here: the result holds them with the histograms, and [`ValueScan::ensure_clean`] turns
/// them into one.
///
/// # Errors
///
/// Fails on anything [`validate`] refuses, or if a read fails.
pub fn scan_checkpoint(dirs: CheckpointDirs<'_>) -> Result<ValueScan, Error> {
    scan_with(dirs, &Plan::qwen4())
}

/// Validates and scans with a given plan.
fn scan_with(dirs: CheckpointDirs<'_>, plan: &Plan) -> Result<ValueScan, Error> {
    let sources = Sources::open(dirs)?;
    validate_sources(&sources, plan)?;
    let mut scanner = ValueScanner::new();
    let mut buffer = vec![0u8; STREAM_BYTES];
    for layer in 0..plan.layers {
        for expert in 0..plan.experts_per_layer {
            let blob = &mut buffer[..EXPERT_STRIDE];
            read_expert_values((&sources.qwen, layer, expert), blob)?;
            let values = &blob[EXPERT_VALUES_OFFSET..EXPERT_VALUES_OFFSET + EXPERT_VALUES_BYTES];
            scanner.add_expert(((layer, expert), values));
        }
    }

    for shard in 0..plan.ngram_shards {
        let name = ngram_shard_name(shard);
        let bytes = plan.ngram_shard_rows * NGRAM_ROW_BYTES;
        let mut position = 0;
        while position < bytes {
            let chunk = &mut buffer[..STREAM_BYTES.min(bytes - position)];
            sources.qwen.read_range((&name, position, chunk))?;
            scanner.add_ngram(chunk);
            position += chunk.len();
        }
    }

    let mut scale = [0u8; 4];
    sources.qwen.read((&ngram_scale_name(), &mut scale))?;
    scanner.add_ngram_scale(f32::from_le_bytes(scale));
    Ok(scanner.scan())
}

/// Reads an expert's block scales and scalars to their places in a blob.
fn read_expert_values(
    (qwen, layer, expert): (&SafetensorsIndex, usize, usize),
    blob: &mut [u8],
) -> Result<(), Error> {
    for projection in Projection::ALL {
        let scales = projection.scales_offset();
        let name = expert_name((layer, expert, projection, "weight_scale"));
        qwen.read((
            &name,
            &mut blob[scales..scales + crate::pack::EXPERT_SCALES_BYTES],
        ))?;
        let scalars = projection.scalars_offset();
        for (position, suffix) in SCALAR_SUFFIXES.into_iter().enumerate() {
            let name = expert_name((layer, expert, projection, suffix));
            let start = scalars + position * 4;
            qwen.read((&name, &mut blob[start..start + 4]))?;
        }
    }

    Ok(())
}

/// Converts the checkpoints into a pack.
///
/// Nothing is created until validation passes. Every expert scale and n-gram value is scanned while
/// copying, and any bad one refuses the conversion once those sections are done. The pack is written
/// to `<output>.partial`, flushed, and renamed to `output` only on success; on failure the partial file
/// is removed. One left by an interrupted conversion is overwritten.
///
/// # Errors
///
/// Fails if `output` exists at the start or at the end, on anything [`validate`] refuses, if another
/// conversion to `output` is running, if the disk has no room for the whole pack, on a bad expert scale
/// or n-gram value, or on an I/O error.
pub fn convert(params: ConvertParams<'_>) -> Result<ConvertReport, Error> {
    run(params, &Plan::qwen4())
}

/// Refuses an output path that is taken, even by a dangling symbolic link.
fn ensure_absent(output: &Path) -> Result<(), Error> {
    match output.symlink_metadata() {
        Ok(_) => Err(Error::OutputExists(output.to_path_buf())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(io_error(output)(error)),
    }
}

/// Finds the free bytes of the filesystem that holds a file. Tests replace [`free_bytes`].
type FreeBytes<'a> = &'a dyn Fn(&File) -> std::io::Result<u64>;

/// Converts with a given plan.
fn run(params: ConvertParams<'_>, plan: &Plan) -> Result<ConvertReport, Error> {
    run_with(params, (plan, &free_bytes))
}

/// Converts with a given plan and way to find the free space.
fn run_with(
    params: ConvertParams<'_>,
    (plan, free_bytes): (&Plan, FreeBytes<'_>),
) -> Result<ConvertReport, Error> {
    let started = Instant::now();
    let ConvertParams {
        dirs,
        output,
        model,
        progress,
    } = params;
    ensure_absent(output)?;
    progress(&Progress {
        stage: Stage::Validating,
        bytes_done: 0,
        bytes_total: 0,
    });
    let sources = Sources::open(dirs)?;
    let validated = validate_sources(&sources, plan)?;
    let needed = sources.pack_bytes((plan, model))?;
    // From here on, every return removes the partial file by dropping it, and only then unlocks it.
    let partial = PartialFile::claim(output)?;
    // Another conversion may have finished between the check above and the lock.
    ensure_absent(output)?;
    let reclaimable = partial.reclaimable_bytes()?;
    let free = free_bytes(partial.file()).map_err(io_error(partial.path()))?;
    if free.saturating_add(reclaimable) < needed {
        return Err(Error::NoSpace {
            path: output.to_path_buf(),
            needed,
            free,
            reclaimable,
        });
    }

    // The clone shares the lock, which lasts until both are closed.
    let file = partial
        .file()
        .try_clone()
        .map_err(io_error(partial.path()))?;
    let bytes_total = sources.source_bytes(plan);
    let copier = Copier {
        sources: &sources,
        writer: PackWriter::new(partial.path(), file)?,
        buffer: vec![0; STREAM_BYTES],
        scanner: ValueScanner::new(),
        model,
        progress,
        bytes_done: 0,
        bytes_total,
    };
    let (finished, scan) = copier.copy_all((plan, validated))?;
    partial.publish(output)?;
    sync_parent(output)?;
    Ok(ConvertReport {
        scan,
        file_bytes: finished.file_bytes,
        source_bytes: bytes_total,
        validated,
        sections: finished.sections,
        elapsed: started.elapsed(),
    })
}

/// Flushes a file's directory entry to disk, so a finished rename survives a crash.
fn sync_parent(path: &Path) -> Result<(), Error> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    let parent = parent.unwrap_or_else(|| Path::new("."));
    gravel_sys::file::sync_directory(parent).map_err(io_error(parent))
}

/// Streams tensors from the checkpoints to the pack through one buffer.
struct Copier<'a, 'b> {
    /// The checkpoints.
    sources: &'a Sources<'a>,
    /// The output.
    writer: PackWriter,
    /// The one buffer used for all tensor data.
    buffer: Vec<u8>,
    /// What has been seen of the expert scales and n-gram values.
    scanner: ValueScanner,
    /// The model's name.
    model: &'b ModelName,
    /// The caller's callback.
    progress: &'b mut dyn FnMut(&Progress),
    /// Source bytes copied so far.
    bytes_done: u64,
    /// Source bytes to copy in total.
    bytes_total: u64,
}

impl Copier<'_, '_> {
    /// Writes every section and finishes the pack.
    fn copy_all(
        mut self,
        (plan, validated): (&Plan, ValidationRecord),
    ) -> Result<(FinishedPack, ValueScan), Error> {
        self.copy_experts(plan)?;
        self.copy_ngram(plan)?;
        let scan = self.scanner.scan();
        scan.ensure_clean()?;
        let qwen = &self.sources.qwen;
        self.copy_named((qwen, SectionKind::Dense, &plan.dense))?;
        self.copy_named((qwen, SectionKind::Mtp, &plan.mtp))?;
        self.copy_named((qwen, SectionKind::Vision, &plan.vision))?;
        let dflash = &self.sources.dflash;
        self.copy_named((dflash, SectionKind::Dflash, &plan.dflash))?;
        self.copy_blobs(&plan.blobs)?;
        self.report(Stage::Finishing);
        Ok((self.writer.finish(validated)?, scan))
    }

    /// Reports progress.
    fn report(&mut self, stage: Stage) {
        (self.progress)(&Progress {
            stage,
            bytes_done: self.bytes_done,
            bytes_total: self.bytes_total,
        });
    }

    /// Writes the routed experts: one fixed-stride blob each, in layer-then-expert order.
    fn copy_experts(&mut self, plan: &Plan) -> Result<(), Error> {
        let kind = SectionKind::Experts;
        self.writer.begin_section(kind)?;
        for layer in 0..plan.layers {
            for expert in 0..plan.experts_per_layer {
                self.fill_expert_blob((layer, expert))?;
                let values =
                    &self.buffer[EXPERT_VALUES_OFFSET..EXPERT_VALUES_OFFSET + EXPERT_VALUES_BYTES];
                self.scanner.add_expert(((layer, expert), values));
                self.writer.write(&self.buffer[..EXPERT_STRIDE])?;
                let payload = crate::pack::EXPERT_PAYLOAD_BYTES + crate::pack::EXPERT_SCALARS_BYTES;
                self.bytes_done += payload as u64;
                self.report(Stage::Copying(kind));
            }
        }

        self.writer.end_section()
    }

    /// Assembles one expert's blob at the start of the buffer.
    fn fill_expert_blob(&mut self, (layer, expert): (usize, usize)) -> Result<(), Error> {
        let qwen = &self.sources.qwen;
        let blob = &mut self.buffer[..EXPERT_STRIDE];
        blob.fill(0);
        for projection in Projection::ALL {
            let codes = projection.codes_offset();
            let name = expert_name((layer, expert, projection, "weight"));
            qwen.read((
                &name,
                &mut blob[codes..codes + crate::pack::EXPERT_CODES_BYTES],
            ))?;
        }

        read_expert_values((qwen, layer, expert), blob)
    }

    /// Writes the n-gram shards as one array, then the scale as its own section.
    fn copy_ngram(&mut self, plan: &Plan) -> Result<(), Error> {
        let kind = SectionKind::NgramTable;
        let qwen = &self.sources.qwen;
        self.writer.begin_section(kind)?;
        for shard in 0..plan.ngram_shards {
            let bytes = plan.ngram_shard_rows * NGRAM_ROW_BYTES;
            self.stream((qwen, kind, &ngram_shard_name(shard), bytes))?;
        }

        self.writer.end_section()?;
        let kind = SectionKind::NgramScale;
        self.writer.begin_section(kind)?;
        self.stream((qwen, kind, &ngram_scale_name(), NGRAM_SCALE_BYTES))?;
        self.writer.end_section()
    }

    /// Writes a section of named tensors.
    fn copy_named(
        &mut self,
        (source, kind, tensors): (&SafetensorsIndex, SectionKind, &[Expected]),
    ) -> Result<(), Error> {
        self.writer.begin_section(kind)?;
        for tensor in tensors {
            self.writer.begin_tensor(tensor.spec())?;
            let bytes = usize::try_from(tensor.byte_len()).unwrap_or(usize::MAX);
            self.stream((source, kind, &tensor.name, bytes))?;
        }

        self.writer.end_section()
    }

    /// Streams one tensor to the pack in chunks.
    fn stream(
        &mut self,
        (source, kind, name, bytes): (&SafetensorsIndex, SectionKind, &str, usize),
    ) -> Result<(), Error> {
        let mut position = 0;
        while position < bytes {
            let take = STREAM_BYTES.min(bytes - position);
            source.read_range((name, position, &mut self.buffer[..take]))?;
            self.writer.write(&self.buffer[..take])?;
            match (kind, self.buffer[..take].first_chunk::<4>()) {
                (SectionKind::NgramTable, _) => self.scanner.add_ngram(&self.buffer[..take]),
                (SectionKind::NgramScale, Some(scale)) => {
                    self.scanner.add_ngram_scale(f32::from_le_bytes(*scale));
                }
                _ => {}
            }

            position += take;
            self.bytes_done += take as u64;
            self.report(Stage::Copying(kind));
        }

        Ok(())
    }

    /// Writes the opaque files as named `U8` tensors.
    fn copy_blobs(&mut self, blobs: &[Blob]) -> Result<(), Error> {
        let kind = SectionKind::Blobs;
        self.writer.begin_section(kind)?;
        for blob in blobs {
            let path = self.sources.blob_path(blob);
            let bytes = std::fs::read(&path).map_err(io_error(&path))?;
            self.writer.begin_tensor(TensorSpec {
                name: &blob.name,
                dtype: Dtype::U8,
                shape: &[bytes.len()],
            })?;
            self.writer.write(&bytes)?;
            self.bytes_done += bytes.len() as u64;
            self.report(Stage::Copying(kind));
        }

        let name = self.model.to_json();
        self.writer.begin_tensor(model_spec(&[name.len()]))?;
        self.writer.write(&name)?;
        self.writer.end_section()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::{CHECKPOINT_TENSORS, DFLASH_TENSORS, MANIFEST_DIGEST, Pack};
    use crate::safetensors::test_support::{RawTensor, TestDir, write_file};
    use serde_json::json;

    /// The name the tests' packs get.
    fn test_name() -> ModelName {
        ModelName::new(("test-model", "Tests")).unwrap()
    }

    /// A plan small enough for tests: two layers of two experts, two shards and few named tensors.
    fn small_plan() -> Plan {
        let mut dense = vec![bf16("lm_head.weight", &[3, 2])];
        dense.extend(ple_buffers());
        Plan {
            layers: 2,
            experts_per_layer: 2,
            ngram_shards: 2,
            ngram_shard_rows: 40,
            dense,
            mtp: vec![bf16("mtp.fc_hidden.weight", &[2, 2])],
            vision: vec![bf16("model.visual.pos_embed.weight", &[5000])],
            dflash: vec![bf16("norm.weight", &[4])],
            blobs: blob_list(),
        }
    }

    /// Deterministic bytes that differ between tensors.
    fn fill_bytes(name: &str, len: usize) -> Vec<u8> {
        let mut hasher = Xxh64::new();
        hasher.update(name.as_bytes());
        let seed = hasher.digest().to_le_bytes()[0];
        (0..len)
            .map(|index| seed.wrapping_add(index.to_le_bytes()[0].wrapping_mul(31)))
            .collect()
    }

    /// The bytes of one expected tensor, using the real values where validation reads them.
    fn tensor_bytes(tensor: &Expected) -> Vec<u8> {
        let [multipliers, offsets, sizes] = ple_buffers();
        let words: Option<Vec<u64>> = match tensor.name.as_str() {
            name if name == multipliers.name => Some(NGRAM_MULTIPLIERS.to_vec()),
            name if name == sizes.name => Some(NGRAM_HEAD_SIZES.to_vec()),
            name if name == offsets.name => Some(
                NGRAM_HEAD_SIZES
                    .iter()
                    .scan(0, |sum, &size| {
                        let offset = *sum;
                        *sum += size;
                        Some(offset)
                    })
                    .collect(),
            ),
            _ => None,
        };
        if let Some(words) = words {
            return words.iter().flat_map(|word| word.to_le_bytes()).collect();
        }

        if tensor.name == ngram_scale_name() {
            return 0.25f32.to_le_bytes().to_vec();
        }

        if tensor.name.ends_with(SCALAR_SUFFIXES[0]) || tensor.name.ends_with(SCALAR_SUFFIXES[1]) {
            return 1.5f32.to_le_bytes().to_vec();
        }

        let mut bytes = fill_bytes(&tensor.name, usize::try_from(tensor.byte_len()).unwrap());
        if tensor.name.ends_with(".weight_scale") {
            for byte in &mut bytes {
                *byte %= 0x7f;
            }
        }

        if tensor.name.contains(".shard_") {
            for byte in bytes
                .iter_mut()
                .filter(|byte| crate::nvfp4::is_e4m3_nan(**byte))
            {
                *byte = 0;
            }
        }

        bytes
    }

    /// Turns expected tensors into raw ones.
    fn raw(tensors: &[Expected]) -> Vec<RawTensor> {
        tensors
            .iter()
            .map(|t| {
                (
                    t.name.clone(),
                    t.dtype.name(),
                    t.shape.clone(),
                    tensor_bytes(t),
                )
            })
            .collect()
    }

    /// Two checkpoint directories and an output path.
    struct Fixture {
        /// The directory owning everything.
        dir: TestDir,
        /// The NVFP4 tensors, which tests may edit before writing.
        tensors: Vec<RawTensor>,
        /// The `DFlash` 2 tensors.
        dflash: Vec<RawTensor>,
        /// The plan.
        plan: Plan,
    }

    impl Fixture {
        /// A fixture for a valid checkpoint.
        fn new(label: &str) -> Self {
            let plan = small_plan();
            Self {
                dir: TestDir::new(label),
                tensors: raw(&plan.checkpoint_tensors()),
                dflash: raw(&plan.dflash),
                plan,
            }
        }

        /// Replaces one tensor's description, with bytes to match.
        fn replace(&mut self, (name, dtype, shape): (&str, &'static str, Vec<usize>)) {
            let tensor = self
                .tensors
                .iter_mut()
                .find(|tensor| tensor.0 == name)
                .unwrap();
            let elements: usize = shape.iter().product();
            let size = Dtype::parse(dtype).unwrap().size();
            *tensor = (name.to_owned(), dtype, shape, vec![0; elements * size]);
        }

        /// The NVFP4 directory.
        fn qwen_dir(&self) -> PathBuf {
            self.dir.0.join("qwen")
        }

        /// The `DFlash` 2 directory.
        fn dflash_dir(&self) -> PathBuf {
            self.dir.0.join("dflash")
        }

        /// The output path.
        fn output(&self) -> PathBuf {
            self.dir.0.join("out.gravel")
        }

        /// Writes the checkpoints, sharding the NVFP4 one in two.
        fn write(&self) {
            let (qwen, dflash) = (self.qwen_dir(), self.dflash_dir());
            for path in [qwen.join("tokenizer-compat"), dflash.clone()] {
                std::fs::create_dir_all(path).unwrap();
            }

            let (first, second) = self.tensors.split_at(self.tensors.len() / 2);
            let shards = [("a.safetensors", first), ("b.safetensors", second)];
            let mut map = serde_json::Map::new();
            for (file, tensors) in shards {
                write_file(&qwen.join(file), tensors);
                for tensor in tensors {
                    map.insert(tensor.0.clone(), json!(file));
                }
            }

            let index = json!({"weight_map": map}).to_string();
            std::fs::write(qwen.join("model.safetensors.index.json"), index).unwrap();
            write_file(&dflash.join("model.safetensors"), &self.dflash);
            for file in QWEN_BLOBS {
                std::fs::write(qwen.join(file), file).unwrap();
            }

            for file in DFLASH_BLOBS {
                std::fs::write(dflash.join(file), format!("dflash {file}")).unwrap();
            }

            let layer_types: Vec<&str> = (0..LAYERS)
                .map(|layer| {
                    if (layer + 1).is_multiple_of(QSA_INTERVAL) {
                        "full_attention"
                    } else {
                        "linear_attention"
                    }
                })
                .collect();
            let config = json!({"text_config": {
                "hidden_size": HIDDEN,
                "num_hidden_layers": LAYERS,
                "hc_count": HC_STREAMS,
                "vocab_size": VOCAB,
                "eos_token_id": EOS_TOKEN,
                "num_experts": EXPERTS_PER_LAYER,
                "num_experts_per_tok": EXPERTS_PER_TOKEN,
                "moe_intermediate_size": EXPERT_INTERMEDIATE,
                "split_ngram_parts": NGRAM_SHARDS,
                "layer_types": layer_types,
            }});
            std::fs::write(qwen.join("config.json"), config.to_string()).unwrap();
            let config = json!({
                "hidden_size": HIDDEN,
                "vocab_size": VOCAB,
                "num_hidden_layers": DFLASH_LAYERS,
            });
            std::fs::write(dflash.join("config.json"), config.to_string()).unwrap();
        }

        /// The temporary file's path.
        fn partial(&self) -> PathBuf {
            self.dir.0.join("out.gravel.partial")
        }

        /// The predicted size of the pack, from checkpoints already written.
        fn pack_bytes(&self) -> u64 {
            let (qwen, dflash) = (self.qwen_dir(), self.dflash_dir());
            let sources = Sources::open(CheckpointDirs {
                checkpoint: &qwen,
                dflash: &dflash,
            });
            sources
                .unwrap()
                .pack_bytes((&self.plan, &test_name()))
                .unwrap()
        }

        /// Asserts that the output is a pack with correct checksums.
        fn assert_valid_output(&self) {
            let pack = Pack::open_shaped((&self.output(), self.plan.pack_shape())).unwrap();
            pack.verify(&mut |_| {}).unwrap();
        }

        /// Writes the checkpoints and converts them.
        fn convert(&self) -> Result<ConvertReport, Error> {
            self.write();
            self.convert_with((&free_bytes, &mut |_| {}))
        }

        /// Converts checkpoints already written, with a given free space and progress callback.
        fn convert_with(
            &self,
            (free_bytes, progress): (FreeBytes<'_>, &mut dyn FnMut(&Progress)),
        ) -> Result<ConvertReport, Error> {
            let (qwen, dflash, output) = (self.qwen_dir(), self.dflash_dir(), self.output());
            let model = test_name();
            let params = ConvertParams {
                dirs: CheckpointDirs {
                    checkpoint: &qwen,
                    dflash: &dflash,
                },
                output: &output,
                model: &model,
                progress,
            };
            run_with(params, (&self.plan, free_bytes))
        }

        /// Asserts that a conversion was refused, left nothing behind, and said `needle`.
        fn assert_refused(&self, needle: &str) {
            let error = self.convert().unwrap_err().to_string();
            assert!(error.contains(needle), "wanted {needle} in: {error}");
            self.assert_no_output();
        }

        /// Asserts that neither the pack nor its temporary file exists.
        fn assert_no_output(&self) {
            assert!(!self.output().exists());
            assert!(!self.partial().exists());
        }
    }

    mod plan_qwen4 {
        use super::*;

        #[test]
        fn expects_exactly_the_checkpoints_tensor_counts() {
            let plan = Plan::qwen4();
            assert_eq!(plan.expert_tensors().len(), 10_240 * 3 * 4);
            assert_eq!(plan.ngram_tensors().len(), 128 + 1);
            assert_eq!(plan.checkpoint_tensors().len() as u64, CHECKPOINT_TENSORS);
            assert_eq!(plan.dflash.len() as u64, DFLASH_TENSORS);
            assert_eq!(CHECKPOINT_TENSORS, 124_267);
            assert_eq!(DFLASH_TENSORS, 81);
        }

        #[test]
        fn expects_exactly_the_checkpoints_total_bytes() {
            let plan = Plan::qwen4();
            let total: u64 = plan
                .checkpoint_tensors()
                .iter()
                .map(Expected::byte_len)
                .sum();
            assert_eq!(total, 46_861_194_748, "the index's metadata.total_size");
        }

        #[test]
        fn has_no_duplicate_names() {
            let plan = Plan::qwen4();
            let tensors = plan.checkpoint_tensors();
            let names: std::collections::HashSet<&str> =
                tensors.iter().map(|tensor| tensor.name.as_str()).collect();
            assert_eq!(names.len(), tensors.len());
        }

        #[test]
        fn records_the_pinned_manifest_digest() {
            assert_eq!(Plan::qwen4().record().manifest_digest, MANIFEST_DIGEST);
        }
    }

    mod convert_small {
        use super::*;

        #[test]
        fn stores_the_model_name() {
            let fixture = Fixture::new("convert-name");
            fixture.convert().unwrap();
            let pack = Pack::open_shaped((&fixture.output(), fixture.plan.pack_shape())).unwrap();
            assert_eq!((pack.version(), pack.model_name()), (2, &test_name()));
            let blob = pack.tensor((SectionKind::Blobs, MODEL_BLOB)).unwrap();
            let mut bytes = vec![0; usize::try_from(blob.range.length).unwrap()];
            pack.read((blob.range.offset, &mut bytes)).unwrap();
            assert_eq!(bytes, test_name().to_json());
        }

        #[test]
        fn round_trips_every_part_of_the_pack() {
            let fixture = Fixture::new("convert-round-trip");
            let report = fixture.convert().unwrap();
            let output = fixture.output();
            assert!(!fixture.dir.0.join("out.gravel.partial").exists());
            assert_eq!(std::fs::metadata(&output).unwrap().len(), report.file_bytes);
            let pack = Pack::open_shaped((&output, fixture.plan.pack_shape())).unwrap();
            pack.verify(&mut |_| {}).unwrap();
            assert_eq!(pack.validated(), report.validated);
            let tensor_of = |name: &str| {
                fixture
                    .tensors
                    .iter()
                    .find(|tensor| tensor.0 == name)
                    .unwrap()
                    .3
                    .clone()
            };
            for (layer, expert) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let location = pack.expert((layer, expert)).unwrap();
                for projection in Projection::ALL {
                    let mut codes = vec![0; crate::pack::EXPERT_CODES_BYTES];
                    pack.read((location.codes(projection).offset, &mut codes))
                        .unwrap();
                    let name = expert_name((layer, expert, projection, "weight"));
                    assert_eq!(codes, tensor_of(&name), "{name}");
                    let mut scales = vec![0; crate::pack::EXPERT_SCALES_BYTES];
                    pack.read((location.scales(projection).offset, &mut scales))
                        .unwrap();
                    let name = expert_name((layer, expert, projection, "weight_scale"));
                    assert_eq!(scales, tensor_of(&name), "{name}");
                }

                let scalars = pack.expert_scalars(location).unwrap();
                let name = expert_name((layer, expert, Projection::Down, "input_scale"));
                let bytes = tensor_of(&name);
                assert_eq!(scalars.down.input_scale.to_le_bytes().to_vec(), bytes);
            }

            let table = pack.ngram();
            assert_eq!(table.rows, 80);
            assert!((table.scale - 0.25).abs() < f32::EPSILON);
            let mut row = [0u8; NGRAM_ROW_BYTES];
            pack.read((table.row_offset(40).unwrap(), &mut row))
                .unwrap();
            assert_eq!(row[..], tensor_of(&ngram_shard_name(1))[..NGRAM_ROW_BYTES]);
            let location = pack.tensor((SectionKind::Vision, "model.visual.pos_embed.weight"));
            let location = location.unwrap();
            assert_eq!(location.shape, [5000]);
            let mut bytes = vec![0; 10_000];
            pack.read((location.range.offset, &mut bytes)).unwrap();
            assert_eq!(bytes, tensor_of("model.visual.pos_embed.weight"));
            let blob = pack
                .tensor((SectionKind::Blobs, "dflash2/LICENSE"))
                .unwrap();
            let mut bytes = vec![0; usize::try_from(blob.range.length).unwrap()];
            pack.read((blob.range.offset, &mut bytes)).unwrap();
            assert_eq!(bytes, b"dflash LICENSE");
        }

        #[test]
        fn reports_monotonic_progress_ending_at_the_total() {
            let fixture = Fixture::new("convert-progress");
            fixture.write();
            let (qwen, dflash, output) =
                (fixture.qwen_dir(), fixture.dflash_dir(), fixture.output());
            let mut reports = Vec::new();
            let model = test_name();
            let params = ConvertParams {
                dirs: CheckpointDirs {
                    checkpoint: &qwen,
                    dflash: &dflash,
                },
                output: &output,
                model: &model,
                progress: &mut |progress| reports.push(*progress),
            };
            run(params, &fixture.plan).unwrap();
            assert_eq!(reports[0].stage, Stage::Validating);
            let last = reports.last().unwrap();
            assert_eq!(last.stage, Stage::Finishing);
            assert_eq!(last.bytes_done, last.bytes_total);
            assert!(
                reports
                    .windows(2)
                    .all(|pair| pair[0].bytes_done <= pair[1].bytes_done)
            );
        }

        #[test]
        fn refuses_an_existing_output_and_leaves_it_alone() {
            let fixture = Fixture::new("convert-exists");
            std::fs::write(fixture.output(), b"precious").unwrap();
            let error = fixture.convert().unwrap_err();
            assert!(matches!(error, Error::OutputExists(_)));
            assert_eq!(std::fs::read(fixture.output()).unwrap(), b"precious");
        }

        #[test]
        fn removes_the_temporary_file_when_copying_fails() {
            let fixture = Fixture::new("convert-midway");
            fixture.write();
            let (qwen, dflash, output) =
                (fixture.qwen_dir(), fixture.dflash_dir(), fixture.output());
            let doomed = qwen.join("tiktoken.model");
            let partial = fixture.dir.0.join("out.gravel.partial");
            let mut partial_seen = false;
            let model = test_name();
            let params = ConvertParams {
                dirs: CheckpointDirs {
                    checkpoint: &qwen,
                    dflash: &dflash,
                },
                output: &output,
                model: &model,
                progress: &mut |progress| {
                    if let Stage::Copying(SectionKind::Experts) = progress.stage {
                        partial_seen = partial.exists();
                        drop(std::fs::remove_file(&doomed));
                    }
                },
            };
            let error = run(params, &fixture.plan).unwrap_err().to_string();
            assert!(error.contains("tiktoken.model"), "{error}");
            assert!(partial_seen);
            fixture.assert_no_output();
        }
    }

    mod space {
        use super::*;

        #[test]
        fn predicts_the_exact_size_of_the_pack() {
            let fixture = Fixture::new("space-exact");
            let report = fixture.convert().unwrap();
            assert_eq!(fixture.pack_bytes(), report.file_bytes);
        }

        #[test]
        fn predicts_the_exact_size_when_the_directory_spans_pages() {
            let mut fixture = Fixture::new("space-directory");
            for index in 0..150 {
                let name = format!("model.visual.extra.{index}.weight");
                fixture.plan.vision.push(bf16(&name, &[index + 1, 3]));
            }

            fixture.tensors = raw(&fixture.plan.checkpoint_tensors());
            let report = fixture.convert().unwrap();
            let directory = report.sections.last().unwrap();
            assert!(directory.length > crate::pack::PAGE_BYTES);
            assert_eq!(fixture.pack_bytes(), report.file_bytes);
        }

        #[test]
        fn refuses_one_byte_too_few_with_the_numbers_and_leaves_nothing() {
            let fixture = Fixture::new("space-short");
            fixture.write();
            let needed = fixture.pack_bytes();
            let free = needed - 1;
            let result = fixture.convert_with((&|_| Ok(free), &mut |progress| {
                assert_eq!(progress.stage, Stage::Validating, "nothing is copied");
            }));
            let error = result.unwrap_err().to_string();
            for part in [
                format!("needs {}", gravel_metrics::units::bytes(needed)),
                format!("has {} available", gravel_metrics::units::bytes(free)),
                ", 1 B short".to_owned(),
                fixture.output().display().to_string(),
            ] {
                assert!(error.contains(&part), "wanted {part} in: {error}");
            }

            fixture.assert_no_output();
        }

        #[test]
        fn accepts_exactly_enough() {
            let fixture = Fixture::new("space-enough");
            fixture.write();
            let needed = fixture.pack_bytes();
            let report = fixture.convert_with((&|_| Ok(needed), &mut |_| {}));
            assert_eq!(report.unwrap().file_bytes, needed);
        }

        #[test]
        fn counts_a_stale_partial_file_as_available_and_overwrites_it() {
            let fixture = Fixture::new("space-stale");
            fixture.write();
            let needed = fixture.pack_bytes();
            let stale = vec![0xaa; usize::try_from(needed).unwrap() + 12_345];
            std::fs::write(fixture.partial(), &stale).unwrap();
            let free = |file: &File| {
                assert_eq!(file.metadata()?.len(), stale.len() as u64, "still intact");
                Ok(0)
            };
            let report = fixture.convert_with((&free, &mut |_| {})).unwrap();
            assert_eq!(report.file_bytes, needed);
            fixture.assert_valid_output();
            assert!(!fixture.partial().exists());
        }

        #[test]
        #[cfg_attr(
            windows,
            ignore = "needs a sparse file from set_len, which NTFS allocates, and the removal of a file still open"
        )]
        fn counts_only_the_blocks_a_stale_partial_file_has() {
            let fixture = Fixture::new("space-sparse");
            fixture.write();
            let sparse = File::create(fixture.partial()).unwrap();
            sparse.set_len(fixture.pack_bytes() * 2).unwrap();
            let error = fixture.convert_with((&|_| Ok(0), &mut |_| {})).unwrap_err();
            assert!(matches!(error, Error::NoSpace { .. }), "{error}");
            fixture.assert_no_output();
        }
    }

    mod concurrent {
        use super::*;

        /// Plenty of free space.
        const PLENTY: FreeBytes<'static> = &|_| Ok(u64::MAX);

        #[test]
        fn refuses_a_second_conversion_while_the_first_one_finishes() {
            let fixture = Fixture::new("concurrent-second");
            fixture.write();
            let mut refused = 0;
            let report = fixture.convert_with((PLENTY, &mut |progress| {
                let due = matches!(
                    progress.stage,
                    Stage::Copying(SectionKind::Mtp) | Stage::Finishing
                );
                if !due {
                    return;
                }

                let before = std::fs::metadata(fixture.partial()).unwrap().len();
                let error = fixture.convert_with((PLENTY, &mut |_| {})).unwrap_err();
                assert!(matches!(error, Error::ConversionRunning(_)), "{error}");
                let after = std::fs::metadata(fixture.partial()).unwrap().len();
                assert_eq!(before, after);
                refused += 1;
            }));
            assert_eq!(report.unwrap().file_bytes, fixture.pack_bytes());
            assert_eq!(refused, 2);
            fixture.assert_valid_output();
        }

        #[test]
        fn refuses_when_the_other_conversion_finished_during_validation() {
            let fixture = Fixture::new("concurrent-finished");
            fixture.write();
            let result = fixture.convert_with((PLENTY, &mut |progress| {
                assert_eq!(progress.stage, Stage::Validating, "nothing is copied");
                fixture.convert_with((PLENTY, &mut |_| {})).unwrap();
            }));
            assert!(matches!(result, Err(Error::OutputExists(_))));
            assert!(!fixture.partial().exists());
            fixture.assert_valid_output();
        }

        #[test]
        fn releases_the_lock_after_success_and_after_failure() {
            let fixture = Fixture::new("concurrent-release");
            fixture.write();
            fixture.convert_with((PLENTY, &mut |_| {})).unwrap();
            File::open(fixture.output()).unwrap().try_lock().unwrap();
            std::fs::remove_file(fixture.output()).unwrap();

            let mut held = None;
            let doomed = fixture.qwen_dir().join("tiktoken.model");
            let result = fixture.convert_with((PLENTY, &mut |progress| {
                if progress.stage == Stage::Copying(SectionKind::Mtp) {
                    held = Some(File::open(fixture.partial()).unwrap());
                    std::fs::remove_file(&doomed).unwrap();
                }
            }));
            assert!(result.is_err());
            held.unwrap().try_lock().unwrap();
            fixture.assert_no_output();
            std::fs::write(&doomed, b"back").unwrap();
            fixture.convert_with((PLENTY, &mut |_| {})).unwrap();
        }

        #[test]
        fn keeps_an_output_that_appears_during_the_conversion() {
            let fixture = Fixture::new("concurrent-output");
            fixture.write();
            let result = fixture.convert_with((PLENTY, &mut |progress| {
                if progress.stage == Stage::Finishing {
                    std::fs::write(fixture.output(), b"precious").unwrap();
                }
            }));
            assert!(matches!(result, Err(Error::OutputExists(_))));
            assert_eq!(std::fs::read(fixture.output()).unwrap(), b"precious");
            assert!(!fixture.partial().exists());
        }
    }

    mod refusals {
        use super::*;

        /// The first expert code tensor in the small plan.
        fn code_name() -> String {
            expert_name((0, 0, Projection::Gate, "weight"))
        }

        #[test]
        fn refuses_a_wrong_shape() {
            let mut fixture = Fixture::new("refuse-shape");
            fixture.replace((&code_name(), "U8", vec![512, 512]));
            fixture.assert_refused("expected U8 [512, 1024], found U8 [512, 512]");
        }

        #[test]
        fn accepts_a_scalar_ngram_scale() {
            let mut fixture = Fixture::new("scalar-scale");
            fixture.replace((&ngram_scale_name(), "F32", Vec::new()));
            let name = ngram_scale_name();
            let tensor = fixture
                .tensors
                .iter_mut()
                .find(|tensor| tensor.0 == name)
                .unwrap();
            tensor.3 = 0.25f32.to_le_bytes().to_vec();
            fixture.convert().unwrap();
            fixture.assert_valid_output();
        }

        #[test]
        fn refuses_an_ngram_scale_of_two_values() {
            let mut fixture = Fixture::new("scale-two");
            fixture.replace((&ngram_scale_name(), "F32", vec![2]));
            fixture.assert_refused("expected F32 [1], found F32 [2]");
        }

        #[test]
        fn refuses_a_scalar_code_tensor() {
            let mut fixture = Fixture::new("scalar-code");
            fixture.replace((&code_name(), "U8", Vec::new()));
            fixture.assert_refused("expected U8 [512, 1024], found U8 []");
        }

        #[test]
        fn refuses_a_wrong_dtype() {
            let mut fixture = Fixture::new("refuse-dtype");
            fixture.replace((&code_name(), "I8", vec![512, 1024]));
            fixture.assert_refused("expected U8 [512, 1024], found I8 [512, 1024]");
        }

        #[test]
        fn refuses_a_missing_tensor() {
            let mut fixture = Fixture::new("refuse-missing");
            let name = expert_name((1, 1, Projection::Down, "input_scale"));
            fixture.tensors.retain(|tensor| tensor.0 != name);
            fixture.assert_refused(&format!("{name}: expected F32 [], found nothing (missing)"));
        }

        #[test]
        fn refuses_an_extra_tensor() {
            let mut fixture = Fixture::new("refuse-extra");
            fixture
                .tensors
                .push(("surprise.weight".to_owned(), "BF16", vec![1], vec![0, 0]));
            fixture
                .assert_refused("surprise.weight: expected nothing (unexpected), found BF16 [1]");
        }

        #[test]
        fn refuses_an_extra_dflash_tensor() {
            let mut fixture = Fixture::new("refuse-extra-dflash");
            fixture
                .dflash
                .push(("surprise".to_owned(), "BF16", vec![1], vec![0, 0]));
            fixture.assert_refused("surprise: expected nothing (unexpected)");
        }

        #[test]
        fn refuses_a_short_ngram_table() {
            let mut fixture = Fixture::new("refuse-rows");
            fixture.replace((&ngram_shard_name(1), "F8_E4M3", vec![39, 128]));
            fixture.assert_refused("expected 80 rows in total, found 79");
        }

        #[test]
        fn refuses_wrong_ngram_multipliers() {
            let mut fixture = Fixture::new("refuse-multipliers");
            let name = ple_embedding_name("layer_multipliers");
            let tensor = fixture
                .tensors
                .iter_mut()
                .find(|tensor| tensor.0 == name)
                .unwrap();
            tensor.3[0] ^= 1;
            fixture.assert_refused("layer_multipliers: expected values");
        }

        #[test]
        fn refuses_wrong_ngram_head_sizes() {
            let mut fixture = Fixture::new("refuse-sizes");
            let name = ple_embedding_name("ngram_heads_vocab_sizes");
            let tensor = fixture
                .tensors
                .iter_mut()
                .find(|tensor| tensor.0 == name)
                .unwrap();
            tensor.3[8] ^= 1;
            fixture.assert_refused("ngram_heads_vocab_sizes: expected values");
        }

        #[test]
        fn refuses_wrong_ngram_head_offsets() {
            let mut fixture = Fixture::new("refuse-offsets");
            let name = ple_embedding_name("ngram_heads_offsets");
            let tensor = fixture
                .tensors
                .iter_mut()
                .find(|tensor| tensor.0 == name)
                .unwrap();
            tensor.3[8] ^= 1;
            fixture.assert_refused("ngram_heads_offsets: expected values");
        }

        #[test]
        fn refuses_a_zero_ngram_scale() {
            let mut fixture = Fixture::new("refuse-scale");
            let name = ngram_scale_name();
            let tensor = fixture
                .tensors
                .iter_mut()
                .find(|tensor| tensor.0 == name)
                .unwrap();
            tensor.3 = 0f32.to_le_bytes().to_vec();
            fixture.assert_refused("expected a finite positive scale, found 0");
        }

        #[test]
        fn refuses_a_missing_blob() {
            let fixture = Fixture::new("refuse-blob");
            fixture.write();
            std::fs::remove_file(fixture.qwen_dir().join("tiktoken.model")).unwrap();
            let (qwen, dflash) = (fixture.qwen_dir(), fixture.dflash_dir());
            let sources = Sources::open(CheckpointDirs {
                checkpoint: &qwen,
                dflash: &dflash,
            })
            .unwrap();
            let error = validate_sources(&sources, &fixture.plan)
                .unwrap_err()
                .to_string();
            assert!(error.contains("tiktoken.model"), "{error}");
        }

        #[test]
        fn reports_all_problems_at_once_up_to_the_cap() {
            let mut fixture = Fixture::new("refuse-many");
            let extras = (0..200).map(|index| (format!("x{index}"), "U8", vec![1], vec![0]));
            fixture.tensors.extend(extras);
            fixture.replace((&code_name(), "I8", vec![512, 1024]));
            fixture.write();
            let (qwen, dflash) = (fixture.qwen_dir(), fixture.dflash_dir());
            let sources = Sources::open(CheckpointDirs {
                checkpoint: &qwen,
                dflash: &dflash,
            })
            .unwrap();
            let error = validate_sources(&sources, &fixture.plan).unwrap_err();
            let Error::Validation { total, problems } = &error else {
                panic!("{error}");
            };
            assert_eq!(*total, 201);
            assert_eq!(problems.len(), MAX_REPORTED_PROBLEMS);
            assert!(problems.iter().any(|problem| problem.contains("found I8")));
            assert!(
                problems
                    .iter()
                    .any(|problem| problem.contains("unexpected"))
            );
            assert!(error.to_string().contains("201 problem(s), showing 64"));
        }
    }

    mod value_refusals {
        use super::*;

        /// A fixture with a tensor's bytes edited.
        fn with_edit(label: &str, (name, offset, bytes): (&str, usize, &[u8])) -> Fixture {
            let mut fixture = Fixture::new(label);
            let tensor = fixture
                .tensors
                .iter_mut()
                .find(|tensor| tensor.0 == name)
                .unwrap();
            tensor.3[offset..offset + bytes.len()].copy_from_slice(bytes);
            fixture
        }

        /// The name of a block-scale tensor in the small plan.
        fn scales_name() -> String {
            expert_name((1, 0, Projection::Down, "weight_scale"))
        }

        #[test]
        fn refuses_every_bad_block_scale_byte_and_leaves_no_output() {
            for bad in [0x7f, 0x80, 0xb8, 0xfe, 0xff] {
                let label = format!("value-scale-{bad}");
                let fixture = with_edit(&label, (&scales_name(), 9, &[bad]));
                fixture.assert_refused(&format!(
                    "layer 1 expert 0 down_proj weight_scale offset 9: expected 0x00..=0x7e, \
                     found byte {bad:#04x}"
                ));
            }
        }

        #[test]
        fn accepts_the_boundary_block_scales() {
            for good in [0x00, 0x7e] {
                let label = format!("value-boundary-{good}");
                let fixture = with_edit(&label, (&scales_name(), 9, &[good]));
                let report = fixture.convert().unwrap();
                assert!(report.scan.down.block_scales.count(good) >= 1);
                assert_eq!(report.scan.total_problems, 0);
                assert!(fixture.output().exists());
            }
        }

        #[test]
        fn refuses_every_bad_scalar_and_leaves_no_output() {
            for suffix in SCALAR_SUFFIXES {
                for bad in [0.0, -0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let name = expert_name((0, 1, Projection::Up, suffix));
                    let label = format!("value-scalar-{suffix}-{}", bad.to_bits());
                    let fixture = with_edit(&label, (&name, 0, &bad.to_le_bytes()));
                    fixture.assert_refused(&format!("layer 0 expert 1 up_proj {suffix}"));
                }
            }
        }

        #[test]
        fn refuses_ngram_nan_codes_and_leaves_no_output() {
            for bad in [0x7f, 0xff] {
                let label = format!("value-ngram-{bad}");
                let offset = NGRAM_ROW_BYTES + 5;
                let fixture = with_edit(&label, (&ngram_shard_name(1), offset, &[bad]));
                fixture.assert_refused(&format!(
                    "n-gram row 41 value 5: expected a number, found NaN code {bad:#04x}"
                ));
            }
        }

        #[test]
        fn accepts_negative_ngram_values() {
            let name = ngram_shard_name(0);
            let fixture = with_edit("value-ngram-negative", (&name, 0, &[0x80, 0xb8, 0xfe]));
            let report = fixture.convert().unwrap();
            assert!(report.scan.ngram.count(0xfe) >= 1);
            assert!(fixture.output().exists());
        }

        #[test]
        fn reports_every_kind_of_problem_at_once_with_the_total() {
            let mut fixture = with_edit("value-all", (&scales_name(), 0, &[0xff; 300]));
            let scalar = expert_name((0, 0, Projection::Gate, "input_scale"));
            let tensor = fixture
                .tensors
                .iter_mut()
                .find(|tensor| tensor.0 == scalar)
                .unwrap();
            tensor.3 = (-1f32).to_le_bytes().to_vec();
            let shard = ngram_shard_name(0);
            let tensor = fixture
                .tensors
                .iter_mut()
                .find(|tensor| tensor.0 == shard)
                .unwrap();
            tensor.3[0] = 0x7f;
            let error = fixture.convert().unwrap_err();
            let Error::Validation { total, problems } = &error else {
                panic!("{error}");
            };
            assert_eq!(*total, 302);
            assert!(problems.len() <= MAX_REPORTED_PROBLEMS);
            assert!(
                problems
                    .iter()
                    .any(|problem| problem.contains("weight_scale offset"))
            );
            assert!(
                problems
                    .iter()
                    .any(|problem| problem.contains("input_scale"))
            );
            assert!(
                problems
                    .iter()
                    .any(|problem| problem.contains("n-gram row 0 value 0"))
            );
            fixture.assert_no_output();
        }

        #[test]
        fn keeps_the_fast_validation_from_reading_the_values() {
            let fixture = with_edit("value-validate", (&scales_name(), 9, &[0xff]));
            fixture.write();
            let (qwen, dflash) = (fixture.qwen_dir(), fixture.dflash_dir());
            let dirs = CheckpointDirs {
                checkpoint: &qwen,
                dflash: &dflash,
            };
            let sources = Sources::open(dirs).unwrap();
            super::super::validate_sources(&sources, &fixture.plan).unwrap();
            let scan = scan_with(dirs, &fixture.plan).unwrap();
            assert_eq!(scan.total_problems, 1);
            assert_eq!(scan.down.block_scales.count(0xff), 1);
        }
    }

    mod scan_with_plan {
        use super::*;

        #[test]
        fn agrees_with_the_scan_of_the_pack_it_converts_to() {
            let fixture = Fixture::new("scan-agrees");
            let report = fixture.convert().unwrap();
            let (qwen, dflash, output) =
                (fixture.qwen_dir(), fixture.dflash_dir(), fixture.output());
            let dirs = CheckpointDirs {
                checkpoint: &qwen,
                dflash: &dflash,
            };
            let from_checkpoint = scan_with(dirs, &fixture.plan).unwrap();
            let pack = Pack::open_shaped((&output, fixture.plan.pack_shape())).unwrap();
            let from_pack = pack.scan_values().unwrap();
            assert_eq!(from_checkpoint, from_pack);
            assert_eq!(from_checkpoint, report.scan);
        }
    }

    mod validate_sources {
        use super::*;

        #[test]
        fn writes_nothing_and_returns_the_record() {
            let fixture = Fixture::new("validate-ok");
            fixture.write();
            let before = std::fs::read_dir(&fixture.dir.0).unwrap().count();
            let (qwen, dflash) = (fixture.qwen_dir(), fixture.dflash_dir());
            let sources = Sources::open(CheckpointDirs {
                checkpoint: &qwen,
                dflash: &dflash,
            })
            .unwrap();
            let record = super::super::validate_sources(&sources, &fixture.plan).unwrap();
            assert_eq!(record, fixture.plan.record());
            assert_eq!(std::fs::read_dir(&fixture.dir.0).unwrap().count(), before);
        }
    }

    mod validate {
        use super::*;

        #[test]
        fn refuses_a_small_checkpoint_against_the_real_manifest() {
            let fixture = Fixture::new("validate-real");
            fixture.write();
            let error = super::super::validate(CheckpointDirs {
                checkpoint: &fixture.qwen_dir(),
                dflash: &fixture.dflash_dir(),
            })
            .unwrap_err()
            .to_string();
            assert!(error.contains("problem(s)"), "{error}");
            fixture.assert_no_output();
        }
    }
}
