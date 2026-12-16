//! Converts `mlx-community/Qwen4-35B-A3B-4bit` (MLX's affine 4-bit, groups of 64) into a pack of
//! [`Recipe::MlxAffine4`], the pack that Apple Silicon runs (`docs/spec/macos.md`, `docs/pack-format.md`).
//!
//! As for NVFP4, the checkpoint is validated against a manifest fixed at compile time from `geometry` before any output
//! exists, and its bytes are copied unchanged: the experts regrouped into one blob each, the n-gram table's codes,
//! scales and biases regrouped into rows of 72 bytes, everything else as named tensors. Nothing is re-encoded.
//!
//! What this checkpoint holds, read from its headers at revision `8f55c0174eea7d6ee46ccaefdc1b59b219800209`:
//! every projection, the embedding, the head and the n-gram table in affine 4-bit with groups of 64 (`U32` codes,
//! `BF16` scales and biases); the routers, norms, convolutions and the GDN decay parameters in `BF16`; the vision tower in
//! `BF16`. It has no MTP layer and no hash buffers of the n-gram block (their values are `geometry`'s constants). Each
//! hyper-connection's `input_mix_weight_down` has 260 rows: the 256 of the checkpoint's and the 4 of its
//! `block_inject_weight`, which mlx-lm joins; the engine splits them again.

use super::{
    Blob, Error, Expected, FinishedPack, MAX_REPORTED_PROBLEMS, ModelName, PackSizer, PackWriter,
    PartialFile, Path, PathBuf, Progress, STREAM_BYTES, SafetensorsIndex, Section, SectionKind,
    Stage, TensorSpec, ValidationRecord, Xxh64, bf16, check_config, check_tensors, ensure_absent,
    free_bytes, io_error, model_spec, sync_parent,
};
use crate::geometry::{
    CONV_KERNEL, EXPERT_INTERMEDIATE, EXPERTS_PER_LAYER, EXPERTS_PER_TOKEN, GDN_HEAD_DIM,
    GDN_KEY_HEADS, GDN_VALUE_HEADS, HC_RANK, HC_STREAMS, HIDDEN, INDEXER_HEAD_DIM,
    INDEXER_KEY_HEADS, INDEXER_QUERY_HEADS, LAYERS, NGRAM_HEAD_SIZES, NGRAM_ROW_VALUES, NGRAM_ROWS,
    PLE_LAYER, QSA_HEAD_DIM, QSA_INTERVAL, QSA_KV_HEADS, QSA_QUERY_HEADS, STREAM_WIDTH, VOCAB,
};
use crate::recipe::{MLX_NGRAM_ROW_BYTES, MlxExpert, Recipe};
use crate::safetensors::Dtype;
use std::time::{Duration, Instant};

/// The name of the tokenizer file that the converter writes from `tokenizer.json` ([`super::tiktoken`]).
const TIKTOKEN: &str = "tiktoken.model";

/// `tiktoken.model`, made from the checkpoint's `tokenizer.json`.
fn tiktoken_blob(dir: &Path) -> Result<Vec<u8>, Error> {
    let path = dir.join("tokenizer.json");
    let text = std::fs::read_to_string(&path).map_err(io_error(&path))?;
    super::tiktoken::from_tokenizer_json(&text).map_err(|problem| Error::Validation {
        total: 1,
        problems: vec![format!("{}: {problem}", path.display())],
    })
}

/// What a pack of [`Recipe::MlxAffine4`] records, which [`Pack::open`](crate::pack::Pack::open) requires. A unit test
/// recomputes it from the manifest.
pub(crate) const MLX_RECORD: ValidationRecord = ValidationRecord {
    manifest_digest: 17_525_988_828_213_157_944,
    checkpoint_tensors: 2604,
    dflash_tensors: 0,
};

/// Values per group of MLX's affine quantization.
const GROUP: usize = MlxExpert::GROUP;
/// The root of the text tensors' names.
const ROOT: &str = "model";
/// The opaque files copied from the checkpoint.
const MLX_BLOBS: [&str; 9] = [
    "README.md",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "preprocessor_config.json",
];
/// The number of vision blocks.
const VISION_BLOCKS: usize = 27;
/// Width of the vision tower.
const VISION_WIDTH: usize = 1152;
/// The vision tensors of each block, `BF16`, as (name, shape).
const VISION_BLOCK: [(&str, &[usize]); 12] = [
    ("attn.proj.bias", &[VISION_WIDTH]),
    ("attn.proj.weight", &[VISION_WIDTH, VISION_WIDTH]),
    ("attn.qkv.bias", &[3 * VISION_WIDTH]),
    ("attn.qkv.weight", &[3 * VISION_WIDTH, VISION_WIDTH]),
    ("mlp.linear_fc1.bias", &[4304]),
    ("mlp.linear_fc1.weight", &[4304, VISION_WIDTH]),
    ("mlp.linear_fc2.bias", &[VISION_WIDTH]),
    ("mlp.linear_fc2.weight", &[VISION_WIDTH, 4304]),
    ("norm1.bias", &[VISION_WIDTH]),
    ("norm1.weight", &[VISION_WIDTH]),
    ("norm2.bias", &[VISION_WIDTH]),
    ("norm2.weight", &[VISION_WIDTH]),
];
/// The other vision tensors, `BF16`.
const VISION_REST: [(&str, &[usize]); 9] = [
    ("patch_embed.proj.bias", &[VISION_WIDTH]),
    ("patch_embed.proj.weight", &[VISION_WIDTH, 1536]),
    ("pos_embed.weight", &[2304, VISION_WIDTH]),
    ("merger.linear_fc1.bias", &[4 * VISION_WIDTH]),
    (
        "merger.linear_fc1.weight",
        &[4 * VISION_WIDTH, 4 * VISION_WIDTH],
    ),
    ("merger.linear_fc2.bias", &[HIDDEN]),
    ("merger.linear_fc2.weight", &[HIDDEN, 4 * VISION_WIDTH]),
    ("merger.norm.bias", &[VISION_WIDTH]),
    ("merger.norm.weight", &[VISION_WIDTH]),
];

/// The three tensors of a quantized `[rows, cols]` matrix, with any leading dimensions (the experts of `switch_mlp`).
fn quantized((name, lead, rows, cols): (&str, &[usize], usize, usize)) -> [Expected; 3] {
    let shape = |last: usize| [lead, &[rows, last]].concat();
    [
        Expected {
            name: format!("{name}.weight"),
            dtype: Dtype::U32,
            shape: shape(cols / 8),
        },
        Expected {
            name: format!("{name}.scales"),
            dtype: Dtype::Bf16,
            shape: shape(cols / GROUP),
        },
        Expected {
            name: format!("{name}.biases"),
            dtype: Dtype::Bf16,
            shape: shape(cols / GROUP),
        },
    ]
}

/// A hyper-connection: its norm, and its gates, whose down projection carries the injection's rows when it has one.
fn hyper_connection((prefix, inject): (&str, bool)) -> Vec<Expected> {
    let down_rows = HC_RANK + if inject { HC_STREAMS } else { 0 };
    let mut out = vec![bf16(format!("{prefix}.hc_norm.weight"), &[STREAM_WIDTH])];
    out.extend(quantized((
        &format!("{prefix}.input_mix_weight_down"),
        &[],
        down_rows,
        STREAM_WIDTH,
    )));
    out.extend(quantized((
        &format!("{prefix}.input_mix_weight_up"),
        &[],
        STREAM_WIDTH,
        HC_RANK,
    )));
    out
}

/// A GDN layer.
fn gdn(prefix: &str) -> Vec<Expected> {
    let keys = GDN_KEY_HEADS * GDN_HEAD_DIM;
    let values = GDN_VALUE_HEADS * GDN_HEAD_DIM;
    let mut out = vec![
        bf16(format!("{prefix}.A_log"), &[GDN_VALUE_HEADS]),
        bf16(
            format!("{prefix}.conv1d.weight"),
            &[2 * keys + values, CONV_KERNEL, 1],
        ),
        bf16(format!("{prefix}.dt_bias"), &[GDN_VALUE_HEADS]),
        bf16(format!("{prefix}.norm.weight"), &[GDN_HEAD_DIM]),
    ];
    for (name, rows, cols) in [
        ("in_proj_a", GDN_VALUE_HEADS, HIDDEN),
        ("in_proj_b", GDN_VALUE_HEADS, HIDDEN),
        ("in_proj_qkv", 2 * keys + values, HIDDEN),
        ("in_proj_z", values, HIDDEN),
        ("out_proj", HIDDEN, values),
    ] {
        out.extend(quantized((&format!("{prefix}.{name}"), &[], rows, cols)));
    }

    out
}

/// A QSA layer with its indexer.
fn qsa(prefix: &str) -> Vec<Expected> {
    let queries = QSA_QUERY_HEADS * QSA_HEAD_DIM;
    let kv = QSA_KV_HEADS * QSA_HEAD_DIM;
    let indexer = (INDEXER_QUERY_HEADS + INDEXER_KEY_HEADS) * INDEXER_HEAD_DIM;
    let mut out = vec![
        bf16(
            format!("{prefix}.indexer.k_layernorm.weight"),
            &[INDEXER_HEAD_DIM],
        ),
        bf16(
            format!("{prefix}.indexer.q_layernorm.weight"),
            &[INDEXER_HEAD_DIM],
        ),
        bf16(format!("{prefix}.k_norm.weight"), &[QSA_HEAD_DIM]),
        bf16(format!("{prefix}.q_norm.weight"), &[QSA_HEAD_DIM]),
    ];
    for (name, rows, cols) in [
        ("indexer.index_qk_proj", indexer, HIDDEN),
        ("k_proj", kv, HIDDEN),
        ("o_proj", HIDDEN, queries),
        ("q_proj", 2 * queries, HIDDEN),
        ("v_proj", kv, HIDDEN),
    ] {
        out.extend(quantized((&format!("{prefix}.{name}"), &[], rows, cols)));
    }

    out
}

/// The dense part of a `MoE` block: the router, the shared expert and its gate.
fn moe_dense(prefix: &str) -> Vec<Expected> {
    let mut out = vec![bf16(
        format!("{prefix}.gate.weight"),
        &[EXPERTS_PER_LAYER, HIDDEN],
    )];
    for (name, rows, cols) in [
        ("shared_expert.gate_proj", EXPERT_INTERMEDIATE, HIDDEN),
        ("shared_expert.up_proj", EXPERT_INTERMEDIATE, HIDDEN),
        ("shared_expert.down_proj", HIDDEN, EXPERT_INTERMEDIATE),
        ("shared_expert_gate", 1, HIDDEN),
    ] {
        out.extend(quantized((&format!("{prefix}.{name}"), &[], rows, cols)));
    }

    out
}

/// The PLE block's dense tensors, without the n-gram table.
fn ple(prefix: &str) -> Vec<Expected> {
    let mut out = vec![
        bf16(
            format!("{prefix}.conv1d.weight"),
            &[STREAM_WIDTH, CONV_KERNEL, 1],
        ),
        bf16(format!("{prefix}.norm_conv.weight"), &[STREAM_WIDTH]),
        bf16(format!("{prefix}.norm_key.weight"), &[STREAM_WIDTH]),
        bf16(format!("{prefix}.norm_query.weight"), &[STREAM_WIDTH]),
    ];
    out.extend(quantized((
        &format!("{prefix}.key_proj"),
        &[],
        STREAM_WIDTH,
        HIDDEN,
    )));
    out.extend(quantized((
        &format!("{prefix}.value_proj"),
        &[],
        HIDDEN,
        HIDDEN,
    )));
    out
}

/// The name of one head's n-gram table, without the suffix.
fn ngram_head(head: usize) -> String {
    format!("{ROOT}.layers.{PLE_LAYER}.ple.ple_embedding.ngram_embedding.{head}")
}

/// The name of a projection of the routed experts of a layer, without the suffix.
fn switch(layer: usize, projection: &str) -> String {
    format!("{ROOT}.layers.{layer}.mlp.switch_mlp.{projection}")
}

/// Everything a conversion expects.
#[derive(Debug, Clone)]
struct MlxPlan {
    /// Layers holding routed experts.
    layers: usize,
    /// Routed experts per layer.
    experts_per_layer: usize,
    /// Rows of each n-gram head.
    heads: Vec<usize>,
    /// Rows of the table in the pack, the heads' rows and zero rows after them.
    table_rows: usize,
    /// Named text tensors.
    dense: Vec<Expected>,
    /// Named vision tensors.
    vision: Vec<Expected>,
    /// Opaque files.
    blobs: Vec<Blob>,
}

impl MlxPlan {
    /// The one model.
    fn qwen4() -> Self {
        Self {
            layers: LAYERS,
            experts_per_layer: EXPERTS_PER_LAYER,
            heads: NGRAM_HEAD_SIZES
                .iter()
                .map(|rows| usize::try_from(*rows).unwrap_or(usize::MAX))
                .collect(),
            table_rows: NGRAM_ROWS,
            dense: text_tensors(),
            vision: vision_tensors(),
            blobs: MLX_BLOBS
                .into_iter()
                .map(|file| Blob {
                    name: file.to_owned(),
                    from_dflash: false,
                    file,
                })
                .collect(),
        }
    }

    /// The routed experts' tensors.
    fn expert_tensors(&self) -> Vec<Expected> {
        let lead = [self.experts_per_layer];
        (0..self.layers)
            .flat_map(|layer| {
                [
                    ("gate_proj", EXPERT_INTERMEDIATE, HIDDEN),
                    ("up_proj", EXPERT_INTERMEDIATE, HIDDEN),
                    ("down_proj", HIDDEN, EXPERT_INTERMEDIATE),
                ]
                .into_iter()
                .flat_map(move |(name, rows, cols)| {
                    quantized((&switch(layer, name), &lead, rows, cols))
                })
            })
            .collect()
    }

    /// The n-gram heads' tensors.
    fn ngram_tensors(&self) -> Vec<Expected> {
        self.heads
            .iter()
            .enumerate()
            .flat_map(|(head, rows)| quantized((&ngram_head(head), &[], *rows, NGRAM_ROW_VALUES)))
            .collect()
    }

    /// Every tensor expected from the checkpoint.
    fn checkpoint_tensors(&self) -> Vec<Expected> {
        let mut out = self.expert_tensors();
        out.extend(self.ngram_tensors());
        out.extend(self.dense.iter().cloned());
        out.extend(self.vision.iter().cloned());
        out
    }

    /// What the pack's header records.
    fn record(&self) -> ValidationRecord {
        let tensors = self.checkpoint_tensors();
        let mut hasher = Xxh64::new();
        hasher.update(Recipe::MlxAffine4.name().as_bytes());
        hasher.update(&[0]);
        for tensor in &tensors {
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
            checkpoint_tensors: tensors.len() as u64,
            dflash_tensors: 0,
        }
    }

    /// The exact size of the pack, adding sections in the order they are written.
    fn pack_bytes(&self, (dir, model): (&Path, &ModelName)) -> Result<u64, Error> {
        let recipe = Recipe::MlxAffine4;
        let mut sizer = PackSizer::new();
        sizer.add_aligned((self.layers * self.experts_per_layer * recipe.expert_stride()) as u64);
        sizer.add_aligned(recipe.ngram_table_bytes(self.table_rows) as u64);
        sizer.add_aligned(4);
        for tensor in &self.dense {
            sizer.add_tensor((SectionKind::Dense, tensor.spec()));
        }

        for tensor in &self.vision {
            sizer.add_tensor((SectionKind::Vision, tensor.spec()));
        }

        for blob in &self.blobs {
            let path = dir.join(blob.file);
            let bytes = std::fs::metadata(&path).map_err(io_error(&path))?.len();
            let spec = TensorSpec {
                name: &blob.name,
                dtype: Dtype::U8,
                shape: &[usize::try_from(bytes).unwrap_or(usize::MAX)],
            };
            sizer.add_tensor((SectionKind::Blobs, spec));
        }

        let tiktoken = [tiktoken_blob(dir)?.len()];
        sizer.add_tensor((
            SectionKind::Blobs,
            TensorSpec {
                name: TIKTOKEN,
                dtype: Dtype::U8,
                shape: &tiktoken,
            },
        ));
        let shape = [model.to_json().len()];
        sizer.add_tensor((SectionKind::Blobs, model_spec(&shape)));
        Ok(sizer.finish())
    }
}

/// Every named text tensor: everything but the routed experts and the n-gram table.
fn text_tensors() -> Vec<Expected> {
    let mut out = Vec::new();
    out.extend(quantized(("lm_head", &[], VOCAB, HIDDEN)));
    out.extend(quantized((
        &format!("{ROOT}.embed_tokens"),
        &[],
        VOCAB,
        HIDDEN,
    )));
    out.extend(hyper_connection((
        &format!("{ROOT}.hyper_connection_mixer"),
        false,
    )));
    for layer in 0..LAYERS {
        let prefix = format!("{ROOT}.layers.{layer}");
        out.extend(hyper_connection((
            &format!("{prefix}.attn_hyper_connection"),
            true,
        )));
        out.extend(hyper_connection((
            &format!("{prefix}.mlp_hyper_connection"),
            true,
        )));
        out.extend(moe_dense(&format!("{prefix}.mlp")));
        if (layer + 1).is_multiple_of(QSA_INTERVAL) {
            out.extend(qsa(&format!("{prefix}.self_attn")));
        } else {
            out.extend(gdn(&format!("{prefix}.linear_attn")));
        }

        if layer == PLE_LAYER {
            out.extend(ple(&format!("{prefix}.ple")));
        }
    }

    out
}

/// Every vision tensor.
fn vision_tensors() -> Vec<Expected> {
    let prefix = format!("{ROOT}.vision_tower");
    let mut out: Vec<Expected> = (0..VISION_BLOCKS)
        .flat_map(|block| {
            let prefix = format!("{prefix}.blocks.{block}");
            VISION_BLOCK
                .iter()
                .map(move |(name, shape)| bf16(format!("{prefix}.{name}"), shape))
        })
        .collect();
    out.extend(
        VISION_REST
            .iter()
            .map(|(name, shape)| bf16(format!("{prefix}.{name}"), shape)),
    );
    out
}

/// Checks the checkpoint's `config.json` against `geometry` and its quantization against the recipe.
fn check_mlx_config(dir: &Path, problems: &mut Vec<String>) {
    let checks = [
        ("/text_config/hidden_size", HIDDEN as u64),
        ("/text_config/num_hidden_layers", LAYERS as u64),
        ("/text_config/hc_count", HC_STREAMS as u64),
        ("/text_config/vocab_size", VOCAB as u64),
        ("/text_config/num_experts", EXPERTS_PER_LAYER as u64),
        ("/text_config/num_experts_per_tok", EXPERTS_PER_TOKEN as u64),
        (
            "/text_config/moe_intermediate_size",
            EXPERT_INTERMEDIATE as u64,
        ),
        ("/quantization/group_size", GROUP as u64),
        ("/quantization/bits", 4),
    ];
    let path = dir.join("config.json");
    let root = check_config((&path, &checks), problems);
    let mode = root
        .as_ref()
        .and_then(|root| root.pointer("/quantization/mode"))
        .and_then(serde_json::Value::as_str);
    if root.is_some() && mode != Some("affine") {
        problems.push(format!(
            "{} /quantization/mode: expected \"affine\", found {mode:?}",
            path.display()
        ));
    }
}

/// Checks everything and reports every problem at once, without writing.
fn validate_with(
    (dir, index, plan): (&Path, &SafetensorsIndex, &MlxPlan),
) -> Result<ValidationRecord, Error> {
    let mut problems = Vec::new();
    check_mlx_config(dir, &mut problems);
    for blob in &plan.blobs {
        let path = dir.join(blob.file);
        if !path.is_file() {
            problems.push(format!(
                "{}: expected a file, found nothing (missing)",
                path.display()
            ));
        }
    }

    check_tensors(index, (&plan.checkpoint_tensors(), &mut problems));
    if let Err(Error::Validation {
        problems: found, ..
    }) = tiktoken_blob(dir)
    {
        problems.extend(found);
    }

    if problems.is_empty() {
        return Ok(plan.record());
    }

    let total = problems.len();
    problems.truncate(MAX_REPORTED_PROBLEMS);
    Err(Error::Validation { total, problems })
}

/// Validates an MLX checkpoint without writing anything, returning what a pack would record.
///
/// # Errors
///
/// Fails if a file is unreadable or a header malformed, or with [`Error::Validation`], which lists every mismatch with
/// the manifest.
pub fn validate_mlx(dir: &Path) -> Result<ValidationRecord, Error> {
    validate_with((dir, &SafetensorsIndex::open(dir)?, &MlxPlan::qwen4()))
}

/// The input to [`convert_mlx`].
pub struct MlxConvertParams<'a> {
    /// The checkpoint's directory.
    pub checkpoint: &'a Path,
    /// The pack to create, which must not exist.
    pub output: &'a Path,
    /// The model's name.
    pub model: &'a ModelName,
    /// Called at each stage and after each copied chunk.
    pub progress: &'a mut dyn FnMut(&Progress),
}

/// The result of [`convert_mlx`].
#[derive(Debug, Clone)]
pub struct MlxConvertReport {
    /// The pack's size in bytes.
    pub file_bytes: u64,
    /// The validation record stored in the header.
    pub validated: ValidationRecord,
    /// All sections, in file order.
    pub sections: Vec<Section>,
    /// The wall-clock time.
    pub elapsed: Duration,
}

/// Converts an MLX checkpoint into a pack of [`Recipe::MlxAffine4`], as [`super::convert`] does for NVFP4: validated
/// first, written to `<output>.partial` and renamed on success.
///
/// # Errors
///
/// As [`super::convert`].
pub fn convert_mlx(params: MlxConvertParams<'_>) -> Result<MlxConvertReport, Error> {
    run_mlx((params, &MlxPlan::qwen4()))
}

/// Converts with a given plan.
fn run_mlx((params, plan): (MlxConvertParams<'_>, &MlxPlan)) -> Result<MlxConvertReport, Error> {
    let started = Instant::now();
    let MlxConvertParams {
        checkpoint,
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
    let index = SafetensorsIndex::open(checkpoint)?;
    let validated = validate_with((checkpoint, &index, plan))?;
    let needed = plan.pack_bytes((checkpoint, model))?;
    let partial = PartialFile::claim(output)?;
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

    let file = partial
        .file()
        .try_clone()
        .map_err(io_error(partial.path()))?;
    let mut writer = PackWriter::new(partial.path(), file)?;
    writer.set_recipe(Recipe::MlxAffine4);
    let copier = MlxCopier {
        dir: checkpoint,
        index: &index,
        writer,
        buffer: vec![0; STREAM_BYTES],
        model,
        progress,
        bytes_done: 0,
        bytes_total: needed,
    };
    let finished = copier.copy_all((plan, validated))?;
    partial.publish(output)?;
    sync_parent(output)?;
    Ok(MlxConvertReport {
        file_bytes: finished.file_bytes,
        validated,
        sections: finished.sections,
        elapsed: started.elapsed(),
    })
}

/// Streams the checkpoint into the pack.
struct MlxCopier<'a, 'b> {
    /// The checkpoint's directory.
    dir: &'a Path,
    /// The checkpoint.
    index: &'a SafetensorsIndex,
    /// The output.
    writer: PackWriter,
    /// The one buffer.
    buffer: Vec<u8>,
    /// The model's name.
    model: &'b ModelName,
    /// The caller's callback.
    progress: &'b mut dyn FnMut(&Progress),
    /// Bytes written so far.
    bytes_done: u64,
    /// Bytes to write.
    bytes_total: u64,
}

impl MlxCopier<'_, '_> {
    /// Writes every section and finishes the pack.
    fn copy_all(
        mut self,
        (plan, validated): (&MlxPlan, ValidationRecord),
    ) -> Result<FinishedPack, Error> {
        self.copy_experts(plan)?;
        self.copy_ngram(plan)?;
        self.writer.begin_section(SectionKind::NgramScale)?;
        self.writer.write(&1.0f32.to_le_bytes())?;
        self.writer.end_section()?;
        self.copy_named((SectionKind::Dense, &plan.dense))?;
        self.copy_named((SectionKind::Mtp, &[]))?;
        self.copy_named((SectionKind::Vision, &plan.vision))?;
        self.copy_named((SectionKind::Dflash, &[]))?;
        self.copy_blobs(&plan.blobs)?;
        self.report(Stage::Finishing);
        self.writer.finish(validated)
    }

    /// Reports progress.
    fn report(&mut self, stage: Stage) {
        (self.progress)(&Progress {
            stage,
            bytes_done: self.bytes_done,
            bytes_total: self.bytes_total,
        });
    }

    /// Writes one blob per expert: its slices of the nine `switch_mlp` tensors of its layer.
    fn copy_experts(&mut self, plan: &MlxPlan) -> Result<(), Error> {
        let kind = SectionKind::Experts;
        self.writer.begin_section(kind)?;
        for layer in 0..plan.layers {
            for expert in 0..plan.experts_per_layer {
                let blob = &mut self.buffer[..MlxExpert::BYTES];
                for (suffix, projection, offset, bytes) in MlxExpert::parts() {
                    let name = format!("{}.{suffix}", switch(layer, projection));
                    self.index.read_range((
                        &name,
                        expert * bytes,
                        &mut blob[offset..offset + bytes],
                    ))?;
                }

                self.writer.write(&self.buffer[..MlxExpert::BYTES])?;
                self.bytes_done += MlxExpert::BYTES as u64;
                self.report(Stage::Copying(kind));
            }
        }

        self.writer.end_section()
    }

    /// Writes the n-gram table: the heads in order, each row its 64 bytes of codes, two scales and two biases, 56 rows
    /// to a page, then zero rows up to the table's size.
    fn copy_ngram(&mut self, plan: &MlxPlan) -> Result<(), Error> {
        let kind = SectionKind::NgramTable;
        let recipe = Recipe::MlxAffine4;
        let per_page = recipe.ngram_rows_per_page();
        self.writer.begin_section(kind)?;
        let codes_bytes = NGRAM_ROW_VALUES / 2;
        let group_bytes = NGRAM_ROW_VALUES / GROUP * 2;
        // Pages of rows assembled at a time.
        let pages_per_chunk = 512;
        let rows_per_chunk = pages_per_chunk * per_page;
        let mut codes = vec![0u8; rows_per_chunk * codes_bytes];
        let mut scales = vec![0u8; rows_per_chunk * group_bytes];
        let mut biases = vec![0u8; rows_per_chunk * group_bytes];
        let mut page = vec![0u8; 4096];
        let mut pending: Vec<u8> = Vec::with_capacity(4096);
        let mut written_rows = 0usize;
        let mut emit = |copier: &mut Self, row: &[u8]| -> Result<(), Error> {
            pending.extend_from_slice(row);
            written_rows += 1;
            if written_rows.is_multiple_of(per_page) {
                page.fill(0);
                page[..pending.len()].copy_from_slice(&pending);
                copier.writer.write(&page)?;
                pending.clear();
            }

            Ok(())
        };
        for (head, rows) in plan.heads.iter().enumerate() {
            let name = ngram_head(head);
            let mut first = 0;
            while first < *rows {
                let count = rows_per_chunk.min(rows - first);
                for (suffix, buffer, width) in [
                    ("weight", &mut codes, codes_bytes),
                    ("scales", &mut scales, group_bytes),
                    ("biases", &mut biases, group_bytes),
                ] {
                    self.index.read_range((
                        &format!("{name}.{suffix}"),
                        first * width,
                        &mut buffer[..count * width],
                    ))?;
                }

                let mut row = [0u8; MLX_NGRAM_ROW_BYTES];
                for index in 0..count {
                    row[..codes_bytes]
                        .copy_from_slice(&codes[index * codes_bytes..][..codes_bytes]);
                    row[codes_bytes..codes_bytes + group_bytes]
                        .copy_from_slice(&scales[index * group_bytes..][..group_bytes]);
                    row[codes_bytes + group_bytes..]
                        .copy_from_slice(&biases[index * group_bytes..][..group_bytes]);
                    emit(self, &row)?;
                }

                first += count;
                self.bytes_done += (count * MLX_NGRAM_ROW_BYTES) as u64;
                self.report(Stage::Copying(kind));
            }
        }

        let used: usize = plan.heads.iter().sum();
        for _ in used..plan.table_rows {
            emit(self, &[0u8; MLX_NGRAM_ROW_BYTES])?;
        }

        // The last page is cut after its last row.
        drop(emit);
        self.writer.write(&pending)?;
        self.writer.end_section()
    }

    /// Writes a section of named tensors, unchanged.
    fn copy_named(&mut self, (kind, tensors): (SectionKind, &[Expected])) -> Result<(), Error> {
        self.writer.begin_section(kind)?;
        for tensor in tensors {
            self.writer.begin_tensor(tensor.spec())?;
            let bytes = usize::try_from(tensor.byte_len()).unwrap_or(usize::MAX);
            let mut position = 0;
            while position < bytes {
                let take = STREAM_BYTES.min(bytes - position);
                self.index
                    .read_range((&tensor.name, position, &mut self.buffer[..take]))?;
                self.writer.write(&self.buffer[..take])?;
                position += take;
                self.bytes_done += take as u64;
            }

            self.report(Stage::Copying(kind));
        }

        self.writer.end_section()
    }

    /// Writes the opaque files and the model's name.
    fn copy_blobs(&mut self, blobs: &[Blob]) -> Result<(), Error> {
        self.writer.begin_section(SectionKind::Blobs)?;
        for blob in blobs {
            let path: PathBuf = self.dir.join(blob.file);
            let bytes = std::fs::read(&path).map_err(io_error(&path))?;
            self.writer.begin_tensor(TensorSpec {
                name: &blob.name,
                dtype: Dtype::U8,
                shape: &[bytes.len()],
            })?;
            self.writer.write(&bytes)?;
        }

        let tiktoken = tiktoken_blob(self.dir)?;
        self.writer.begin_tensor(TensorSpec {
            name: TIKTOKEN,
            dtype: Dtype::U8,
            shape: &[tiktoken.len()],
        })?;
        self.writer.write(&tiktoken)?;
        let name = self.model.to_json();
        self.writer.begin_tensor(model_spec(&[name.len()]))?;
        self.writer.write(&name)?;
        self.writer.end_section()
    }
}

#[cfg(test)]
mod tests {
    use super::{MLX_RECORD, MlxPlan};

    mod record {
        use super::{MLX_RECORD, MlxPlan};

        #[test]
        fn is_the_manifest_s() {
            assert_eq!(MlxPlan::qwen4().record(), MLX_RECORD);
        }
    }

    mod manifest {
        use super::MlxPlan;

        #[test]
        fn has_every_quantized_matrix_with_its_scales_and_biases() {
            let plan = MlxPlan::qwen4();
            let tensors = plan.checkpoint_tensors();
            let names: std::collections::HashSet<&str> =
                tensors.iter().map(|tensor| tensor.name.as_str()).collect();
            assert_eq!(names.len(), tensors.len(), "duplicate names");
            for tensor in tensors
                .iter()
                .filter(|tensor| tensor.name.ends_with(".scales"))
            {
                let stem = tensor.name.trim_end_matches(".scales");
                assert!(names.contains(format!("{stem}.weight").as_str()), "{stem}");
                assert!(names.contains(format!("{stem}.biases").as_str()), "{stem}");
            }
        }
    }
}
