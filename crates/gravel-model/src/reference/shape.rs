//! Runtime dimensions, read from a model's `config.json`.

use std::path::Path;

use serde_json::Value;

use super::{Error, Precision};

/// Everything about a model's dimensions, so that the reference runs tiny models and the real one.
#[derive(Debug, Clone, PartialEq)]
pub struct Shape {
    /// The dtype of the graph.
    pub precision: Precision,
    /// Vocabulary size.
    pub vocab: usize,
    /// Hidden size.
    pub hidden: usize,
    /// Number of hyper-connection streams.
    pub streams: usize,
    /// Rank of the hyper-connection mix.
    pub mix_rank: usize,
    /// For each layer, whether it is a Gated `DeltaNet` rather than QSA.
    pub is_gdn: Vec<bool>,
    /// The end-of-sequence token.
    pub eos: u32,
    /// The variance floor of the norms.
    pub epsilon: f32,
    /// GDN key heads.
    pub gdn_key_heads: usize,
    /// GDN value heads.
    pub gdn_value_heads: usize,
    /// GDN dimensions per key head.
    pub gdn_key_dim: usize,
    /// GDN dimensions per value head.
    pub gdn_value_dim: usize,
    /// GDN convolution kernel.
    pub gdn_kernel: usize,
    /// QSA query heads.
    pub qsa_heads: usize,
    /// QSA key and value heads.
    pub qsa_kv_heads: usize,
    /// QSA dimensions per head.
    pub qsa_head_dim: usize,
    /// Indexer query heads.
    pub indexer_heads: usize,
    /// Indexer dimensions per head.
    pub indexer_head_dim: usize,
    /// Indexer token budget.
    pub indexer_budget: usize,
    /// Tokens per indexer group.
    pub indexer_group: usize,
    /// Rotated dimensions per head.
    pub rope_dim: usize,
    /// The rotary base.
    pub rope_theta: f32,
    /// Routed experts per layer.
    pub experts: usize,
    /// Experts selected per token.
    pub experts_per_token: usize,
    /// Intermediate width of the routed experts.
    pub expert_width: usize,
    /// Intermediate width of the shared expert.
    pub shared_width: usize,
    /// Whether the selected routing weights are renormalized.
    pub normalize_routing: bool,
    /// The layer holding the PLE block.
    pub ple_layer: usize,
    /// Width of the concatenated n-gram embedding.
    pub ple_embed: usize,
    /// PLE convolution kernel.
    pub ple_kernel: usize,
    /// Tokens per longest n-gram; also the PLE convolution's dilation.
    pub ngram_size: usize,
    /// N-gram heads per n-gram length.
    pub heads_per_ngram: usize,
    /// Head sizes are the consecutive primes from this value.
    pub ngram_base: u64,
    /// The table's rows are padded to a multiple of this.
    pub ngram_divisor: u64,
    /// Seed of the n-gram multipliers.
    pub seed: u64,
    /// How the routed experts take their inputs. A `config.json` gives [`ExpertActivations::Exact`].
    pub expert_activations: ExpertActivations,
}

/// How the routed experts take their inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertActivations {
    /// As they are, which is what the model's graph does.
    Exact,
    /// Rounded to NVFP4 with each projection's `input_scale`, as the FP4 tensor core takes them (W4A4). The rule is
    /// [`crate::nvfp4::quantize_activations`], and it is inferred. Only NVFP4 checkpoints have the scales.
    W4a4,
}

/// A JSON object from which required fields are read.
struct Fields<'a>(&'a Value);

impl Fields<'_> {
    /// A required field.
    fn value(&self, name: &str) -> Result<&Value, Error> {
        self.0
            .get(name)
            .ok_or_else(|| Error::Config(format!("missing field {name}")))
    }

    /// A required unsigned integer.
    fn integer(&self, name: &str) -> Result<u64, Error> {
        self.value(name)?
            .as_u64()
            .ok_or_else(|| Error::Config(format!("field {name} is not an unsigned integer")))
    }

    /// A required dimension.
    fn size(&self, name: &str) -> Result<usize, Error> {
        usize::try_from(self.integer(name)?)
            .map_err(|_| Error::Config(format!("field {name} is out of range")))
    }

    /// A required floating-point number.
    fn number(&self, name: &str) -> Result<f64, Error> {
        self.value(name)?
            .as_f64()
            .ok_or_else(|| Error::Config(format!("field {name} is not a number")))
    }
}

impl Shape {
    /// Reads `config.json` from a model directory.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or lacks a field.
    pub fn from_dir(dir: &Path) -> Result<Self, Error> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|error| Error::Config(format!("{}: {error}", path.display())))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|error| Error::Config(format!("{}: {error}", path.display())))?;
        Self::from_json(root.get("text_config").unwrap_or(&root))
    }

    /// Reads the text config, in the form `config.to_json_file` writes it.
    ///
    /// # Errors
    ///
    /// Returns an error if a field is missing or has the wrong type.
    pub fn from_json(json: &Value) -> Result<Self, Error> {
        let fields = Fields(json);
        let rope = Fields(fields.value("rope_parameters")?);
        let qsa_head_dim = fields.size("head_dim")?;
        let rope_dim = rope_dim((qsa_head_dim, rope.number("partial_rotary_factor")?))?;
        let eos = match fields.value("eos_token_id")? {
            Value::Array(list) => list.first().and_then(Value::as_u64),
            single => single.as_u64(),
        }
        .and_then(|token| u32::try_from(token).ok())
        .ok_or_else(|| Error::Config("eos_token_id is not a token".to_owned()))?;
        let is_gdn = fields
            .value("layer_types")?
            .as_array()
            .ok_or_else(|| Error::Config("layer_types is not a list".to_owned()))?
            .iter()
            .map(|kind| kind.as_str() == Some("linear_attention"))
            .collect();
        let ple_layers = fields
            .value("ple_layer_ids")?
            .as_array()
            .ok_or_else(|| Error::Config("ple_layer_ids is not a list".to_owned()))?;
        let [ple_id] = ple_layers.as_slice() else {
            return Err(Error::Config(
                "the reference supports exactly one PLE layer".to_owned(),
            ));
        };
        let ple_layer = ple_id
            .as_u64()
            .and_then(|id| usize::try_from(id).ok())
            .and_then(|id| id.checked_sub(1))
            .ok_or_else(|| Error::Config("ple_layer_ids holds a non-id".to_owned()))?;
        if fields.value("output_gate_type")?.as_str() != Some("sigmoid")
            || fields.value("hidden_act")?.as_str() != Some("silu")
        {
            return Err(Error::Config(
                "the reference supports the silu activation and sigmoid output gate".to_owned(),
            ));
        }

        Ok(Self {
            precision: match fields.value("dtype")?.as_str() {
                Some("bfloat16") => Precision::Bf16,
                Some("float32") => Precision::F32,
                other => return Err(Error::Config(format!("unsupported dtype {other:?}"))),
            },
            vocab: fields.size("vocab_size")?,
            hidden: fields.size("hidden_size")?,
            streams: fields.size("hc_count")?,
            mix_rank: fields.size("hc_lowrank")?,
            is_gdn,
            eos,
            epsilon: super::math::narrow(fields.number("rms_norm_eps")?),
            gdn_key_heads: fields.size("linear_num_key_heads")?,
            gdn_value_heads: fields.size("linear_num_value_heads")?,
            gdn_key_dim: fields.size("linear_key_head_dim")?,
            gdn_value_dim: fields.size("linear_value_head_dim")?,
            gdn_kernel: fields.size("linear_conv_kernel_dim")?,
            qsa_heads: fields.size("num_attention_heads")?,
            qsa_kv_heads: fields.size("num_key_value_heads")?,
            qsa_head_dim,
            indexer_heads: fields.size("indexer_n_heads")?,
            indexer_head_dim: fields.size("indexer_head_dim")?,
            indexer_budget: fields.size("indexer_budget")?,
            indexer_group: fields.size("indexer_compress_ratio")?,
            rope_dim,
            rope_theta: super::math::narrow(rope.number("rope_theta")?),
            experts: fields.size("num_experts")?,
            experts_per_token: fields.size("num_experts_per_tok")?,
            expert_width: fields.size("moe_intermediate_size")?,
            shared_width: fields.size("shared_expert_intermediate_size")?,
            normalize_routing: json
                .get("norm_topk_prob")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            ple_layer,
            ple_embed: fields.size("ple_embed_dim")?,
            ple_kernel: fields.size("ple_conv_kernel_size")?,
            ngram_size: fields.size("ngram_size")?,
            heads_per_ngram: fields.size("heads_per_ngram")?,
            ngram_base: fields.integer("ngram_vocab_size_base")?,
            ngram_divisor: fields.integer("make_ngram_vocab_size_divisible_by")?,
            seed: json.get("seed").and_then(Value::as_u64).unwrap_or(1234),
            expert_activations: ExpertActivations::Exact,
        })
    }

    /// Number of decoder layers.
    #[must_use]
    pub fn layers(&self) -> usize {
        self.is_gdn.len()
    }

    /// Width of the vector carried between layers.
    #[must_use]
    pub fn stream_width(&self) -> usize {
        self.hidden * self.streams
    }

    /// Number of n-gram heads.
    #[must_use]
    pub fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Values per n-gram table row.
    #[must_use]
    pub fn ngram_row_values(&self) -> usize {
        self.ple_embed / self.ngram_heads()
    }
}

/// `int(head_dim * partial_rotary_factor)`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "the config's small factor and dimension, truncating as Python's int() does"
)]
fn rope_dim((head_dim, factor): (usize, f64)) -> Result<usize, Error> {
    let dim = (head_dim as f64 * factor) as usize;
    match dim {
        0 => Err(Error::Config("the rotary dimension is zero".to_owned())),
        _ => Ok(dim),
    }
}
