//! The two attention blocks: Gated `DeltaNet` and Qwen Sparse Attention with its indexer.

use std::collections::VecDeque;

use super::hyper::{load_matrix, load_norm, load_vector};
use super::math::{
    DepthwiseConv, RmsNorm, Rotation, dot, float, inverse_rms, narrow, sigmoid, silu, softmax,
    softplus,
};
use super::ple::load_conv;
use super::{Error, Matrix, Precision, Shape, Weights};

/// Scales a head to unit length: `x * rsqrt(sum(x²) + eps)`, in fp32.
fn l2_normalize((head, epsilon): (&mut [f32], f32)) {
    let scale = 1.0 / (narrow(dot((head, head))) + epsilon).sqrt();
    for value in head {
        *value *= scale;
    }
}

/// One value head's inputs to one step of the delta rule.
struct DeltaStep<'a> {
    /// The head's recurrent state, `[key_dim, value_dim]`.
    state: &'a mut [f32],
    /// The normalized query.
    query: &'a [f32],
    /// The normalized key.
    key: &'a [f32],
    /// The value.
    value: &'a [f32],
    /// How much of the correction is written.
    beta: f32,
    /// The state's decay, `exp(g)`.
    decay: f32,
}

/// A GDN layer's sequence state.
#[derive(Debug, Clone)]
pub struct GdnState {
    /// `S`, `[value_heads, key_dim, value_dim]`.
    pub recurrent: Vec<f32>,
    /// The convolution's past inputs.
    pub history: VecDeque<Vec<f32>>,
}

/// A `GatedDeltaNet`.
#[derive(Debug)]
pub struct Gdn {
    /// `in_proj_qkv`.
    in_qkv: Matrix,
    /// `in_proj_z`.
    in_z: Matrix,
    /// `in_proj_b`.
    in_b: Matrix,
    /// `in_proj_a`.
    in_a: Matrix,
    /// `out_proj`.
    out: Matrix,
    /// `conv1d`.
    conv: DepthwiseConv,
    /// `A_log`.
    a_log: Vec<f32>,
    /// `dt_bias`.
    dt_bias: Vec<f32>,
    /// The weight of the gated norm.
    norm_weight: Vec<f32>,
    /// Key heads.
    key_heads: usize,
    /// Value heads.
    value_heads: usize,
    /// Dimensions per key head.
    key_dim: usize,
    /// Dimensions per value head.
    value_dim: usize,
    /// The variance floor.
    epsilon: f32,
    /// The graph's dtype.
    precision: Precision,
}

impl Gdn {
    /// Loads the block at `name`.
    ///
    /// # Errors
    ///
    /// Returns an error if a tensor cannot be read or has the wrong shape.
    pub fn load((weights, name, shape): (&dyn Weights, &str, &Shape)) -> Result<Self, Error> {
        let hidden = shape.hidden;
        let key_total = shape.gdn_key_heads * shape.gdn_key_dim;
        let value_total = shape.gdn_value_heads * shape.gdn_value_dim;
        let qkv = 2 * key_total + value_total;
        let heads = shape.gdn_value_heads;
        Ok(Self {
            in_qkv: load_matrix((weights, &format!("{name}.in_proj_qkv.weight"), qkv, hidden))?,
            in_z: load_matrix((
                weights,
                &format!("{name}.in_proj_z.weight"),
                value_total,
                hidden,
            ))?,
            in_b: load_matrix((weights, &format!("{name}.in_proj_b.weight"), heads, hidden))?,
            in_a: load_matrix((weights, &format!("{name}.in_proj_a.weight"), heads, hidden))?,
            out: load_matrix((
                weights,
                &format!("{name}.out_proj.weight"),
                hidden,
                value_total,
            ))?,
            conv: DepthwiseConv {
                weight: load_conv((
                    weights,
                    &format!("{name}.conv1d.weight"),
                    qkv,
                    shape.gdn_kernel,
                ))?,
                kernel: shape.gdn_kernel,
                dilation: 1,
                precision: shape.precision,
            },
            a_log: load_vector((weights, &format!("{name}.A_log"), heads))?,
            dt_bias: load_vector((weights, &format!("{name}.dt_bias"), heads))?,
            norm_weight: load_vector((
                weights,
                &format!("{name}.norm.weight"),
                shape.gdn_value_dim,
            ))?,
            key_heads: shape.gdn_key_heads,
            value_heads: heads,
            key_dim: shape.gdn_key_dim,
            value_dim: shape.gdn_value_dim,
            epsilon: shape.epsilon,
            precision: shape.precision,
        })
    }

    /// The state at the start of a sequence.
    #[must_use]
    pub fn new_state(&self) -> GdnState {
        GdnState {
            recurrent: vec![0.0; self.value_heads * self.key_dim * self.value_dim],
            history: self.conv.empty_history(),
        }
    }

    /// `RMSNormGated`, per value head: `w * (x * rsqrt(mean(x²) + eps)) * sigmoid(z)`.
    fn gated_norm(&self, (output, gate): (&[f32], &[f32])) -> Vec<f32> {
        let precision = self.precision;
        output
            .chunks_exact(self.value_dim)
            .zip(gate.chunks_exact(self.value_dim))
            .flat_map(|(head, gates)| {
                let scale = inverse_rms((head, self.epsilon));
                head.iter()
                    .zip(gates)
                    .zip(&self.norm_weight)
                    .map(|((value, gate), weight)| {
                        let normed = precision.round(value * scale);
                        let weighted = precision.round(weight * normed);
                        precision.round(weighted * sigmoid(*gate))
                    })
                    .collect::<Vec<f32>>()
            })
            .collect()
    }

    /// One step of the gated delta rule for one value head; the recurrent state is fp32.
    /// Returns the read `qᵀS`, taken after the update.
    fn delta_rule(
        &self,
        DeltaStep {
            state,
            query,
            key,
            value,
            beta,
            decay,
        }: DeltaStep<'_>,
    ) -> Vec<f32> {
        for cell in state.iter_mut() {
            *cell *= decay;
        }

        let delta: Vec<f32> = (0..self.value_dim)
            .map(|column| {
                let memory: f64 = state
                    .iter()
                    .skip(column)
                    .step_by(self.value_dim)
                    .zip(key)
                    .map(|(cell, component)| f64::from(*cell) * f64::from(*component))
                    .sum();
                (value[column] - narrow(memory)) * beta
            })
            .collect();
        state
            .chunks_exact_mut(self.value_dim)
            .zip(key)
            .for_each(|(row, component)| {
                row.iter_mut()
                    .zip(&delta)
                    .for_each(|(cell, change)| *cell += component * change);
            });
        (0..self.value_dim)
            .map(|column| {
                let read: f64 = state
                    .iter()
                    .skip(column)
                    .step_by(self.value_dim)
                    .zip(query)
                    .map(|(cell, component)| f64::from(*cell) * f64::from(*component))
                    .sum();
                narrow(read)
            })
            .collect()
    }

    /// Runs the block on the mixed hidden vector.
    #[must_use]
    pub fn forward(&self, (state, input): (&mut GdnState, &[f32])) -> Vec<f32> {
        let precision = self.precision;
        let projected = precision.linear((&self.in_qkv, input));
        let gate = precision.linear((&self.in_z, input));
        let raw_beta = precision.linear((&self.in_b, input));
        let raw_decay = precision.linear((&self.in_a, input));

        let convolved = self.conv.step((&mut state.history, &projected));
        let activated = precision.map((&convolved, silu));
        let key_total = self.key_heads * self.key_dim;
        let (queries, rest) = activated.split_at(key_total);
        let (keys, values) = rest.split_at(key_total);

        let betas = precision.map((&raw_beta, sigmoid));
        let root = float(self.key_dim).sqrt();
        let per_key_head = self.value_heads / self.key_heads;
        let head_state = self.key_dim * self.value_dim;
        let output: Vec<f32> = state
            .recurrent
            .chunks_exact_mut(head_state)
            .zip(values.chunks_exact(self.value_dim))
            .enumerate()
            .flat_map(|(head, (cells, value))| {
                let source = (head / per_key_head) * self.key_dim;
                let mut query = queries[source..source + self.key_dim].to_vec();
                let mut key = keys[source..source + self.key_dim].to_vec();
                l2_normalize((&mut query, self.epsilon));
                l2_normalize((&mut key, self.epsilon));
                for component in &mut query {
                    *component /= root;
                }

                let log_decay =
                    -self.a_log[head].exp() * softplus(raw_decay[head] + self.dt_bias[head]);
                self.delta_rule(DeltaStep {
                    state: cells,
                    query: &query,
                    key: &key,
                    value,
                    beta: betas[head],
                    decay: log_decay.exp(),
                })
            })
            .collect();
        let rounded = precision.map((&output, |value| value));
        precision.linear((&self.out, &self.gated_norm((&rounded, &gate))))
    }
}

/// The highest-scoring groups. Equal scores keep the lowest group index, which is what the
/// `deterministic` mode of Hugging Face's `select_topk_indices` does. Its default, `torch.topk`,
/// leaves ties undefined, and scores of exactly 0 are common: see the spec.
fn top_groups((scores, budget): (&[f32], usize)) -> Vec<usize> {
    let mut ranked: Vec<usize> = (0..scores.len()).collect();
    ranked.sort_by(|left, right| scores[*right].total_cmp(&scores[*left]));
    ranked.truncate(budget);
    ranked
}

/// A QSA layer's sequence state.
#[derive(Debug, Clone, Default)]
pub struct QsaState {
    /// Cached keys, `[tokens, kv_heads, head_dim]`.
    pub keys: Vec<f32>,
    /// Cached values, `[tokens, kv_heads, head_dim]`.
    pub values: Vec<f32>,
    /// Tokens seen.
    pub count: usize,
    /// Compressed indexer keys, `[groups, indexer_dim]`.
    pub compressed: Vec<f32>,
    /// Raw indexer keys of the incomplete group.
    pub pending: Vec<f32>,
    /// The first pending token's rotation.
    pub pending_rotation: Option<Rotation>,
}

/// A QSA `Attention` block with its indexer.
#[derive(Debug)]
pub struct Qsa {
    /// `q_proj`.
    q_proj: Matrix,
    /// `k_proj`.
    k_proj: Matrix,
    /// `v_proj`.
    v_proj: Matrix,
    /// `o_proj`.
    o_proj: Matrix,
    /// `q_norm`.
    q_norm: RmsNorm,
    /// `k_norm`.
    k_norm: RmsNorm,
    /// `index_qk_proj`.
    index_proj: Matrix,
    /// `q_layernorm`.
    index_q_norm: RmsNorm,
    /// `k_layernorm`.
    index_k_norm: RmsNorm,
    /// Query heads.
    heads: usize,
    /// Key and value heads.
    kv_heads: usize,
    /// Dimensions per head.
    head_dim: usize,
    /// Indexer query heads.
    index_heads: usize,
    /// Dimensions per indexer head.
    index_dim: usize,
    /// Groups the top-k keeps.
    group_budget: usize,
    /// Tokens per group.
    group: usize,
    /// The graph's dtype.
    precision: Precision,
}

impl Qsa {
    /// Loads the block at `name`.
    ///
    /// # Errors
    ///
    /// Returns an error if a tensor cannot be read or has the wrong shape.
    pub fn load((weights, name, shape): (&dyn Weights, &str, &Shape)) -> Result<Self, Error> {
        let (hidden, heads, kv_heads) = (shape.hidden, shape.qsa_heads, shape.qsa_kv_heads);
        let (head_dim, index_dim) = (shape.qsa_head_dim, shape.indexer_head_dim);
        let index_out = (shape.indexer_heads + 1) * index_dim;
        let index = format!("{name}.indexer");
        Ok(Self {
            q_proj: load_matrix((
                weights,
                &format!("{name}.q_proj.weight"),
                heads * head_dim * 2,
                hidden,
            ))?,
            k_proj: load_matrix((
                weights,
                &format!("{name}.k_proj.weight"),
                kv_heads * head_dim,
                hidden,
            ))?,
            v_proj: load_matrix((
                weights,
                &format!("{name}.v_proj.weight"),
                kv_heads * head_dim,
                hidden,
            ))?,
            o_proj: load_matrix((
                weights,
                &format!("{name}.o_proj.weight"),
                hidden,
                heads * head_dim,
            ))?,
            q_norm: load_norm((
                weights,
                &format!("{name}.q_norm"),
                head_dim,
                head_dim,
                shape,
            ))?,
            k_norm: load_norm((
                weights,
                &format!("{name}.k_norm"),
                head_dim,
                head_dim,
                shape,
            ))?,
            index_proj: load_matrix((
                weights,
                &format!("{index}.index_qk_proj.weight"),
                index_out,
                hidden,
            ))?,
            index_q_norm: load_norm((
                weights,
                &format!("{index}.q_layernorm"),
                index_dim,
                index_dim,
                shape,
            ))?,
            index_k_norm: load_norm((
                weights,
                &format!("{index}.k_layernorm"),
                index_dim,
                index_dim,
                shape,
            ))?,
            heads,
            kv_heads,
            head_dim,
            index_heads: shape.indexer_heads,
            index_dim,
            group_budget: shape.indexer_budget / shape.indexer_group,
            group: shape.indexer_group,
            precision: shape.precision,
        })
    }

    /// Applies `RMSNorm` to each head of `heads`, whose norm weight covers one head.
    fn norm_heads((norm, heads, dim): (&RmsNorm, &[f32], usize)) -> Vec<f32> {
        heads
            .chunks_exact(dim)
            .flat_map(|head| norm.apply(head))
            .collect()
    }

    /// Updates the indexer and selects the cells this query may attend to. The current token is
    /// already counted, and a group completed by it is already visible.
    fn select(&self, (state, input, rotation): (&mut QsaState, &[f32], &Rotation)) -> Vec<usize> {
        let precision = self.precision;
        let projected = precision.linear((&self.index_proj, input));
        let (raw_queries, raw_key) = projected.split_at(self.index_heads * self.index_dim);
        let mut queries = Self::norm_heads((&self.index_q_norm, raw_queries, self.index_dim));
        queries
            .chunks_exact_mut(self.index_dim)
            .for_each(|head| rotation.rotate(head));

        if state.pending.is_empty() {
            state.pending_rotation = Some(rotation.clone());
        }

        state.pending.extend_from_slice(raw_key);
        if state.pending.len() == self.group * self.index_dim {
            self.compress(state);
        }

        let complete = state.count / self.group;
        let root = f64::from(float(self.index_dim).sqrt());
        let scores: Vec<f32> = state
            .compressed
            .chunks_exact(self.index_dim)
            .map(|key| {
                let total: f64 = queries
                    .chunks_exact(self.index_dim)
                    .map(|query| f64::from(narrow(dot((query, key))).max(0.0)))
                    .sum();
                narrow(total / root)
            })
            .collect();
        top_groups((&scores[..complete], self.group_budget))
            .into_iter()
            .flat_map(|group| (0..self.group).map(move |offset| group * self.group + offset))
            .chain((complete * self.group..state.count).take(self.group - 1))
            .collect()
    }

    /// Compresses the completed group: mean, norm, then rotation by its first token's position.
    fn compress(&self, state: &mut QsaState) {
        let precision = self.precision;
        let mean: Vec<f32> = (0..self.index_dim)
            .map(|index| {
                let total: f64 = state
                    .pending
                    .chunks_exact(self.index_dim)
                    .map(|key| f64::from(key[index]))
                    .sum();
                precision.round(narrow(total / f64::from(float(self.group))))
            })
            .collect();
        let mut key = self.index_k_norm.apply(&mean);
        if let Some(rotation) = state.pending_rotation.take() {
            rotation.rotate(&mut key);
        }

        state.compressed.extend_from_slice(&key);
        state.pending.clear();
    }

    /// Runs the block. Returns the output and the attended cells.
    #[must_use]
    pub fn forward(
        &self,
        (state, input, rotation): (&mut QsaState, &[f32], &Rotation),
    ) -> (Vec<f32>, Vec<usize>) {
        let precision = self.precision;
        let dim = self.head_dim;
        let projected = precision.linear((&self.q_proj, input));
        let raw_queries: Vec<f32> = projected
            .chunks_exact(dim * 2)
            .flat_map(|pair| pair[..dim].to_vec())
            .collect();
        let raw_gates: Vec<f32> = projected
            .chunks_exact(dim * 2)
            .flat_map(|pair| pair[dim..].to_vec())
            .collect();

        let mut queries = Self::norm_heads((&self.q_norm, &raw_queries, dim));
        let mut keys =
            Self::norm_heads((&self.k_norm, &precision.linear((&self.k_proj, input)), dim));
        let values = precision.linear((&self.v_proj, input));
        queries
            .chunks_exact_mut(dim)
            .for_each(|head| rotation.rotate(head));
        keys.chunks_exact_mut(dim)
            .for_each(|head| rotation.rotate(head));

        state.keys.extend_from_slice(&keys);
        state.values.extend_from_slice(&values);
        state.count += 1;
        let cells = self.select((state, input, rotation));

        let attended: Vec<f32> = queries
            .chunks_exact(dim)
            .enumerate()
            .flat_map(|(head, query)| self.attend((&*state, &cells, head, query)))
            .collect();
        let open = precision.map((&raw_gates, sigmoid));
        let gated = precision.multiply((&attended, &open));
        (precision.linear((&self.o_proj, &gated)), cells)
    }

    /// One head's attention over the selected cells. The score and the attention weight are
    /// rounded, the softmax itself is fp32.
    fn attend(
        &self,
        (state, cells, head, query): (&QsaState, &[usize], usize, &[f32]),
    ) -> Vec<f32> {
        let precision = self.precision;
        let dim = self.head_dim;
        let kv_head = head / (self.heads / self.kv_heads);
        let cell_range = |cell: usize| {
            let start = (cell * self.kv_heads + kv_head) * dim;
            start..start + dim
        };
        let scaling = 1.0 / float(dim).sqrt();
        let scores: Vec<f32> = cells
            .iter()
            .map(|cell| {
                let raw = precision.round(narrow(dot((query, &state.keys[cell_range(*cell)]))));
                precision.round(raw * scaling)
            })
            .collect();
        let weights: Vec<f32> = softmax(&scores)
            .into_iter()
            .map(|weight| precision.round_exact(weight))
            .collect();
        (0..dim)
            .map(|index| {
                let total: f64 = cells
                    .iter()
                    .zip(&weights)
                    .map(|(cell, weight)| {
                        f64::from(*weight) * f64::from(state.values[cell_range(*cell)][index])
                    })
                    .sum();
                precision.round(narrow(total))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::top_groups;

    mod top_groups_choice {
        use super::top_groups;

        #[test]
        fn keeps_the_highest_scores() {
            assert_eq!(top_groups((&[0.1, 0.9, 0.5], 2)), vec![1, 2]);
        }

        #[test]
        fn breaks_ties_towards_the_lowest_group() {
            assert_eq!(top_groups((&[0.0, 0.1, 0.0], 2)), vec![1, 0]);
        }

        #[test]
        fn returns_everything_under_budget() {
            assert_eq!(top_groups((&[0.0, 0.1], 5)).len(), 2);
        }
    }
}
