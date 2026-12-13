//! `DFlash` 2: five causal layers that propose a block of tokens from the target's hidden states.

use std::path::Path;

use crate::geometry::{HIDDEN, VOCAB};
use crate::reference::{Error, Matrix, Precision, Rope, Rotation};
use crate::safetensors::{Dtype, SafetensorsIndex};

/// Rows of a block: the anchor and the proposals.
pub const BLOCK_ROWS: usize = 8;
/// The token in the rows that propose.
pub const MASK_TOKEN: u32 = 248_077;
/// The target's layers whose attention input is tapped. The checkpoint's `target_layer_ids` are one less.
pub const TAPPED_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];
/// Values of one position's features.
pub const FEATURE_WIDTH: usize = TAPPED_LAYERS.len() * HIDDEN;
/// Positions a row attends to, its own included.
pub const WINDOW_CELLS: usize = 2048;
/// Candidates of each proposal.
pub const CANDIDATES: usize = 16;

/// Layers.
const LAYERS: usize = 5;
/// Query heads.
const HEADS: usize = 16;
/// Key and value heads.
const KV_HEADS: usize = 2;
/// Dimensions of a head.
const HEAD_DIM: usize = 128;
/// Values of a position's keys, and of its values, in one layer.
const CELL: usize = KV_HEADS * HEAD_DIM;
/// Width of the feed-forward layer.
const FEED_FORWARD: usize = 6144;
/// Terms of the convolution.
const TAPS: usize = 2;
/// Channel groups of the convolution.
const GROUPS: usize = 128;
/// Channels of a group.
const GROUP_CHANNELS: usize = HIDDEN / GROUPS;
/// Rank of the selector.
const RANK: usize = 256;
/// The variance floor of the norms.
const EPSILON: f32 = 1e-6;

/// Narrows a sum.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the sums are rounded to fp32 on purpose"
)]
fn narrow(value: f64) -> f32 {
    value as f32
}

/// The dot product in `f64`.
fn dot((left, right): (&[f32], &[f32])) -> f64 {
    left.iter()
        .zip(right)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum()
}

/// `w * x * rsqrt(mean(x²) + eps)`, unrounded. The weight multiplies directly, not as `1 + w`.
fn normalize((weight, values): (&[f32], &[f32])) -> Vec<f32> {
    #[expect(clippy::cast_precision_loss, reason = "at most 2,048 values")]
    let mean = narrow(dot((values, values)) / values.len() as f64);
    let scale = 1.0 / (mean + EPSILON).sqrt();
    values
        .iter()
        .zip(weight)
        .map(|(value, weight)| value * scale * weight)
        .collect()
}

/// Rounds every value.
fn rounded((precision, values): (Precision, &[f32])) -> Vec<f32> {
    precision.map((values, |value| value))
}

/// Reads the checkpoint's tensors.
struct Reader {
    /// The checkpoint.
    index: SafetensorsIndex,
    /// The dtype to compute in.
    precision: Precision,
}

impl Reader {
    /// A BF16 tensor of this shape.
    fn values(&self, (name, shape): (&str, &[usize])) -> Result<Vec<f32>, Error> {
        let failed = |reason: String| Error::Tensor {
            name: name.to_owned(),
            reason,
        };
        let info = self
            .index
            .tensor(name)
            .ok_or_else(|| failed("not in the checkpoint".to_owned()))?;
        if info.dtype != Dtype::Bf16 || info.shape != shape {
            return Err(failed(format!(
                "{} {:?}, expected BF16 {shape:?}",
                info.dtype.name(),
                info.shape
            )));
        }

        let mut bytes = vec![0; info.byte_len];
        self.index.read((name, &mut bytes))?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
            .collect())
    }

    /// A linear layer.
    fn matrix(&self, (name, rows, cols): (&str, usize, usize)) -> Result<Matrix, Error> {
        Ok(Matrix {
            rows,
            cols,
            data: self.values((&format!("{name}.weight"), &[rows, cols]))?,
        })
    }
}

/// One sublayer's grouped dynamic convolution.
#[derive(Debug)]
struct Convolution {
    /// `[side, tap, channel]`.
    base: Vec<f32>,
    /// Gives the corrections, `[side, tap, group]`.
    projection: Matrix,
    /// The graph's dtype.
    precision: Precision,
}

impl Convolution {
    /// Reads one.
    fn load((reader, name): (&Reader, &str)) -> Result<Self, Error> {
        Ok(Self {
            base: reader.values((&format!("{name}.base_kernel"), &[2, TAPS, HIDDEN]))?,
            projection: reader.matrix((
                &format!("{name}.kernel_projection"),
                2 * TAPS * GROUPS,
                HIDDEN,
            ))?,
            precision: reader.precision,
        })
    }

    /// The corrections of each row, from the sublayer's normalized input.
    fn corrections(&self, rows: &[Vec<f32>]) -> Vec<Vec<f32>> {
        rows.iter()
            .map(|row| self.precision.linear((&self.projection, row)))
            .collect()
    }

    /// Convolves one side. Row 0 has nothing behind it.
    fn apply(&self, (side, rows, corrections): (usize, &[Vec<f32>], &[Vec<f32>])) -> Vec<Vec<f32>> {
        let term = |tap: usize, row: usize, channel: usize| {
            let Some(source) = row.checked_sub(tap) else {
                return 0.0;
            };
            let base = self.base[(side * TAPS + tap) * HIDDEN + channel];
            let correction =
                corrections[row][(side * TAPS + tap) * GROUPS + channel / GROUP_CHANNELS];
            (base + correction) * rows[source][channel]
        };
        (0..rows.len())
            .map(|row| {
                (0..HIDDEN)
                    .map(|channel| {
                        self.precision
                            .round(term(0, row, channel) + term(1, row, channel))
                    })
                    .collect()
            })
            .collect()
    }
}

/// One layer.
#[derive(Debug)]
struct Layer {
    /// `input_layernorm`.
    attention_norm: Vec<f32>,
    /// `attention_conv`.
    attention_conv: Convolution,
    /// `q_proj`.
    q_proj: Matrix,
    /// `k_proj`.
    k_proj: Matrix,
    /// `v_proj`.
    v_proj: Matrix,
    /// `o_proj`.
    o_proj: Matrix,
    /// `q_norm`.
    q_norm: Vec<f32>,
    /// `k_norm`.
    k_norm: Vec<f32>,
    /// `post_attention_layernorm`.
    feed_norm: Vec<f32>,
    /// `mlp_conv`.
    feed_conv: Convolution,
    /// `mlp.gate_proj`.
    gate: Matrix,
    /// `mlp.up_proj`.
    up: Matrix,
    /// `mlp.down_proj`.
    down: Matrix,
    /// The graph's dtype.
    precision: Precision,
}

/// A position's keys and values in one layer.
#[derive(Debug, Clone)]
struct Cell {
    /// `[2, 128]`, rotated.
    keys: Vec<f32>,
    /// `[2, 128]`.
    values: Vec<f32>,
}

/// Normalizes each head and rotates it, rounding once.
fn rotated((precision, norm, rotation, heads): (Precision, &[f32], &Rotation, &[f32])) -> Vec<f32> {
    heads
        .as_chunks::<HEAD_DIM>()
        .0
        .iter()
        .flat_map(|head| {
            let mut head = normalize((norm, head));
            rotation.rotate(&mut head);
            rounded((precision, &head))
        })
        .collect()
}

impl Layer {
    /// Reads one.
    fn load((reader, index): (&Reader, usize)) -> Result<Self, Error> {
        let name = format!("layers.{index}");
        let norm = |suffix: &str, length: usize| {
            reader.values((&format!("{name}.{suffix}.weight"), &[length]))
        };
        let matrix = |suffix: &str, rows: usize, cols: usize| {
            reader.matrix((&format!("{name}.{suffix}"), rows, cols))
        };
        Ok(Self {
            attention_norm: norm("input_layernorm", HIDDEN)?,
            attention_conv: Convolution::load((reader, &format!("{name}.attention_conv")))?,
            q_proj: matrix("self_attn.q_proj", HEADS * HEAD_DIM, HIDDEN)?,
            k_proj: matrix("self_attn.k_proj", CELL, HIDDEN)?,
            v_proj: matrix("self_attn.v_proj", CELL, HIDDEN)?,
            o_proj: matrix("self_attn.o_proj", HIDDEN, HEADS * HEAD_DIM)?,
            q_norm: norm("self_attn.q_norm", HEAD_DIM)?,
            k_norm: norm("self_attn.k_norm", HEAD_DIM)?,
            feed_norm: norm("post_attention_layernorm", HIDDEN)?,
            feed_conv: Convolution::load((reader, &format!("{name}.mlp_conv")))?,
            gate: matrix("mlp.gate_proj", FEED_FORWARD, HIDDEN)?,
            up: matrix("mlp.up_proj", FEED_FORWARD, HIDDEN)?,
            down: matrix("mlp.down_proj", HIDDEN, FEED_FORWARD)?,
            precision: reader.precision,
        })
    }

    /// The cell of a position, from its context vector or from a block row's attention input.
    fn cell(&self, (input, rotation): (&[f32], &Rotation)) -> Cell {
        let keys = self.precision.linear((&self.k_proj, input));
        Cell {
            keys: rotated((self.precision, &self.k_norm, rotation, &keys)),
            values: self.precision.linear((&self.v_proj, input)),
        }
    }

    /// One row's attention over the cells it sees.
    fn attend((precision, queries, cells): (Precision, &[f32], &[&Cell])) -> Vec<f32> {
        let scale = 1.0 / 128f64.sqrt();
        queries
            .as_chunks::<HEAD_DIM>()
            .0
            .iter()
            .enumerate()
            .flat_map(|(head, query)| {
                let start = head / (HEADS / KV_HEADS) * HEAD_DIM;
                let part = start..start + HEAD_DIM;
                let scores: Vec<f64> = cells
                    .iter()
                    .map(|cell| dot((query, &cell.keys[part.clone()])) * scale)
                    .collect();
                let mut sums = vec![0f64; HEAD_DIM];
                for (cell, weight) in cells.iter().zip(softmax(&scores)) {
                    for (sum, value) in sums.iter_mut().zip(&cell.values[part.clone()]) {
                        *sum += weight * f64::from(*value);
                    }
                }

                sums.into_iter()
                    .map(|sum| precision.round(narrow(sum)))
                    .collect::<Vec<f32>>()
            })
            .collect()
    }

    /// The attention of a block whose first row follows the cells of `state`.
    fn attention(
        &self,
        (state, rope, index, inputs): (&ContextState, &Rope, usize, &[Vec<f32>]),
    ) -> Vec<Vec<f32>> {
        let rotations: Vec<Rotation> = (0..inputs.len())
            .map(|row| rope.at(state.count + row))
            .collect();
        let block: Vec<Cell> = inputs
            .iter()
            .zip(&rotations)
            .map(|(input, rotation)| self.cell((input, rotation)))
            .collect();
        inputs
            .iter()
            .enumerate()
            .map(|(row, input)| {
                let queries = self.precision.linear((&self.q_proj, input));
                let queries = rotated((self.precision, &self.q_norm, &rotations[row], &queries));
                let seen: Vec<&Cell> = state.cells[index]
                    .iter()
                    .chain(&block[..=row])
                    .rev()
                    .take(WINDOW_CELLS)
                    .collect();
                self.precision.linear((
                    &self.o_proj,
                    &Self::attend((self.precision, &queries, &seen)),
                ))
            })
            .collect()
    }

    /// The feed-forward layer of one row.
    fn feed_forward(&self, input: &[f32]) -> Vec<f32> {
        let gate = self.precision.linear((&self.gate, input));
        let up = self.precision.linear((&self.up, input));
        let hidden: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(gate, up)| self.precision.round(gate / (1.0 + (-gate).exp()) * up))
            .collect();
        self.precision.linear((&self.down, &hidden))
    }

    /// Runs the layer over a block.
    fn forward(
        &self,
        (state, rope, index, rows): (&ContextState, &Rope, usize, &[Vec<f32>]),
    ) -> Vec<Vec<f32>> {
        let normed = normed((self.precision, &self.attention_norm, rows));
        let corrections = self.attention_conv.corrections(&normed);
        let inputs = self.attention_conv.apply((0, &normed, &corrections));
        let outputs = self.attention((state, rope, index, &inputs));
        let rows = plus((
            self.precision,
            rows,
            &self.attention_conv.apply((1, &outputs, &corrections)),
        ));

        let normed = self::normed((self.precision, &self.feed_norm, &rows));
        let corrections = self.feed_conv.corrections(&normed);
        let outputs: Vec<Vec<f32>> = self
            .feed_conv
            .apply((0, &normed, &corrections))
            .iter()
            .map(|input| self.feed_forward(input))
            .collect();
        plus((
            self.precision,
            &rows,
            &self.feed_conv.apply((1, &outputs, &corrections)),
        ))
    }
}

/// Normalizes every row.
fn normed((precision, weight, rows): (Precision, &[f32], &[Vec<f32>])) -> Vec<Vec<f32>> {
    rows.iter()
        .map(|row| rounded((precision, &normalize((weight, row)))))
        .collect()
}

/// Adds a residual to every row.
fn plus((precision, rows, outputs): (Precision, &[Vec<f32>], &[Vec<f32>])) -> Vec<Vec<f32>> {
    rows.iter()
        .zip(outputs)
        .map(|(row, output)| precision.plus((row, output)))
        .collect()
}

/// The softmax in `f64`.
fn softmax(scores: &[f64]) -> Vec<f64> {
    let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|score| (score - best).exp()).collect();
    let total: f64 = weights.iter().sum();
    weights.into_iter().map(|weight| weight / total).collect()
}

/// The committed positions' cells. It keeps all of them, and a block reads the last [`WINDOW_CELLS`].
#[derive(Debug, Clone)]
pub struct ContextState {
    /// Committed positions.
    count: usize,
    /// For each layer, its cells from the first position whose features were given.
    cells: Vec<Vec<Cell>>,
}

impl ContextState {
    /// The state of a sequence whose first `count` positions are not known to the drafter.
    #[must_use]
    pub fn after(count: usize) -> Self {
        Self {
            count,
            cells: vec![Vec::new(); LAYERS],
        }
    }

    /// Committed positions.
    #[must_use]
    pub fn count(&self) -> usize {
        self.count
    }

    /// The keys and values of a layer's last position, `[2, 128]` each.
    #[must_use]
    pub fn last(&self, layer: usize) -> Option<(&[f32], &[f32])> {
        self.cells[layer]
            .last()
            .map(|cell| (cell.keys.as_slice(), cell.values.as_slice()))
    }
}

/// The best logits of a row.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidates {
    /// Their ids, best first, the lower id first among equals.
    pub ids: Vec<u32>,
    /// Their logits.
    pub values: Vec<f32>,
}

impl Candidates {
    /// The [`CANDIDATES`] best of a row of logits.
    #[must_use]
    pub fn best(logits: &[f32]) -> Self {
        let mut ranked: Vec<(u32, f32)> = (0..).zip(logits.iter().copied()).collect();
        ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
        ranked.truncate(CANDIDATES);
        Self {
            ids: ranked.iter().map(|(id, _)| *id).collect(),
            values: ranked.iter().map(|(_, value)| *value).collect(),
        }
    }
}

/// The drafter, without the target's embedding and head.
#[derive(Debug)]
pub struct Dflash {
    /// `fc`.
    fc: Matrix,
    /// `hidden_norm`.
    hidden_norm: Vec<f32>,
    /// The layers.
    layers: Vec<Layer>,
    /// `norm`.
    norm: Vec<f32>,
    /// `candidate_selector.hidden_projection`.
    projection: Matrix,
    /// `candidate_selector.predecessor_codebook`.
    predecessors: Matrix,
    /// `candidate_selector.successor_codebook`.
    successors: Matrix,
    /// The rotary embedding over a whole head.
    rope: Rope,
    /// The graph's dtype.
    precision: Precision,
}

impl Dflash {
    /// Loads the checkpoint in `directory`. The model is BF16; fp32 is for comparing the maths with other
    /// implementations, without their rounding.
    ///
    /// # Errors
    ///
    /// Fails if a tensor is missing, has another shape or cannot be read.
    pub fn load((directory, precision): (&Path, Precision)) -> Result<Self, Error> {
        let reader = Reader {
            index: SafetensorsIndex::open(directory)?,
            precision,
        };
        let codebook = |name: &str| {
            Ok::<_, Error>(Matrix {
                rows: VOCAB,
                cols: RANK,
                data: reader.values((&format!("candidate_selector.{name}"), &[VOCAB, RANK]))?,
            })
        };
        Ok(Self {
            fc: reader.matrix(("fc", HIDDEN, FEATURE_WIDTH))?,
            hidden_norm: reader.values(("hidden_norm.weight", &[HIDDEN]))?,
            layers: (0..LAYERS)
                .map(|index| Layer::load((&reader, index)))
                .collect::<Result<_, _>>()?,
            norm: reader.values(("norm.weight", &[HIDDEN]))?,
            projection: reader.matrix(("candidate_selector.hidden_projection", RANK, HIDDEN))?,
            predecessors: codebook("predecessor_codebook")?,
            successors: codebook("successor_codebook")?,
            // The sines and cosines are fp32: only the rotated value is rounded.
            rope: Rope::new((1e7, HEAD_DIM, Precision::F32)),
            precision,
        })
    }

    /// The context vector of a position, from its [`FEATURE_WIDTH`] features.
    #[must_use]
    pub fn context(&self, features: &[f32]) -> Vec<f32> {
        let projected = self.precision.linear((&self.fc, features));
        rounded((self.precision, &normalize((&self.hidden_norm, &projected))))
    }

    /// Adds the cells of the next committed position.
    pub fn follow(&self, (state, features): (&mut ContextState, &[f32])) {
        let context = self.context(features);
        let rotation = self.rope.at(state.count);
        for (layer, cells) in self.layers.iter().zip(&mut state.cells) {
            cells.push(layer.cell((&context, &rotation)));
        }

        state.count += 1;
    }

    /// Runs a block from its rows' embeddings. Returns the rows after every layer, and last the normalized ones,
    /// which the head reads.
    #[must_use]
    pub fn block(&self, (state, embeddings): (&ContextState, &[Vec<f32>])) -> Vec<Vec<Vec<f32>>> {
        let mut steps: Vec<Vec<Vec<f32>>> = Vec::with_capacity(LAYERS + 1);
        for (index, layer) in self.layers.iter().enumerate() {
            let rows = steps.last().map_or(embeddings, Vec::as_slice);
            steps.push(layer.forward((state, &self.rope, index, rows)));
        }

        let last = steps.last().map_or(embeddings, Vec::as_slice);
        steps.push(normed((self.precision, &self.norm, last)));
        steps
    }

    /// The scores of a row's candidates after each of `before`: `[before, candidates]`.
    #[must_use]
    pub fn scores(
        &self,
        (hidden, before, candidates): (&[f32], &[u32], &Candidates),
    ) -> Vec<Vec<f64>> {
        let projected = self.precision.linear((&self.projection, hidden));
        let row = |table: &Matrix, id: u32| {
            let start = id as usize * RANK;
            table.data[start..start + RANK].to_vec()
        };
        before
            .iter()
            .map(|id| {
                let context: Vec<f64> = row(&self.predecessors, *id)
                    .iter()
                    .zip(&projected)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .collect();
                candidates
                    .ids
                    .iter()
                    .zip(&candidates.values)
                    .map(|(id, unary)| {
                        let transition: f64 = context
                            .iter()
                            .zip(row(&self.successors, *id))
                            .map(|(a, b)| a * f64::from(b))
                            .sum();
                        f64::from(*unary) + transition
                    })
                    .collect()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    mod best {
        use super::super::{CANDIDATES, Candidates};

        #[test]
        fn ranks_equal_logits_by_id() {
            let mut logits = vec![0.0; 40];
            logits[30] = 2.0;
            logits[7] = 2.0;
            logits[9] = 3.0;
            let best = Candidates::best(&logits);
            assert_eq!(best.ids[..5], [9, 7, 30, 0, 1]);
            assert_eq!(best.ids.len(), CANDIDATES);
        }
    }

    mod apply {
        use super::super::{Convolution, GROUPS, HIDDEN};
        use crate::reference::{Matrix, Precision};

        #[test]
        fn adds_the_row_before_and_never_looks_behind_the_block() {
            // Side 1 only: tap 0 is 1, tap 1 is 2, and group 3 is corrected by 0.5 on tap 1.
            let mut base = vec![0.0; 4 * HIDDEN];
            base[2 * HIDDEN..3 * HIDDEN].fill(1.0);
            base[3 * HIDDEN..].fill(2.0);
            let convolution = Convolution {
                base,
                projection: Matrix {
                    rows: 0,
                    cols: HIDDEN,
                    data: Vec::new(),
                },
                precision: Precision::Bf16,
            };
            let mut corrections = vec![vec![0.0; 4 * GROUPS]; 2];
            corrections[1][3 * GROUPS + 3] = 0.5;
            let rows = [vec![1.0; HIDDEN], vec![10.0; HIDDEN]];
            let out = convolution.apply((1, &rows, &corrections));
            assert_eq!(out[0], vec![1.0; HIDDEN]);
            assert!((out[1][0] - 12.0).abs() < f32::EPSILON);
            assert!((out[1][3 * 16] - 12.5).abs() < f32::EPSILON);
            assert!((out[1][4 * 16] - 12.0).abs() < f32::EPSILON);
        }
    }
}
