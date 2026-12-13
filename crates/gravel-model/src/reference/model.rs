//! The whole text decoder: embedding, layers, final mixer and head.

use super::attention::{Gdn, GdnState, Qsa, QsaState};
use super::hyper::{GatedResidual, load_matrix};
use super::math::{Rope, Rotation};
use super::moe::Moe;
use super::ple::{Ple, PleState};
use super::weights::TEXT_PREFIX;
use super::{Error, Matrix, Shape, Variation, Weights};

/// A layer's attention block.
#[derive(Debug)]
enum Attention {
    /// A Gated `DeltaNet`.
    Gdn(Gdn),
    /// Qwen Sparse Attention.
    Qsa(Qsa),
}

/// One decoder layer.
#[derive(Debug)]
struct Layer {
    /// The PLE block, on one layer only.
    ple: Option<Ple>,
    /// The hyper-connection around attention.
    attention_mix: GatedResidual,
    /// The attention block.
    attention: Attention,
    /// The hyper-connection around the experts.
    moe_mix: GatedResidual,
    /// The experts.
    moe: Moe,
}

/// One layer's sequence state.
#[derive(Debug, Clone)]
enum AttentionState {
    /// Of a GDN layer.
    Gdn(GdnState),
    /// Of a QSA layer.
    Qsa(QsaState),
}

/// Intermediate values of the latest token, for comparison against other implementations.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Trace {
    /// The stream vector after each layer.
    pub layer_outputs: Vec<Vec<f32>>,
    /// The cells attended by each QSA layer.
    pub selections: Vec<Vec<usize>>,
    /// The experts selected by each layer, with their weights.
    pub routing: Vec<Vec<(usize, f32)>>,
    /// How many layers had a router tie across the top-k, resolved towards the lowest index.
    pub routing_ties: usize,
}

/// The state of one sequence, advanced one token at a time.
#[derive(Debug, Clone)]
pub struct State {
    /// Tokens processed so far.
    position: usize,
    /// The PLE block's state.
    ple: PleState,
    /// Each layer's attention state.
    attention: Vec<AttentionState>,
    /// When present, receives the latest token's intermediates.
    trace: Option<Trace>,
}

impl State {
    /// Asks for intermediates to be recorded from now on.
    pub fn enable_trace(&mut self) {
        self.trace = Some(Trace::default());
    }

    /// The latest token's intermediates, if tracing is on.
    #[must_use]
    pub fn trace(&self) -> Option<&Trace> {
        self.trace.as_ref()
    }

    /// Tokens processed so far.
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }
}

/// The text decoder.
pub struct ReferenceModel {
    /// The dimensions.
    shape: Shape,
    /// The on-demand weights.
    weights: Box<dyn Weights>,
    /// The embedding's name; rows are read on demand.
    embedding: String,
    /// The decoder layers.
    layers: Vec<Layer>,
    /// The final hyper-connection.
    mixer: GatedResidual,
    /// The output head.
    head: Matrix,
    /// The rotary embedding.
    rope: Rope,
    /// The harmless changes to apply; none by default.
    variation: Variation,
}

impl std::fmt::Debug for ReferenceModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ReferenceModel")
            .field("shape", &self.shape)
            .finish_non_exhaustive()
    }
}

impl ReferenceModel {
    /// Loads the dense weights. Experts, the embedding and the n-gram table stay on disk.
    ///
    /// # Errors
    ///
    /// Returns an error if a tensor cannot be read or does not fit `shape`.
    pub fn load((weights, shape): (Box<dyn Weights>, Shape)) -> Result<Self, Error> {
        let source: &dyn Weights = weights.as_ref();
        let layers = (0..shape.layers())
            .map(|index| Layer::load((source, index, &shape)))
            .collect::<Result<Vec<Layer>, Error>>()?;
        let mixer = GatedResidual::load((
            source,
            &format!("{TEXT_PREFIX}hyper_connection_mixer"),
            &shape,
            false,
        ))?;
        let head = load_matrix((source, "lm_head.weight", shape.vocab, shape.hidden))?;
        let rope = Rope::new((shape.rope_theta, shape.rope_dim, shape.precision));
        Ok(Self {
            embedding: format!("{TEXT_PREFIX}embed_tokens.weight"),
            weights,
            layers,
            mixer,
            head,
            rope,
            shape,
            variation: Variation::default(),
        })
    }

    /// Applies harmless changes to every later step; see [`Variation`].
    pub fn set_variation(&mut self, variation: Variation) {
        self.variation = variation;
    }

    /// The model's dimensions.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The state at the start of a sequence.
    ///
    /// # Panics
    ///
    /// Panics if no layer holds the PLE block, which needs a config whose PLE layer is out of range.
    #[must_use]
    pub fn new_state(&self) -> State {
        let ple = self
            .layers
            .iter()
            .find_map(|layer| layer.ple.as_ref())
            .map_or_else(
                || unreachable!("Shape requires exactly one PLE layer"),
                Ple::new_state,
            );
        State {
            position: 0,
            ple,
            attention: self
                .layers
                .iter()
                .map(|layer| match &layer.attention {
                    Attention::Gdn(block) => AttentionState::Gdn(block.new_state()),
                    Attention::Qsa(_) => AttentionState::Qsa(QsaState::default()),
                })
                .collect(),
            trace: None,
        }
    }

    /// Saves a sequence's state, so that a long run can continue in another process. Traces are not
    /// part of it.
    #[must_use]
    pub fn save_state(&self, state: &State) -> Vec<u8> {
        let mut output = (state.position as u64).to_le_bytes().to_vec();
        for token in &state.ple.context {
            output.extend(token.to_le_bytes());
        }

        let mut write = |values: &[f32]| {
            output.extend((values.len() as u64).to_le_bytes());
            output.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        };
        state.ple.history.iter().for_each(|row| write(row));
        for attention in &state.attention {
            match attention {
                AttentionState::Gdn(gdn) => {
                    write(&gdn.recurrent);
                    gdn.history.iter().for_each(|row| write(row));
                }
                AttentionState::Qsa(qsa) => {
                    for values in [&qsa.keys, &qsa.values, &qsa.compressed, &qsa.pending] {
                        write(values);
                    }
                }
            }
        }

        output
    }

    /// Restores a state from [`ReferenceModel::save_state`]. Later steps give the same bits as if
    /// the sequence had never been interrupted.
    ///
    /// # Errors
    ///
    /// Returns an error if the bytes were not saved by this model.
    pub fn restore_state(&self, bytes: &[u8]) -> Result<State, Error> {
        let mut state = self.new_state();
        let mut reader = StateReader(bytes);
        state.position = reader.count()?;
        for token in &mut state.ple.context {
            *token = u32::from_le_bytes(reader.take()?);
        }

        for row in &mut state.ple.history {
            *row = reader.values()?;
        }

        for attention in &mut state.attention {
            match attention {
                AttentionState::Gdn(gdn) => {
                    gdn.recurrent = reader.values()?;
                    for row in &mut gdn.history {
                        *row = reader.values()?;
                    }
                }
                AttentionState::Qsa(qsa) => {
                    qsa.keys = reader.values()?;
                    qsa.values = reader.values()?;
                    qsa.compressed = reader.values()?;
                    qsa.pending = reader.values()?;
                    qsa.count = state.position;
                    let waiting = qsa.pending.len() / self.shape.indexer_head_dim;
                    if waiting > 0 {
                        let first = state.position.checked_sub(waiting).ok_or_else(|| {
                            Error::SavedState("more pending tokens than positions".to_owned())
                        })?;
                        qsa.pending_rotation = Some(self.rope.at(first));
                    }
                }
            }
        }

        if reader.0.is_empty() {
            Ok(state)
        } else {
            Err(Error::SavedState("trailing bytes".to_owned()))
        }
    }

    /// Feeds one token and returns its logits.
    ///
    /// # Errors
    ///
    /// Returns an error if the token is outside the vocabulary or a weight cannot be read.
    pub fn step(&self, (state, token): (&mut State, u32)) -> Result<Vec<f32>, Error> {
        let row = StepRow {
            token,
            embedding: None,
            place: [state.position; 3],
        };
        self.step_row((state, &row))
    }

    /// Feeds one token of a prompt with images and returns its logits. A state saved inside an indexer group that
    /// began at another place than its token's index does not restore right.
    ///
    /// # Errors
    ///
    /// As [`Self::step`], and if the row has another width than the model.
    pub fn step_row(&self, (state, row): (&mut State, &StepRow<'_>)) -> Result<Vec<f32>, Error> {
        let token = row.token;
        let index = usize::try_from(token).unwrap_or(usize::MAX);
        if index >= self.shape.vocab {
            return Err(Error::Token {
                token,
                vocab: self.shape.vocab,
            });
        }

        let _guard = self.variation.enter();
        let mut embedded = vec![0.0; self.shape.hidden];
        match row.embedding {
            Some(values) if values.len() == embedded.len() => embedded.copy_from_slice(values),
            Some(values) => {
                return Err(Error::Tensor {
                    name: "an image's row".to_owned(),
                    reason: format!("{} values", values.len()),
                });
            }
            None => self.weights.row((&self.embedding, index, &mut embedded))?,
        }

        let mut streams = embedded.repeat(self.shape.streams);
        let rotation = self.rope.at_place(row.place);
        if let Some(trace) = &mut state.trace {
            *trace = Trace::default();
        }

        for (layer, attention) in self.layers.iter().zip(state.attention.iter_mut()) {
            let context = LayerContext {
                weights: self.weights.as_ref(),
                token,
                rotation: &rotation,
                trace: state.trace.as_mut(),
            };
            streams = layer.forward((context, &mut state.ple, attention, &streams))?;
            if let Some(trace) = &mut state.trace {
                trace.layer_outputs.push(streams.clone());
            }
        }

        state.position += 1;
        let mixed = self.mixer.forward(&streams).mixed;
        Ok(self.shape.precision.linear((&self.head, &mixed)))
    }
}

/// A token with what an image changes about it.
#[derive(Clone, Copy, Debug)]
pub struct StepRow<'a> {
    /// The token, which the n-gram hash sees in any case.
    pub token: u32,
    /// What takes the place of its embedding, if it is an image's.
    pub embedding: Option<&'a [f32]>,
    /// Its position in time, rows and columns.
    pub place: [usize; 3],
}

/// Reads what [`ReferenceModel::save_state`] wrote.
struct StateReader<'a>(&'a [u8]);

impl StateReader<'_> {
    /// The next `N` bytes.
    fn take<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        let (head, rest) = self
            .0
            .split_first_chunk::<N>()
            .ok_or_else(|| Error::SavedState("too short".to_owned()))?;
        self.0 = rest;
        Ok(*head)
    }

    /// The next count.
    fn count(&mut self) -> Result<usize, Error> {
        usize::try_from(u64::from_le_bytes(self.take()?))
            .map_err(|_| Error::SavedState("a count is out of range".to_owned()))
    }

    /// The next length-prefixed values.
    fn values(&mut self) -> Result<Vec<f32>, Error> {
        let count = self.count()?;
        (0..count)
            .map(|_| Ok(f32::from_le_bytes(self.take()?)))
            .collect()
    }
}

/// What every layer of a step shares.
struct LayerContext<'a> {
    /// The on-demand weights.
    weights: &'a dyn Weights,
    /// The current token.
    token: u32,
    /// The current position's rotation.
    rotation: &'a Rotation,
    /// Receives QSA selections when tracing.
    trace: Option<&'a mut Trace>,
}

impl Layer {
    /// Loads one decoder layer.
    fn load((weights, index, shape): (&dyn Weights, usize, &Shape)) -> Result<Self, Error> {
        let name = format!("{TEXT_PREFIX}layers.{index}");
        let ple = if index == shape.ple_layer {
            Some(Ple::load((weights, &format!("{name}.ple"), shape))?)
        } else {
            None
        };
        let attention = if shape.is_gdn[index] {
            Attention::Gdn(Gdn::load((weights, &format!("{name}.linear_attn"), shape))?)
        } else {
            Attention::Qsa(Qsa::load((weights, &format!("{name}.self_attn"), shape))?)
        };
        Ok(Self {
            ple,
            attention_mix: GatedResidual::load((
                weights,
                &format!("{name}.attn_hyper_connection"),
                shape,
                true,
            ))?,
            attention,
            moe_mix: GatedResidual::load((
                weights,
                &format!("{name}.mlp_hyper_connection"),
                shape,
                true,
            ))?,
            moe: Moe::load((weights, &format!("{name}.mlp"), index, shape))?,
        })
    }

    /// Runs the layer on the stream vector.
    fn forward(
        &self,
        (context, ple_state, state, input): (
            LayerContext<'_>,
            &mut PleState,
            &mut AttentionState,
            &[f32],
        ),
    ) -> Result<Vec<f32>, Error> {
        let LayerContext {
            weights,
            token,
            rotation,
            mut trace,
        } = context;
        let added;
        let mut streams = input;
        if let Some(ple) = &self.ple {
            let addition = ple.forward((weights, ple_state, streams, token))?;
            added = ple.sum((streams, &addition));
            streams = &added;
        }

        let mixed = self.attention_mix.forward(streams);
        let output = match (&self.attention, state) {
            (Attention::Gdn(block), AttentionState::Gdn(gdn)) => block.forward((gdn, &mixed.mixed)),
            (Attention::Qsa(block), AttentionState::Qsa(qsa)) => {
                let (output, cells) = block.forward((qsa, &mixed.mixed, rotation));
                if let Some(trace) = trace.as_deref_mut() {
                    trace.selections.push(cells);
                }

                output
            }
            _ => unreachable!("a layer's state is built from its own attention block"),
        };
        let streams = self
            .attention_mix
            .inject((streams, &output, &mixed.injection));

        let mixed = self.moe_mix.forward(&streams);
        let routing = self.moe.route(&mixed.mixed);
        if let Some(trace) = trace {
            trace.routing.push(routing.selected.clone());
            trace.routing_ties += usize::from(routing.tied);
        }

        let output = self.moe.forward((weights, &routing, &mixed.mixed))?;
        Ok(self.moe_mix.inject((&streams, &output, &mixed.injection)))
    }
}
