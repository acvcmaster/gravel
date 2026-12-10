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

    /// Feeds one token and returns its logits.
    ///
    /// # Errors
    ///
    /// Returns an error if the token is outside the vocabulary or a weight cannot be read.
    pub fn step(&self, (state, token): (&mut State, u32)) -> Result<Vec<f32>, Error> {
        let index = usize::try_from(token).unwrap_or(usize::MAX);
        if index >= self.shape.vocab {
            return Err(Error::Token {
                token,
                vocab: self.shape.vocab,
            });
        }

        let _guard = self.variation.enter();
        let mut embedded = vec![0.0; self.shape.hidden];
        self.weights.row((&self.embedding, index, &mut embedded))?;
        let mut streams = embedded.repeat(self.shape.streams);
        let rotation = self.rope.at(state.position);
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
