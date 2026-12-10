//! The sparse mixture of experts.

use super::hyper::load_matrix;
use super::math::{narrow, sigmoid, silu, softmax};
use super::{Error, ExpertWeights, Matrix, Precision, Shape, Weights};

/// `act(gate(x)) * up(x)` through `down`, the body of every expert.
fn expert_forward((precision, weights, input): (Precision, &ExpertWeights, &[f32])) -> Vec<f32> {
    let gate = precision.linear((&weights.gate, input));
    let gate = precision.map((&gate, silu));
    let up = precision.linear((&weights.up, input));
    let product = precision.multiply((&gate, &up));
    precision.linear((&weights.down, &product))
}

/// The experts chosen for one token.
#[derive(Debug, Clone, PartialEq)]
pub struct Routing {
    /// The experts and their rounded weights, in ascending expert order: the order in which
    /// Hugging Face accumulates them, which matters because each addition rounds.
    pub selected: Vec<(usize, f32)>,
    /// Whether the last selected probability equals the first rejected one. `torch.topk` leaves
    /// such a choice undefined; here the lowest index wins.
    pub tied: bool,
}

/// A `SparseMoeBlock`.
#[derive(Debug)]
pub struct Moe {
    /// This block's layer.
    layer: usize,
    /// The router, `[experts, hidden]`.
    router: Matrix,
    /// The always-on expert.
    shared: ExpertWeights,
    /// The shared expert's gate, `[1, hidden]`.
    shared_gate: Matrix,
    /// Experts selected per token.
    per_token: usize,
    /// Whether selected probabilities are renormalized.
    normalize: bool,
    /// The graph's dtype.
    precision: Precision,
}

impl Moe {
    /// Loads a layer's block, without its routed experts.
    ///
    /// # Errors
    ///
    /// Returns an error if a tensor cannot be read or has the wrong shape.
    pub fn load(
        (weights, name, layer, shape): (&dyn Weights, &str, usize, &Shape),
    ) -> Result<Self, Error> {
        let (hidden, width) = (shape.hidden, shape.shared_width);
        let shared = format!("{name}.shared_expert");
        Ok(Self {
            layer,
            router: load_matrix((
                weights,
                &format!("{name}.gate.weight"),
                shape.experts,
                hidden,
            ))?,
            shared: ExpertWeights {
                gate: load_matrix((
                    weights,
                    &format!("{shared}.gate_proj.weight"),
                    width,
                    hidden,
                ))?,
                up: load_matrix((weights, &format!("{shared}.up_proj.weight"), width, hidden))?,
                down: load_matrix((
                    weights,
                    &format!("{shared}.down_proj.weight"),
                    hidden,
                    width,
                ))?,
            },
            shared_gate: load_matrix((
                weights,
                &format!("{name}.shared_expert_gate.weight"),
                1,
                hidden,
            ))?,
            per_token: shape.experts_per_token,
            normalize: shape.normalize_routing,
            precision: shape.precision,
        })
    }

    /// Selects the experts for a token. Equal probabilities keep the lowest expert index; see
    /// [`Routing::tied`].
    #[must_use]
    pub fn route(&self, input: &[f32]) -> Routing {
        let logits = self.precision.linear((&self.router, input));
        let probabilities = softmax(&logits);
        let mut ranked: Vec<(usize, f32)> = probabilities.into_iter().enumerate().collect();
        ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
        let tied = ranked
            .get(self.per_token)
            .is_some_and(|next| next.1.to_bits() == ranked[self.per_token - 1].1.to_bits());
        ranked.truncate(self.per_token);
        let total = narrow(ranked.iter().map(|(_, weight)| f64::from(*weight)).sum());
        let mut selected: Vec<(usize, f32)> = ranked
            .into_iter()
            .map(|(expert, weight)| {
                let weight = if self.normalize {
                    weight / total
                } else {
                    weight
                };
                (expert, self.precision.round(weight))
            })
            .collect();
        selected.sort_by_key(|(expert, _)| *expert);
        Routing { selected, tied }
    }

    /// Runs the block on a routing from [`Moe::route`], reading its experts through `weights`.
    ///
    /// # Errors
    ///
    /// Returns an error if an expert cannot be read.
    pub fn forward(
        &self,
        (weights, routing, input): (&dyn Weights, &Routing, &[f32]),
    ) -> Result<Vec<f32>, Error> {
        let precision = self.precision;
        let shared = expert_forward((precision, &self.shared, input));
        let mut total = vec![0.0; input.len()];
        for (expert, weight) in routing.selected.iter().copied() {
            let routed = weights.expert((self.layer, expert))?;
            let output = expert_forward((precision, &routed, input));
            let scaled = precision.map((&output, |value| value * weight));
            total = precision.plus((&total, &scaled));
        }

        let switch = precision.linear((&self.shared_gate, input));
        let switch = precision.round(sigmoid(precision.round(switch[0])));
        let shared = precision.map((&shared, |value| switch * value));
        Ok(precision.plus((&total, &shared)))
    }
}

#[cfg(test)]
mod tests {
    use super::{Matrix, Moe, Precision, Routing};

    /// A block with a router that reads its logits directly from the input.
    fn block(per_token: usize) -> Moe {
        let identity = |size: usize| Matrix {
            rows: size,
            cols: size,
            data: (0..size * size)
                .map(|i| f32::from(u8::from(i % (size + 1) == 0)))
                .collect(),
        };
        let expert = super::ExpertWeights {
            gate: identity(3),
            up: identity(3),
            down: identity(3),
        };
        Moe {
            layer: 0,
            router: identity(3),
            shared: expert,
            shared_gate: Matrix {
                rows: 1,
                cols: 3,
                data: vec![0.0; 3],
            },
            per_token,
            normalize: true,
            precision: Precision::F32,
        }
    }

    mod route_choice {
        use super::{Routing, block};

        #[test]
        fn returns_normalized_weights_in_ascending_expert_order() {
            let Routing { selected, tied } = block(2).route(&[3.0, 1.0, 2.0]);
            assert_eq!(
                selected.iter().map(|(e, _)| *e).collect::<Vec<_>>(),
                vec![0, 2]
            );
            assert!((selected.iter().map(|(_, w)| w).sum::<f32>() - 1.0).abs() < 1e-6);
            assert!(!tied);
        }

        #[test]
        fn reports_a_tie_across_the_cut_and_keeps_the_lowest_index() {
            let Routing { selected, tied } = block(1).route(&[1.0, 1.0, 0.0]);
            assert_eq!(selected[0].0, 0);
            assert!(tied);
        }

        #[test]
        fn ignores_a_tie_inside_the_selection() {
            assert!(!block(2).route(&[1.0, 1.0, 0.0]).tied);
        }
    }
}
