//! The sparse mixture of experts.

use super::hyper::load_matrix;
use super::math::{THREADS, normalize_weight, relative_exponentials, sigmoid, silu, total_weight};
use super::variation::fingerprint;
use super::{
    Error, ExpertActivations, ExpertWeights, Matrix, Precision, Shape, Variation, Weights,
};
use crate::nvfp4::quantize_activations;

/// An expert projection's input: as it is, or rounded to NVFP4 with the projection's `input_scale` and expanded again.
fn expert_input((values, scale): (&[f32], Option<f32>)) -> Vec<f32> {
    match scale {
        None => values.to_vec(),
        Some(scale) => quantize_activations((values, scale)).dequantized(scale),
    }
}

/// `act(gate(x)) * up(x)` through `down`, the body of every expert. With `input_scale`s of gate, up and down, each
/// projection's input is rounded to NVFP4 first ([`ExpertActivations::W4a4`]).
fn expert_forward(
    (precision, weights, input, scales): (Precision, &ExpertWeights, &[f32], Option<[f32; 3]>),
) -> Vec<f32> {
    let [gate_scale, up_scale, down_scale] = scales.map_or([None; 3], |scales| scales.map(Some));
    let gate = precision.linear((&weights.gate, &expert_input((input, gate_scale))));
    let gate = precision.map((&gate, silu));
    let up = precision.linear((&weights.up, &expert_input((input, up_scale))));
    let product = precision.multiply((&gate, &up));
    let output = if Variation::current().partial_sums {
        Precision::F32
    } else {
        precision
    };
    output.linear((&weights.down, &expert_input((&product, down_scale))))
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

/// A selected expert's index, its weight and its output.
type ExpertTerm = (usize, f32, Vec<f32>);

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
    /// How the routed experts take their inputs.
    activations: ExpertActivations,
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
            activations: shape.expert_activations,
        })
    }

    /// Selects the experts for a token. Equal probabilities keep the lowest expert index; see
    /// [`Routing::tied`].
    #[must_use]
    pub fn route(&self, input: &[f32]) -> Routing {
        let logits = self.precision.linear((&self.router, input));
        let exponentials = relative_exponentials(&logits);
        let everything = total_weight(&exponentials);
        let mut ranked: Vec<(usize, f64)> = exponentials.into_iter().enumerate().collect();
        ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
        let tied = ranked
            .get(self.per_token)
            .is_some_and(|next| next.1.to_bits() == ranked[self.per_token - 1].1.to_bits());
        let context = fingerprint(input) ^ self.layer as u64;
        Variation::current().take_best((
            &mut ranked,
            self.per_token,
            context,
            |left: &(usize, f64), right: &(usize, f64)| left.1.to_bits() == right.1.to_bits(),
        ));
        let total = if self.normalize {
            total_weight(
                &ranked
                    .iter()
                    .map(|(_, weight)| *weight)
                    .collect::<Vec<f64>>(),
            )
        } else {
            everything
        };
        let mut selected: Vec<(usize, f32)> = ranked
            .into_iter()
            .map(|(expert, weight)| {
                (
                    expert,
                    self.precision
                        .round_exact(normalize_weight((weight, total))),
                )
            })
            .collect();
        selected.sort_by_key(|(expert, _)| *expert);
        Routing { selected, tied }
    }

    /// Reads and runs the selected experts, one thread each, up to [`THREADS`] at a time. Returns
    /// their outputs in the routing's order, so the caller's additions do not depend on timing.
    fn run_experts(
        &self,
        (weights, routing, input): (&dyn Weights, &Routing, &[f32]),
    ) -> Result<Vec<Vec<f32>>, Error> {
        let precision = self.precision;
        let variation = Variation::current();
        let run = |expert: usize| {
            let _guard = variation.enter();
            let routed = weights.expert((self.layer, expert))?;
            let scales = match self.activations {
                ExpertActivations::Exact => None,
                ExpertActivations::W4a4 => Some(weights.input_scales((self.layer, expert))?),
            };
            Ok(expert_forward((precision, &routed, input, scales)))
        };
        let mut outputs = Vec::with_capacity(routing.selected.len());
        for group in routing.selected.chunks(THREADS) {
            let results: Vec<Result<Vec<f32>, Error>> = std::thread::scope(|scope| {
                let handles: Vec<_> = group
                    .iter()
                    .map(|(expert, _)| scope.spawn(|| run(*expert)))
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| {
                        handle
                            .join()
                            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                    })
                    .collect()
            });
            for result in results {
                outputs.push(result?);
            }
        }

        Ok(outputs)
    }

    /// [`Variation::partial_sums`]: one fp32 sum per tier, added to the shared expert and rounded
    /// once. An expert is always in the same tier for a given seed, as a resident expert is.
    fn combine_partials(&self, (terms, shared, switch): (&[ExpertTerm], &[f32], f32)) -> Vec<f32> {
        let variation = Variation::current();
        let mut tiers = [vec![0.0f32; shared.len()], vec![0.0f32; shared.len()]];
        for (expert, weight, output) in terms {
            let random = variation.random([self.layer as u64, *expert as u64]);
            let tier = &mut tiers[usize::from(random & 1 == 1)];
            tier.iter_mut()
                .zip(output)
                .for_each(|(sum, value)| *sum += value * weight);
        }

        let [main, host] = &tiers;
        main.iter()
            .zip(host)
            .zip(shared)
            .map(|((main, host), shared)| self.precision.round(main + host + switch * shared))
            .collect()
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
        let shared = expert_forward((precision, &self.shared, input, None));
        let outputs = self.run_experts((weights, routing, input))?;
        let mut terms: Vec<ExpertTerm> = routing
            .selected
            .iter()
            .zip(outputs)
            .map(|((expert, weight), output)| (*expert, *weight, output))
            .collect();
        let switch = precision.linear((&self.shared_gate, input));
        let switch = precision.round(sigmoid(precision.round(switch[0])));
        let variation = Variation::current();
        if variation.expert_order {
            variation.shuffle((&mut terms, fingerprint(input) ^ self.layer as u64));
        }

        if variation.partial_sums {
            return Ok(self.combine_partials((&terms, &shared, switch)));
        }

        let mut total = vec![0.0; input.len()];
        for (_, weight, output) in &terms {
            let scaled = precision.map((output, |value| value * weight));
            total = precision.plus((&total, &scaled));
        }

        let shared = precision.map((&shared, |value| switch * value));
        Ok(precision.plus((&total, &shared)))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Error, ExpertActivations, ExpertWeights, Matrix, Moe, Precision, Routing, Variation,
        Weights,
    };
    use crate::reference::Tensor;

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
            activations: ExpertActivations::Exact,
        }
    }

    /// Weights whose experts scale their input by different amounts.
    struct Scaled;

    impl Weights for Scaled {
        fn tensor(&self, _: &str) -> Result<Tensor, Error> {
            unreachable!("the block is already loaded")
        }

        fn integers(&self, _: &str) -> Result<Vec<i64>, Error> {
            unreachable!("the block is already loaded")
        }

        fn row(&self, _: (&str, usize, &mut [f32])) -> Result<(), Error> {
            unreachable!("the block is already loaded")
        }

        fn ngram_row(&self, _: (usize, &mut [f32])) -> Result<(), Error> {
            unreachable!("the block is already loaded")
        }

        fn expert(&self, (_, expert): (usize, usize)) -> Result<ExpertWeights, Error> {
            let diagonal = |scale: f32| Matrix {
                rows: 3,
                cols: 3,
                data: (0..9u8)
                    .map(|i| f32::from(u8::from(i % 4 == 0)) * scale)
                    .collect(),
            };
            let scale = [1.0, -0.37, 2.71][expert];
            Ok(ExpertWeights {
                gate: diagonal(1.0),
                up: diagonal(scale),
                down: diagonal(1.0),
            })
        }
    }

    mod expert_forward_w4a4 {
        use super::super::{expert_forward, silu};
        use super::{ExpertWeights, Matrix, Precision};
        use crate::nvfp4::quantize_activations;

        /// The identity of a size.
        fn identity(size: usize) -> Matrix {
            Matrix {
                rows: size,
                cols: size,
                data: (0..size * size)
                    .map(|i| f32::from(u8::from(i % (size + 1) == 0)))
                    .collect(),
            }
        }

        #[test]
        fn rounds_the_input_of_each_projection_with_its_own_scale() {
            let input: Vec<f32> = (0..16u8).map(|i| f32::from(i) * 0.013 - 0.09).collect();
            let expert = ExpertWeights {
                gate: identity(16),
                up: identity(16),
                down: identity(16),
            };
            let scales = [0.0021, 0.0034, 0.0057];
            let output = expert_forward((Precision::F32, &expert, &input, Some(scales)));
            let gate = quantize_activations((&input, scales[0])).dequantized(scales[0]);
            let up = quantize_activations((&input, scales[1])).dequantized(scales[1]);
            let hidden: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
            let expected = quantize_activations((&hidden, scales[2])).dequantized(scales[2]);
            assert_eq!(output, expected);
            let exact = expert_forward((Precision::F32, &expert, &input, None));
            assert_ne!(output, exact);
        }
    }

    mod forward_variations {
        use super::{Precision, Scaled, Variation, block};
        use std::collections::BTreeSet;

        /// The distinct outputs over many inputs and seeds, and the largest distance from the plain
        /// output.
        fn distinct(make: fn(u64) -> Variation) -> (usize, f32) {
            let mut moe = block(3);
            moe.precision = Precision::Bf16;
            let mut changed = BTreeSet::new();
            let mut largest = 0.0f32;
            for step in 0..20u8 {
                let input = [
                    0.31 + f32::from(step) * 0.07,
                    -0.77,
                    1.13 - f32::from(step) * 0.03,
                ]
                .map(crate::reference::bf16_round);
                let routing = moe.route(&input);
                let plain = moe.forward((&Scaled, &routing, &input)).unwrap();
                for seed in 0..10 {
                    let _guard = make(seed).enter();
                    let varied = moe.forward((&Scaled, &routing, &input)).unwrap();
                    for (a, b) in plain.iter().zip(&varied) {
                        largest = largest.max((a - b).abs());
                        if a.to_bits() != b.to_bits() {
                            changed.insert((step, seed));
                        }
                    }
                }
            }

            (changed.len(), largest)
        }

        #[test]
        fn expert_order_changes_some_outputs_slightly() {
            let (changed, largest) = distinct(|seed| Variation {
                seed,
                expert_order: true,
                ..Variation::default()
            });
            assert!(changed > 0);
            assert!(largest < 0.05, "{largest}");
        }

        #[test]
        fn partial_sums_change_some_outputs_slightly() {
            let (changed, largest) = distinct(|seed| Variation {
                seed,
                partial_sums: true,
                ..Variation::default()
            });
            assert!(changed > 0);
            assert!(largest < 0.05, "{largest}");
        }
    }

    mod route_choice {
        use super::{Matrix, Precision, Routing, block};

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
        fn rounds_the_exact_weight_once() {
            // Step 9, layer 7 of the first `tiny-bf16`: the exact weight of expert 3 is
            // 0.49707035, just above the BF16 midpoint 0.4970703125. Rounding its fp32
            // probabilities first lands on the midpoint and then on the wrong side.
            let logits = [
                0xbec7_0000,
                0x3ee8_0000,
                0xbe09_0000,
                0x3ee2_0000,
                0xbef6_0000,
                0xbe47_0000,
            ]
            .map(f32::from_bits);
            let identity = Matrix {
                rows: 6,
                cols: 6,
                data: (0..36).map(|i| f32::from(u8::from(i % 7 == 0))).collect(),
            };
            let mut moe = block(2);
            moe.router = identity;
            moe.precision = Precision::Bf16;
            let Routing { selected, .. } = moe.route(&logits);
            assert_eq!(selected[0].0, 1);
            assert_eq!(selected[0].1.to_bits(), 0x3f01_0000);
            assert_eq!(selected[1].0, 3);
            assert_eq!(selected[1].1.to_bits(), 0x3eff_0000);
        }

        #[test]
        fn ignores_a_tie_inside_the_selection() {
            assert!(!block(2).route(&[1.0, 1.0, 0.0]).tied);
        }
    }
}
