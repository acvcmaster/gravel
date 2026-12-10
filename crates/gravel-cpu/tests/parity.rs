//! Each SIMD variant against the `f64` scalar reference, on seeded random experts and inputs.
//!
//! Stated tolerance. Let `w` be the row's magnitudes after scales and the global scale, `P` the peak
//! of the input and `H` the peak of the hidden vector:
//!
//! - The result of the whole expert is within `TOLERANCE` of the scale of its row:
//!   `|simd - scalar| <= TOLERANCE * sum(|w_down|) * H`, with `TOLERANCE = 2^-12`. This covers input
//!   quantization to 16 bits through two layers and accumulator rounding, and is checked on all
//!   outputs. `Avx2Float` must meet the same bound.
//! - Silu is covered through the full forward pass, with gates from tiny to saturating.

#![allow(clippy::unwrap_used, reason = "tests")]
#![allow(clippy::cast_possible_truncation, reason = "test data generation")]
#![allow(clippy::cast_precision_loss, reason = "test data generation")]
#![allow(clippy::cast_sign_loss, reason = "test data generation")]
#![allow(missing_docs, reason = "integration test")]
#![allow(clippy::missing_docs_in_private_items, reason = "test helpers")]
#![allow(
    clippy::chunks_exact_to_as_chunks,
    reason = "test code favours plain slices"
)]

use gravel_cpu::format::{
    DOWN_CODE_BYTES, DOWN_SCALE_BYTES, GATE_UP_CODE_BYTES, GATE_UP_SCALE_BYTES,
};
use gravel_cpu::{
    Executor, ExpertError, ExpertJob, ExpertParts, ExpertScratch, ExpertTask, ExpertWeights,
    Kernel, KernelVariant, LayerJob, PoolConfig, SplitJob, TokenInputs, WorkerPool,
};

#[allow(dead_code, reason = "the tests use only the decoders")]
#[path = "../../gravel-model/src/nvfp4.rs"]
mod model_nvfp4;

use model_nvfp4::{decode_e2m1, decode_e4m3};
use std::time::Duration;

/// The tolerance stated at the top of this file.
const TOLERANCE: f64 = 1.0 / 4096.0;
/// The variants under test.
const VARIANTS: [KernelVariant; 3] = [
    KernelVariant::Avx2Float,
    KernelVariant::Avx2,
    KernelVariant::AvxVnni,
];

/// A small seeded generator (xorshift64*), so the suite needs no dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn float(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| (self.next() >> 56) as u8).collect()
    }
}

/// How the scales of a random expert are drawn.
#[derive(Clone, Copy)]
enum Scales {
    /// Bytes like the checkpoint's: positive, near one exponent.
    Realistic,
    /// Any byte a validated checkpoint can hold, including negatives and subnormals.
    Any,
    /// Positive bytes across a given number of octaves, from a low exponent.
    Span(u8),
}

struct Tensors {
    gate: (Vec<u8>, Vec<u8>, f32),
    up: (Vec<u8>, Vec<u8>, f32),
    down: (Vec<u8>, Vec<u8>, f32),
}

fn scale_bytes(rng: &mut Rng, (len, kind): (usize, Scales)) -> Vec<u8> {
    match kind {
        Scales::Any => rng
            .bytes(len)
            .into_iter()
            .map(|byte| if byte & 0x7f == 0x7f { byte - 1 } else { byte })
            .collect(),
        Scales::Realistic => (0..len)
            .map(|_| {
                let draw = rng.next();
                let exponent = 5 + ((draw >> 60) % 4) as u8;
                (exponent << 3) | ((draw >> 50) & 7) as u8
            })
            .collect(),
        Scales::Span(span) => (0..len)
            .map(|index| {
                let draw = rng.next();
                // Make sure both ends of the span occur in every block group.
                let octave = match index % 16 {
                    0 => 0,
                    1 => span,
                    _ => ((draw >> 58) % (u64::from(span) + 1)) as u8,
                };
                ((3 + octave) << 3) | ((draw >> 50) & 7) as u8
            })
            .collect(),
    }
}

fn random_tensors(rng: &mut Rng, kind: Scales) -> Tensors {
    let mut part = |codes, scales| {
        let global = 0.01 + rng.float();
        (rng.bytes(codes), scale_bytes(rng, (scales, kind)), global)
    };
    Tensors {
        gate: part(GATE_UP_CODE_BYTES, GATE_UP_SCALE_BYTES),
        up: part(GATE_UP_CODE_BYTES, GATE_UP_SCALE_BYTES),
        down: part(DOWN_CODE_BYTES, DOWN_SCALE_BYTES),
    }
}

fn weights(tensors: &Tensors) -> ExpertWeights<'_> {
    ExpertWeights::new(ExpertParts {
        gate_codes: &tensors.gate.0,
        gate_scales: &tensors.gate.1,
        gate_global: tensors.gate.2,
        up_codes: &tensors.up.0,
        up_scales: &tensors.up.1,
        up_global: tensors.up.2,
        down_codes: &tensors.down.0,
        down_scales: &tensors.down.1,
        down_global: tensors.down.2,
    })
    .unwrap()
}

/// Inputs of different shapes: uniform, with one outlier, or mostly zero.
fn random_inputs(rng: &mut Rng, tokens: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(tokens * 2048);
    for token in 0..tokens {
        let magnitude = [0.01, 1.0, 30.0][token % 3];
        for index in 0..2048 {
            let value = (rng.float() - 0.5) * magnitude;
            values.push(match token % 4 {
                2 if index == 77 => magnitude * 25.0,
                3 if index % 5 != 0 => 0.0,
                _ => value,
            });
        }
    }

    values
}

/// The definition of the forward pass, with `gravel_model`'s decoders, for one token.
fn definition(tensors: &Tensors, x: &[f32]) -> (Vec<f64>, f64) {
    let matvec = |(codes, scales, global): &(Vec<u8>, Vec<u8>, f32), x: &[f64]| -> Vec<f64> {
        let blocks = x.len() / 16;
        let rows = scales.len() / blocks;
        (0..rows)
            .map(|row| {
                let mut sum = 0.0;
                for (column, value) in x.iter().enumerate() {
                    let byte = codes[row * blocks * 8 + column / 2];
                    let code = if column % 2 == 0 {
                        byte & 0xf
                    } else {
                        byte >> 4
                    };
                    let scale = scales[row * blocks + column / 16];
                    sum += f64::from(decode_e2m1(code)) * f64::from(decode_e4m3(scale)) * value;
                }

                sum * f64::from(*global)
            })
            .collect()
    };
    let x: Vec<f64> = x.iter().map(|value| f64::from(*value)).collect();
    let gate = matvec(&tensors.gate, &x);
    let up = matvec(&tensors.up, &x);
    let hidden: Vec<f64> = gate
        .iter()
        .zip(&up)
        .map(|(gate, up)| gate / (1.0 + (-gate).exp()) * up)
        .collect();
    let peak = hidden
        .iter()
        .fold(0.0f64, |peak, value| peak.max(value.abs()));
    (matvec(&tensors.down, &hidden), peak)
}

/// The sum of the magnitudes of one down row, with its scales and the global scale.
fn down_row_weight(tensors: &Tensors, row: usize) -> f64 {
    let (codes, scales, global) = &tensors.down;
    let mut sum = 0.0;
    for column in 0..512 {
        let byte = codes[row * 256 + column / 2];
        let code = if column % 2 == 0 {
            byte & 0xf
        } else {
            byte >> 4
        };
        let scale = scales[row * 32 + column / 16];
        sum += f64::from(decode_e2m1(code)).abs() * f64::from(decode_e4m3(scale)).abs();
    }

    sum * f64::from(*global)
}

fn forward(
    kernel: Kernel,
    (expert, inputs, tokens): (&ExpertWeights<'_>, TokenInputs<'_>, usize),
) -> Vec<f32> {
    let mut scratch = ExpertScratch::new(tokens);
    let mut out = vec![0.0; tokens * 2048];
    kernel
        .forward(ExpertJob {
            weights: expert,
            inputs,
            tokens: None,
            out: &mut out,
            scratch: &mut scratch,
        })
        .unwrap();
    out
}

/// Checks one output matrix against the definition, returning the worst ratio to the bound.
fn check_against_definition(tensors: &Tensors, (x, out, what): (&[f32], &[f32], &str)) -> f64 {
    let mut worst = 0.0f64;
    for (token, (x, out)) in x.chunks_exact(2048).zip(out.chunks_exact(2048)).enumerate() {
        let (expected, peak) = definition(tensors, x);
        for (row, (value, expected)) in out.iter().zip(&expected).enumerate() {
            let bound = TOLERANCE * down_row_weight(tensors, row) * peak + 1e-30;
            let error = (f64::from(*value) - expected).abs();
            assert!(
                error <= bound,
                "{what} token {token} row {row}: {value} vs {expected}, bound {bound}"
            );
            worst = worst.max(error / bound);
        }
    }

    worst
}

#[test]
fn scalar_reference_matches_the_definition() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let tensors = random_tensors(&mut rng, Scales::Realistic);
    let inputs = random_inputs(&mut rng, 2);
    let kernel = Kernel::with_variant(KernelVariant::Scalar).unwrap();
    let out = forward(kernel, (&weights(&tensors), TokenInputs::F32(&inputs), 2));
    for (x, out) in inputs.chunks_exact(2048).zip(out.chunks_exact(2048)) {
        let (expected, peak) = definition(&tensors, x);
        for (row, (value, expected)) in out.iter().zip(&expected).enumerate() {
            // The reference rounds its gate, up and hidden values to `f32` between matrices.
            let tolerance = 1e-6 * down_row_weight(&tensors, row) * peak + 1e-30;
            assert!((f64::from(*value) - expected).abs() <= tolerance);
        }
    }
}

#[test]
fn every_variant_stays_within_the_tolerance_on_random_experts() {
    let mut rng = Rng(0xfeed_beef_dead_cafe);
    for round in 0..6 {
        let kind = match round {
            0 | 2 => Scales::Realistic,
            1 => Scales::Any,
            3 => Scales::Span(3),
            4 => Scales::Span(5),
            _ => Scales::Span(7),
        };
        let tensors = random_tensors(&mut rng, kind);
        let expert = weights(&tensors);
        for tokens in [1, 2, 3, 8] {
            let inputs = random_inputs(&mut rng, tokens);
            for variant in VARIANTS {
                let kernel = Kernel::with_variant(variant).unwrap();
                let out = forward(kernel, (&expert, TokenInputs::F32(&inputs), tokens));
                let what = format!("{variant:?} round {round} tokens {tokens}");
                let worst = check_against_definition(&tensors, (&inputs, &out, &what));
                println!("{what}: worst error / bound = {worst:.4}");
                assert!(worst <= 1.0, "{what}: ratio {worst}");
            }
        }
    }
}

/// Every weight and every input at the top of its range, for each span class of the folded rows.
#[test]
fn worst_case_values_do_not_overflow_the_integer_accumulators() {
    for span in [0u8, 3, 4, 5, 6, 7, 8, 11] {
        let top = |len: usize, row_blocks: usize| -> Vec<u8> {
            (0..len)
                .map(|index| match (index / row_blocks, index % row_blocks) {
                    // All blocks at the top of the span, except one that sets the bottom.
                    (_, 0) => (3 << 3) | 7,
                    _ => ((3 + span) << 3) | 7,
                })
                .collect()
        };
        let matrix = |codes: usize, scales: usize, blocks: usize| {
            (vec![0x77u8; codes], top(scales, blocks), 1.0e-6f32)
        };
        let tensors = Tensors {
            gate: matrix(GATE_UP_CODE_BYTES, GATE_UP_SCALE_BYTES, 128),
            up: matrix(GATE_UP_CODE_BYTES, GATE_UP_SCALE_BYTES, 128),
            down: matrix(DOWN_CODE_BYTES, DOWN_SCALE_BYTES, 32),
        };
        let expert = weights(&tensors);
        let inputs = vec![1.0f32; 2048 * 2];
        for variant in VARIANTS {
            let kernel = Kernel::with_variant(variant).unwrap();
            for tokens in [1, 2] {
                let out = forward(
                    kernel,
                    (&expert, TokenInputs::F32(&inputs[..tokens * 2048]), tokens),
                );
                let what = format!("{variant:?} span {span} tokens {tokens}");
                check_against_definition(&tensors, (&inputs[..tokens * 2048], &out, &what));
            }
        }
    }
}

#[test]
fn batched_tokens_match_their_single_token_results() {
    let mut rng = Rng(0x0dd0_dd0d_d0dd_0dd1);
    let tensors = random_tensors(&mut rng, Scales::Realistic);
    let expert = weights(&tensors);
    let inputs = random_inputs(&mut rng, 5);
    for variant in VARIANTS {
        let kernel = Kernel::with_variant(variant).unwrap();
        let batch = forward(kernel, (&expert, TokenInputs::F32(&inputs), 5));
        for (x, batched) in inputs.chunks_exact(2048).zip(batch.chunks_exact(2048)) {
            let single = forward(kernel, (&expert, TokenInputs::F32(x), 1));
            let (_, peak) = definition(&tensors, x);
            for (row, (a, b)) in batched.iter().zip(&single).enumerate() {
                let bound = 2.0 * TOLERANCE * down_row_weight(&tensors, row) * peak + 1e-30;
                assert!(f64::from((a - b).abs()) <= bound, "{variant:?} row {row}");
            }
        }
    }
}

/// `f32` to half by truncating the mantissa, for values in the normal range of FP16.
fn to_half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff).cast_signed() - 127 + 15;
    if exponent <= 0 {
        return sign;
    }

    sign | ((exponent as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
}

#[test]
fn fp16_inputs_match_their_f32_equivalents() {
    let mut rng = Rng(0xabad_1dea_abad_1dea);
    let tensors = random_tensors(&mut rng, Scales::Realistic);
    let expert = weights(&tensors);
    let original = random_inputs(&mut rng, 2);
    let halves: Vec<u16> = original.iter().map(|value| to_half(*value)).collect();
    let scalar = Kernel::with_variant(KernelVariant::Scalar).unwrap();
    let from_halves = forward(scalar, (&expert, TokenInputs::F16(&halves), 2));
    for variant in VARIANTS {
        let kernel = Kernel::with_variant(variant).unwrap();
        let out = forward(kernel, (&expert, TokenInputs::F16(&halves), 2));
        let what = format!("{variant:?} on FP16");
        let converted: Vec<f32> = from_halves.clone();
        let mut floats = Vec::with_capacity(halves.len());
        for half in &halves {
            floats.push(half_value(*half));
        }

        drop(converted);
        check_against_definition(&tensors, (&floats, &out, &what));
    }
}

/// Decodes a half for the test's own definition.
fn half_value(half: u16) -> f32 {
    let sign = if half & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((half >> 10) & 0x1f);
    let mantissa = f32::from(half & 0x3ff);
    match exponent {
        0 => sign * mantissa * 2f32.powi(-24),
        _ => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
    }
}

#[test]
fn all_zero_input_gives_zero_output() {
    let mut rng = Rng(0x7777_7777_7777_7771);
    let tensors = random_tensors(&mut rng, Scales::Realistic);
    let expert = weights(&tensors);
    let inputs = vec![0.0; 2048 * 2];
    for variant in VARIANTS {
        let kernel = Kernel::with_variant(variant).unwrap();
        let out = forward(kernel, (&expert, TokenInputs::F32(&inputs), 2));
        assert!(out.iter().all(|value| *value == 0.0), "{variant:?}");
    }
}

#[test]
fn non_finite_inputs_are_refused_by_every_variant() {
    let mut rng = Rng(0x3333_3333_3333_3331);
    let tensors = random_tensors(&mut rng, Scales::Realistic);
    let expert = weights(&tensors);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut inputs = random_inputs(&mut rng, 2);
        inputs[2048 + 9] = bad;
        for variant in [KernelVariant::Scalar, VARIANTS[0], VARIANTS[1], VARIANTS[2]] {
            let kernel = Kernel::with_variant(variant).unwrap();
            let mut scratch = ExpertScratch::new(2);
            let mut out = vec![0.0; 2048 * 2];
            let result = kernel.forward(ExpertJob {
                weights: &expert,
                inputs: TokenInputs::F32(&inputs),
                tokens: None,
                out: &mut out,
                scratch: &mut scratch,
            });
            assert_eq!(
                result,
                Err(ExpertError::NonFinite {
                    token: 1,
                    stage: "input"
                }),
                "{variant:?}"
            );
        }
    }
}

fn executor(variant: KernelVariant, threads: usize) -> Executor {
    let pool = WorkerPool::new(&PoolConfig {
        threads,
        cpus: Vec::new(),
        pin_caller: false,
        spin: Duration::from_micros(20),
    })
    .unwrap();
    Executor::new((pool, Kernel::with_variant(variant).unwrap()), 8)
}

#[test]
fn a_layer_on_the_pool_equals_each_expert_run_alone() {
    let mut rng = Rng(0x5a5a_5a5a_5a5a_5a51);
    let tensors: Vec<Tensors> = (0..4)
        .map(|_| random_tensors(&mut rng, Scales::Realistic))
        .collect();
    let experts: Vec<ExpertWeights<'_>> = tensors.iter().map(weights).collect();
    let inputs = random_inputs(&mut rng, 6);
    let routes: [&[u32]; 5] = [&[0, 3], &[1], &[0, 2, 4, 5], &[5], &[1, 2, 3]];
    let tasks: Vec<ExpertTask<'_>> = routes
        .iter()
        .enumerate()
        .map(|(index, tokens)| ExpertTask {
            expert: (index % 4) as u32,
            tokens,
        })
        .collect();
    let total: usize = routes.iter().map(|tokens| tokens.len()).sum();
    for variant in VARIANTS {
        let mut executor = executor(variant, 4);
        let kernel = executor.kernel();
        let mut out = vec![0.0; total * 2048];
        for _ in 0..3 {
            executor
                .run_layer(LayerJob {
                    weights: &experts,
                    inputs: TokenInputs::F32(&inputs),
                    tasks: &tasks,
                    out: &mut out,
                })
                .unwrap();
            let mut position = 0;
            for task in &tasks {
                let count = task.tokens.len();
                let mut alone = vec![0.0; count * 2048];
                let mut scratch = ExpertScratch::new(count);
                kernel
                    .forward(ExpertJob {
                        weights: &experts[task.expert as usize],
                        inputs: TokenInputs::F32(&inputs),
                        tokens: Some(task.tokens),
                        out: &mut alone,
                        scratch: &mut scratch,
                    })
                    .unwrap();
                assert_eq!(&out[position..position + alone.len()], &alone[..]);
                position += alone.len();
            }
        }
    }
}

#[test]
fn a_small_layer_splits_its_experts_and_equals_each_run_alone() {
    let mut rng = Rng(0x2b2b_2b2b_2b2b_2b21);
    let tensors: Vec<Tensors> = (0..2)
        .map(|_| random_tensors(&mut rng, Scales::Realistic))
        .collect();
    let experts: Vec<ExpertWeights<'_>> = tensors.iter().map(weights).collect();
    let inputs = random_inputs(&mut rng, 3);
    let routes: [&[u32]; 2] = [&[0, 2], &[1]];
    let tasks = [
        ExpertTask {
            expert: 1,
            tokens: routes[0],
        },
        ExpertTask {
            expert: 0,
            tokens: routes[1],
        },
    ];
    let mut executor = executor(KernelVariant::Avx2, 6);
    let mut out = vec![0.0; 3 * 2048];
    executor
        .run_layer(LayerJob {
            weights: &experts,
            inputs: TokenInputs::F32(&inputs),
            tasks: &tasks,
            out: &mut out,
        })
        .unwrap();
    let mut position = 0;
    for task in &tasks {
        let count = task.tokens.len();
        let mut alone = vec![0.0; count * 2048];
        let mut scratch = ExpertScratch::new(count);
        executor
            .kernel()
            .forward(ExpertJob {
                weights: &experts[task.expert as usize],
                inputs: TokenInputs::F32(&inputs),
                tokens: Some(task.tokens),
                out: &mut alone,
                scratch: &mut scratch,
            })
            .unwrap();
        assert_eq!(&out[position..position + alone.len()], &alone[..]);
        position += alone.len();
    }
}

#[test]
fn a_split_expert_equals_the_same_expert_run_alone() {
    let mut rng = Rng(0xc3c3_c3c3_c3c3_c3c1);
    let tensors = random_tensors(&mut rng, Scales::Realistic);
    let expert = weights(&tensors);
    let inputs = random_inputs(&mut rng, 3);
    for variant in VARIANTS {
        let mut executor = executor(variant, 6);
        for count in [1usize, 3] {
            let picks: Vec<u32> = (0..count as u32).collect();
            let mut out = vec![0.0; count * 2048];
            executor
                .run_split(SplitJob {
                    weights: &expert,
                    inputs: TokenInputs::F32(&inputs),
                    tokens: Some(&picks),
                    out: &mut out,
                })
                .unwrap();
            let mut alone = vec![0.0; count * 2048];
            let mut scratch = ExpertScratch::new(count);
            executor
                .kernel()
                .forward(ExpertJob {
                    weights: &expert,
                    inputs: TokenInputs::F32(&inputs),
                    tokens: Some(&picks),
                    out: &mut alone,
                    scratch: &mut scratch,
                })
                .unwrap();
            assert_eq!(out, alone, "{variant:?} with {count} tokens");
        }
    }
}

#[test]
fn a_layer_with_a_bad_expert_index_is_refused_before_it_runs() {
    let mut rng = Rng(0x1111_1111_1111_1113);
    let tensors = random_tensors(&mut rng, Scales::Realistic);
    let experts = [weights(&tensors)];
    let inputs = random_inputs(&mut rng, 1);
    let tasks = [ExpertTask {
        expert: 1,
        tokens: &[0],
    }];
    let mut executor = executor(KernelVariant::Avx2, 2);
    let mut out = vec![0.0; 2048];
    let result = executor.run_layer(LayerJob {
        weights: &experts,
        inputs: TokenInputs::F32(&inputs),
        tasks: &tasks,
        out: &mut out,
    });
    assert!(matches!(result, Err(ExpertError::BadIndex { .. })));
}
