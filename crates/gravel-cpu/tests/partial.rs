//! The tile-major kernels and the partial-sum executor against the definition, on seeded random
//! experts.
//!
//! Stated tolerance, for one row of the partial sum over experts `e` with routing weight `p_e`:
//! `|simd - exact| <= 2^-16 * Σ_e p_e * Σ|w_down row| * peak|hidden_e|`.
//!
//! The definition rounds gate, up, silu and their product to BF16, as the reference and the cards do. A
//! value next to a rounding midpoint may then differ by one BF16 step, which the bound has room for.

#![allow(clippy::unwrap_used, reason = "tests")]
#![allow(clippy::cast_possible_truncation, reason = "test data generation")]
#![allow(clippy::cast_precision_loss, reason = "test data generation")]
#![allow(missing_docs, reason = "integration test")]
#![allow(clippy::missing_docs_in_private_items, reason = "test helpers")]

use gravel_cpu::partial::TILED_MATRIX_BYTES;
use gravel_cpu::{
    ExpertError, ExpertRows, KernelVariant, PartialExecutor, PartialJob, PoolConfig, TiledExpert,
    TokenInputs, WorkerPool, tile_payload,
};
use gravel_model::nvfp4::{decode_e2m1, decode_e4m3};
use gravel_model::pack::{EXPERT_CODES_BYTES, EXPERT_SCALES_BYTES};
use gravel_model::reference::Precision;
use std::time::Duration;

const TOLERANCE: f64 = 1.0 / 65536.0;

/// The kernels that this CPU has. The architecture's baseline (AVX2 or NEON) is always tried, because the engine needs
/// it, and AVX-VNNI is optional.
fn variants() -> impl Iterator<Item = KernelVariant> + Clone {
    [KernelVariant::BASELINE, KernelVariant::AvxVnni]
        .into_iter()
        .filter(|variant| *variant == KernelVariant::BASELINE || variant.is_supported())
}
/// Columns of gate, up and down.
const COLUMNS: [usize; 3] = [2048, 2048, 512];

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
}

/// An expert in the pack's order and in the slot's.
struct Expert {
    payload: Vec<u8>,
    tiled: Vec<u8>,
    globals: [f32; 3],
}

impl Expert {
    /// Random codes with scales drawn from `lowest..=highest`.
    fn random(rng: &mut Rng, (lowest, highest): (u8, u8)) -> Self {
        let mut payload: Vec<u8> = (0..3 * EXPERT_CODES_BYTES)
            .map(|_| (rng.next() >> 56) as u8)
            .collect();
        let span = u64::from(highest - lowest) + 1;
        payload.extend(
            (0..3 * EXPERT_SCALES_BYTES).map(|_| lowest + ((rng.next() >> 32) % span) as u8),
        );
        let globals = [0.01, 0.02, 0.03].map(|base| base + rng.float() * 0.01);
        Self::from_payload((payload, globals))
    }

    fn from_payload((payload, globals): (Vec<u8>, [f32; 3])) -> Self {
        let mut tiled = vec![0; 3 * TILED_MATRIX_BYTES];
        tile_payload((&payload, &mut tiled)).unwrap();
        Self {
            payload,
            tiled,
            globals,
        }
    }

    fn view(&self) -> TiledExpert<'_> {
        TiledExpert::new((&self.tiled, self.globals)).unwrap()
    }

    /// One weight, read from the pack's order.
    fn weight(&self, (matrix, row, column): (usize, usize, usize)) -> f64 {
        let columns = COLUMNS[matrix];
        let byte = self.payload[matrix * EXPERT_CODES_BYTES + row * columns / 2 + column / 2];
        let code = if column % 2 == 0 {
            byte & 0xf
        } else {
            byte >> 4
        };
        let scale = self.payload[3 * EXPERT_CODES_BYTES
            + matrix * EXPERT_SCALES_BYTES
            + row * columns / 16
            + column / 16];
        f64::from(decode_e2m1(code))
            * f64::from(decode_e4m3(scale))
            * f64::from(self.globals[matrix])
    }

    fn multiply(&self, (matrix, rows, x): (usize, usize, &[f64])) -> Vec<f64> {
        (0..rows)
            .map(|row| {
                x.iter()
                    .enumerate()
                    .map(|(column, value)| self.weight((matrix, row, column)) * value)
                    .sum()
            })
            .collect()
    }

    /// The expert's output and its error bound per output, from the definition.
    fn definition(&self, x: &[f32]) -> (Vec<f64>, Vec<f64>) {
        let x: Vec<f64> = x.iter().map(|value| f64::from(*value)).collect();
        let gate = self.multiply((0, 512, &x));
        let up = self.multiply((1, 512, &x));
        let hidden: Vec<f64> = gate
            .iter()
            .zip(&up)
            .map(|(gate, up)| {
                let round = |value: f64| f64::from(Precision::Bf16.round_exact(value));
                let gate = round(*gate);
                round(round(gate / (1.0 + (-gate).exp())) * round(*up))
            })
            .collect();
        let peak = hidden
            .iter()
            .fold(0.0f64, |peak, value| peak.max(value.abs()));
        let bounds = (0..2048)
            .map(|row| {
                let sum: f64 = (0..512)
                    .map(|column| self.weight((2, row, column)).abs())
                    .sum();
                TOLERANCE * sum * peak
            })
            .collect();
        (self.multiply((2, 2048, &hidden)), bounds)
    }
}

fn random_inputs(rng: &mut Rng, rows: usize) -> Vec<f32> {
    (0..rows * 2048)
        .map(|index| match index % 2048 {
            77 if index / 2048 == 1 => 20.0,
            _ => (rng.float() - 0.5) * [1.0, 2.0, 0.05, 30.0][index / 2048 % 4],
        })
        .collect()
}

fn executor((variant, threads, rows): (KernelVariant, usize, usize)) -> PartialExecutor {
    let pool = WorkerPool::new(&PoolConfig {
        threads,
        cpus: Vec::new(),
        pin_caller: false,
        spin: Duration::from_micros(20),
    })
    .unwrap();
    PartialExecutor::new((pool, variant, rows)).unwrap()
}

/// Routing of a window: for each expert its rows and their weights.
type Routes = Vec<(Vec<u32>, Vec<f32>)>;

fn run(
    executor: &mut PartialExecutor,
    (experts, routes, inputs): (&[Expert], &Routes, TokenInputs<'_>),
) -> Vec<f32> {
    let rows = match inputs {
        TokenInputs::F32(values) => values.len(),
        TokenInputs::Bf16(values) => values.len(),
    } / 2048;
    let groups: Vec<ExpertRows<'_>> = experts
        .iter()
        .zip(routes)
        .map(|(expert, (rows, weights))| ExpertRows {
            expert: expert.view(),
            rows,
            weights,
        })
        .collect();
    // Stale values must not survive.
    let mut partial = vec![f32::NAN; rows * 2048];
    executor
        .run(PartialJob {
            experts: &groups,
            inputs,
            partial: &mut partial,
        })
        .unwrap();
    partial
}

fn assert_bits_equal((left, right, what): (&[f32], &[f32], &str)) {
    let differing = left
        .iter()
        .zip(right)
        .filter(|(left, right)| left.to_bits() != right.to_bits())
        .count();
    assert_eq!(differing, 0, "{what}");
}

#[test]
fn partial_sums_stay_within_the_tolerance_of_the_definition() {
    let mut rng = Rng(0x1357_2468_9abc_def1);
    // Realistic, every valid scale with subnormals and zero, and the top of the range.
    for (kind, scales) in [(40, 71), (0, 0x7e), (0x70, 0x7e)].into_iter().enumerate() {
        let experts = [
            Expert::random(&mut rng, scales),
            Expert::random(&mut rng, scales),
        ];
        let inputs = random_inputs(&mut rng, 3);
        let routes: Routes = vec![(vec![0, 2], vec![0.25, 1.0]), (vec![0], vec![0.75])];
        let exact: Vec<Vec<(Vec<f64>, Vec<f64>)>> = experts
            .iter()
            .map(|expert| inputs.chunks(2048).map(|x| expert.definition(x)).collect())
            .collect();
        for variant in variants() {
            let mut executor = executor((variant, 3, 8));
            let partial = run(
                &mut executor,
                (&experts, &routes, TokenInputs::F32(&inputs)),
            );
            let mut worst = 0.0f64;
            for (row, partial) in partial.chunks(2048).enumerate() {
                for (column, value) in partial.iter().enumerate() {
                    let (mut expected, mut bound) = (0.0, 1e-30);
                    for (exact, (rows, weights)) in exact.iter().zip(&routes) {
                        if let Some(at) =
                            rows.iter().position(|candidate| *candidate as usize == row)
                        {
                            let weight = f64::from(weights[at]);
                            expected += weight * exact[row].0[column];
                            bound += weight * exact[row].1[column];
                        }
                    }

                    let error = (f64::from(*value) - expected).abs();
                    worst = worst.max(error / bound);
                    assert!(
                        error <= bound,
                        "{variant:?} scales {kind} row {row} column {column}: {value} vs {expected}"
                    );
                }
            }

            assert!(partial[2048..4096].iter().all(|value| *value == 0.0));
            println!("{variant:?} scales {kind}: worst error / bound = {worst:.4}");
        }
    }
}

/// A row's bits must not depend on the other rows of the window, so that drafting cannot change
/// greedy output through the host tier, nor on the threads or the instruction set.
#[test]
fn a_row_has_the_same_bits_alone_in_a_window_and_on_any_threads() {
    let mut rng = Rng(0x0f0f_1e1e_2d2d_3c3d);
    let experts = [
        Expert::random(&mut rng, (30, 80)),
        Expert::random(&mut rng, (0, 0x7e)),
    ];
    let count = 11usize;
    let inputs = random_inputs(&mut rng, count);
    let all: Vec<u32> = (0..count as u32).collect();
    let weights: Vec<f32> = (0..count).map(|_| rng.float()).collect();
    let routes: Routes = vec![(all.clone(), weights.clone()), (all, weights.clone())];
    let mut reference = executor((KernelVariant::BASELINE, 1, count));
    let window = run(
        &mut reference,
        (&experts, &routes, TokenInputs::F32(&inputs)),
    );
    for variant in variants() {
        for threads in [1, 2, 7] {
            let mut executor = executor((variant, threads, count));
            let again = run(
                &mut executor,
                (&experts, &routes, TokenInputs::F32(&inputs)),
            );
            assert_bits_equal((
                &window,
                &again,
                &format!("{variant:?} on {threads} threads"),
            ));
            for row in 0..count {
                let alone: Routes = vec![(vec![0], vec![weights[row]]); 2];
                let x = &inputs[row * 2048..][..2048];
                let single = run(&mut executor, (&experts, &alone, TokenInputs::F32(x)));
                let what = format!("{variant:?} on {threads} threads, row {row}");
                assert_bits_equal((&window[row * 2048..][..2048], &single, &what));
            }
        }
    }
}

/// The largest codes, scales and activations of both signs, where an integer overflow would show.
#[test]
fn the_largest_values_do_not_overflow() {
    for (byte, x) in [(0x77u8, 1.0f32), (0xff, 1.0), (0x77, -1.0), (0xff, -1.0)] {
        let mut payload = vec![byte; 3 * EXPERT_CODES_BYTES];
        payload.extend(vec![0x7e; 3 * EXPERT_SCALES_BYTES]);
        let expert = [Expert::from_payload((payload, [1e-8, 1e-8, 1e-8]))];
        let inputs = vec![x; 2 * 2048];
        let routes: Routes = vec![(vec![0, 1], vec![1.0, 1.0])];
        let (exact, bounds) = expert[0].definition(&inputs[..2048]);
        for variant in variants() {
            let mut executor = executor((variant, 2, 2));
            let partial = run(&mut executor, (&expert, &routes, TokenInputs::F32(&inputs)));
            for (column, value) in partial.iter().enumerate() {
                let error = (f64::from(*value) - exact[column % 2048]).abs();
                assert!(
                    error <= bounds[column % 2048] + 1e-30,
                    "{variant:?} {byte:#x} {x}"
                );
            }
        }
    }
}

#[test]
fn bf16_inputs_equal_their_f32_values() {
    let mut rng = Rng(0x4242_4242_4242_4243);
    let experts = [Expert::random(&mut rng, (40, 71))];
    let bits: Vec<u16> = random_inputs(&mut rng, 2)
        .iter()
        .map(|value| (value.to_bits() >> 16) as u16)
        .collect();
    let floats: Vec<f32> = bits
        .iter()
        .map(|bits| f32::from_bits(u32::from(*bits) << 16))
        .collect();
    let routes: Routes = vec![(vec![0, 1], vec![0.5, 0.25])];
    let mut executor = executor((KernelVariant::BASELINE, 2, 2));
    let from_bits = run(&mut executor, (&experts, &routes, TokenInputs::Bf16(&bits)));
    let from_floats = run(
        &mut executor,
        (&experts, &routes, TokenInputs::F32(&floats)),
    );
    assert_bits_equal((&from_bits, &from_floats, "BF16"));
}

#[test]
fn refuses_bad_shapes_rows_and_values() {
    let mut rng = Rng(0x9999_8888_7777_6667);
    let expert = Expert::random(&mut rng, (40, 71));
    let mut executor = executor((KernelVariant::BASELINE, 2, 2));
    let mut inputs = random_inputs(&mut rng, 2);
    let mut partial = vec![0.0; 2 * 2048];
    let mut attempt = |(rows, weights, inputs, partial): (&[u32], &[f32], &[f32], &mut [f32])| {
        executor.run(PartialJob {
            experts: &[ExpertRows {
                expert: expert.view(),
                rows,
                weights,
            }],
            inputs: TokenInputs::F32(inputs),
            partial,
        })
    };
    assert!(matches!(
        attempt((&[2], &[1.0], &inputs, &mut partial)),
        Err(ExpertError::BadIndex { what: "row", .. })
    ));
    assert!(matches!(
        attempt((&[0, 1], &[1.0], &inputs, &mut partial)),
        Err(ExpertError::BadLength { .. })
    ));
    assert!(matches!(
        attempt((&[0], &[1.0], &inputs, &mut partial[..2048])),
        Err(ExpertError::BadLength { .. })
    ));
    assert!(attempt((&[0, 1], &[1.0, 1.0], &inputs, &mut partial)).is_ok());
    inputs[2048 + 5] = f32::NAN;
    // A row that no expert names may hold anything.
    assert!(attempt((&[0], &[1.0], &inputs, &mut partial)).is_ok());
    assert_eq!(
        attempt((&[1], &[1.0], &inputs, &mut partial)),
        Err(ExpertError::NonFinite {
            token: 1,
            stage: "input"
        })
    );
    assert!(TiledExpert::new((&expert.tiled[1..], expert.globals)).is_err());
}

#[test]
fn tile_payload_places_each_byte_where_the_gpu_kernel_reads_it() {
    let mut rng = Rng(0x5555_6666_7777_8889);
    let expert = Expert::random(&mut rng, (0, 0x7e));
    for matrix in 0..3 {
        let (row_bytes, blocks) = (COLUMNS[matrix] / 2, COLUMNS[matrix] / 16);
        let codes = &expert.payload[matrix * EXPERT_CODES_BYTES..][..EXPERT_CODES_BYTES];
        let scales = &expert.payload[3 * EXPERT_CODES_BYTES + matrix * EXPERT_SCALES_BYTES..]
            [..EXPERT_SCALES_BYTES];
        let tiled = &expert.tiled[matrix * TILED_MATRIX_BYTES..][..TILED_MATRIX_BYTES];
        // The formula of `gravel_kernels::expert::tile_weights`.
        for (index, step) in tiled.chunks(144).enumerate() {
            let (tile, block) = (index / blocks, index % blocks);
            for thread in 0..32 {
                let row = tile * 16 + thread / 4 * 2;
                let offset = block * 8 + thread % 4 * 2;
                let word = &step[thread * 4..][..4];
                assert_eq!(word[..2], codes[row * row_bytes + offset..][..2]);
                assert_eq!(word[2..], codes[(row + 1) * row_bytes + offset..][..2]);
            }

            for row in 0..16 {
                assert_eq!(step[128 + row], scales[(tile * 16 + row) * blocks + block]);
            }
        }
    }
}
