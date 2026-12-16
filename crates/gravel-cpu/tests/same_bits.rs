//! Every kernel gives the same bits on every architecture: the outputs of fixed pseudo-random inputs are hashed and
//! compared with hashes recorded on x86-64 (AVX2, 2026-12-16). The same test runs on arm64 with NEON (under qemu on
//! Linux, natively on macOS), so equal bits are checked there, not assumed. `docs/spec/macos.md` says why they can be
//! equal: the same columns per lane, exact integer sums, and the same floating-point operations in the same order.
//!
//! A hash that changes on x86-64 means a kernel's arithmetic changed, which the CPU mode's and the CPU tier's bits
//! depend on: find out why before recording a new value.

#![allow(clippy::unwrap_used, reason = "tests")]
#![allow(clippy::cast_possible_truncation, reason = "test data generation")]
#![allow(clippy::cast_precision_loss, reason = "test data generation")]
#![allow(missing_docs, reason = "integration test")]
#![allow(clippy::missing_docs_in_private_items, reason = "test helpers")]

use gravel_cpu::partial::TILED_MATRIX_BYTES;
use gravel_cpu::{
    DeltaStep, DenseFormat, DenseMatrix, ExpertRows, KernelVariant, PartialExecutor, PartialJob,
    PoolConfig, Product, Simd, TiledExpert, TokenInputs, WorkerPool, tile_payload,
};
use gravel_model::pack::{EXPERT_CODES_BYTES, EXPERT_SCALES_BYTES};
use std::io::Write;
use std::time::Duration;

/// Seeded xorshift.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// In `[-1, 1)`.
    fn float(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    /// A BF16 bit pattern of a value in `[-scale, scale)`.
    fn bf16(&mut self, scale: f32) -> u16 {
        ((self.float() * scale).to_bits() >> 16) as u16
    }
}

/// FNV-1a over the bits of some floats.
fn hash(values: &[f32]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, value| {
        value
            .to_bits()
            .to_le_bytes()
            .iter()
            .fold(hash, |hash, byte| {
                (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
            })
    })
}

fn pool(threads: usize) -> WorkerPool {
    WorkerPool::new(&PoolConfig {
        threads,
        cpus: Vec::new(),
        pin_caller: false,
        spin: Duration::from_micros(20),
    })
    .unwrap()
}

/// Checks a hash, printing the one found so that a new recording is easy and a mismatch says what it got.
fn check((what, found, recorded): (&str, u64, u64)) {
    writeln!(std::io::stdout().lock(), "{what}: {found:#018x}").unwrap();
    assert_eq!(
        found,
        recorded,
        "{what} on {}: {found:#018x}, recorded on x86-64: {recorded:#018x}",
        std::env::consts::ARCH
    );
}

mod dense_product {
    use super::{DenseFormat, DenseMatrix, Product, Rng, check, hash, pool};

    /// Rows that are not a multiple of the kernel's blocks, columns not a multiple of 16, and token counts that use
    /// each block shape.
    fn outputs(format: DenseFormat) -> Vec<f32> {
        let (rows, cols) = (75, 520);
        let mut rng = Rng(0x0dd5_eed5_1234_5678);
        let values: Vec<u16> = (0..rows * cols).map(|_| rng.bf16(0.5)).collect();
        let matrix = DenseMatrix::new((values, rows, cols, format)).unwrap();
        let mut pool = pool(3);
        let mut all = Vec::new();
        for tokens in [1, 3, 4, 9] {
            let input: Vec<f32> = (0..tokens * cols).map(|_| rng.float() * 4.0).collect();
            let mut output = vec![f32::NAN; tokens * rows];
            matrix
                .product((
                    &mut pool,
                    Product {
                        input: &input,
                        output: &mut output,
                    },
                ))
                .unwrap();
            all.extend(output);
        }

        all
    }

    #[test]
    fn bf16_has_the_recorded_bits() {
        check((
            "dense bf16",
            hash(&outputs(DenseFormat::Bf16)),
            0x575f_a0c5_981d_87b3,
        ));
    }

    #[test]
    fn int8_rows_have_the_recorded_bits() {
        check((
            "dense int8",
            hash(&outputs(DenseFormat::Int8Rows)),
            0x90aa_b59c_068e_61e8,
        ));
    }
}

mod vector_kernels {
    use super::{DeltaStep, Rng, Simd, check, hash};

    #[test]
    fn dot_products_and_sums_have_the_recorded_bits() {
        let simd = Simd::require().unwrap();
        let mut rng = Rng(0x5eed_0fd0);
        let mut all = Vec::new();
        vectors::<8>(simd, (&mut rng, &mut all));
        vectors::<131>(simd, (&mut rng, &mut all));
        vectors::<256>(simd, (&mut rng, &mut all));
        vectors::<1000>(simd, (&mut rng, &mut all));

        check(("vector", hash(&all), 0x9662_736a_ead0_f465));
    }

    /// Adds to `all` the results of the vector operations on random rows of `N` values, which the kernels take as arrays.
    fn vectors<const N: usize>(simd: Simd, (rng, all): (&mut Rng, &mut Vec<f32>)) {
        let left: [f32; N] = std::array::from_fn(|_| rng.float());
        let right: [f32; N] = std::array::from_fn(|_| rng.float());
        let row: [u16; N] = std::array::from_fn(|_| rng.bf16(2.0));
        all.push(simd.dot((&left, &right)));
        all.push(simd.dot_bf16((&left, &row)));
        let mut sum = right;
        simd.add_scaled_bf16((&mut sum, rng.float(), &row));
        all.extend(sum);
    }

    #[test]
    fn the_delta_rule_has_the_recorded_bits() {
        let simd = Simd::require().unwrap();
        let mut rng = Rng(0xde17_a5ee_d000_0001);
        let mut state: Vec<f32> = (0..128 * 128).map(|_| rng.float() * 0.1).collect();
        let mut all = Vec::new();
        for _ in 0..5 {
            let [query, key, value]: [Vec<f32>; 3] =
                std::array::from_fn(|_| (0..128).map(|_| rng.float()).collect());
            let mut out = vec![0.0; 128];
            simd.delta_step(DeltaStep {
                state: &mut state,
                query: &query,
                key: &key,
                value: &value,
                beta: 0.5 + rng.float() * 0.25,
                decay: 0.9 + rng.float() * 0.05,
                out: &mut out,
            })
            .unwrap();
            all.extend(out);
        }

        all.extend(state);
        check(("delta rule", hash(&all), 0x86b8_e836_5daa_3db6));
    }
}

mod expert_kernels {
    use super::{
        EXPERT_CODES_BYTES, EXPERT_SCALES_BYTES, ExpertRows, KernelVariant, PartialExecutor,
        PartialJob, Rng, TILED_MATRIX_BYTES, TiledExpert, TokenInputs, check, hash, pool,
        tile_payload,
    };

    /// An expert in the slot's layout with random codes and scales in `lowest..=highest`.
    fn expert(rng: &mut Rng, (lowest, highest): (u8, u8)) -> (Vec<u8>, [f32; 3]) {
        let mut payload: Vec<u8> = (0..3 * EXPERT_CODES_BYTES)
            .map(|_| (rng.next() >> 56) as u8)
            .collect();
        let span = u64::from(highest - lowest) + 1;
        payload.extend(
            (0..3 * EXPERT_SCALES_BYTES).map(|_| lowest + ((rng.next() >> 32) % span) as u8),
        );
        let mut tiled = vec![0; 3 * TILED_MATRIX_BYTES];
        tile_payload((&payload, &mut tiled)).unwrap();
        let globals = [0.01, 0.02, 0.03].map(|base: f32| base + rng.float().abs() * 0.01);
        (tiled, globals)
    }

    /// Runs a window of `rows` rows through two experts per kind of scale on every variant this CPU has, and returns
    /// all partial sums. Row 1 holds a value whose significand is all ones as its peak, the one value whose fixed
    /// point reaches `2^23`.
    fn outputs(bf16: bool) -> Vec<f32> {
        let mut rng = Rng(0xe1e2_e3e4_e5e6_e7e8);
        let rows = 9;
        let mut inputs: Vec<f32> = (0..rows * 2048)
            .map(|index| rng.float() * [1.0, 2.0, 0.05, 30.0][index / 2048 % 4])
            .collect();
        inputs[2048 + 5] = f32::from_bits(0x3fff_ffff);
        let words: Vec<u16> = inputs
            .iter()
            .map(|value| (value.to_bits() >> 16) as u16)
            .collect();
        let mut all = Vec::new();
        let variants = [KernelVariant::BASELINE, KernelVariant::AvxVnni];
        for scales in [(40, 71), (0, 0x7e)] {
            let experts = [expert(&mut rng, scales), expert(&mut rng, scales)];
            let routes: [(Vec<u32>, Vec<f32>); 2] = [
                (
                    (0..9).collect(),
                    (0..9).map(|_| rng.float().abs()).collect(),
                ),
                (vec![1, 4, 8], vec![0.5, 0.25, 0.125]),
            ];
            let groups: Vec<ExpertRows<'_>> = experts
                .iter()
                .zip(&routes)
                .map(|((tiled, globals), (rows, weights))| ExpertRows {
                    expert: TiledExpert::new((tiled, *globals)).unwrap(),
                    rows,
                    weights,
                })
                .collect();
            for variant in variants
                .into_iter()
                .filter(|variant| variant.is_supported())
            {
                let mut executor = PartialExecutor::new((pool(2), variant, rows)).unwrap();
                let mut partial = vec![f32::NAN; rows * 2048];
                let inputs = if bf16 {
                    TokenInputs::Bf16(&words)
                } else {
                    TokenInputs::F32(&inputs)
                };
                executor
                    .run(PartialJob {
                        experts: &groups,
                        inputs,
                        partial: &mut partial,
                    })
                    .unwrap();
                // AVX-VNNI must give the baseline's bits, so the hash is of one copy.
                if variant == KernelVariant::BASELINE {
                    all.extend(partial);
                } else {
                    let start = all.len() - rows * 2048;
                    assert!(
                        all[start..]
                            .iter()
                            .zip(&partial)
                            .all(|(left, right)| left.to_bits() == right.to_bits()),
                        "{variant:?} differs from the baseline"
                    );
                }
            }
        }

        all
    }

    #[test]
    fn f32_inputs_have_the_recorded_bits() {
        check(("experts f32", hash(&outputs(false)), 0xe29d_110c_d557_3702));
    }

    #[test]
    fn bf16_inputs_have_the_recorded_bits() {
        check(("experts bf16", hash(&outputs(true)), 0xea09_a993_3496_5d9b));
    }
}
