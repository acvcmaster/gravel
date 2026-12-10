//! The AVX2 and AVX-VNNI kernels.
//!
//! With one token, each block is decoded, multiplied by the token with `vpmaddwd`, converted to
//! `f32` and accumulated with its scale. With more, each row is decoded once with its scale's
//! integer mantissa folded into the weights, and blocks that share a power of two accumulate in
//! 32-bit integers. Real checkpoint rows have about 3.5 such groups for their 128 blocks, so most of
//! the float work per block disappears, which pays for the row's grouping pass from two tokens up.
//!
//! The largest integer in a group is `128 blocks * 2 * (12 * 15) * 32767`, which fits an `i32`.

#![allow(
    clippy::wildcard_imports,
    reason = "this module uses dozens of intrinsics"
)]

use crate::expert::{Hidden, MatVec};
use crate::format::{
    BLOCK_BYTES, Block16, E2M1_DOUBLED, E4M3_VALUES, F32x8, SCALE_GROUP, SCALE_GROUP_FACTOR,
    SCALE_GROUPS, SCALE_MANTISSA,
};
use std::arch::x86_64::*;
use std::iter::zip;

/// The largest number of blocks of a row, and so the largest buffer needed for a row.
const MAX_BLOCKS: usize = 128;

/// Loads a quantized block.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn load_block(block: &Block16) -> __m256i {
    // SAFETY: `Block16` is 32 bytes aligned to 32.
    unsafe { _mm256_load_si256(std::ptr::from_ref(block).cast()) }
}

/// Loads eight floats from an array.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn load_floats(values: &[f32; 8]) -> __m256 {
    // SAFETY: the array holds the eight values read.
    unsafe { _mm256_loadu_ps(values.as_ptr()) }
}

/// Stores eight floats to an array.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn store_floats((values, out): (__m256, &mut [f32; 8])) {
    // SAFETY: the array holds the eight values written.
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), values) };
}

/// Decodes one block's 8 code bytes to `2 * e2m1`, low nibble first.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn decode_block(codes: &[u8; BLOCK_BYTES]) -> __m256i {
    // SAFETY: the array holds the eight bytes read.
    let bytes = unsafe { _mm_loadl_epi64(codes.as_ptr().cast()) };
    let mask = _mm_set1_epi8(0x0f);
    let low = _mm_and_si128(bytes, mask);
    let high = _mm_and_si128(_mm_srli_epi16::<4>(bytes), mask);
    let nibbles = _mm_unpacklo_epi8(low, high);
    // SAFETY: the table holds the sixteen bytes read.
    let table = unsafe { _mm_loadu_si128(E2M1_DOUBLED.as_ptr().cast()) };
    _mm256_cvtepi8_epi16(_mm_shuffle_epi8(table, nibbles))
}

/// Adds the lanes of a vector.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn sum_lanes(values: __m256) -> f32 {
    let quad = _mm_add_ps(
        _mm256_castps256_ps128(values),
        _mm256_extractf128_ps::<1>(values),
    );
    let pair = _mm_add_ps(quad, _mm_movehl_ps(quad, quad));
    _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps::<1>(pair, pair)))
}

/// Adds four vectors.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn add_four(parts: [__m256; 4]) -> __m256 {
    _mm256_add_ps(
        _mm256_add_ps(parts[0], parts[1]),
        _mm256_add_ps(parts[2], parts[3]),
    )
}

/// The raw dot product of one row with one token's quantized vector, decoding as it goes.
///
/// Four accumulators keep the 4-cycle latency of FMA from limiting the loop.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn row_single((codes, scales, x): (&[u8], &[u8], &[Block16])) -> f32 {
    let mut sums = [_mm256_setzero_ps(); 4];
    let code_groups = codes.as_chunks::<BLOCK_BYTES>().0.as_chunks::<4>().0;
    let scale_groups = scales.as_chunks::<4>().0;
    let x_groups = x.as_chunks::<4>().0;
    for ((block_codes, block_scales), block_x) in zip(zip(code_groups, scale_groups), x_groups) {
        for (lane, sum) in sums.iter_mut().enumerate() {
            let product =
                _mm256_madd_epi16(decode_block(&block_codes[lane]), load_block(&block_x[lane]));
            let scale = _mm256_set1_ps(E4M3_VALUES[usize::from(block_scales[lane])]);
            *sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(product), scale, *sum);
        }
    }

    sum_lanes(add_four(sums))
}

/// Computes all rows for a single token.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn matvec_single<const BLOCKS: usize>(job: MatVec<'_>) {
    let MatVec {
        codes,
        scales,
        ints,
        factors,
        out,
        ..
    } = job;
    let codes = codes.chunks_exact(BLOCKS * BLOCK_BYTES);
    let scales = scales.as_chunks::<BLOCKS>().0;
    for ((codes, scales), out) in zip(zip(codes, scales), out) {
        *out = row_single((codes, scales, ints)) * factors[0];
    }
}

/// One row decoded once, with its blocks ordered by the power of two of their scales.
struct RowPlan {
    /// `2 * e2m1 * mantissa` of each block.
    weights: [Block16; MAX_BLOCKS],
    /// The block indexes in group order.
    order: [u8; MAX_BLOCKS],
    /// The end in `order` of each group in use.
    group_ends: [u8; SCALE_GROUPS],
    /// The power of two of each group in use.
    group_factors: [f32; SCALE_GROUPS],
    /// Number of groups in use.
    groups: usize,
}

impl RowPlan {
    /// An empty plan.
    fn new() -> Self {
        Self {
            weights: [Block16([0; 16]); MAX_BLOCKS],
            order: [0; MAX_BLOCKS],
            group_ends: [0; SCALE_GROUPS],
            group_factors: [0.0; SCALE_GROUPS],
            groups: 0,
        }
    }

    /// Decodes a row and orders its blocks.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a row has at most 128 blocks"
    )]
    fn fill(&mut self, (codes, scales): (&[u8], &[u8])) {
        let mut starts = [0u8; SCALE_GROUPS + 1];
        for scale in scales {
            let group = SCALE_GROUP[usize::from(*scale)];
            starts[usize::from(group) + 1] += 1;
        }

        self.groups = 0;
        let mut running = 0;
        for (group, count) in starts[1..].iter().enumerate() {
            if *count != 0 {
                running += *count;
                self.group_ends[self.groups] = running;
                self.group_factors[self.groups] = SCALE_GROUP_FACTOR[group];
                self.groups += 1;
            }
        }

        let mut next = [0u8; SCALE_GROUPS];
        let mut total = 0;
        for (slot, count) in zip(next.iter_mut(), &starts[1..]) {
            *slot = total;
            total += *count;
        }

        let blocks = codes.as_chunks::<BLOCK_BYTES>().0;
        let rows = zip(zip(blocks, scales), self.weights.iter_mut());
        for (index, ((block, scale), weights)) in rows.enumerate() {
            let mantissa = _mm256_set1_epi16(SCALE_MANTISSA[usize::from(*scale)]);
            let decoded = _mm256_mullo_epi16(decode_block(block), mantissa);
            // SAFETY: `Block16` is 32 bytes aligned to 32.
            unsafe { _mm256_store_si256(std::ptr::from_mut(weights).cast(), decoded) };
            let slot = &mut next[usize::from(SCALE_GROUP[usize::from(*scale)])];
            self.order[usize::from(*slot)] = index as u8;
            *slot += 1;
        }
    }
}

/// Defines the grouped kernel with a given integer accumulation step.
macro_rules! grouped_kernel {
    ($name:ident, $features:literal, $doc:literal, |$acc:ident, $w:ident, $x:ident| $step:expr) => {
        #[doc = $doc]
        #[target_feature(enable = $features)]
        fn $name<const BLOCKS: usize>(job: MatVec<'_>) {
            let tokens = job.factors.len();
            let mut plan = RowPlan::new();
            let codes = job.codes.chunks_exact(BLOCKS * BLOCK_BYTES);
            let scales = job.scales.as_chunks::<BLOCKS>().0;
            for ((codes, scales), out) in zip(zip(codes, scales), job.out.chunks_exact_mut(tokens))
            {
                plan.fill((codes, scales));
                let weights = &plan.weights;
                let order = &plan.order[..BLOCKS];
                let token_inputs = job.ints.chunks_exact(BLOCKS);
                for ((value, factor), x) in zip(zip(out, job.factors), token_inputs) {
                    let mut sum = _mm256_setzero_ps();
                    let mut start = 0;
                    for group in 0..plan.groups {
                        let end = usize::from(plan.group_ends[group]);
                        let (quads, rest) = order[start..end].as_chunks::<4>();
                        let mut parts = [_mm256_setzero_si256(); 4];
                        for quad in quads {
                            for (part, block) in zip(parts.iter_mut(), quad) {
                                let index = usize::from(*block);
                                debug_assert!(index < BLOCKS);
                                // SAFETY: `order` holds indexes below `BLOCKS`, the row's length.
                                let $w = load_block(unsafe { weights.get_unchecked(index) });
                                // SAFETY: as above, and each token input has `BLOCKS` blocks.
                                let $x = load_block(unsafe { x.get_unchecked(index) });
                                let $acc = *part;
                                *part = $step;
                            }
                        }

                        for block in rest {
                            let index = usize::from(*block);
                            let $w = load_block(&weights[index]);
                            let $x = load_block(&x[index]);
                            let $acc = parts[0];
                            parts[0] = $step;
                        }

                        let [a, b, c, d] = parts;
                        let total =
                            _mm256_add_epi32(_mm256_add_epi32(a, b), _mm256_add_epi32(c, d));
                        let factor = _mm256_set1_ps(plan.group_factors[group]);
                        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(total), factor, sum);
                        start = end;
                    }

                    *value = sum_lanes(sum) * *factor;
                }
            }
        }
    };
}

grouped_kernel!(
    grouped_avx2,
    "avx2,fma,f16c",
    "The grouped kernel over `vpmaddwd` and `vpaddd`.",
    |acc, w, x| _mm256_add_epi32(acc, _mm256_madd_epi16(w, x))
);

grouped_kernel!(
    grouped_vnni,
    "avx2,fma,f16c,avxvnni",
    "The grouped kernel over `vpdpwssd`.",
    |acc, w, x| _mm256_dpwssd_avx_epi32(acc, w, x)
);

/// One matrix through `vpmaddwd`.
#[target_feature(enable = "avx2,fma,f16c")]
pub fn matvec_avx2<const BLOCKS: usize>(job: MatVec<'_>) {
    match job.factors.len() {
        1 => matvec_single::<BLOCKS>(job),
        _ => grouped_avx2::<BLOCKS>(job),
    }
}

/// One matrix with `vpdpwssd` on the grouped path. A single token has nothing to accumulate
/// between scales, so that path is the same as in [`matvec_avx2`].
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub fn matvec_vnni<const BLOCKS: usize>(job: MatVec<'_>) {
    match job.factors.len() {
        1 => matvec_single::<BLOCKS>(job),
        _ => grouped_vnni::<BLOCKS>(job),
    }
}

/// One matrix with each row inflated to `f32` weights: the baseline the integer path must beat.
#[target_feature(enable = "avx2,fma,f16c")]
pub fn matvec_float<const BLOCKS: usize>(job: MatVec<'_>) {
    let MatVec {
        codes,
        scales,
        floats,
        factors,
        out,
        ..
    } = job;
    let tokens = factors.len();
    let columns = BLOCKS * 16;
    let half = _mm256_set1_ps(0.5);
    let mut row = [F32x8([0.0; 8]); MAX_BLOCKS * 2];
    let codes = codes.chunks_exact(BLOCKS * BLOCK_BYTES);
    let scales = scales.as_chunks::<BLOCKS>().0;
    for ((codes, scales), out) in zip(zip(codes, scales), out.chunks_exact_mut(tokens)) {
        let blocks = zip(codes.as_chunks::<BLOCK_BYTES>().0, scales);
        for ((block, scale), slots) in zip(blocks, row.as_chunks_mut::<2>().0) {
            let scale = _mm256_mul_ps(half, _mm256_set1_ps(E4M3_VALUES[usize::from(*scale)]));
            let wide = decode_block(block);
            let low = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(wide));
            let high = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(wide));
            store_floats((
                _mm256_mul_ps(_mm256_cvtepi32_ps(low), scale),
                &mut slots[0].0,
            ));
            store_floats((
                _mm256_mul_ps(_mm256_cvtepi32_ps(high), scale),
                &mut slots[1].0,
            ));
        }

        for ((value, factor), x) in zip(zip(out, factors), floats.chunks_exact(columns)) {
            let mut sums = [_mm256_setzero_ps(); 4];
            let weights = row[..BLOCKS * 2].as_chunks::<4>().0;
            let inputs = x.as_chunks::<8>().0.as_chunks::<4>().0;
            for (weights, inputs) in zip(weights, inputs) {
                for (index, sum) in sums.iter_mut().enumerate() {
                    let weight = load_floats(&weights[index].0);
                    *sum = _mm256_fmadd_ps(weight, load_floats(&inputs[index]), *sum);
                }
            }

            *value = sum_lanes(add_four(sums)) * *factor;
        }
    }
}

/// `e^x` of each lane, with a relative error near `2e-7` and arguments clamped to `f32`'s range.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn exp_lanes(x: __m256) -> __m256 {
    let x = _mm256_max_ps(
        _mm256_min_ps(x, _mm256_set1_ps(88.0)),
        _mm256_set1_ps(-87.0),
    );
    let whole = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
        _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)),
    );
    let r = _mm256_fnmadd_ps(whole, _mm256_set1_ps(0.693_359_4), x);
    let r = _mm256_fnmadd_ps(whole, _mm256_set1_ps(-2.121_944_4e-4), r);
    let mut poly = _mm256_set1_ps(1.0 / 5040.0);
    for coefficient in [
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(coefficient));
    }

    let exponent = _mm256_add_epi32(_mm256_cvtps_epi32(whole), _mm256_set1_epi32(127));
    _mm256_mul_ps(poly, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(exponent)))
}

/// `silu(gate) * up` element by element. Lengths are multiples of 8, as every shape here is.
#[target_feature(enable = "avx2,fma,f16c")]
pub fn hidden(job: Hidden<'_>) {
    let Hidden { gate, up, out } = job;
    debug_assert_eq!(gate.len() % 8, 0);
    let one = _mm256_set1_ps(1.0);
    let gates = gate.as_chunks::<8>().0;
    let ups = up.as_chunks::<8>().0;
    let outs = out.as_chunks_mut::<8>().0;
    for ((gate, up), out) in zip(zip(gates, ups), outs) {
        let gate = load_floats(gate);
        let negated = _mm256_sub_ps(_mm256_setzero_ps(), gate);
        let silu = _mm256_div_ps(gate, _mm256_add_ps(one, exp_lanes(negated)));
        store_floats((_mm256_mul_ps(silu, load_floats(up)), out));
    }
}

/// The largest magnitude of a vector, or `None` if a value is not finite.
#[target_feature(enable = "avx2,fma,f16c")]
fn peak(values: &[f32]) -> Option<f32> {
    let sign = _mm256_set1_ps(-0.0);
    let infinity = _mm256_set1_ps(f32::INFINITY);
    let mut largest = _mm256_setzero_ps();
    let mut bad = _mm256_setzero_ps();
    for chunk in values.as_chunks::<8>().0 {
        let magnitude = _mm256_andnot_ps(sign, load_floats(chunk));
        bad = _mm256_or_ps(bad, _mm256_cmp_ps::<_CMP_NLT_UQ>(magnitude, infinity));
        largest = _mm256_max_ps(largest, magnitude);
    }

    if _mm256_movemask_ps(bad) != 0 {
        return None;
    }

    let mut lanes = [0.0; 8];
    store_floats((largest, &mut lanes));
    Some(lanes.into_iter().fold(0.0, f32::max))
}

/// True if every value is finite. The length is a multiple of 8.
#[target_feature(enable = "avx2,fma,f16c")]
pub fn all_finite(values: &[f32]) -> bool {
    peak(values).is_some()
}

/// Scales a vector so that its peak is 32767 and rounds it to `i16`. Returns the factor to multiply
/// a sum of `2 * e2m1 * quantized` by, or `None` if a value is not finite.
#[target_feature(enable = "avx2,fma,f16c")]
pub fn quantize((values, out): (&[f32], &mut [Block16])) -> Option<f32> {
    let largest = peak(values)?;
    let usable = largest >= f32::MIN_POSITIVE;
    let scale = _mm256_set1_ps(if usable { 32767.0 / largest } else { 0.0 });
    for (pair, block) in zip(values.as_chunks::<8>().0.as_chunks::<2>().0, out) {
        let low = _mm256_cvtps_epi32(_mm256_mul_ps(load_floats(&pair[0]), scale));
        let high = _mm256_cvtps_epi32(_mm256_mul_ps(load_floats(&pair[1]), scale));
        let packed = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(low, high));
        // SAFETY: `Block16` is 32 bytes aligned to 32.
        unsafe { _mm256_store_si256(std::ptr::from_mut(block).cast(), packed) };
    }

    Some(if usable { largest / 32767.0 * 0.5 } else { 0.0 })
}

/// Converts FP16 bit patterns to `f32`. The length is a multiple of 8.
#[target_feature(enable = "avx2,fma,f16c")]
pub fn halves_to_f32((source, out): (&[u16], &mut [f32])) {
    let chunks = zip(source.as_chunks::<8>().0, out.as_chunks_mut::<8>().0);
    for (halves, floats) in chunks {
        // SAFETY: the array holds the eight values read.
        let loaded = unsafe { _mm_loadu_si128(halves.as_ptr().cast()) };
        store_floats((_mm256_cvtph_ps(loaded), floats));
    }
}
