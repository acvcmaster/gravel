//! The AVX2 and AVX-VNNI kernels.
//!
//! Each row is folded to one exponent: a block's integer weights become `2 * e2m1 * scale`, in units
//! of the row's lowest power of two, so all its blocks accumulate in the same 32-bit integers and no
//! float operation is needed per block. Real checkpoint rows span about three octaves, so the folded
//! weights still fit an `i16`, and the row is folded once into a buffer shared by the tokens. A
//! single token does not repay the folding, and takes the path `row_single`, which multiplies each
//! block's integer sum by its scale in `f32`.
//!
//! Overflow is excluded by flushing the integers to `f32` at an interval chosen from the row's
//! span: a lane adds at most `2 * 12 * 15 * 2^span * 32767` per block, so
//! spans up to 3 allow 16 blocks, up to 5 allow 4, and up to 7 allow 1. A wider span cannot fold
//! into an `i16`, and that row runs through the float path, `row_single`.

#![allow(
    clippy::wildcard_imports,
    reason = "this module uses dozens of intrinsics"
)]

use crate::expert::{Hidden, MatVec};
use crate::format::{
    BLOCK_BYTES, Block16, E2M1_DOUBLED, E4M3_VALUES, F32x8, GROUP_FACTOR, SCALE_FOLDED,
};
use std::arch::x86_64::*;
use std::iter::zip;

/// The largest number of blocks of a row, and so the largest buffer needed for a row.
const MAX_BLOCKS: usize = 128;
/// The widest span of powers of two that a row can fold across.
const MAX_FOLD_SPAN: u8 = 7;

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
pub fn load_floats(values: &[f32; 8]) -> __m256 {
    // SAFETY: the array holds the eight values read.
    unsafe { _mm256_loadu_ps(values.as_ptr()) }
}

/// Stores eight floats to an array.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub fn store_floats((values, out): (__m256, &mut [f32; 8])) {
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
            let weights = decode_block(&block_codes[lane]);
            let product = _mm256_madd_epi16(weights, load_block(&block_x[lane]));
            let scale = _mm256_set1_ps(E4M3_VALUES[usize::from(block_scales[lane])]);
            *sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(product), scale, *sum);
        }
    }

    sum_lanes(add_four(sums))
}

/// The largest byte of a vector.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn max_byte(values: __m256i) -> u8 {
    !min_byte(_mm256_xor_si256(values, _mm256_set1_epi8(-1)))
}

/// The smallest byte of a vector.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn min_byte(values: __m256i) -> u8 {
    let narrow = _mm_min_epu8(
        _mm256_castsi256_si128(values),
        _mm256_extracti128_si256::<1>(values),
    );
    let pairs = _mm_min_epu8(narrow, _mm_srli_epi16::<8>(narrow));
    _mm_cvtsi128_si32(_mm_minpos_epu16(pairs)).to_le_bytes()[0]
}

/// How a row folds: its lowest group and the blocks allowed between flushes.
#[derive(Clone, Copy)]
struct Fold {
    /// The power-of-two group of the row's smallest non-zero scale.
    lowest: u8,
    /// Blocks between flushes to `f32`.
    interval: u8,
}

/// Finds how a row folds, or `None` if its scales span too many powers of two.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn plan_fold(scales: &[u8]) -> Option<Fold> {
    let magnitude_mask = _mm256_set1_epi8(0x7f);
    let exponent_mask = _mm256_set1_epi8(0x78);
    let mut largest = _mm256_setzero_si256();
    let mut smallest = _mm256_set1_epi8(-1);
    for chunk in scales.as_chunks::<32>().0 {
        // SAFETY: the array holds the 32 bytes read.
        let bytes = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
        let magnitude = _mm256_and_si256(bytes, magnitude_mask);
        let is_zero = _mm256_cmpeq_epi8(magnitude, _mm256_setzero_si256());
        let exponent = _mm256_and_si256(magnitude, exponent_mask);
        largest = _mm256_max_epu8(largest, exponent);
        smallest = _mm256_min_epu8(smallest, _mm256_or_si256(exponent, is_zero));
    }

    let highest = (max_byte(largest) >> 3).max(1) - 1;
    let low_byte = min_byte(smallest);
    let lowest = match low_byte {
        0xff => highest,
        _ => (low_byte >> 3).max(1) - 1,
    };
    let span = highest - lowest;
    let interval = match span {
        0..=3 => 16,
        4..=5 => 4,
        6..=MAX_FOLD_SPAN => 1,
        _ => return None,
    };
    Some(Fold { lowest, interval })
}

/// One block as `2 * e2m1 * scale`, in units of the row's lowest group.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(
    clippy::cast_possible_truncation,
    reason = "`plan_fold` keeps the folded scale within 15 * 2^7"
)]
fn folded_block((codes, scale, lowest): (&[u8; BLOCK_BYTES], u8, u8)) -> __m256i {
    let factor = (SCALE_FOLDED[usize::from(scale)] >> lowest) as i16;
    _mm256_mullo_epi16(decode_block(codes), _mm256_set1_epi16(factor))
}

/// Folds a whole row into a buffer.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn fill_row((codes, scales, lowest): (&[u8], &[u8], u8), weights: &mut [Block16]) {
    let blocks = zip(codes.as_chunks::<BLOCK_BYTES>().0, scales);
    for ((block, scale), slot) in zip(blocks, weights) {
        let folded = folded_block((block, *scale, lowest));
        // SAFETY: `Block16` is 32 bytes aligned to 32.
        unsafe { _mm256_store_si256(std::ptr::from_mut(slot).cast(), folded) };
    }
}

/// Defines the integer kernels of one instruction set around its accumulation step.
macro_rules! folded_kernels {
    ($shared:ident, $row:ident, $features:literal, $parts:literal, |$acc:ident, $w:ident, $x:ident| $step:expr) => {
        /// One token's sum of a row already folded into a buffer.
        #[inline]
        #[target_feature(enable = $features)]
        fn $shared<const INTERVAL: usize>(weights: &[Block16], x: &[Block16]) -> f32 {
            let mut total = _mm256_setzero_ps();
            let weights = weights.as_chunks::<INTERVAL>().0;
            let inputs = x.as_chunks::<INTERVAL>().0;
            for (weights, inputs) in zip(weights, inputs) {
                let mut parts = [_mm256_setzero_si256(); $parts];
                for (index, (weight, input)) in zip(weights, inputs).enumerate() {
                    let $w = load_block(weight);
                    let $x = load_block(input);
                    let $acc = parts[index & ($parts - 1)];
                    parts[index & ($parts - 1)] = $step;
                }

                let mut sum = parts[0];
                for part in &parts[1..] {
                    sum = _mm256_add_epi32(sum, *part);
                }

                total = _mm256_add_ps(total, _mm256_cvtepi32_ps(sum));
            }

            sum_lanes(total)
        }

        /// All rows of one matrix for every token.
        #[target_feature(enable = $features)]
        fn $row<const BLOCKS: usize>(job: MatVec<'_>) {
            let MatVec {
                codes,
                scales,
                ints,
                factors,
                out,
                ..
            } = job;
            let tokens = factors.len();
            let codes = codes.chunks_exact(BLOCKS * BLOCK_BYTES);
            let scales = scales.as_chunks::<BLOCKS>().0;
            let mut weights = [Block16([0; 16]); MAX_BLOCKS];
            let weights = &mut weights[..BLOCKS];
            for ((codes, scales), out) in zip(zip(codes, scales), out.chunks_exact_mut(tokens)) {
                let fold = if tokens == 1 { None } else { plan_fold(scales) };
                let Some(fold) = fold else {
                    let token_inputs = ints.as_chunks::<BLOCKS>().0;
                    for ((value, factor), x) in zip(zip(out, factors), token_inputs) {
                        *value = row_single((codes, scales, x)) * *factor;
                    }

                    continue;
                };
                let unit = GROUP_FACTOR[usize::from(fold.lowest)];
                fill_row((codes, scales, fold.lowest), weights);
                let token_inputs = ints.as_chunks::<BLOCKS>().0;
                for ((value, factor), x) in zip(zip(out, factors), token_inputs) {
                    let sum = match fold.interval {
                        16 => $shared::<16>(weights, x),
                        4 => $shared::<4>(weights, x),
                        _ => $shared::<1>(weights, x),
                    };
                    *value = sum * unit * *factor;
                }
            }
        }
    };
}

folded_kernels!(shared_avx2, rows_avx2, "avx2,fma,f16c", 2, |acc, w, x| {
    _mm256_add_epi32(acc, _mm256_madd_epi16(w, x))
});

folded_kernels!(
    shared_vnni,
    rows_vnni,
    "avx2,fma,f16c,avxvnni",
    4,
    |acc, w, x| _mm256_dpwssd_avx_epi32(acc, w, x)
);

/// One matrix through `vpmaddwd` and `vpaddd`.
#[target_feature(enable = "avx2,fma,f16c")]
pub fn matvec_avx2<const BLOCKS: usize>(job: MatVec<'_>) {
    rows_avx2::<BLOCKS>(job);
}

/// One matrix through `vpdpwssd`.
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub fn matvec_vnni<const BLOCKS: usize>(job: MatVec<'_>) {
    rows_vnni::<BLOCKS>(job);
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
pub fn exp_lanes(x: __m256) -> __m256 {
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
pub fn peak(values: &[f32]) -> Option<f32> {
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
