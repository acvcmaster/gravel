//! The dense kernel with AVX2, FMA and F16C. See [`super`].

#![allow(
    clippy::wildcard_imports,
    reason = "this module uses a dozen intrinsics"
)]

use std::arch::x86_64::*;
use std::iter::zip;

use super::{Code, LANES, PREFETCH_EVERY, PREFETCH_STEPS, Part, SUB_ROWS, TOKEN_STEP, View};

/// A kind of weight code that widens to `f32` in AVX2 registers.
pub(super) trait Widen: Code {
    /// Widens eight codes.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2.
    unsafe fn widen(chunk: &[Self; LANES]) -> __m256;
}

impl Widen for u16 {
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn widen(chunk: &[Self; LANES]) -> __m256 {
        // SAFETY: the array holds the eight values read.
        let loaded = unsafe { _mm_loadu_si128(chunk.as_ptr().cast()) };
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(loaded)))
    }
}

impl Widen for i8 {
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn widen(chunk: &[Self; LANES]) -> __m256 {
        // SAFETY: the array holds the eight values read.
        let loaded = unsafe { _mm_loadl_epi64(chunk.as_ptr().cast()) };
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(loaded))
    }
}

/// The sum of the lanes, always in the same order.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn horizontal(values: __m256) -> f32 {
    let low = _mm256_castps256_ps128(values);
    let high = _mm256_extractf128_ps::<1>(values);
    let quad = _mm_add_ps(low, high);
    let pair = _mm_add_ps(quad, _mm_movehl_ps(quad, quad));
    _mm_cvtss_f32(_mm_add_ss(pair, _mm_movehdup_ps(pair)))
}

/// Loads eight inputs.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn load(values: &[f32; LANES]) -> __m256 {
    // SAFETY: the array holds the eight values read.
    unsafe { _mm256_loadu_ps(values.as_ptr()) }
}

/// A row or an input in loads of 8.
type Loads<'a, C> = &'a [[C; LANES]];

/// The sums of `R` rows with `T` tokens, all of the same length in loads of 8.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn block<C: Widen, const R: usize, const T: usize>(
    (rows, inputs): ([Loads<'_, C>; R], [Loads<'_, f32>; T]),
) -> [[f32; T]; R] {
    let mut sums = [[_mm256_setzero_ps(); T]; R];
    let steps = rows[0].len();
    let mut weights = [_mm256_setzero_ps(); R];
    for step in 0..steps {
        // With one token the weights stream from RAM, and a row is often one page, where the hardware's prefetch starts
        // over: ask for each row's line some steps ahead, which runs into the next rows at the end.
        if T == 1 && step.is_multiple_of(PREFETCH_EVERY) {
            for row in &rows {
                let ahead = row.as_ptr().wrapping_add(step + PREFETCH_STEPS);
                _mm_prefetch::<_MM_HINT_T0>(ahead.cast());
            }
        }

        for (weight, row) in zip(&mut weights, &rows) {
            // SAFETY: every row has `steps` loads, which `run_part` made sure of.
            let chunk = unsafe { row.get_unchecked(step) };
            // SAFETY: AVX2 is enabled here.
            *weight = unsafe { C::widen(chunk) };
        }

        for (token, input) in inputs.iter().enumerate() {
            // SAFETY: every input has `steps` loads, as above.
            let value = load(unsafe { input.get_unchecked(step) });
            for (sum, weight) in zip(&mut sums, &weights) {
                sum[token] = _mm256_fmadd_ps(*weight, value, sum[token]);
            }
        }
    }

    let mut out = [[0.0; T]; R];
    for (out, sum) in zip(&mut out, &sums) {
        for (value, lanes) in zip(out, sum) {
            *value = horizontal(*lanes);
        }
    }

    out
}

/// Runs `R` rows from `first` with `T` tokens from `token` and stores the results.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn store_block<C: Widen, const R: usize, const T: usize>(
    (view, part): (&View<'_, C>, &Part<'_>),
    (first, token): (usize, usize),
) {
    let rows: [&[[C; LANES]]; R] = std::array::from_fn(|index| view.row(first + index));
    let inputs: [&[[f32; LANES]]; T] = std::array::from_fn(|index| {
        part.input[(token + index) * view.cols..][..view.cols]
            .as_chunks()
            .0
    });
    let sums = block::<C, R, T>((rows, inputs));
    for index in 0..T {
        // SAFETY: the rows and tokens of a part belong to it alone, so the range is written by this item only, and the
        // output stays borrowed until the pool is done.
        let out = unsafe { part.output.range(((token + index) * view.rows + first, R)) };
        for (row, (value, sums)) in zip(out, &sums).enumerate() {
            *value = sums[index] * view.scale(first + row);
        }
    }
}

/// Runs the rows of one pool item for every token.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn run_part<C: Widen>((view, part): (View<'_, C>, Part<'_>)) {
    let mut first = part.rows.start;
    while first < part.rows.end {
        let end = (first + SUB_ROWS).min(part.rows.end);
        let mut token = part.tokens.start;
        while token + TOKEN_STEP <= part.tokens.end {
            let mut row = first;
            while row + 2 <= end {
                store_block::<C, 2, 4>((&view, &part), (row, token));
                row += 2;
            }

            if row < end {
                store_block::<C, 1, 4>((&view, &part), (row, token));
            }

            token += TOKEN_STEP;
        }

        while token < part.tokens.end {
            let mut row = first;
            while row + 4 <= end {
                store_block::<C, 4, 1>((&view, &part), (row, token));
                row += 4;
            }

            while row < end {
                store_block::<C, 1, 1>((&view, &part), (row, token));
                row += 1;
            }

            token += 1;
        }

        first = end;
    }
}
