//! The dense kernel with NEON. See [`super`].
//!
//! Eight lanes are two `float32x4_t`, lanes 0 to 3 and 4 to 7. Each lane is one chain of fused multiply-adds
//! (`vfmaq_f32`, one rounding, as `vfmadd` on x86-64) in column order, and the lanes are added as on x86-64:
//! `((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))`. So a result has the bits of the x86-64 kernel.

#![allow(
    clippy::wildcard_imports,
    reason = "this module uses a dozen intrinsics"
)]

use std::arch::aarch64::*;
use std::iter::zip;

use super::{Code, LANES, PREFETCH_EVERY, PREFETCH_STEPS, Part, SUB_ROWS, TOKEN_STEP, View};

/// Eight lanes: 0 to 3, then 4 to 7.
#[derive(Clone, Copy)]
pub(super) struct Lanes(float32x4_t, float32x4_t);

/// A kind of weight code that widens to `f32` in NEON registers.
pub(super) trait Widen: Code {
    /// Widens eight codes.
    ///
    /// # Safety
    ///
    /// The CPU must have NEON.
    unsafe fn widen(chunk: &[Self; LANES]) -> Lanes;
}

impl Widen for u16 {
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn widen(chunk: &[Self; LANES]) -> Lanes {
        // SAFETY: the array holds the eight values read.
        let loaded = unsafe { vld1q_u16(chunk.as_ptr()) };
        Lanes(
            vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(loaded))),
            vreinterpretq_f32_u32(vshll_high_n_u16::<16>(loaded)),
        )
    }
}

impl Widen for i8 {
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn widen(chunk: &[Self; LANES]) -> Lanes {
        // SAFETY: the array holds the eight values read.
        let loaded = vmovl_s8(unsafe { vld1_s8(chunk.as_ptr()) });
        Lanes(
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(loaded))),
            vcvtq_f32_s32(vmovl_high_s16(loaded)),
        )
    }
}

/// The sum of the lanes, in the order of the x86-64 kernel.
#[inline]
#[target_feature(enable = "neon")]
fn horizontal(values: Lanes) -> f32 {
    let quad = vaddq_f32(values.0, values.1);
    let pair = vadd_f32(vget_low_f32(quad), vget_high_f32(quad));
    vget_lane_f32::<0>(pair) + vget_lane_f32::<1>(pair)
}

/// Loads eight inputs.
#[inline]
#[target_feature(enable = "neon")]
fn load(values: &[f32; LANES]) -> Lanes {
    let (low, high) = values.split_at(4);
    // SAFETY: each half holds the four values read.
    let low = unsafe { vld1q_f32(low.as_ptr()) };
    // SAFETY: as above.
    let high = unsafe { vld1q_f32(high.as_ptr()) };
    Lanes(low, high)
}

/// `sum + weight * value` in each lane, fused.
#[inline]
#[target_feature(enable = "neon")]
fn fused((sum, weight, value): (Lanes, Lanes, Lanes)) -> Lanes {
    Lanes(
        vfmaq_f32(sum.0, weight.0, value.0),
        vfmaq_f32(sum.1, weight.1, value.1),
    )
}

/// Asks for the cache line at `address` to be brought into the first cache. Only a hint: it never faults.
#[inline]
fn prefetch(address: *const u8) {
    // SAFETY: `prfm` is a hint that reads nothing architecturally and does not fault on any address.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{address}]",
            address = in(reg) address,
            options(nostack, readonly, preserves_flags)
        );
    }
}

/// A row or an input in loads of 8.
type Loads<'a, C> = &'a [[C; LANES]];

/// The sums of `R` rows with `T` tokens, all of the same length in loads of 8.
#[inline]
#[target_feature(enable = "neon")]
fn block<C: Widen, const R: usize, const T: usize>(
    (rows, inputs): ([Loads<'_, C>; R], [Loads<'_, f32>; T]),
) -> [[f32; T]; R] {
    let zero = Lanes(vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let mut sums = [[zero; T]; R];
    let steps = rows[0].len();
    let mut weights = [zero; R];
    for step in 0..steps {
        // As on x86-64: with one token the weights stream from RAM, so ask for each row's line some steps ahead.
        if T == 1 && step.is_multiple_of(PREFETCH_EVERY) {
            for row in &rows {
                prefetch(row.as_ptr().wrapping_add(step + PREFETCH_STEPS).cast());
            }
        }

        for (weight, row) in zip(&mut weights, &rows) {
            // SAFETY: every row has `steps` loads, which `run_part` made sure of.
            let chunk = unsafe { row.get_unchecked(step) };
            // SAFETY: NEON is enabled here.
            *weight = unsafe { C::widen(chunk) };
        }

        for (token, input) in inputs.iter().enumerate() {
            // SAFETY: every input has `steps` loads, as above.
            let value = load(unsafe { input.get_unchecked(step) });
            for (sum, weight) in zip(&mut sums, &weights) {
                sum[token] = fused((sum[token], *weight, value));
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
#[target_feature(enable = "neon")]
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

/// Runs the rows of one pool item for every token, in the blocks of the x86-64 kernel.
#[target_feature(enable = "neon")]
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
