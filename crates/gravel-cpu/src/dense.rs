//! Dense linear layers of the CPU mode: `y = W x` for some tokens at once, with `W` in BF16 or in int8 rows.
//!
//! Int8 rows are what `--dense int8` gives on a card (`docs/spec/decode-contract.md`): one FP32 scale per output row,
//! `max |w| / 127`, and codes rounded to nearest, ties to even. Activations stay `f32`, so a product is exact up to the
//! order of its additions.
//!
//! **A result does not depend on how many tokens run together:** each output is one chain of 8-lane fused multiply-adds
//! over its columns, in column order, and then the same horizontal sum, whatever block of rows and tokens it is
//! computed in. A test checks this, because prefix reuse relies on it.

#![allow(
    clippy::wildcard_imports,
    reason = "this module uses a dozen intrinsics"
)]

use std::arch::x86_64::*;
use std::iter::zip;

use crate::error::{ExpertError, check_len};
use crate::partial::{KernelVariant, Shared};
use crate::pool::{Item, WorkerPool};

/// Columns of one load.
const LANES: usize = 8;
/// Rows that share the inputs while they are in the first cache.
const SUB_ROWS: usize = 16;
/// Loads between a weight that is read and the one that is prefetched, with one token: 1 KiB of BF16.
const PREFETCH_STEPS: usize = 64;
/// Loads between two prefetches of a row: one cache line of BF16.
const PREFETCH_EVERY: usize = 4;
/// Tokens that share the loads of a block of weights.
const TOKEN_STEP: usize = 4;
/// The most rows of one pool item.
const MAX_ITEM_ROWS: usize = 512;
/// Pool items per thread that a matrix is split into, at least, so that threads that start late still get work.
const ITEMS_PER_THREAD: usize = 4;
/// Bytes of BF16 values in one piece of [`DenseMatrix::read`], at most, unless one row is larger.
pub const PIECE_BYTES: usize = 2 << 20;

/// How a dense weight is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseFormat {
    /// The checkpoint's BF16 values.
    Bf16,
    /// `i8` codes and one FP32 scale per row, rounded once from BF16.
    Int8Rows,
}

/// The values of a matrix.
#[derive(Debug)]
enum Storage {
    /// BF16 bit patterns, row-major.
    Bf16(Vec<u16>),
    /// Codes, row-major, and the scale of each row.
    Int8 {
        /// The codes.
        codes: Vec<i8>,
        /// The scales.
        scales: Vec<f32>,
    },
}

/// A weight `[rows, cols]` in RAM.
#[derive(Debug)]
pub struct DenseMatrix {
    /// Outputs.
    rows: usize,
    /// Inputs, a multiple of 8.
    cols: usize,
    /// The values.
    storage: Storage,
}

/// One product: `output[t][r] = Σ_c W[r][c] * input[t][c]` for every token `t`.
pub struct Product<'a> {
    /// `[tokens, cols]`.
    pub input: &'a [f32],
    /// `[tokens, rows]`.
    pub output: &'a mut [f32],
}

/// Rounds a row of BF16 values to int8 codes, the way the cards do. Returns the row's scale.
fn round_row((values, codes): (&[u16], &mut [i8])) -> f32 {
    let widen = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    let magnitude = values
        .iter()
        .map(|bits| widen(*bits).abs())
        .fold(0.0f32, f32::max);
    let scale = magnitude / 127.0;
    if scale == 0.0 {
        codes.fill(0);
        return scale;
    }

    for (code, bits) in zip(codes, values) {
        let rounded = (widen(*bits) / scale)
            .round_ties_even()
            .clamp(-127.0, 127.0);
        // The value is a whole number from -127 to 127.
        #[expect(clippy::cast_possible_truncation, reason = "see above")]
        let narrowed = rounded as i8;
        *code = narrowed;
    }

    scale
}

/// Refuses a shape that the kernels cannot take: no rows or columns, or columns that are not a multiple of 8.
fn check_shape((rows, cols): (usize, usize)) -> Result<(), ExpertError> {
    check_len(("dense columns", cols), cols.next_multiple_of(LANES))?;
    if rows == 0 || cols == 0 {
        return Err(ExpertError::BadLength {
            what: "dense shape",
            actual: rows * cols,
            expected: 1,
        });
    }

    Ok(())
}

impl DenseMatrix {
    /// Takes a matrix of BF16 bit patterns, row-major, and stores it in a format.
    ///
    /// # Errors
    ///
    /// [`ExpertError::BadLength`] if the values are not `rows * cols`, there are no rows or columns, or `cols` is not a
    /// multiple of 8.
    pub fn new(
        (values, rows, cols, format): (Vec<u16>, usize, usize, DenseFormat),
    ) -> Result<Self, ExpertError> {
        check_shape((rows, cols))?;
        check_len(("dense weights", values.len()), rows * cols)?;
        let storage = match format {
            DenseFormat::Bf16 => Storage::Bf16(values),
            DenseFormat::Int8Rows => {
                let mut codes = vec![0i8; values.len()];
                let scales = zip(values.chunks_exact(cols), codes.chunks_exact_mut(cols))
                    .map(round_row)
                    .collect();
                Storage::Int8 { codes, scales }
            }
        };
        Ok(Self {
            rows,
            cols,
            storage,
        })
    }

    /// Rows of one piece of [`DenseMatrix::read`]: as many as fit in [`PIECE_BYTES`], and at least one.
    #[must_use]
    pub const fn piece_rows(cols: usize) -> usize {
        match PIECE_BYTES.checked_div(cols * 2) {
            None | Some(0) => 1,
            Some(rows) => rows,
        }
    }

    /// Makes a matrix from BF16 bit patterns that `fill` writes, row-major, a piece of whole rows at a time:
    /// `fill((first_row, values))`. BF16 values go straight to their place; int8 rows are rounded from one reused piece.
    /// Beyond the matrix itself, this takes at most one piece, [`PIECE_BYTES`] or one row, of memory.
    ///
    /// # Errors
    ///
    /// [`ExpertError::BadLength`] for a shape that [`DenseMatrix::new`] refuses, and what `fill` returns.
    pub fn read<E: From<ExpertError>>(
        (rows, cols, format): (usize, usize, DenseFormat),
        mut fill: impl FnMut((usize, &mut [u16])) -> Result<(), E>,
    ) -> Result<Self, E> {
        check_shape((rows, cols))?;
        let piece_rows = Self::piece_rows(cols);
        let storage = match format {
            DenseFormat::Bf16 => {
                let mut values = vec![0u16; rows * cols];
                values
                    .chunks_mut(piece_rows * cols)
                    .enumerate()
                    .try_for_each(|(index, piece)| fill((index * piece_rows, piece)))?;
                Storage::Bf16(values)
            }
            DenseFormat::Int8Rows => {
                let mut codes = vec![0i8; rows * cols];
                let mut scales = Vec::with_capacity(rows);
                let mut piece = vec![0u16; piece_rows.min(rows) * cols];
                codes
                    .chunks_mut(piece_rows * cols)
                    .enumerate()
                    .try_for_each(|(index, codes)| {
                        let piece = &mut piece[..codes.len()];
                        fill((index * piece_rows, &mut *piece))?;
                        scales.extend(
                            zip(piece.chunks_exact(cols), codes.chunks_exact_mut(cols))
                                .map(round_row),
                        );
                        Ok::<(), E>(())
                    })?;
                Storage::Int8 { codes, scales }
            }
        };
        Ok(Self {
            rows,
            cols,
            storage,
        })
    }

    /// Outputs.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Inputs.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The format.
    #[must_use]
    pub fn format(&self) -> DenseFormat {
        match self.storage {
            Storage::Bf16(_) => DenseFormat::Bf16,
            Storage::Int8 { .. } => DenseFormat::Int8Rows,
        }
    }

    /// Bytes of RAM that the values take.
    #[must_use]
    pub fn bytes(&self) -> usize {
        match &self.storage {
            Storage::Bf16(values) => values.len() * 2,
            Storage::Int8 { codes, scales } => codes.len() + scales.len() * 4,
        }
    }

    /// Bytes that one format takes for a shape, scales included.
    #[must_use]
    pub const fn bytes_of((rows, cols, format): (usize, usize, DenseFormat)) -> usize {
        match format {
            DenseFormat::Bf16 => rows * cols * 2,
            DenseFormat::Int8Rows => rows * cols + rows * 4,
        }
    }

    /// Computes a product on the pool. The caller joins the work.
    ///
    /// # Errors
    ///
    /// [`ExpertError::BadLength`] if the buffers do not fit the matrix, and [`ExpertError::Unsupported`] without AVX2,
    /// FMA and F16C.
    pub fn product(&self, (pool, job): (&mut WorkerPool, Product<'_>)) -> Result<(), ExpertError> {
        if !KernelVariant::Avx2.is_supported() {
            return Err(ExpertError::Unsupported(KernelVariant::Avx2));
        }

        let tokens = job.input.len() / self.cols;
        check_len(("dense input", job.input.len()), tokens * self.cols)?;
        check_len(("dense output", job.output.len()), tokens * self.rows)?;
        if tokens == 0 {
            return Ok(());
        }

        let wanted = pool.threads() * ITEMS_PER_THREAD;
        let item_rows = (self.rows.div_ceil(wanted))
            .next_multiple_of(SUB_ROWS)
            .min(MAX_ITEM_ROWS);
        let row_items = self.rows.div_ceil(item_rows);
        // A matrix with few rows splits its tokens too, in fours, so that every thread has work.
        let item_tokens = match wanted.div_ceil(row_items) {
            0 | 1 => tokens,
            split => tokens.div_ceil(split).next_multiple_of(TOKEN_STEP),
        };
        let token_items = tokens.div_ceil(item_tokens);
        let output = Shared::new(job.output);
        let input = job.input;
        pool.run((row_items * token_items, &|item: Item| {
            let first = item.index / token_items * item_rows;
            let first_token = item.index % token_items * item_tokens;
            let part = Part {
                rows: first..(first + item_rows).min(self.rows),
                tokens: first_token..(first_token + item_tokens).min(tokens),
                input,
                output: &output,
            };
            match &self.storage {
                // SAFETY: AVX2, FMA and F16C were checked above.
                Storage::Bf16(values) => unsafe { run_part((self.view(values), part)) },
                Storage::Int8 { codes, scales } => {
                    let view = self.view(codes).with_scales(scales);
                    // SAFETY: as above.
                    unsafe { run_part((view, part)) };
                }
            }
        }));
        Ok(())
    }

    /// A view of the values.
    fn view<'a, C: Code>(&self, values: &'a [C]) -> View<'a, C> {
        View {
            values,
            scales: None,
            cols: self.cols,
            rows: self.rows,
        }
    }
}

/// A matrix of some kind of codes.
#[derive(Clone, Copy)]
struct View<'a, C> {
    /// Row-major values.
    values: &'a [C],
    /// The scale of each row, if there are any.
    scales: Option<&'a [f32]>,
    /// Inputs.
    cols: usize,
    /// Outputs.
    rows: usize,
}

impl<'a, C: Code> View<'a, C> {
    /// The same with row scales.
    fn with_scales(self, scales: &'a [f32]) -> Self {
        Self {
            scales: Some(scales),
            ..self
        }
    }

    /// One row in loads of 8.
    fn row(&self, row: usize) -> &'a [[C; LANES]] {
        self.values[row * self.cols..][..self.cols].as_chunks().0
    }

    /// What multiplies a row's sums.
    fn scale(&self, row: usize) -> f32 {
        self.scales.map_or(1.0, |scales| scales[row])
    }
}

/// The share of one pool item.
struct Part<'a> {
    /// Its rows.
    rows: std::ops::Range<usize>,
    /// Its tokens.
    tokens: std::ops::Range<usize>,
    /// `[tokens, cols]`.
    input: &'a [f32],
    /// `[tokens, rows of the matrix]`.
    output: &'a Shared<f32>,
}

/// A kind of weight code that widens to `f32`.
trait Code: Copy + Sync {
    /// Widens eight codes.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2.
    unsafe fn widen(chunk: &[Self; LANES]) -> __m256;
}

impl Code for u16 {
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn widen(chunk: &[Self; LANES]) -> __m256 {
        // SAFETY: the array holds the eight values read.
        let loaded = unsafe { _mm_loadu_si128(chunk.as_ptr().cast()) };
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(loaded)))
    }
}

impl Code for i8 {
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
fn block<C: Code, const R: usize, const T: usize>(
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
fn store_block<C: Code, const R: usize, const T: usize>(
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
fn run_part<C: Code>((view, part): (View<'_, C>, Part<'_>)) {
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

#[cfg(test)]
mod tests {
    use super::{DenseFormat, DenseMatrix, Product};
    use crate::pool::{PoolConfig, WorkerPool};
    use std::time::Duration;

    /// A pool of some unpinned threads.
    fn pool(threads: usize) -> WorkerPool {
        WorkerPool::new(&PoolConfig {
            threads,
            cpus: Vec::new(),
            pin_caller: false,
            spin: Duration::from_millis(1),
        })
        .unwrap()
    }

    /// BF16 bits of a value, rounded to nearest even.
    fn bf16(value: f32) -> u16 {
        let bits = value.to_bits();
        let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16;
        u16::try_from(rounded).unwrap()
    }

    /// Awkward values of either sign, some zero.
    fn values(count: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|index| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let unit = f32::from(u16::try_from(state >> 16).unwrap()) / 65_536.0 - 0.5;
                if index % 13 == 0 { 0.0 } else { unit * 3.0 }
            })
            .collect()
    }

    /// The product in `f64`, of the values that the matrix holds.
    fn exact((weights, rows, cols, input): (&[f32], usize, usize, &[f32])) -> Vec<f64> {
        let tokens = input.len() / cols;
        (0..tokens)
            .flat_map(|token| {
                (0..rows).map(move |row| {
                    (0..cols)
                        .map(|col| {
                            f64::from(weights[row * cols + col])
                                * f64::from(input[token * cols + col])
                        })
                        .sum()
                })
            })
            .collect()
    }

    /// Runs a product.
    fn run((matrix, input, threads): (&DenseMatrix, &[f32], usize)) -> Vec<f32> {
        let mut output = vec![f32::NAN; input.len() / matrix.cols() * matrix.rows()];
        matrix
            .product((
                &mut pool(threads),
                Product {
                    input,
                    output: &mut output,
                },
            ))
            .unwrap();
        output
    }

    mod product {
        use super::*;

        #[test]
        fn matches_the_exact_product_of_bf16_weights() {
            for (rows, cols, tokens) in [(1, 8, 1), (37, 72, 1), (37, 72, 9), (130, 256, 6)] {
                let bits: Vec<u16> = values(rows * cols, 7).into_iter().map(bf16).collect();
                let weights: Vec<f32> = bits
                    .iter()
                    .map(|bits| f32::from_bits(u32::from(*bits) << 16))
                    .collect();
                let input = values(tokens * cols, 11);
                let matrix = DenseMatrix::new((bits, rows, cols, DenseFormat::Bf16)).unwrap();
                let found = run((&matrix, &input, 3));
                let expected = exact((&weights, rows, cols, &input));
                for (found, expected) in found.iter().zip(&expected) {
                    let bound = 1e-5 * (1.0 + expected.abs());
                    assert!(
                        (f64::from(*found) - expected).abs() < bound,
                        "{found} {expected}"
                    );
                }
            }
        }

        #[test]
        fn matches_the_exact_product_of_the_int8_codes() {
            let (rows, cols, tokens) = (45, 136, 7);
            let bits: Vec<u16> = values(rows * cols, 5).into_iter().map(bf16).collect();
            let matrix =
                DenseMatrix::new((bits.clone(), rows, cols, DenseFormat::Int8Rows)).unwrap();
            let super::super::Storage::Int8 { codes, scales } = &matrix.storage else {
                unreachable!("an int8 matrix")
            };
            let weights: Vec<f32> = codes
                .iter()
                .enumerate()
                .map(|(index, code)| f32::from(*code) * scales[index / cols])
                .collect();
            // Every code is within half a step of the BF16 value.
            for (index, bits) in bits.iter().enumerate() {
                let value = f32::from_bits(u32::from(*bits) << 16);
                assert!((value - weights[index]).abs() <= scales[index / cols] * 0.5 + 1e-7);
            }

            let input = values(tokens * cols, 3);
            let found = run((&matrix, &input, 4));
            for (found, expected) in found.iter().zip(exact((&weights, rows, cols, &input))) {
                assert!((f64::from(*found) - expected).abs() < 1e-4 * (1.0 + expected.abs()));
            }
        }

        #[test]
        fn gives_the_same_bits_for_any_number_of_tokens_and_threads() {
            let (rows, cols, tokens) = (70, 512, 11);
            let bits: Vec<u16> = values(rows * cols, 9).into_iter().map(bf16).collect();
            let input = values(tokens * cols, 4);
            for format in [DenseFormat::Bf16, DenseFormat::Int8Rows] {
                let matrix = DenseMatrix::new((bits.clone(), rows, cols, format)).unwrap();
                let together = run((&matrix, &input, 3));
                for token in 0..tokens {
                    let alone = run((&matrix, &input[token * cols..][..cols], 1));
                    assert_eq!(
                        alone
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        together[token * rows..][..rows]
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        "{format:?} token {token}"
                    );
                }
            }
        }

        #[test]
        fn refuses_buffers_of_another_size() {
            let matrix = DenseMatrix::new((vec![0; 16], 2, 8, DenseFormat::Bf16)).unwrap();
            let mut output = vec![0.0; 3];
            let product = Product {
                input: &[0.0; 8],
                output: &mut output,
            };
            assert!(matrix.product((&mut pool(1), product)).is_err());
            assert!(DenseMatrix::new((vec![0; 12], 2, 6, DenseFormat::Bf16)).is_err());
        }
    }

    mod new {
        use super::*;

        #[test]
        fn refuses_zero_rows_or_columns() {
            for format in [DenseFormat::Bf16, DenseFormat::Int8Rows] {
                assert!(DenseMatrix::new((Vec::new(), 0, 8, format)).is_err());
                assert!(DenseMatrix::new((Vec::new(), 3, 0, format)).is_err());
                assert!(DenseMatrix::new((vec![0; 8], 1, 8, format)).is_ok());
            }
        }
    }

    mod read {
        use super::*;
        use crate::ExpertError;

        #[test]
        fn makes_the_same_matrix_as_new_in_pieces_of_whole_rows() {
            // Rows of 8,192 values take 16 KiB, so a piece holds 128 of them and 300 rows take three pieces.
            let (rows, cols) = (300, 8192);
            assert_eq!(DenseMatrix::piece_rows(cols), 128);
            let bits: Vec<u16> = values(rows * cols, 2).into_iter().map(bf16).collect();
            let input = values(2 * cols, 6);
            for format in [DenseFormat::Bf16, DenseFormat::Int8Rows] {
                let mut pieces = Vec::new();
                let read = DenseMatrix::read((rows, cols, format), |(first, piece)| {
                    pieces.push((first, piece.len()));
                    piece.copy_from_slice(&bits[first * cols..][..piece.len()]);
                    Ok::<(), ExpertError>(())
                })
                .unwrap();
                assert_eq!(
                    pieces,
                    [(0, 128 * cols), (128, 128 * cols), (256, 44 * cols)]
                );
                let new = DenseMatrix::new((bits.clone(), rows, cols, format)).unwrap();
                assert_eq!(read.bytes(), new.bytes());
                let bits_of = |found: Vec<f32>| -> Vec<u32> {
                    found.iter().map(|value| value.to_bits()).collect()
                };
                assert_eq!(
                    bits_of(run((&read, &input, 2))),
                    bits_of(run((&new, &input, 2))),
                    "{format:?}"
                );
            }
        }

        #[test]
        fn refuses_zero_rows_and_passes_on_the_error_of_a_piece() {
            let never = |_: (usize, &mut [u16])| -> Result<(), ExpertError> {
                unreachable!("nothing to read")
            };
            assert!(DenseMatrix::read((0, 8, DenseFormat::Bf16), never).is_err());
            let failed = DenseMatrix::read((4, 8, DenseFormat::Int8Rows), |_| {
                Err(ExpertError::BadLength {
                    what: "test",
                    actual: 0,
                    expected: 1,
                })
            });
            assert!(failed.is_err());
        }
    }

    mod round_row {
        use super::super::round_row;
        use super::bf16;

        #[test]
        #[expect(clippy::cast_possible_truncation, reason = "whole numbers of a code")]
        fn scales_the_largest_magnitude_to_127_and_rounds_ties_to_even() {
            let values: Vec<u16> = [-2.54f32, 0.01, 1.27, 0.0].into_iter().map(bf16).collect();
            let mut codes = [0i8; 4];
            let scale = round_row((&values, &mut codes));
            let largest = f32::from_bits(u32::from(values[0]) << 16).abs();
            assert_eq!(scale, largest / 127.0);
            assert_eq!(codes[0], -127);
            assert_eq!(codes[3], 0);
            let mut zeros = [5i8; 2];
            assert_eq!(round_row((&[0, 0x8000], &mut zeros)), 0.0);
            assert_eq!(zeros, [0, 0]);
            // 0.5 and 1.5 steps round to 0 and 2.
            let step = 1.0 / 127.0;
            let ties = [1.0, 0.5 * step, 1.5 * step].map(bf16);
            let mut codes = [0i8; 3];
            let scale = round_row((&ties, &mut codes));
            let exact = |bits: u16| f32::from_bits(u32::from(bits) << 16) / scale;
            assert_eq!(codes[1], exact(ties[1]).round_ties_even() as i8);
            assert_eq!(codes[2], exact(ties[2]).round_ties_even() as i8);
        }
    }
}
