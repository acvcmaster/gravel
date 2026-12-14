//! Linear layers: `y = W x` over tile-major weights in BF16 or int8 rows.
//!
//! The format is chosen when a weight is uploaded, and every launch works with either. A [`Linear`] is
//! a plain view over device memory the caller owns, so weights can share one allocation. Matrices
//! with the same columns and the same input can be stacked into one weight and run in one launch, by
//! uploading each at its own [`RowRange::first_row`]. See `docs/spec/decode-contract.md`.

use crate::params::dense::{DensePackParams, DenseParams};
use crate::{KernelError, Result, TILE_ROWS, TILE_TOKENS, WARP};
use gravel_sys::cuda::{Context, DeviceBuffer, DevicePtr, Dims, Function, Module, Stream};

/// The linear layer kernels.
pub const DENSE_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dense.cubin"));

/// The name errors carry.
const FAMILY: &str = "dense";
/// The columns of a weight are a multiple of this: one int8 chunk, which is also two BF16 ones.
const COLUMN_STEP: u32 = 32;
/// Threads of a block of the weight-building kernels.
const PACK_THREADS: u32 = 256;
/// Bytes of one thread's share of a chunk.
const UNIT_BYTES: usize = 16;
/// Bytes of shared memory per warp, when several warps share a tile.
const PART_BYTES: u32 = 512;
/// The most warps a block can have.
const MAX_WARPS: u32 = 32;
/// The most tokens a launch takes.
pub const MAX_TOKENS: u32 = 1024;
/// The alignment of a weight's address.
pub const WEIGHT_ALIGNMENT: u64 = 16;

/// How a weight is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFormat {
    /// The checkpoint's values.
    Bf16,
    /// `i8` codes and one FP32 scale per output row, rounded from BF16 at load.
    Int8Rows,
}

/// The dimensions of a weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearShape {
    /// Outputs.
    pub rows: u32,
    /// Inputs, a multiple of 32.
    pub cols: u32,
}

impl LinearShape {
    /// Rows including the zeros that fill the last tile.
    fn padded_rows(self) -> usize {
        self.rows.next_multiple_of(TILE_ROWS) as usize
    }

    /// Bytes of the tiles alone.
    fn tile_bytes(self, format: WeightFormat) -> usize {
        let values = self.padded_rows() * self.cols as usize;
        match format {
            WeightFormat::Bf16 => values * 2,
            WeightFormat::Int8Rows => values,
        }
    }

    /// Device bytes of a weight of this shape, scales included: a multiple of 16.
    #[must_use]
    pub fn device_bytes(self, format: WeightFormat) -> usize {
        match format {
            WeightFormat::Bf16 => self.tile_bytes(format),
            WeightFormat::Int8Rows => self.tile_bytes(format) + self.padded_rows() * 4,
        }
    }
}

/// A weight in device memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Linear {
    /// The dimensions.
    shape: LinearShape,
    /// The format.
    format: WeightFormat,
    /// The first tile. In int8, the scales follow the last one.
    base: DevicePtr,
}

impl Linear {
    /// Describes a weight at `base`, which must have [`LinearShape::device_bytes`] of room and stay
    /// allocated for as long as the weight is used.
    ///
    /// # Errors
    ///
    /// Fails if the shape is empty or its columns are not a multiple of 32, or the address is not
    /// aligned to [`WEIGHT_ALIGNMENT`].
    pub fn at((base, shape, format): (DevicePtr, LinearShape, WeightFormat)) -> Result<Self> {
        if shape.rows == 0 || shape.cols == 0 || !shape.cols.is_multiple_of(COLUMN_STEP) {
            return Err(invalid(format!(
                "[{}, {}] is empty or its columns are not a multiple of {COLUMN_STEP}",
                shape.rows, shape.cols
            )));
        }

        if !base.0.is_multiple_of(WEIGHT_ALIGNMENT) {
            return Err(invalid(format!(
                "weight address {:#x} is unaligned",
                base.0
            )));
        }

        Ok(Self {
            shape,
            format,
            base,
        })
    }

    /// The dimensions.
    #[must_use]
    pub fn shape(&self) -> LinearShape {
        self.shape
    }

    /// The format.
    #[must_use]
    pub fn format(&self) -> WeightFormat {
        self.format
    }

    /// The address of the first tile.
    #[must_use]
    pub fn tiles(&self) -> DevicePtr {
        self.base
    }

    /// The address of the row scales, null for BF16.
    #[must_use]
    pub fn scales(&self) -> DevicePtr {
        match self.format {
            WeightFormat::Bf16 => DevicePtr::NULL,
            WeightFormat::Int8Rows => self.base.offset(self.shape.tile_bytes(self.format)),
        }
    }
}

/// Activations in device memory, `[tokens, cols]`, aligned to 8 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activations {
    /// `BFloat16`.
    Bf16(DevicePtr),
    /// IEEE half precision.
    F16(DevicePtr),
}

/// Where a product goes, `[tokens, rows]` without gaps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    /// The sums, unrounded.
    F32(DevicePtr),
    /// The sums, rounded once to nearest even.
    Bf16(DevicePtr),
}

/// One product.
#[derive(Clone, Copy, Debug)]
pub struct Product {
    /// The weight.
    pub weight: Linear,
    /// The input.
    pub inputs: Activations,
    /// The output.
    pub output: Output,
    /// Tokens, 1 to [`MAX_TOKENS`].
    pub tokens: u32,
}

/// Row-major BF16 rows to store in a weight.
#[derive(Clone, Copy, Debug)]
pub struct RowRange<'a> {
    /// The weight to write.
    pub weight: Linear,
    /// The first row to write, a multiple of 16.
    pub first_row: u32,
    /// Whole rows of little-endian BF16, as in the checkpoint.
    pub bytes: &'a [u8],
}

/// The linear layer kernels, loaded on one context.
#[derive(Clone, Debug)]
pub struct DenseKernels {
    /// `dense_bf16_by_bf16`.
    bf16_by_bf16: Function,
    /// `dense_bf16_by_f16`.
    bf16_by_f16: Function,
    /// `dense_int8_by_bf16`.
    int8_by_bf16: Function,
    /// `dense_int8_by_f16`.
    int8_by_f16: Function,
    /// `dense_row_scales`.
    row_scales: Function,
    /// `dense_pack_bf16`.
    pack_bf16: Function,
    /// `dense_pack_int8`.
    pack_int8: Function,
}

/// Builds an error of this family.
fn invalid(reason: String) -> KernelError {
    KernelError::Invalid {
        kernel: FAMILY,
        reason,
    }
}

/// How many warps share a tile's columns: one per 256 columns, or per 128 in narrow weights. Within
/// 10% of the best count for every shape of the model, format and card (`bench_dense sweep`).
fn default_warps(cols: u32) -> u32 {
    let wanted = if cols <= 512 { cols / 128 } else { cols / 256 };
    (1..=wanted.clamp(1, MAX_WARPS))
        .rev()
        .find(|warps| (cols / COLUMN_STEP).is_multiple_of(*warps))
        .unwrap_or(1)
}

/// Columns that each warp of [`DenseKernels::product`] sums for a weight of `cols` columns. The wide kernels of
/// [`crate::dense_wide`] sum the same chains to give the same bits.
pub(crate) fn share_columns(cols: u32) -> u32 {
    cols / default_warps(cols)
}

impl DenseKernels {
    /// Loads the kernels on `context`.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects the image or a kernel is missing.
    pub fn load(context: &Context) -> Result<Self> {
        let module = Module::load(context, DENSE_IMAGE)?;
        Ok(Self {
            bf16_by_bf16: module.function("dense_bf16_by_bf16")?,
            bf16_by_f16: module.function("dense_bf16_by_f16")?,
            int8_by_bf16: module.function("dense_int8_by_bf16")?,
            int8_by_f16: module.function("dense_int8_by_f16")?,
            row_scales: module.function("dense_row_scales")?,
            pack_bf16: module.function("dense_pack_bf16")?,
            pack_int8: module.function("dense_pack_int8")?,
        })
    }

    /// Returns every kernel with the size of its Rust parameter struct, to check against the sizes
    /// the driver reads from the compiled image.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        let products = [
            &self.bf16_by_bf16,
            &self.bf16_by_f16,
            &self.int8_by_bf16,
            &self.int8_by_f16,
        ];
        let packs = [&self.row_scales, &self.pack_bf16, &self.pack_int8];
        products
            .into_iter()
            .map(|function| (function, size_of::<DenseParams>()))
            .chain(
                packs
                    .into_iter()
                    .map(|function| (function, size_of::<DensePackParams>())),
            )
            .collect()
    }

    /// Queues a product.
    ///
    /// # Errors
    ///
    /// Fails if the token count is out of range or the driver refuses the launch.
    pub fn product(&self, (stream, product): (&Stream, &Product)) -> Result<()> {
        self.product_with((stream, product, default_warps(product.weight.shape.cols)))
    }

    /// Queues a product whose tiles are each shared by `warps` warps. [`Self::product`] picks the
    /// measured best count; this is for measuring it.
    ///
    /// # Errors
    ///
    /// Fails if the token count is out of range, `warps` does not divide the columns into whole
    /// chunks, or the driver refuses the launch.
    pub fn product_with(&self, (stream, product, warps): (&Stream, &Product, u32)) -> Result<()> {
        let Product {
            weight,
            inputs,
            output,
            tokens,
        } = *product;
        if tokens == 0 || tokens > MAX_TOKENS {
            return Err(invalid(format!("{tokens} tokens is not 1 to {MAX_TOKENS}")));
        }

        let LinearShape { rows, cols } = weight.shape;
        if warps == 0 || warps > MAX_WARPS || !(cols / COLUMN_STEP).is_multiple_of(warps) {
            return Err(invalid(format!(
                "{warps} warps cannot share {cols} columns"
            )));
        }

        let (function, inputs) = match (weight.format, inputs) {
            (WeightFormat::Bf16, Activations::Bf16(at)) => (&self.bf16_by_bf16, at),
            (WeightFormat::Bf16, Activations::F16(at)) => (&self.bf16_by_f16, at),
            (WeightFormat::Int8Rows, Activations::Bf16(at)) => (&self.int8_by_bf16, at),
            (WeightFormat::Int8Rows, Activations::F16(at)) => (&self.int8_by_f16, at),
        };
        let (output_f32, output_bf16) = match output {
            Output::F32(at) => (at, DevicePtr::NULL),
            Output::Bf16(at) => (DevicePtr::NULL, at),
        };
        let params = DenseParams {
            weights: weight.base.0,
            scales: weight.scales().0,
            inputs: inputs.0,
            output_f32: output_f32.0,
            output_bf16: output_bf16.0,
            rows,
            cols,
            tokens,
            reserved: 0,
        };
        let dims = Dims {
            blocks: rows.div_ceil(TILE_ROWS) * tokens.div_ceil(TILE_TOKENS),
            threads: WARP * warps,
            shared_bytes: PART_BYTES * warps,
        };
        Ok(stream.launch((function, dims, &params))?)
    }
}

/// Row-major BF16 rows in device memory to store in a BF16 weight.
#[derive(Clone, Copy, Debug)]
pub struct StagedRows {
    /// The weight to write.
    pub weight: Linear,
    /// The first row to write, a multiple of 16.
    pub first_row: u32,
    /// How many rows. Only the weight's last ones may end inside a tile.
    pub rows: u32,
    /// The rows, `[rows, cols]`.
    pub source: DevicePtr,
}

impl DenseKernels {
    /// Queues the conversion of rows that are on the card already. [`Uploader`] is for rows in RAM and waits for each
    /// part; this is for a caller that has its own staging memory.
    ///
    /// # Errors
    ///
    /// Fails if the weight is not BF16, if the rows are not whole tiles of it, or if the driver refuses.
    pub fn pack_bf16(&self, (stream, staged): (&Stream, &StagedRows)) -> Result<()> {
        let StagedRows {
            weight,
            first_row,
            rows,
            source,
        } = *staged;
        let end = first_row.saturating_add(rows);
        let is_whole = first_row.is_multiple_of(TILE_ROWS)
            && (end == weight.shape.rows || end.is_multiple_of(TILE_ROWS))
            && end <= weight.shape.rows;
        if weight.format != WeightFormat::Bf16 || rows == 0 || !is_whole {
            return Err(invalid(format!(
                "{rows} rows at {first_row} are not whole tiles of a BF16 weight of {} rows",
                weight.shape.rows
            )));
        }

        let cols = weight.shape.cols;
        let shape = LinearShape { rows, cols };
        let units = count((shape.tile_bytes(weight.format) / UNIT_BYTES, "units"))?;
        let params = DensePackParams {
            source: source.0,
            target: weight.base.offset(first_row as usize * cols as usize * 2).0,
            scales: 0,
            rows,
            cols,
        };
        let dims = Dims {
            blocks: units.div_ceil(PACK_THREADS),
            threads: PACK_THREADS,
            shared_bytes: 0,
        };
        Ok(stream.launch((&self.pack_bf16, dims, &params))?)
    }
}

/// Stores checkpoint rows as tile-major weights, rounding them to int8 if the weight asks for it. The
/// card does the work, from a staging buffer that this owns.
#[derive(Debug)]
pub struct Uploader {
    /// The kernels.
    kernels: DenseKernels,
    /// Receives row-major rows.
    staging: DeviceBuffer,
}

impl Uploader {
    /// Allocates `staging_bytes` of device memory, which bounds how many rows go up at a time. It
    /// must hold 16 rows of the widest weight.
    ///
    /// # Errors
    ///
    /// Fails if the card has no room for it.
    pub fn new(
        (context, kernels, staging_bytes): (&Context, &DenseKernels, usize),
    ) -> Result<Self> {
        Ok(Self {
            kernels: kernels.clone(),
            staging: context.alloc(staging_bytes)?,
        })
    }

    /// Stores `range` and waits until the weight is complete.
    ///
    /// # Errors
    ///
    /// Fails if the range is not whole rows of the weight starting at a tile, if it ends inside a
    /// tile before the weight's last row, if 16 rows do not fit the staging buffer, or if the driver
    /// reports a failure.
    pub fn upload(&self, (stream, range): (&Stream, &RowRange<'_>)) -> Result<()> {
        let RowRange {
            weight,
            first_row,
            bytes,
        } = *range;
        let row_bytes = weight.shape.cols as usize * 2;
        let rows = check_range(range)?;
        let tile_rows = TILE_ROWS as usize;
        let step = self.staging.len() / (row_bytes * tile_rows) * tile_rows;
        if step == 0 {
            return Err(invalid(format!(
                "a staging buffer of {} B does not hold 16 rows of {row_bytes} B",
                self.staging.len()
            )));
        }

        let start = first_row as usize;
        let tile_row_bytes = weight.shape.tile_bytes(weight.format) / weight.shape.padded_rows();
        for (index, part) in bytes.chunks(step * row_bytes).enumerate() {
            let row = start + index * step;
            self.staging.write((0, part))?;
            let params = DensePackParams {
                source: self.staging.ptr().0,
                target: weight.base.offset(row * tile_row_bytes).0,
                scales: match weight.format {
                    WeightFormat::Bf16 => 0,
                    WeightFormat::Int8Rows => weight.scales().offset(row * 4).0,
                },
                rows: count((part.len() / row_bytes, "rows"))?,
                cols: weight.shape.cols,
            };
            self.pack((stream, weight.format, &params))?;
            stream.sync()?;
        }

        debug_assert!(start + rows <= weight.shape.rows as usize);
        Ok(())
    }

    /// Queues the kernels that turn the staged rows into tiles.
    fn pack(
        &self,
        (stream, format, params): (&Stream, WeightFormat, &DensePackParams),
    ) -> Result<()> {
        let dims = |blocks| Dims {
            blocks,
            threads: PACK_THREADS,
            shared_bytes: 0,
        };
        let shape = LinearShape {
            rows: params.rows,
            cols: params.cols,
        };
        let units = count((shape.tile_bytes(format) / UNIT_BYTES, "units"))?;
        let function = match format {
            WeightFormat::Bf16 => &self.kernels.pack_bf16,
            WeightFormat::Int8Rows => {
                stream.launch((&self.kernels.row_scales, dims(params.rows), params))?;
                &self.kernels.pack_int8
            }
        };
        Ok(stream.launch((function, dims(units.div_ceil(PACK_THREADS)), params))?)
    }
}

/// Converts a count to the kernels' type.
fn count((value, what): (usize, &str)) -> Result<u32> {
    u32::try_from(value).map_err(|_| invalid(format!("{value} {what} is too many")))
}

/// Checks a range against its weight and returns its rows.
fn check_range(range: &RowRange<'_>) -> Result<usize> {
    let LinearShape { rows, cols } = range.weight.shape;
    let row_bytes = cols as usize * 2;
    let given = range.bytes.len() / row_bytes;
    let end = range.first_row as usize + given;
    let whole = given > 0 && range.bytes.len().is_multiple_of(row_bytes);
    let starts_a_tile = range.first_row.is_multiple_of(TILE_ROWS);
    let ends_a_tile = end == rows as usize || end.is_multiple_of(TILE_ROWS as usize);
    if whole && starts_a_tile && ends_a_tile && end <= rows as usize {
        return Ok(given);
    }

    Err(invalid(format!(
        "{} B at row {} is not whole tiles of a [{rows}, {cols}] weight",
        range.bytes.len(),
        range.first_row
    )))
}

#[cfg(test)]
mod tests {
    use super::{Linear, LinearShape, RowRange, WeightFormat, check_range, default_warps};
    use gravel_sys::cuda::DevicePtr;

    /// A `[40, 64]` weight that no test dereferences.
    fn weight() -> Linear {
        let shape = LinearShape { rows: 40, cols: 64 };
        Linear::at((DevicePtr(4096), shape, WeightFormat::Int8Rows)).unwrap()
    }

    mod device_bytes {
        use super::{LinearShape, WeightFormat};

        #[test]
        fn pads_rows_to_tiles_and_adds_int8_scales() {
            let shape = LinearShape {
                rows: 4,
                cols: 8192,
            };
            assert_eq!(shape.device_bytes(WeightFormat::Bf16), 16 * 8192 * 2);
            assert_eq!(shape.device_bytes(WeightFormat::Int8Rows), 16 * 8192 + 64);
        }
    }

    mod default_warps_count {
        use super::default_warps;

        #[test]
        fn divides_the_columns_into_whole_chunks() {
            assert_eq!(default_warps(8192), 32);
            assert_eq!(default_warps(2048), 8);
            assert_eq!(default_warps(512), 4);
            assert_eq!(default_warps(32), 1);
            assert_eq!(default_warps(1376), 1);
        }
    }

    mod at {
        use super::{DevicePtr, Linear, LinearShape, WeightFormat, weight};

        #[test]
        fn refuses_bad_columns_and_addresses() {
            let format = WeightFormat::Bf16;
            let bad = LinearShape { rows: 16, cols: 48 };
            assert!(Linear::at((DevicePtr(4096), bad, format)).is_err());
            let good = LinearShape { rows: 16, cols: 64 };
            assert!(Linear::at((DevicePtr(4100), good, format)).is_err());
            assert!(Linear::at((DevicePtr(4096), good, format)).is_ok());
        }

        #[test]
        fn puts_the_scales_after_the_last_tile() {
            assert_eq!(weight().scales(), DevicePtr(4096 + 48 * 64));
        }
    }

    mod check_range_bounds {
        use super::{RowRange, check_range, weight};

        /// Checks `rows` rows starting at `first_row`.
        fn check((first_row, rows): (u32, usize)) -> bool {
            let bytes = vec![0u8; rows * 128];
            check_range(&RowRange {
                weight: weight(),
                first_row,
                bytes: &bytes,
            })
            .is_ok()
        }

        #[test]
        fn takes_whole_tiles_and_the_short_last_one() {
            assert!(check((0, 40)));
            assert!(check((0, 16)));
            assert!(check((32, 8)));
        }

        #[test]
        fn refuses_partial_tiles_and_rows_past_the_end() {
            assert!(!check((8, 8)));
            assert!(!check((0, 8)));
            assert!(!check((32, 16)));
            assert!(!check((0, 0)));
        }
    }
}
