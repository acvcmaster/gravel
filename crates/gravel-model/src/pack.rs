//! The `.gravel` pack: one file holding everything the engine loads, laid out for direct I/O.
//!
//! `docs/pack-format.md` is the format's reference. A header page lists the sections, each with
//! its offset, length and checksum. Every section and every tensor starts on a 4 KiB boundary.
//! [`PackWriter`] computes checksums while it writes, so conversion reads the source only once.
//! [`Pack`] returns locations rather than bytes, so callers can use direct I/O or upload to a GPU.

use gravel_sys::file::{read_exact_at, write_all_at};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::geometry::{EXPERTS_PER_LAYER, LAYERS, NGRAM_ROW_VALUES, NGRAM_ROWS};
use crate::identity::{MODEL_BLOB, ModelName};
use crate::nvfp4::{is_e4m3_nan, is_valid_block_scale};
pub use crate::recipe::Recipe;
use crate::safetensors::{Dtype, Error, io_error};

/// The first eight bytes of every pack.
pub const PACK_MAGIC: [u8; 8] = *b"GRAVELPK";
/// The format version this code writes. Version 2 added the model's name, [`MODEL_BLOB`].
pub const PACK_VERSION: u32 = 2;
/// The newest format version this code reads. Version 3 adds the [`Recipe`] field; the NVFP4 converter still writes 2.
pub const NEWEST_PACK_VERSION: u32 = 3;
/// The oldest format version this code reads. Its packs have no name and are [`ModelName::default`].
pub const OLDEST_PACK_VERSION: u32 = 1;
/// The alignment of every section and tensor, and the size of the header.
pub const PAGE_BYTES: u64 = PAGE_USIZE as u64;
/// [`PAGE_BYTES`] as a `usize`, for buffers.
const PAGE_USIZE: usize = 4096;
/// The source tensors a pack holds from the NVFP4 checkpoint.
pub const CHECKPOINT_TENSORS: u64 = 124_267;
/// The source tensors a pack holds from the `DFlash` 2 checkpoint.
pub const DFLASH_TENSORS: u64 = 81;
/// The digest of the manifest this build validates against; see [`ValidationRecord`]. A test
/// recomputes it from the manifest in `convert`.
pub const MANIFEST_DIGEST: u64 = 18_026_797_669_426_901_075;
/// Bytes of packed codes per projection. Gate and up are `[512, 1024]`, down is `[2048, 256]`.
pub const EXPERT_CODES_BYTES: usize = 512 * 1024;
/// Bytes of block scales per projection. Gate and up are `[512, 128]`, down is `[2048, 32]`.
pub const EXPERT_SCALES_BYTES: usize = 512 * 128;
/// Bytes of codes and block scales per expert: the part a GPU or CPU tier holds.
pub const EXPERT_PAYLOAD_BYTES: usize = 3 * (EXPERT_CODES_BYTES + EXPERT_SCALES_BYTES);
/// Bytes of the six F32 scalars per expert.
pub const EXPERT_SCALARS_BYTES: usize = 6 * 4;
/// Distance between consecutive experts: the payload and scalars, rounded up to a page.
pub const EXPERT_STRIDE: usize = 433 * 4096;
/// Bytes per n-gram table row. A row is FP8, one byte per value.
pub const NGRAM_ROW_BYTES: usize = NGRAM_ROW_VALUES;

const _: () = {
    assert!(EXPERT_CODES_BYTES == 2048 * 256);
    assert!(EXPERT_SCALES_BYTES == 2048 * 32);
    assert!(EXPERT_PAYLOAD_BYTES.is_multiple_of(4096));
    assert!(EXPERT_PAYLOAD_BYTES + EXPERT_SCALARS_BYTES <= EXPERT_STRIDE);
    assert!(EXPERT_STRIDE - EXPERT_PAYLOAD_BYTES == 4096);
    assert!(4096usize.is_multiple_of(NGRAM_ROW_BYTES));
};

/// Size of the chunks used when streaming a section.
pub(crate) const STREAM_BYTES: usize = 8 * 1024 * 1024;
/// The most problems listed in one validation error.
pub(crate) const MAX_REPORTED_PROBLEMS: usize = 64;
/// Offset within an expert's blob of the part holding block scales and scalars.
pub(crate) const EXPERT_VALUES_OFFSET: usize = 3 * EXPERT_CODES_BYTES;
/// Length of the part of an expert's blob holding block scales and scalars.
pub(crate) const EXPERT_VALUES_BYTES: usize = 3 * EXPERT_SCALES_BYTES + EXPERT_SCALARS_BYTES;
/// The most problems listed per kind of value, so that one kind cannot hide the others.
const MAX_PROBLEMS_PER_KIND: usize = MAX_REPORTED_PROBLEMS / 3;
/// Offset of the section entries in the header.
const HEADER_ENTRIES_OFFSET: usize = 64;
/// Offset of the recipe's code in a header of version 3.
const HEADER_RECIPE_OFFSET: usize = 48;
/// Offset of the header's own checksum.
const HEADER_CHECKSUM_OFFSET: usize = 16;
/// Bytes per section entry in the header.
const HEADER_ENTRY_BYTES: usize = 32;
/// The largest directory accepted, far above the few thousand entries a pack holds.
const MAX_DIRECTORY_BYTES: u64 = 64 * 1024 * 1024;

/// What a section holds. The discriminant is the code stored in the header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum SectionKind {
    /// Routed experts: fixed-stride blobs in layer-then-expert order.
    Experts = 1,
    /// The n-gram table: contiguous FP8 rows.
    NgramTable = 2,
    /// The n-gram table's F32 scale, four bytes.
    NgramScale = 3,
    /// Named text-decoder tensors, including the n-gram hash buffers.
    Dense = 4,
    /// Named MTP tensors.
    Mtp = 5,
    /// Named vision tensors.
    Vision = 6,
    /// Named `DFlash` 2 tensors.
    Dflash = 7,
    /// Named opaque files: configuration, tokenizer and chat protocol.
    Blobs = 8,
    /// The encoded table of named tensors. Always the last section.
    Directory = 9,
}

impl SectionKind {
    /// Every kind, in the order sections appear in a pack.
    pub const ALL: [Self; 9] = [
        Self::Experts,
        Self::NgramTable,
        Self::NgramScale,
        Self::Dense,
        Self::Mtp,
        Self::Vision,
        Self::Dflash,
        Self::Blobs,
        Self::Directory,
    ];

    /// The kind stored under a header code.
    fn from_code(code: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| *kind as u32 == code)
    }
}

/// A section's place in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Section {
    /// What it holds.
    pub kind: SectionKind,
    /// Its absolute offset, a multiple of [`PAGE_BYTES`].
    pub offset: u64,
    /// Its length in bytes, including padding between its tensors but none after the last.
    pub length: u64,
    /// The XXH64 of its bytes, seed 0.
    pub checksum: u64,
}

/// A range of bytes in the pack file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteRange {
    /// The absolute offset.
    pub offset: u64,
    /// The length in bytes.
    pub length: u64,
}

/// A named tensor's place in the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorLocation {
    /// The element type.
    pub dtype: Dtype,
    /// The shape; empty for a scalar.
    pub shape: Vec<usize>,
    /// The tensor's bytes, starting on a page boundary.
    pub range: ByteRange,
}

/// A routed expert's projections, in blob order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projection {
    /// `gate_proj`.
    Gate,
    /// `up_proj`.
    Up,
    /// `down_proj`.
    Down,
}

impl Projection {
    /// All projections, in blob order.
    pub const ALL: [Self; 3] = [Self::Gate, Self::Up, Self::Down];

    /// The projection's position in blob order.
    const fn position(self) -> usize {
        match self {
            Self::Gate => 0,
            Self::Up => 1,
            Self::Down => 2,
        }
    }

    /// The name used in checkpoint tensor names.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gate => "gate_proj",
            Self::Up => "up_proj",
            Self::Down => "down_proj",
        }
    }

    /// The shape of the packed codes.
    #[must_use]
    pub const fn codes_shape(self) -> [usize; 2] {
        match self {
            Self::Gate | Self::Up => [512, 1024],
            Self::Down => [2048, 256],
        }
    }

    /// The shape of the block scales.
    #[must_use]
    pub const fn scales_shape(self) -> [usize; 2] {
        match self {
            Self::Gate | Self::Up => [512, 128],
            Self::Down => [2048, 32],
        }
    }

    /// The offset of the packed codes within an expert's blob.
    #[must_use]
    pub const fn codes_offset(self) -> usize {
        self.position() * EXPERT_CODES_BYTES
    }

    /// The offset of the block scales within an expert's blob.
    #[must_use]
    pub const fn scales_offset(self) -> usize {
        3 * EXPERT_CODES_BYTES + self.position() * EXPERT_SCALES_BYTES
    }

    /// The offset of the global scale within an expert's blob; the input scale follows it.
    #[must_use]
    pub const fn scalars_offset(self) -> usize {
        EXPERT_PAYLOAD_BYTES + self.position() * 8
    }
}

/// The two scalars of one projection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectionScalars {
    /// `weight_scale_2`.
    pub global_scale: f32,
    /// `input_scale`.
    pub input_scale: f32,
}

/// The scalars of one expert.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpertScalars {
    /// Of `gate_proj`.
    pub gate: ProjectionScalars,
    /// Of `up_proj`.
    pub up: ProjectionScalars,
    /// Of `down_proj`.
    pub down: ProjectionScalars,
}

/// An expert's place in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertLocation {
    /// The absolute offset of the blob, a multiple of [`PAGE_BYTES`].
    pub offset: u64,
}

impl ExpertLocation {
    /// The range holding the codes and block scales of all three projections.
    #[must_use]
    pub fn payload(self) -> ByteRange {
        ByteRange {
            offset: self.offset,
            length: EXPERT_PAYLOAD_BYTES as u64,
        }
    }

    /// The range holding one projection's packed codes.
    #[must_use]
    pub fn codes(self, projection: Projection) -> ByteRange {
        ByteRange {
            offset: self.offset + projection.codes_offset() as u64,
            length: EXPERT_CODES_BYTES as u64,
        }
    }

    /// The range holding one projection's block scales.
    #[must_use]
    pub fn scales(self, projection: Projection) -> ByteRange {
        ByteRange {
            offset: self.offset + projection.scales_offset() as u64,
            length: EXPERT_SCALES_BYTES as u64,
        }
    }

    /// The range holding the six scalars.
    #[must_use]
    pub fn scalars(self) -> ByteRange {
        ByteRange {
            offset: self.offset + EXPERT_PAYLOAD_BYTES as u64,
            length: EXPERT_SCALARS_BYTES as u64,
        }
    }
}

/// The n-gram table's place in the file and its scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NgramTable {
    /// How rows are encoded and laid out.
    pub recipe: Recipe,
    /// The absolute offset of row 0, a multiple of [`PAGE_BYTES`].
    pub offset: u64,
    /// The number of rows.
    pub rows: u64,
    /// The F32 scale applied to every value.
    pub scale: f32,
}

impl NgramTable {
    /// The absolute offset of a row, or `None` past the end of the table.
    ///
    /// The table starts on a page boundary and its rows are laid out so that none straddles a page (128 divides 4096
    /// for NVFP4; 56 rows of 72 bytes fill each page for MLX).
    #[must_use]
    pub fn row_offset(self, row: u64) -> Option<u64> {
        (row < self.rows).then(|| self.offset + self.recipe.ngram_row_offset(row))
    }
}

/// The dimensions a pack must have. Production code only uses [`PackShape::QWEN4`]; the reduced
/// shape exists so tests can run the whole format without writing 38 GiB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PackShape {
    /// How the weights are encoded.
    pub(crate) recipe: Recipe,
    /// Decoder layers holding routed experts.
    pub(crate) layers: usize,
    /// Routed experts per layer.
    pub(crate) experts_per_layer: usize,
    /// Rows in the n-gram table.
    pub(crate) ngram_rows: usize,
    /// What the header's validation record must say.
    pub(crate) validated: ValidationRecord,
}

impl PackShape {
    /// The one model Gravel runs.
    pub(crate) const QWEN4: Self = Self {
        recipe: Recipe::Nvfp4,
        layers: LAYERS,
        experts_per_layer: EXPERTS_PER_LAYER,
        ngram_rows: NGRAM_ROWS,
        validated: ValidationRecord {
            manifest_digest: MANIFEST_DIGEST,
            checkpoint_tensors: CHECKPOINT_TENSORS,
            dflash_tensors: DFLASH_TENSORS,
        },
    };

    /// The model as `mlx-community/Qwen4-35B-A3B-4bit` holds it ([`Recipe::MlxAffine4`]).
    pub(crate) const QWEN4_MLX: Self = Self {
        recipe: Recipe::MlxAffine4,
        layers: LAYERS,
        experts_per_layer: EXPERTS_PER_LAYER,
        ngram_rows: NGRAM_ROWS,
        validated: crate::convert::MLX_RECORD,
    };

    /// The shape of the one model in a recipe.
    pub(crate) const fn for_recipe(recipe: Recipe) -> Self {
        match recipe {
            Recipe::Nvfp4 => Self::QWEN4,
            Recipe::MlxAffine4 => Self::QWEN4_MLX,
        }
    }

    /// The expected size of the experts section.
    fn experts_bytes(self) -> u64 {
        (self.layers * self.experts_per_layer * self.recipe.expert_stride()) as u64
    }

    /// The expected size of the n-gram table section.
    fn ngram_bytes(self) -> u64 {
        self.recipe.ngram_table_bytes(self.ngram_rows) as u64
    }
}

/// What the converter validated before writing a pack, stored in its header.
///
/// The digest covers the name, dtype and shape of every expected tensor, in manifest order, so a
/// pack made against a different manifest is refused at open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidationRecord {
    /// The XXH64 of the manifest of expected tensors.
    pub manifest_digest: u64,
    /// NVFP4 checkpoint tensors checked by name, dtype and shape.
    pub checkpoint_tensors: u64,
    /// `DFlash` 2 tensors checked by name, dtype and shape.
    pub dflash_tensors: u64,
}

/// How often each byte value occurs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ByteHistogram {
    /// The count of each byte value.
    counts: [u64; 256],
}

impl ByteHistogram {
    /// An empty histogram.
    pub(crate) const fn new() -> Self {
        Self { counts: [0; 256] }
    }

    /// Counts bytes. Four tables keep consecutive equal bytes from stalling on one counter, since
    /// this runs over the 20 GB n-gram table.
    pub(crate) fn add(&mut self, bytes: &[u8]) {
        let mut tables = [[0u64; 256]; 4];
        let (words, tail) = bytes.as_chunks::<4>();
        for word in words {
            tables[0][usize::from(word[0])] += 1;
            tables[1][usize::from(word[1])] += 1;
            tables[2][usize::from(word[2])] += 1;
            tables[3][usize::from(word[3])] += 1;
        }

        for &byte in tail {
            tables[0][usize::from(byte)] += 1;
        }

        for table in &tables {
            for (count, added) in self.counts.iter_mut().zip(table) {
                *count += added;
            }
        }
    }

    /// How many times a byte value occurs.
    #[must_use]
    pub const fn count(&self, byte: u8) -> u64 {
        self.counts[byte as usize]
    }

    /// How many bytes were counted.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.counts.iter().sum()
    }

    /// The smallest byte value seen.
    #[must_use]
    pub fn min(&self) -> Option<u8> {
        (0..=u8::MAX).find(|byte| self.count(*byte) > 0)
    }

    /// The largest byte value seen.
    #[must_use]
    pub fn max(&self) -> Option<u8> {
        (0..=u8::MAX).rev().find(|byte| self.count(*byte) > 0)
    }

    /// How many bytes have the sign bit set, that is, are at least `0x80`.
    #[must_use]
    pub fn sign_bit_count(&self) -> u64 {
        self.counts[0x80..].iter().sum()
    }

    /// Every byte value seen, with its count, in increasing order of value.
    pub fn nonzero(&self) -> impl Iterator<Item = (u8, u64)> + '_ {
        (0..=u8::MAX)
            .map(|byte| (byte, self.count(byte)))
            .filter(|(_, count)| *count > 0)
    }
}

/// The range of a set of F32 scalars, and how many of them are unusable as scales.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalarStats {
    /// How many values were seen.
    pub count: u64,
    /// The smallest finite value, or positive infinity if there is none.
    pub min: f32,
    /// The largest finite value, or negative infinity if there is none.
    pub max: f32,
    /// How many values are NaN or infinite.
    pub non_finite: u64,
    /// How many values are zero or negative.
    pub non_positive: u64,
}

impl ScalarStats {
    /// Empty statistics.
    const fn new() -> Self {
        Self {
            count: 0,
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            non_finite: 0,
            non_positive: 0,
        }
    }

    /// Adds a value.
    fn add(&mut self, value: f32) {
        self.count += 1;
        if value.is_finite() {
            self.min = self.min.min(value);
            self.max = self.max.max(value);
        } else {
            self.non_finite += 1;
        }

        if value <= 0.0 {
            self.non_positive += 1;
        }
    }
}

/// What a value scan found in one projection across all experts.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectionScan {
    /// The block-scale bytes.
    pub block_scales: ByteHistogram,
    /// The `weight_scale_2` scalars.
    pub global_scale: ScalarStats,
    /// The `input_scale` scalars.
    pub input_scale: ScalarStats,
}

impl ProjectionScan {
    /// An empty scan.
    const fn new() -> Self {
        Self {
            block_scales: ByteHistogram::new(),
            global_scale: ScalarStats::new(),
            input_scale: ScalarStats::new(),
        }
    }
}

/// The result of scanning every expert scale and n-gram value.
#[derive(Debug, Clone, PartialEq)]
pub struct ValueScan {
    /// The `gate_proj` values.
    pub gate: ProjectionScan,
    /// The `up_proj` values.
    pub up: ProjectionScan,
    /// The `down_proj` values.
    pub down: ProjectionScan,
    /// The n-gram table's bytes, which are signed E4M3.
    pub ngram: ByteHistogram,
    /// The n-gram table's scale.
    pub ngram_scale: f32,
    /// How many problems were found, which can exceed `problems.len()`.
    pub total_problems: usize,
    /// The first problems of each kind, each naming its location and value.
    pub problems: Vec<String>,
}

impl ValueScan {
    /// The values of one projection.
    #[must_use]
    pub const fn projection(&self, projection: Projection) -> &ProjectionScan {
        match projection {
            Projection::Gate => &self.gate,
            Projection::Up => &self.up,
            Projection::Down => &self.down,
        }
    }

    /// Turns any problem found into an error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Validation`] if the scan found a problem.
    pub fn ensure_clean(&self) -> Result<(), Error> {
        if self.total_problems == 0 {
            return Ok(());
        }

        Err(Error::Validation {
            total: self.total_problems,
            problems: self.problems.clone(),
        })
    }
}

/// Accumulates a [`ValueScan`], for the converter while it copies and for [`Pack::scan_values`].
#[derive(Debug, Clone)]
pub(crate) struct ValueScanner {
    /// The values of each projection, in blob order.
    projections: [ProjectionScan; 3],
    /// The n-gram table's bytes.
    ngram: ByteHistogram,
    /// How many n-gram bytes were seen, which locates the next chunk.
    ngram_offset: u64,
    /// The n-gram table's scale.
    ngram_scale: f32,
    /// How many problems were found.
    total_problems: usize,
    /// The first bad block-scale bytes.
    scale_problems: Vec<String>,
    /// The first bad scalars.
    scalar_problems: Vec<String>,
    /// The first bad n-gram values.
    ngram_problems: Vec<String>,
}

/// Records a problem, formatting it only if it will be listed.
fn record_problem((total, list): (&mut usize, &mut Vec<String>), message: impl FnOnce() -> String) {
    *total += 1;
    if list.len() < MAX_PROBLEMS_PER_KIND {
        list.push(message());
    }
}

impl ValueScanner {
    /// An empty scanner.
    pub(crate) const fn new() -> Self {
        Self {
            projections: [
                ProjectionScan::new(),
                ProjectionScan::new(),
                ProjectionScan::new(),
            ],
            ngram: ByteHistogram::new(),
            ngram_offset: 0,
            ngram_scale: f32::NAN,
            total_problems: 0,
            scale_problems: Vec::new(),
            scalar_problems: Vec::new(),
            ngram_problems: Vec::new(),
        }
    }

    /// Scans the part of an expert's blob from [`EXPERT_VALUES_OFFSET`], which is
    /// [`EXPERT_VALUES_BYTES`] long: its block scales, then its scalars.
    pub(crate) fn add_expert(&mut self, ((layer, expert), values): ((usize, usize), &[u8])) {
        let (scales, scalars) = values.split_at(3 * EXPERT_SCALES_BYTES);
        let (scales, _) = scales.as_chunks::<EXPERT_SCALES_BYTES>();
        let (scalars, _) = scalars.as_chunks::<4>();
        for projection in Projection::ALL {
            let position = projection.position();
            let bytes = &scales[position];
            self.projections[position].block_scales.add(bytes);
            if !bytes.iter().all(|byte| is_valid_block_scale(*byte)) {
                self.report_block_scales(((layer, expert, projection), bytes));
            }

            let global = f32::from_le_bytes(scalars[position * 2]);
            let input = f32::from_le_bytes(scalars[position * 2 + 1]);
            self.projections[position].global_scale.add(global);
            self.projections[position].input_scale.add(input);
            for (suffix, value) in [("weight_scale_2", global), ("input_scale", input)] {
                if !value.is_finite() || value <= 0.0 {
                    let name = projection.name();
                    record_problem(
                        (&mut self.total_problems, &mut self.scalar_problems),
                        || {
                            format!(
                                "layer {layer} expert {expert} {name} {suffix}: expected a finite \
                             positive scale, found {value}"
                            )
                        },
                    );
                }
            }
        }
    }

    /// Records every bad byte in one projection's block scales.
    fn report_block_scales(
        &mut self,
        ((layer, expert, projection), bytes): ((usize, usize, Projection), &[u8]),
    ) {
        let name = projection.name();
        for (offset, byte) in bytes.iter().enumerate() {
            if !is_valid_block_scale(*byte) {
                record_problem((&mut self.total_problems, &mut self.scale_problems), || {
                    format!(
                        "layer {layer} expert {expert} {name} weight_scale offset {offset}: \
                         expected 0x00..=0x7e, found byte {byte:#04x}"
                    )
                });
            }
        }
    }

    /// Scans the next chunk of the n-gram table, in table order.
    pub(crate) fn add_ngram(&mut self, bytes: &[u8]) {
        self.ngram.add(bytes);
        if bytes.iter().any(|byte| is_e4m3_nan(*byte)) {
            for (position, byte) in bytes.iter().enumerate() {
                if is_e4m3_nan(*byte) {
                    let offset = self.ngram_offset + position as u64;
                    record_problem((&mut self.total_problems, &mut self.ngram_problems), || {
                        let row_bytes = NGRAM_ROW_BYTES as u64;
                        let (row, value) = (offset / row_bytes, offset % row_bytes);
                        format!(
                            "n-gram row {row} value {value}: expected a number, found NaN code \
                             {byte:#04x}"
                        )
                    });
                }
            }
        }

        self.ngram_offset += bytes.len() as u64;
    }

    /// Scans the n-gram table's scale.
    pub(crate) fn add_ngram_scale(&mut self, value: f32) {
        self.ngram_scale = value;
        if !value.is_finite() || value <= 0.0 {
            record_problem((&mut self.total_problems, &mut self.ngram_problems), || {
                format!("n-gram scale: expected a finite positive scale, found {value}")
            });
        }
    }

    /// The scan so far.
    pub(crate) fn scan(&self) -> ValueScan {
        let [gate, up, down] = self.projections.clone();
        let problems = [
            &self.scale_problems,
            &self.scalar_problems,
            &self.ngram_problems,
        ];
        ValueScan {
            gate,
            up,
            down,
            ngram: self.ngram.clone(),
            ngram_scale: self.ngram_scale,
            total_problems: self.total_problems,
            problems: problems.into_iter().flatten().cloned().collect(),
        }
    }
}

/// A streaming XXH64 hash, written from the algorithm's public specification.
///
/// Chosen over CRC32 for its 64 bits, since sections reach 20 GB, and over cryptographic hashes for
/// its speed. Written here to add no dependency. It detects corruption, not tampering.
#[derive(Debug, Clone)]
pub(crate) struct Xxh64 {
    /// The four accumulator lanes.
    lanes: [u64; 4],
    /// Bytes not yet forming a whole 32-byte stripe.
    pending: [u8; 32],
    /// How many bytes of `pending` are in use.
    pending_len: usize,
    /// Total bytes hashed.
    total: u64,
}

/// XXH64's first prime.
const P1: u64 = 0x9E37_79B1_85EB_CA87;
/// XXH64's second prime.
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
/// XXH64's third prime.
const P3: u64 = 0x1656_67B1_9E37_79F9;
/// XXH64's fourth prime.
const P4: u64 = 0x85EB_CA77_C2B2_AE63;
/// XXH64's fifth prime.
const P5: u64 = 0x27D4_EB2F_1656_67C5;

/// Mixes one input word into a lane.
#[inline]
fn xxh_round(lane: u64, input: u64) -> u64 {
    lane.wrapping_add(input.wrapping_mul(P2))
        .rotate_left(31)
        .wrapping_mul(P1)
}

/// Merges a lane into the final hash.
#[inline]
fn xxh_merge(hash: u64, lane: u64) -> u64 {
    (hash ^ xxh_round(0, lane))
        .wrapping_mul(P1)
        .wrapping_add(P4)
}

impl Xxh64 {
    /// Starts a hash with seed 0.
    pub(crate) fn new() -> Self {
        Self {
            lanes: [P1.wrapping_add(P2), P2, 0, 0u64.wrapping_sub(P1)],
            pending: [0; 32],
            pending_len: 0,
            total: 0,
        }
    }

    /// Mixes whole stripes into the lanes.
    #[inline]
    fn stripes(&mut self, stripes: &[[u8; 32]]) {
        let [mut a, mut b, mut c, mut d] = self.lanes;
        for stripe in stripes {
            let (words, _) = stripe.as_chunks::<8>();
            a = xxh_round(a, u64::from_le_bytes(words[0]));
            b = xxh_round(b, u64::from_le_bytes(words[1]));
            c = xxh_round(c, u64::from_le_bytes(words[2]));
            d = xxh_round(d, u64::from_le_bytes(words[3]));
        }

        self.lanes = [a, b, c, d];
    }

    /// Adds bytes to the hash.
    pub(crate) fn update(&mut self, bytes: &[u8]) {
        self.total += bytes.len() as u64;
        let mut input = bytes;
        if self.pending_len > 0 {
            let take = input.len().min(32 - self.pending_len);
            let (head, rest) = input.split_at(take);
            self.pending[self.pending_len..self.pending_len + take].copy_from_slice(head);
            self.pending_len += take;
            input = rest;
            if self.pending_len < 32 {
                return;
            }

            let stripe = [self.pending];
            self.stripes(&stripe);
            self.pending_len = 0;
        }

        let (stripes, tail) = input.as_chunks::<32>();
        self.stripes(stripes);
        self.pending[..tail.len()].copy_from_slice(tail);
        self.pending_len = tail.len();
    }

    /// Returns the hash of everything added so far.
    pub(crate) fn digest(&self) -> u64 {
        let [a, b, c, d] = self.lanes;
        let mut hash = if self.total < 32 {
            P5
        } else {
            let merged = a
                .rotate_left(1)
                .wrapping_add(b.rotate_left(7))
                .wrapping_add(c.rotate_left(12))
                .wrapping_add(d.rotate_left(18));
            self.lanes
                .iter()
                .fold(merged, |hash, &lane| xxh_merge(hash, lane))
        };
        hash = hash.wrapping_add(self.total);
        let (words, tail) = self.pending[..self.pending_len].as_chunks::<8>();
        for word in words {
            hash ^= xxh_round(0, u64::from_le_bytes(*word));
            hash = hash.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        }

        let (half, tail) = tail.as_chunks::<4>();
        for word in half {
            hash ^= u64::from(u32::from_le_bytes(*word)).wrapping_mul(P1);
            hash = hash.rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
        }

        for &byte in tail {
            hash ^= u64::from(byte).wrapping_mul(P5);
            hash = hash.rotate_left(11).wrapping_mul(P1);
        }

        hash ^= hash >> 33;
        hash = hash.wrapping_mul(P2);
        hash ^= hash >> 29;
        hash = hash.wrapping_mul(P3);
        hash ^ (hash >> 32)
    }
}

/// Builds a [`Error::Pack`].
fn pack_error(path: &Path, reason: String) -> Error {
    Error::Pack {
        path: path.to_path_buf(),
        reason,
    }
}

/// Bytes needed to reach the next page boundary.
fn page_padding(position: u64) -> usize {
    usize::try_from(position.next_multiple_of(PAGE_BYTES) - position).unwrap_or(0)
}

/// A tensor about to be written to a named section.
#[derive(Debug, Clone, Copy)]
pub struct TensorSpec<'a> {
    /// The name it is looked up by.
    pub name: &'a str,
    /// The element type.
    pub dtype: Dtype,
    /// The shape.
    pub shape: &'a [usize],
}

impl TensorSpec<'_> {
    /// Its size in bytes, unless that overflows.
    fn byte_len(&self) -> Option<u64> {
        self.shape
            .iter()
            .try_fold(self.dtype.size() as u64, |size, &dim| {
                size.checked_mul(dim as u64)
            })
    }
}

/// A directory entry: where a named tensor is, relative to its section.
#[derive(Debug, Clone)]
struct DirectoryEntry {
    /// The section holding it.
    kind: SectionKind,
    /// The name it is looked up by.
    name: String,
    /// The element type.
    dtype: Dtype,
    /// The shape.
    shape: Vec<usize>,
    /// The offset from the start of the section.
    offset: u64,
    /// The size in bytes.
    length: u64,
}

/// The section being written.
#[derive(Debug)]
struct OpenSection {
    /// Its kind.
    kind: SectionKind,
    /// Its absolute offset.
    start: u64,
    /// The hash of its bytes so far.
    hasher: Xxh64,
}

/// The result of finishing a pack.
#[derive(Debug, Clone)]
pub struct FinishedPack {
    /// The file's size in bytes.
    pub file_bytes: u64,
    /// All its sections, in file order.
    pub sections: Vec<Section>,
}

/// Works out the size of a pack before it is written. It follows the steps of [`PackWriter`].
#[derive(Debug)]
pub(crate) struct PackSizer {
    /// Where the writer would be.
    position: u64,
    /// The named tensors so far. Their offsets stay zero, as they do not change the size.
    directory: Vec<DirectoryEntry>,
}

impl PackSizer {
    /// A pack with only its header page.
    pub(crate) fn new() -> Self {
        Self {
            position: PAGE_BYTES,
            directory: Vec::new(),
        }
    }

    /// Adds bytes starting on the next page boundary, as a whole section without named tensors does.
    pub(crate) fn add_aligned(&mut self, bytes: u64) {
        self.position = self.position.next_multiple_of(PAGE_BYTES) + bytes;
    }

    /// Adds a named tensor to a section.
    pub(crate) fn add_tensor(&mut self, (kind, spec): (SectionKind, TensorSpec<'_>)) {
        // The sizes come from the manifest and from small files, so they cannot overflow.
        let length = spec.byte_len().unwrap_or(0);
        self.add_aligned(length);
        self.directory.push(DirectoryEntry {
            kind,
            name: spec.name.to_owned(),
            dtype: spec.dtype,
            shape: spec.shape.to_vec(),
            offset: 0,
            length,
        });
    }

    /// Adds the directory and returns the exact size of the file in bytes.
    pub(crate) fn finish(mut self) -> u64 {
        let directory = encode_directory(&self.directory).len() as u64;
        self.add_aligned(directory);
        self.position.next_multiple_of(PAGE_BYTES)
    }
}

/// Writes a pack front to back: sections in order, with the header filled in at the end.
#[derive(Debug)]
pub struct PackWriter {
    /// The output path, for error messages.
    path: PathBuf,
    /// The output file.
    file: File,
    /// The write position.
    position: u64,
    /// The finished sections.
    sections: Vec<Section>,
    /// The named tensors so far.
    directory: Vec<DirectoryEntry>,
    /// The section being written.
    open: Option<OpenSection>,
    /// How the weights are encoded, which the header records.
    recipe: Recipe,
    /// Whether writes belong to a named tensor, and so are bounded by `tensor_remaining`.
    in_tensor: bool,
    /// Bytes owed to the tensor being written.
    tensor_remaining: u64,
}

impl PackWriter {
    /// Starts a pack in a file just opened for writing, discarding what it holds, and reserves the
    /// header page. The path is for error messages. The caller opens the file, so that it can lock it
    /// before anything is discarded.
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be written.
    pub fn new(path: &Path, mut file: File) -> Result<Self, Error> {
        file.set_len(0).map_err(io_error(path))?;
        file.write_all(&[0; PAGE_USIZE]).map_err(io_error(path))?;
        Ok(Self {
            path: path.to_path_buf(),
            file,
            position: PAGE_BYTES,
            sections: Vec::new(),
            directory: Vec::new(),
            open: None,
            recipe: Recipe::Nvfp4,
            in_tensor: false,
            tensor_remaining: 0,
        })
    }

    /// Sets how the weights are encoded, which the header records. [`Recipe::Nvfp4`] unless set.
    pub fn set_recipe(&mut self, recipe: Recipe) {
        self.recipe = recipe;
    }

    /// Starts a section on the next page boundary.
    ///
    /// # Errors
    ///
    /// Fails if a section is open, if the kind was already written, or on a write error.
    pub fn begin_section(&mut self, kind: SectionKind) -> Result<(), Error> {
        if self.open.is_some() {
            return Err(pack_error(
                &self.path,
                format!("{kind:?} begun inside a section"),
            ));
        }

        if self.sections.iter().any(|section| section.kind == kind) {
            return Err(pack_error(&self.path, format!("{kind:?} written twice")));
        }

        self.pad_file()?;
        self.open = Some(OpenSection {
            kind,
            start: self.position,
            hasher: Xxh64::new(),
        });
        Ok(())
    }

    /// Writes zeros up to the next page boundary, outside any section.
    fn pad_file(&mut self) -> Result<(), Error> {
        let padding = page_padding(self.position);
        self.file
            .write_all(&[0; PAGE_USIZE][..padding])
            .map_err(io_error(&self.path))?;
        self.position += padding as u64;
        Ok(())
    }

    /// Starts a named tensor on the next page boundary. Exactly its size must then be written.
    ///
    /// # Errors
    ///
    /// Fails if no section is open, if the previous tensor is incomplete, if the shape overflows,
    /// or on a write error.
    pub fn begin_tensor(&mut self, spec: TensorSpec<'_>) -> Result<(), Error> {
        if self.tensor_remaining != 0 {
            let reason = format!("{} begun with a tensor incomplete", spec.name);
            return Err(pack_error(&self.path, reason));
        }

        self.in_tensor = false;
        let padding = page_padding(self.position);
        self.write(&[0; PAGE_USIZE][..padding])?;
        let Some(open) = &self.open else {
            return Err(pack_error(
                &self.path,
                format!("{} outside a section", spec.name),
            ));
        };
        let length = spec
            .byte_len()
            .ok_or_else(|| pack_error(&self.path, format!("{} overflows", spec.name)))?;
        self.directory.push(DirectoryEntry {
            kind: open.kind,
            name: spec.name.to_owned(),
            dtype: spec.dtype,
            shape: spec.shape.to_vec(),
            offset: self.position - open.start,
            length,
        });
        self.in_tensor = true;
        self.tensor_remaining = length;
        Ok(())
    }

    /// Appends bytes to the open section, hashing them as they go.
    ///
    /// # Errors
    ///
    /// Fails if no section is open, if an open tensor would overrun, or on a write error.
    pub fn write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        let Some(open) = self.open.as_mut() else {
            return Err(pack_error(&self.path, "write outside a section".to_owned()));
        };
        let length = bytes.len() as u64;
        if self.in_tensor {
            if length > self.tensor_remaining {
                return Err(pack_error(
                    &self.path,
                    "write overruns its tensor".to_owned(),
                ));
            }

            self.tensor_remaining -= length;
        }

        open.hasher.update(bytes);
        self.file.write_all(bytes).map_err(io_error(&self.path))?;
        self.position += length;
        Ok(())
    }

    /// Ends the open section and records its checksum.
    ///
    /// # Errors
    ///
    /// Fails if no section is open or its last tensor is incomplete.
    pub fn end_section(&mut self) -> Result<(), Error> {
        if self.tensor_remaining != 0 {
            let reason = format!("section ended {} bytes short", self.tensor_remaining);
            return Err(pack_error(&self.path, reason));
        }

        let Some(open) = self.open.take() else {
            return Err(pack_error(&self.path, "end outside a section".to_owned()));
        };
        self.in_tensor = false;
        self.sections.push(Section {
            kind: open.kind,
            offset: open.start,
            length: self.position - open.start,
            checksum: open.hasher.digest(),
        });
        Ok(())
    }

    /// Writes the directory and the header with its validation record, pads the file to a page, and
    /// flushes it to disk.
    ///
    /// # Errors
    ///
    /// Fails if a section is still open, if a required section is missing, or on a write error.
    pub fn finish(mut self, validated: ValidationRecord) -> Result<FinishedPack, Error> {
        let directory = encode_directory(&self.directory);
        self.begin_section(SectionKind::Directory)?;
        self.write(&directory)?;
        self.end_section()?;
        if let Some(kind) = SectionKind::ALL
            .iter()
            .find(|kind| !self.sections.iter().any(|s| s.kind == **kind))
        {
            return Err(pack_error(
                &self.path,
                format!("section {kind:?} was not written"),
            ));
        }

        self.pad_file()?;
        let header = encode_header((&self.sections, validated), self.recipe);
        write_all_at(&self.file, (&header, 0)).map_err(io_error(&self.path))?;
        self.file.sync_all().map_err(io_error(&self.path))?;
        Ok(FinishedPack {
            file_bytes: self.position,
            sections: self.sections,
        })
    }
}

/// Encodes the header page: version 2 for NVFP4, as before, and version 3 with the recipe's code for the others.
fn encode_header(
    (sections, validated): (&[Section], ValidationRecord),
    recipe: Recipe,
) -> [u8; PAGE_USIZE] {
    let mut page = [0u8; PAGE_USIZE];
    page[..8].copy_from_slice(&PACK_MAGIC);
    page[8..12].copy_from_slice(&recipe.pack_version().to_le_bytes());
    if recipe.pack_version() >= 3 {
        page[HEADER_RECIPE_OFFSET..HEADER_RECIPE_OFFSET + 4]
            .copy_from_slice(&recipe.code().to_le_bytes());
    }

    let count = u32::try_from(sections.len()).unwrap_or(u32::MAX);
    page[12..16].copy_from_slice(&count.to_le_bytes());
    page[24..32].copy_from_slice(&validated.manifest_digest.to_le_bytes());
    page[32..40].copy_from_slice(&validated.checkpoint_tensors.to_le_bytes());
    page[40..48].copy_from_slice(&validated.dflash_tensors.to_le_bytes());
    let (slots, _) = page[HEADER_ENTRIES_OFFSET..].as_chunks_mut::<HEADER_ENTRY_BYTES>();
    for (slot, section) in slots.iter_mut().zip(sections) {
        slot[..4].copy_from_slice(&(section.kind as u32).to_le_bytes());
        slot[8..16].copy_from_slice(&section.offset.to_le_bytes());
        slot[16..24].copy_from_slice(&section.length.to_le_bytes());
        slot[24..32].copy_from_slice(&section.checksum.to_le_bytes());
    }

    let checksum = header_checksum(&page);
    page[HEADER_CHECKSUM_OFFSET..HEADER_CHECKSUM_OFFSET + 8]
        .copy_from_slice(&checksum.to_le_bytes());
    page
}

/// The XXH64 of a header page, taken with its checksum field zeroed.
fn header_checksum(page: &[u8; PAGE_USIZE]) -> u64 {
    let mut hasher = Xxh64::new();
    hasher.update(&page[..HEADER_CHECKSUM_OFFSET]);
    hasher.update(&[0; 8]);
    hasher.update(&page[HEADER_CHECKSUM_OFFSET + 8..]);
    hasher.digest()
}

/// Encodes a small count as a little-endian `u32`.
fn encode_count(count: usize) -> [u8; 4] {
    u32::try_from(count).unwrap_or(u32::MAX).to_le_bytes()
}

/// Encodes the directory section.
fn encode_directory(entries: &[DirectoryEntry]) -> Vec<u8> {
    let mut out = encode_count(entries.len()).to_vec();
    for entry in entries {
        let dtype = Dtype::ALL
            .iter()
            .position(|dtype| *dtype == entry.dtype)
            .unwrap_or(usize::MAX);
        out.extend_from_slice(&(entry.kind as u32).to_le_bytes());
        out.extend_from_slice(&encode_count(dtype));
        out.extend_from_slice(&encode_count(entry.shape.len()));
        out.extend_from_slice(&encode_count(entry.name.len()));
        out.extend_from_slice(&entry.offset.to_le_bytes());
        out.extend_from_slice(&entry.length.to_le_bytes());
        for &dim in &entry.shape {
            out.extend_from_slice(&(dim as u64).to_le_bytes());
        }

        out.extend_from_slice(entry.name.as_bytes());
    }

    out
}

/// A forward-only reader over the directory's bytes.
struct DirectoryCursor<'a>(&'a [u8]);

impl DirectoryCursor<'_> {
    /// Takes the next `N` bytes.
    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, rest) = self.0.split_first_chunk::<N>()?;
        self.0 = rest;
        Some(*head)
    }

    /// Takes a little-endian `u32`.
    fn u32(&mut self) -> Option<u32> {
        self.array().map(u32::from_le_bytes)
    }

    /// Takes a little-endian `u64`.
    fn u64(&mut self) -> Option<u64> {
        self.array().map(u64::from_le_bytes)
    }

    /// Decodes one directory entry.
    fn entry(&mut self) -> Option<DirectoryEntry> {
        let kind = SectionKind::from_code(self.u32()?)?;
        let dtype = *Dtype::ALL.get(usize::try_from(self.u32()?).ok()?)?;
        let rank = self.u32()?;
        let name_len = usize::try_from(self.u32()?).ok()?;
        let offset = self.u64()?;
        let length = self.u64()?;
        let shape = (0..rank)
            .map(|_| self.u64().and_then(|dim| usize::try_from(dim).ok()))
            .collect::<Option<Vec<usize>>>()?;
        if name_len > self.0.len() {
            return None;
        }

        let (name, rest) = self.0.split_at(name_len);
        self.0 = rest;
        let name = std::str::from_utf8(name).ok()?.to_owned();
        Some(DirectoryEntry {
            kind,
            name,
            dtype,
            shape,
            offset,
            length,
        })
    }
}

/// An open pack. Reads are positioned, so one pack can serve several threads.
#[derive(Debug)]
pub struct Pack {
    /// The file's path, for callers opening it again with direct I/O.
    path: PathBuf,
    /// The open file.
    file: File,
    /// The dimensions checked at open.
    shape: PackShape,
    /// What the converter validated.
    validated: ValidationRecord,
    /// All sections, in file order.
    sections: Vec<Section>,
    /// Named tensors by section, then by name.
    tensors: BTreeMap<SectionKind, BTreeMap<String, TensorLocation>>,
    /// The n-gram table.
    ngram: NgramTable,
    /// The format version.
    version: u32,
    /// The model's name.
    name: ModelName,
}

impl Pack {
    /// Opens a pack and validates its structure.
    ///
    /// This checks the header, the section layout, the file size and the directory's checksum. It
    /// does not read the tensor data: [`Pack::verify`] checks that.
    ///
    /// # Errors
    ///
    /// Fails on a file error, an unknown magic or version, a corrupt header or directory, or a
    /// layout that does not match Qwen4-35B-A3B.
    pub fn open(path: &Path) -> Result<Self, Error> {
        Self::open_shaped((path, PackShape::QWEN4))
    }

    /// Opens a pack with the given dimensions.
    pub(crate) fn open_shaped((path, shape): (&Path, PackShape)) -> Result<Self, Error> {
        let file = File::open(path).map_err(io_error(path))?;
        let file_len = file.metadata().map_err(io_error(path))?.len();
        if file_len < PAGE_BYTES {
            return Err(pack_error(path, format!("only {file_len} bytes long")));
        }

        let mut page = [0u8; PAGE_USIZE];
        read_exact_at(&file, (&mut page, 0)).map_err(io_error(path))?;
        let (version, recipe, sections) = decode_header(path, &page)?;
        // The production shape follows the recipe; a test's own shape must have it.
        let shape = if shape == PackShape::QWEN4 {
            PackShape::for_recipe(recipe)
        } else {
            shape
        };
        if shape.recipe != recipe {
            return Err(pack_error(
                path,
                format!(
                    "weights of recipe {}, expected {}",
                    recipe.name(),
                    shape.recipe.name()
                ),
            ));
        }

        let validated = decode_record(&page);
        if validated != shape.validated {
            return Err(pack_error(
                path,
                format!(
                    "validated against {validated:?}, this build needs {:?}; reconvert",
                    shape.validated
                ),
            ));
        }

        check_layout(path, (&sections, (file_len, shape)))?;
        let directory_section = find_section(&sections, SectionKind::Directory);
        let directory = read_directory(path, (&file, directory_section))?;
        let tensors = locate_tensors(path, (directory, &sections))?;
        let name = read_name((path, &file), (&tensors, version))?;
        let table = find_section(&sections, SectionKind::NgramTable);
        let scale_section = find_section(&sections, SectionKind::NgramScale);
        let mut scale = [0u8; 4];
        read_exact_at(&file, (&mut scale, scale_section.offset)).map_err(io_error(path))?;
        let ngram = NgramTable {
            recipe,
            offset: table.offset,
            rows: shape.ngram_rows as u64,
            scale: f32::from_le_bytes(scale),
        };
        Ok(Self {
            path: path.to_path_buf(),
            file,
            shape,
            validated,
            sections,
            tensors,
            ngram,
            version,
            name,
        })
    }

    /// The format version of the file.
    #[must_use]
    pub fn version(&self) -> u32 {
        self.version
    }

    /// How the pack's weights are encoded.
    #[must_use]
    pub fn recipe(&self) -> Recipe {
        self.shape.recipe
    }

    /// The model's name: the one the converter stored, or [`ModelName::default`] in a pack of version 1.
    #[must_use]
    pub fn model_name(&self) -> &ModelName {
        &self.name
    }

    /// The file's path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// What the converter validated before writing this pack.
    #[must_use]
    pub fn validated(&self) -> ValidationRecord {
        self.validated
    }

    /// All sections, in file order.
    #[must_use]
    pub fn sections(&self) -> &[Section] {
        &self.sections
    }

    /// One section. An open pack has every kind, as [`Pack::open`] checks.
    #[must_use]
    pub fn section(&self, kind: SectionKind) -> Section {
        find_section(&self.sections, kind)
    }

    /// Looks up a named tensor. Names are the checkpoint's, unique within a section only: `DFlash` 2
    /// uses names such as `norm.weight`. Blobs are `U8` tensors named by their relative path.
    #[must_use]
    pub fn tensor(&self, (kind, name): (SectionKind, &str)) -> Option<&TensorLocation> {
        self.tensors.get(&kind)?.get(name)
    }

    /// Iterates over a section's named tensors, in byte order of their names.
    pub fn tensors(&self, kind: SectionKind) -> impl Iterator<Item = (&str, &TensorLocation)> {
        self.tensors
            .get(&kind)
            .into_iter()
            .flatten()
            .map(|(name, location)| (name.as_str(), location))
    }

    /// Locates a routed expert, or returns `None` if the indexes are out of range.
    #[must_use]
    pub fn expert(&self, (layer, expert): (usize, usize)) -> Option<ExpertLocation> {
        if layer >= self.shape.layers || expert >= self.shape.experts_per_layer {
            return None;
        }

        let index = layer * self.shape.experts_per_layer + expert;
        let section = self.section(SectionKind::Experts);
        Some(ExpertLocation {
            offset: section.offset + (index * self.shape.recipe.expert_stride()) as u64,
        })
    }

    /// Reads an expert's scalars.
    ///
    /// # Errors
    ///
    /// Fails if the read fails.
    pub fn expert_scalars(&self, location: ExpertLocation) -> Result<ExpertScalars, Error> {
        let mut bytes = [0u8; EXPERT_SCALARS_BYTES];
        self.read((location.scalars().offset, &mut bytes))?;
        let (words, _) = bytes.as_chunks::<4>();
        let projection = |index: usize| ProjectionScalars {
            global_scale: f32::from_le_bytes(words[index]),
            input_scale: f32::from_le_bytes(words[index + 1]),
        };
        Ok(ExpertScalars {
            gate: projection(Projection::Gate.position() * 2),
            up: projection(Projection::Up.position() * 2),
            down: projection(Projection::Down.position() * 2),
        })
    }

    /// The n-gram table's location and scale.
    #[must_use]
    pub fn ngram(&self) -> NgramTable {
        self.ngram
    }

    /// Reads bytes at an absolute offset.
    ///
    /// # Errors
    ///
    /// Fails if the read fails or runs past the end of the file.
    pub fn read(&self, (offset, out): (u64, &mut [u8])) -> Result<(), Error> {
        read_exact_at(&self.file, (out, offset)).map_err(io_error(&self.path))
    }

    /// Reads one section and compares its checksum.
    ///
    /// # Errors
    ///
    /// Fails if the read fails or the checksum differs.
    pub fn verify_section(&self, section: &Section) -> Result<(), Error> {
        check_section(&self.path, (&self.file, section))
    }

    /// Scans every expert block scale and scalar, and every n-gram value, for bytes the hardware
    /// would read differently from Rust and for unusable scales.
    ///
    /// This reads about 23 GB, so it is an explicit full check rather than part of [`Pack::open`].
    /// Finding bad values is not an error here: the result holds them along with the histograms,
    /// and [`ValueScan::ensure_clean`] turns them into one.
    ///
    /// # Errors
    ///
    /// Fails if a read fails.
    pub fn scan_values(&self) -> Result<ValueScan, Error> {
        let mut scanner = ValueScanner::new();
        let mut buffer = vec![0u8; STREAM_BYTES];
        for layer in 0..self.shape.layers {
            for expert in 0..self.shape.experts_per_layer {
                let index = layer * self.shape.experts_per_layer + expert;
                let start = self.section(SectionKind::Experts).offset
                    + (index * EXPERT_STRIDE + EXPERT_VALUES_OFFSET) as u64;
                let values = &mut buffer[..EXPERT_VALUES_BYTES];
                self.read((start, values))?;
                scanner.add_expert(((layer, expert), values));
            }
        }

        let table = self.section(SectionKind::NgramTable);
        let mut position = 0;
        while position < table.length {
            let left = usize::try_from(table.length - position).unwrap_or(usize::MAX);
            let chunk = &mut buffer[..left.min(STREAM_BYTES)];
            self.read((table.offset + position, chunk))?;
            scanner.add_ngram(chunk);
            position += chunk.len() as u64;
        }

        scanner.add_ngram_scale(self.ngram.scale);
        Ok(scanner.scan())
    }

    /// Verifies every section, calling `on_verified` after each.
    ///
    /// # Errors
    ///
    /// Fails at the first read error or checksum mismatch.
    pub fn verify(&self, on_verified: &mut dyn FnMut(&Section)) -> Result<(), Error> {
        self.sections.iter().try_for_each(|section| {
            self.verify_section(section)?;
            on_verified(section);
            Ok(())
        })
    }
}

/// Finds a section in a list known to hold every kind.
fn find_section(sections: &[Section], kind: SectionKind) -> Section {
    sections
        .iter()
        .copied()
        .find(|section| section.kind == kind)
        .unwrap_or(Section {
            kind,
            offset: 0,
            length: 0,
            checksum: 0,
        })
}

/// Reads the model's name of a pack: from [`MODEL_BLOB`] from version 2 on, and the default before.
fn read_name(
    (path, file): (&Path, &File),
    (tensors, version): (
        &BTreeMap<SectionKind, BTreeMap<String, TensorLocation>>,
        u32,
    ),
) -> Result<ModelName, Error> {
    if version < 2 {
        return Ok(ModelName::default());
    }

    let location = tensors
        .get(&SectionKind::Blobs)
        .and_then(|blobs| blobs.get(MODEL_BLOB))
        .ok_or_else(|| pack_error(path, format!("format version {version} needs {MODEL_BLOB}")))?;
    let length = usize::try_from(location.range.length).unwrap_or(usize::MAX);
    if length > PAGE_USIZE {
        return Err(pack_error(path, format!("{MODEL_BLOB} has {length} bytes")));
    }

    let mut bytes = vec![0; length];
    read_exact_at(file, (&mut bytes, location.range.offset)).map_err(io_error(path))?;
    ModelName::from_json(&bytes).map_err(|error| pack_error(path, error.to_string()))
}

/// Validates a header page and decodes its format version and section entries.
fn decode_header(
    path: &Path,
    page: &[u8; PAGE_USIZE],
) -> Result<(u32, Recipe, Vec<Section>), Error> {
    if page[..8] != PACK_MAGIC {
        return Err(pack_error(path, "not a Gravel pack (bad magic)".to_owned()));
    }

    let (words, _) = page.as_chunks::<4>();
    let version = u32::from_le_bytes(words[2]);
    if !(OLDEST_PACK_VERSION..=NEWEST_PACK_VERSION).contains(&version) {
        return Err(pack_error(
            path,
            format!(
                "format version {version}, this build reads {OLDEST_PACK_VERSION} to {NEWEST_PACK_VERSION}"
            ),
        ));
    }

    let (longs, _) = page.as_chunks::<8>();
    let stored = u64::from_le_bytes(longs[HEADER_CHECKSUM_OFFSET / 8]);
    if stored != header_checksum(page) {
        return Err(pack_error(path, "header checksum mismatch".to_owned()));
    }

    let count = usize::try_from(u32::from_le_bytes(words[3])).unwrap_or(usize::MAX);
    let (entries, _) = page[HEADER_ENTRIES_OFFSET..].as_chunks::<HEADER_ENTRY_BYTES>();
    if count > entries.len() {
        return Err(pack_error(
            path,
            format!("{count} sections do not fit the header"),
        ));
    }

    let sections = entries[..count]
        .iter()
        .map(|entry| decode_section(path, entry))
        .collect::<Result<_, _>>()?;
    let recipe = if version < 3 {
        Recipe::Nvfp4
    } else {
        let code = u32::from_le_bytes(words[HEADER_RECIPE_OFFSET / 4]);
        Recipe::from_code(code).ok_or_else(|| {
            pack_error(
                path,
                format!("weights of recipe {code}, which this build does not know"),
            )
        })?
    };
    Ok((version, recipe, sections))
}

/// Decodes the validation record from a header page.
fn decode_record(page: &[u8; PAGE_USIZE]) -> ValidationRecord {
    let (longs, _) = page.as_chunks::<8>();
    ValidationRecord {
        manifest_digest: u64::from_le_bytes(longs[3]),
        checkpoint_tensors: u64::from_le_bytes(longs[4]),
        dflash_tensors: u64::from_le_bytes(longs[5]),
    }
}

/// Decodes one section entry.
fn decode_section(path: &Path, entry: &[u8; HEADER_ENTRY_BYTES]) -> Result<Section, Error> {
    let (longs, _) = entry.as_chunks::<8>();
    let [kind, offset, length, checksum] = longs else {
        return Err(pack_error(path, "malformed section entry".to_owned()));
    };
    let code = u64::from_le_bytes(*kind);
    let kind = u32::try_from(code & 0xffff_ffff)
        .ok()
        .and_then(SectionKind::from_code)
        .ok_or_else(|| pack_error(path, format!("unknown section code {code}")))?;
    Ok(Section {
        kind,
        offset: u64::from_le_bytes(*offset),
        length: u64::from_le_bytes(*length),
        checksum: u64::from_le_bytes(*checksum),
    })
}

/// Checks the sections against each other, the file size and the expected dimensions.
fn check_layout(
    path: &Path,
    (sections, (file_len, shape)): (&[Section], (u64, PackShape)),
) -> Result<(), Error> {
    if let Some(kind) = SectionKind::ALL.iter().find(|kind| {
        sections
            .iter()
            .filter(|section| section.kind == **kind)
            .count()
            != 1
    }) {
        return Err(pack_error(
            path,
            format!("section {kind:?} must appear exactly once"),
        ));
    }

    let mut end = PAGE_BYTES;
    for section in sections {
        if !section.offset.is_multiple_of(PAGE_BYTES) || section.offset < end {
            return Err(pack_error(
                path,
                format!(
                    "{:?} at offset {} is misplaced",
                    section.kind, section.offset
                ),
            ));
        }

        end = section.offset.checked_add(section.length).ok_or_else(|| {
            pack_error(path, format!("{:?} has an impossible length", section.kind))
        })?;
    }

    let expected_len = end.next_multiple_of(PAGE_BYTES);
    if file_len != expected_len {
        return Err(pack_error(
            path,
            format!("file has {file_len} bytes, its sections need {expected_len}"),
        ));
    }

    let sizes = [
        (SectionKind::Experts, shape.experts_bytes()),
        (SectionKind::NgramTable, shape.ngram_bytes()),
        (SectionKind::NgramScale, 4),
    ];
    for (kind, expected) in sizes {
        let actual = find_section(sections, kind).length;
        if actual != expected {
            return Err(pack_error(
                path,
                format!("{kind:?} has {actual} bytes, the model needs {expected}"),
            ));
        }
    }

    Ok(())
}

/// Reads and hashes a section, comparing the result to its stored checksum.
fn check_section(path: &Path, (file, section): (&File, &Section)) -> Result<(), Error> {
    let mut buffer = vec![0u8; STREAM_BYTES];
    let mut hasher = Xxh64::new();
    let mut position = 0;
    while position < section.length {
        let take = usize::try_from(section.length - position).unwrap_or(usize::MAX);
        let chunk = &mut buffer[..take.min(STREAM_BYTES)];
        read_exact_at(file, (chunk, section.offset + position)).map_err(io_error(path))?;
        hasher.update(chunk);
        position += chunk.len() as u64;
    }

    let actual = hasher.digest();
    if actual != section.checksum {
        return Err(pack_error(
            path,
            format!(
                "{:?} checksum mismatch: stored {:016x}, computed {actual:016x}",
                section.kind, section.checksum
            ),
        ));
    }

    Ok(())
}

/// Reads, verifies and decodes the directory.
fn read_directory(
    path: &Path,
    (file, section): (&File, Section),
) -> Result<Vec<DirectoryEntry>, Error> {
    if section.length > MAX_DIRECTORY_BYTES {
        return Err(pack_error(
            path,
            format!("directory has {} bytes", section.length),
        ));
    }

    check_section(path, (file, &section))?;
    let mut bytes = vec![0u8; usize::try_from(section.length).unwrap_or(0)];
    read_exact_at(file, (&mut bytes, section.offset)).map_err(io_error(path))?;
    let mut cursor = DirectoryCursor(&bytes);
    let malformed = || pack_error(path, "malformed directory".to_owned());
    let count = cursor.u32().ok_or_else(malformed)?;
    let entries = (0..count)
        .map(|_| cursor.entry().ok_or_else(malformed))
        .collect::<Result<Vec<_>, Error>>()?;
    if !cursor.0.is_empty() {
        return Err(malformed());
    }

    Ok(entries)
}

/// Checks directory entries against their sections and resolves them to absolute locations.
fn locate_tensors(
    path: &Path,
    (entries, sections): (Vec<DirectoryEntry>, &[Section]),
) -> Result<BTreeMap<SectionKind, BTreeMap<String, TensorLocation>>, Error> {
    let mut tensors: BTreeMap<SectionKind, BTreeMap<String, TensorLocation>> = BTreeMap::new();
    for entry in entries {
        let section = find_section(sections, entry.kind);
        let size = entry
            .shape
            .iter()
            .try_fold(entry.dtype.size() as u64, |size, &dim| {
                size.checked_mul(dim as u64)
            });
        let in_bounds = entry
            .offset
            .checked_add(entry.length)
            .is_some_and(|end| end <= section.length);
        if size != Some(entry.length) || !in_bounds || !entry.offset.is_multiple_of(PAGE_BYTES) {
            return Err(pack_error(
                path,
                format!("bad directory entry for {}", entry.name),
            ));
        }

        let location = TensorLocation {
            dtype: entry.dtype,
            shape: entry.shape,
            range: ByteRange {
                offset: section.offset + entry.offset,
                length: entry.length,
            },
        };
        let replaced = tensors
            .entry(entry.kind)
            .or_default()
            .insert(entry.name.clone(), location);
        if replaced.is_some() {
            return Err(pack_error(path, format!("{} is listed twice", entry.name)));
        }
    }

    Ok(tensors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::test_support::TestDir;

    /// A small pack shape: one layer of two experts and 64 rows.
    const SMALL: PackShape = PackShape {
        recipe: Recipe::Nvfp4,
        layers: 1,
        experts_per_layer: 2,
        ngram_rows: 64,
        validated: ValidationRecord {
            manifest_digest: 7,
            checkpoint_tensors: 8,
            dflash_tensors: 9,
        },
    };

    /// A writer to a new file.
    fn new_writer(path: &Path) -> PackWriter {
        PackWriter::new(path, File::create(path).unwrap()).unwrap()
    }

    /// Writes a small valid pack and returns its path.
    fn write_small_pack(dir: &TestDir) -> PathBuf {
        write_small_pack_with((dir, Some(&small_name().to_json())))
    }

    /// The name that [`write_small_pack`] stores.
    fn small_name() -> ModelName {
        ModelName::new(("small-model", "Tests")).unwrap()
    }

    /// Writes the same small pack with these bytes as [`MODEL_BLOB`], or without it.
    fn write_small_pack_with((dir, name): (&TestDir, Option<&[u8]>)) -> PathBuf {
        let path = dir.0.join("small.gravel");
        let mut writer = new_writer(&path);
        writer.begin_section(SectionKind::Experts).unwrap();
        writer.write(&vec![1u8; 2 * EXPERT_STRIDE]).unwrap();
        writer.end_section().unwrap();
        writer.begin_section(SectionKind::NgramTable).unwrap();
        let rows: Vec<u8> = (0..64u8).flat_map(|row| [row; NGRAM_ROW_BYTES]).collect();
        writer.write(&rows).unwrap();
        writer.end_section().unwrap();
        writer.begin_section(SectionKind::NgramScale).unwrap();
        writer.write(&0.5f32.to_le_bytes()).unwrap();
        writer.end_section().unwrap();
        writer.begin_section(SectionKind::Dense).unwrap();
        for name in ["first", "second"] {
            let spec = TensorSpec {
                name,
                dtype: Dtype::Bf16,
                shape: &[3],
            };
            writer.begin_tensor(spec).unwrap();
            writer.write(&[name.as_bytes()[0]; 6]).unwrap();
        }

        writer.end_section().unwrap();
        for kind in [SectionKind::Mtp, SectionKind::Vision, SectionKind::Dflash] {
            writer.begin_section(kind).unwrap();
            writer.end_section().unwrap();
        }

        writer.begin_section(SectionKind::Blobs).unwrap();
        if let Some(bytes) = name {
            let spec = TensorSpec {
                name: MODEL_BLOB,
                dtype: Dtype::U8,
                shape: &[bytes.len()],
            };
            writer.begin_tensor(spec).unwrap();
            writer.write(bytes).unwrap();
        }

        writer.end_section().unwrap();
        writer.finish(SMALL.validated).unwrap();
        path
    }

    /// Rewrites the format version of a pack, with a header checksum to match.
    fn set_version((path, version): (&Path, u32)) {
        let file = File::options().read(true).write(true).open(path).unwrap();
        let mut page = [0u8; PAGE_USIZE];
        read_exact_at(&file, (&mut page, 0)).unwrap();
        page[8..12].copy_from_slice(&version.to_le_bytes());
        let checksum = header_checksum(&page);
        page[HEADER_CHECKSUM_OFFSET..HEADER_CHECKSUM_OFFSET + 8]
            .copy_from_slice(&checksum.to_le_bytes());
        write_all_at(&file, (&page, 0)).unwrap();
    }

    /// Flips one bit of a file.
    fn flip_bit(path: &Path, offset: u64) {
        let file = File::options().read(true).write(true).open(path).unwrap();
        let mut byte = [0u8];
        read_exact_at(&file, (&mut byte, offset)).unwrap();
        byte[0] ^= 1;
        write_all_at(&file, (&byte, offset)).unwrap();
    }

    mod xxh64 {
        use super::Xxh64;

        /// Hashes in one call.
        fn hash(bytes: &[u8]) -> u64 {
            let mut hasher = Xxh64::new();
            hasher.update(bytes);
            hasher.digest()
        }

        #[test]
        fn matches_published_vectors() {
            assert_eq!(hash(b""), 0xEF46_DB37_51D8_E999);
            assert_eq!(hash(b"a"), 0xD24E_C4F1_A98C_6E5B);
            assert_eq!(hash(b"abc"), 0x44BC_2CF5_AD77_0999);
            assert_eq!(hash(b"xxhash"), 0x32DD_3895_2C4B_C720);
            assert_eq!(
                hash(b"Nobody inspects the spammish repetition"),
                0xFBCE_A83C_8A37_8BF1
            );
        }

        #[test]
        fn gives_the_same_hash_for_any_chunking() {
            let data: Vec<u8> = (0..1000u32)
                .map(|value| (value * 7).to_le_bytes()[0])
                .collect();
            let whole = hash(&data);
            for chunk in [1, 3, 31, 32, 33, 64, 999] {
                let mut hasher = Xxh64::new();
                data.chunks(chunk).for_each(|piece| hasher.update(piece));
                assert_eq!(hasher.digest(), whole, "chunk size {chunk}");
            }
        }
    }

    mod open {
        use super::*;

        #[test]
        fn reads_back_what_was_written() {
            let dir = TestDir::new("pack-open");
            let path = write_small_pack(&dir);
            let pack = Pack::open_shaped((&path, SMALL)).unwrap();
            assert_eq!(pack.sections().len(), SectionKind::ALL.len());
            assert!(
                pack.sections()
                    .iter()
                    .all(|s| s.offset.is_multiple_of(PAGE_BYTES))
            );
            assert!(
                std::fs::metadata(&path)
                    .unwrap()
                    .len()
                    .is_multiple_of(PAGE_BYTES)
            );
            let second = pack.tensor((SectionKind::Dense, "second")).unwrap();
            assert_eq!(second.dtype, Dtype::Bf16);
            assert_eq!(second.shape, [3]);
            assert!(second.range.offset.is_multiple_of(PAGE_BYTES));
            let mut out = [0u8; 6];
            pack.read((second.range.offset, &mut out)).unwrap();
            assert_eq!(out, [b's'; 6]);
            assert!(pack.tensor((SectionKind::Mtp, "second")).is_none());
            assert_eq!(pack.tensors(SectionKind::Dense).count(), 2);
        }

        #[test]
        fn refuses_a_small_pack_as_the_real_model() {
            let dir = TestDir::new("pack-shape");
            let path = write_small_pack(&dir);
            let error = Pack::open(&path).unwrap_err().to_string();
            assert!(error.contains("this build needs"), "{error}");
        }

        #[test]
        fn exposes_the_validation_record_and_refuses_another() {
            let dir = TestDir::new("pack-record");
            let path = write_small_pack(&dir);
            let pack = Pack::open_shaped((&path, SMALL)).unwrap();
            assert_eq!(pack.validated(), SMALL.validated);
            let other = PackShape {
                validated: ValidationRecord {
                    manifest_digest: 1,
                    ..SMALL.validated
                },
                ..SMALL
            };
            let error = Pack::open_shaped((&path, other)).unwrap_err().to_string();
            assert!(error.contains("reconvert"), "{error}");
        }

        #[test]
        fn refuses_a_bad_magic() {
            let dir = TestDir::new("pack-magic");
            let path = write_small_pack(&dir);
            flip_bit(&path, 0);
            let error = Pack::open_shaped((&path, SMALL)).unwrap_err().to_string();
            assert!(error.contains("magic"), "{error}");
        }

        #[test]
        fn refuses_another_version() {
            let dir = TestDir::new("pack-version");
            let path = write_small_pack(&dir);
            // The version's second byte: version 2 becomes 258.
            flip_bit(&path, 9);
            let error = Pack::open_shaped((&path, SMALL)).unwrap_err().to_string();
            assert!(error.contains("format version 258"), "{error}");
        }

        #[test]
        fn reads_the_recipe_of_version_3_and_nvfp4_of_version_2() {
            let record = SMALL.validated;
            for recipe in Recipe::ALL {
                let page = encode_header((&[], record), recipe);
                let (version, found, _) = decode_header(Path::new("p"), &page).unwrap();
                assert_eq!((version, found), (recipe.pack_version(), recipe));
            }

            let mut page = encode_header((&[], record), Recipe::MlxAffine4);
            page[HEADER_RECIPE_OFFSET] = 9;
            page[HEADER_CHECKSUM_OFFSET..HEADER_CHECKSUM_OFFSET + 8].fill(0);
            let checksum = header_checksum(&page);
            page[HEADER_CHECKSUM_OFFSET..HEADER_CHECKSUM_OFFSET + 8]
                .copy_from_slice(&checksum.to_le_bytes());
            let error = decode_header(Path::new("p"), &page)
                .unwrap_err()
                .to_string();
            assert!(error.contains("recipe 9"), "{error}");
        }

        #[test]
        fn refuses_a_corrupt_header() {
            let dir = TestDir::new("pack-header");
            let path = write_small_pack(&dir);
            flip_bit(&path, 72);
            let error = Pack::open_shaped((&path, SMALL)).unwrap_err().to_string();
            assert!(error.contains("header checksum"), "{error}");
        }

        #[test]
        fn refuses_sections_of_the_wrong_size() {
            let dir = TestDir::new("pack-sizes");
            let path = write_small_pack(&dir);
            let other = PackShape {
                ngram_rows: 32,
                ..SMALL
            };
            let error = Pack::open_shaped((&path, other)).unwrap_err().to_string();
            assert!(error.contains("the model needs"), "{error}");
        }

        #[test]
        fn refuses_a_truncated_file() {
            let dir = TestDir::new("pack-truncated");
            let path = write_small_pack(&dir);
            let len = std::fs::metadata(&path).unwrap().len();
            File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_len(len - 4096)
                .unwrap();
            let error = Pack::open_shaped((&path, SMALL)).unwrap_err().to_string();
            assert!(error.contains("its sections need"), "{error}");
        }

        #[test]
        fn refuses_a_corrupt_directory() {
            let dir = TestDir::new("pack-directory");
            let path = write_small_pack(&dir);
            let pack = Pack::open_shaped((&path, SMALL)).unwrap();
            let offset = pack.section(SectionKind::Directory).offset;
            drop(pack);
            flip_bit(&path, offset + 2);
            let error = Pack::open_shaped((&path, SMALL)).unwrap_err().to_string();
            assert!(error.contains("Directory checksum"), "{error}");
        }
    }

    mod verify {
        use super::*;

        #[test]
        fn passes_on_an_intact_pack_and_visits_every_section() {
            let dir = TestDir::new("verify-ok");
            let path = write_small_pack(&dir);
            let pack = Pack::open_shaped((&path, SMALL)).unwrap();
            let mut visited = 0;
            pack.verify(&mut |_| visited += 1).unwrap();
            assert_eq!(visited, SectionKind::ALL.len());
        }

        #[test]
        fn names_the_section_holding_a_flipped_bit() {
            let dir = TestDir::new("verify-flip");
            let path = write_small_pack(&dir);
            let pack = Pack::open_shaped((&path, SMALL)).unwrap();
            let row = pack.ngram().row_offset(5).unwrap();
            flip_bit(&path, row + 17);
            let error = pack.verify(&mut |_| {}).unwrap_err().to_string();
            assert!(error.contains("NgramTable checksum"), "{error}");
        }
    }

    mod byte_histogram {
        use super::*;

        #[test]
        fn counts_every_length_including_tails() {
            for length in 0..=9usize {
                let bytes: Vec<u8> = (0..length).map(|index| index.to_le_bytes()[0]).collect();
                let mut histogram = ByteHistogram::new();
                histogram.add(&bytes);
                assert_eq!(histogram.total(), length as u64);
                for &byte in &bytes {
                    assert_eq!(histogram.count(byte), 1);
                }
            }
        }

        #[test]
        fn accumulates_and_reports_the_range_and_sign_bits() {
            let mut histogram = ByteHistogram::new();
            assert_eq!((histogram.min(), histogram.max()), (None, None));
            histogram.add(&[5, 5, 0x7f, 0x80, 0xff]);
            histogram.add(&[5]);
            assert_eq!(histogram.count(5), 3);
            assert_eq!((histogram.min(), histogram.max()), (Some(5), Some(0xff)));
            assert_eq!(histogram.sign_bit_count(), 2);
            let seen: Vec<(u8, u64)> = histogram.nonzero().collect();
            assert_eq!(seen, [(5, 3), (0x7f, 1), (0x80, 1), (0xff, 1)]);
        }
    }

    mod scalar_stats {
        use super::*;

        #[test]
        fn counts_bad_values_and_keeps_the_finite_range() {
            let mut stats = ScalarStats::new();
            for value in [2.0, 0.5, 0.0, -1.0, f32::NAN, f32::INFINITY] {
                stats.add(value);
            }

            assert_eq!(stats.count, 6);
            assert!((stats.min + 1.0).abs() < f32::EPSILON);
            assert!((stats.max - 2.0).abs() < f32::EPSILON);
            assert_eq!(stats.non_finite, 2);
            assert_eq!(stats.non_positive, 2);
        }
    }

    mod scan_values {
        use super::*;

        /// The file offset of a block-scale byte of the first expert.
        fn scale_offset(pack: &Pack, projection: Projection) -> u64 {
            let location = pack.expert((0, 0)).unwrap();
            location.scales(projection).offset + 3
        }

        /// Overwrites part of a file.
        fn poke(path: &Path, (offset, bytes): (u64, &[u8])) {
            let file = File::options().write(true).open(path).unwrap();
            write_all_at(&file, (bytes, offset)).unwrap();
        }

        #[test]
        fn reports_a_clean_pack_with_correct_histograms() {
            let dir = TestDir::new("scan-clean");
            let path = write_small_pack(&dir);
            let pack = Pack::open_shaped((&path, SMALL)).unwrap();
            let scan = pack.scan_values().unwrap();
            scan.ensure_clean().unwrap();
            for projection in Projection::ALL {
                let values = scan.projection(projection);
                assert_eq!(values.block_scales.count(1), 2 * EXPERT_SCALES_BYTES as u64);
                assert_eq!(values.block_scales.total(), 2 * EXPERT_SCALES_BYTES as u64);
                assert_eq!(values.global_scale.count, 2);
                assert_eq!(values.input_scale.count, 2);
            }

            assert_eq!(scan.ngram.total(), 64 * NGRAM_ROW_BYTES as u64);
            assert_eq!(scan.ngram.count(63), NGRAM_ROW_BYTES as u64);
            assert!((scan.ngram_scale - 0.5).abs() < f32::EPSILON);
        }

        #[test]
        fn names_a_bad_block_scale_and_counts_it() {
            for bad in [0x7f, 0x80, 0xff] {
                let dir = TestDir::new(&format!("scan-scale-{bad}"));
                let path = write_small_pack(&dir);
                let pack = Pack::open_shaped((&path, SMALL)).unwrap();
                poke(&path, (scale_offset(&pack, Projection::Up), &[bad]));
                let scan = pack.scan_values().unwrap();
                assert_eq!(scan.total_problems, 1);
                assert_eq!(scan.up.block_scales.count(bad), 1);
                let wanted = format!(
                    "layer 0 expert 0 up_proj weight_scale offset 3: expected 0x00..=0x7e, found byte {bad:#04x}"
                );
                assert_eq!(scan.problems, [wanted]);
                assert!(scan.ensure_clean().is_err());
            }
        }

        #[test]
        fn accepts_the_boundary_block_scales() {
            for good in [0x00, 0x7e] {
                let dir = TestDir::new(&format!("scan-boundary-{good}"));
                let path = write_small_pack(&dir);
                let pack = Pack::open_shaped((&path, SMALL)).unwrap();
                poke(&path, (scale_offset(&pack, Projection::Down), &[good]));
                pack.scan_values().unwrap().ensure_clean().unwrap();
            }
        }

        #[test]
        fn names_a_bad_scalar() {
            for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
                let dir = TestDir::new(&format!("scan-scalar-{}", bad.to_bits()));
                let path = write_small_pack(&dir);
                let pack = Pack::open_shaped((&path, SMALL)).unwrap();
                let scalars = pack.expert((0, 1)).unwrap().scalars().offset + 20;
                poke(&path, (scalars, &bad.to_le_bytes()));
                let scan = pack.scan_values().unwrap();
                assert_eq!(scan.total_problems, 1, "{bad}");
                assert!(scan.problems[0].contains("layer 0 expert 1 down_proj input_scale"));
            }
        }

        #[test]
        fn names_an_ngram_nan_code_but_accepts_negative_values() {
            let dir = TestDir::new("scan-ngram");
            let path = write_small_pack(&dir);
            let pack = Pack::open_shaped((&path, SMALL)).unwrap();
            let row = pack.ngram().row_offset(2).unwrap();
            poke(&path, (row, &[0x80, 0xb8, 0xfe]));
            pack.scan_values().unwrap().ensure_clean().unwrap();
            for bad in [0x7f, 0xff] {
                poke(&path, (row + 5, &[bad]));
                let scan = pack.scan_values().unwrap();
                assert_eq!(scan.total_problems, 1);
                assert!(
                    scan.problems[0].contains("n-gram row 2 value 5"),
                    "{:?}",
                    scan.problems
                );
                assert!(scan.problems[0].contains(&format!("{bad:#04x}")));
            }
        }

        #[test]
        fn caps_the_list_but_counts_everything_and_shows_each_kind() {
            let dir = TestDir::new("scan-cap");
            let path = write_small_pack(&dir);
            let pack = Pack::open_shaped((&path, SMALL)).unwrap();
            let location = pack.expert((0, 0)).unwrap();
            poke(
                &path,
                (location.scales(Projection::Gate).offset, &[0xff; 500]),
            );
            poke(&path, (location.scalars().offset, &0f32.to_le_bytes()));
            let row = pack.ngram().row_offset(0).unwrap();
            poke(&path, (row, &[0x7f]));
            let scan = pack.scan_values().unwrap();
            assert_eq!(scan.total_problems, 502);
            assert!(scan.problems.len() <= MAX_REPORTED_PROBLEMS);
            assert!(
                scan.problems
                    .iter()
                    .any(|problem| problem.contains("weight_scale_2"))
            );
            assert!(
                scan.problems
                    .iter()
                    .any(|problem| problem.contains("n-gram"))
            );
            let error = scan.ensure_clean().unwrap_err().to_string();
            assert!(error.contains("502 problem(s)"), "{error}");
        }
    }

    mod expert {
        use super::*;

        #[test]
        fn indexes_at_the_fixed_stride_and_bounds_checks() {
            let dir = TestDir::new("expert-index");
            let path = write_small_pack(&dir);
            let pack = Pack::open_shaped((&path, SMALL)).unwrap();
            let first = pack.expert((0, 0)).unwrap();
            let second = pack.expert((0, 1)).unwrap();
            assert_eq!(second.offset - first.offset, EXPERT_STRIDE as u64);
            assert!(pack.expert((0, 2)).is_none());
            assert!(pack.expert((1, 0)).is_none());
        }
    }

    mod expert_location {
        use super::*;

        #[test]
        fn lays_out_parts_in_order_without_gaps_and_on_pages() {
            let location = ExpertLocation { offset: 0 };
            let mut position = 0;
            for range in Projection::ALL
                .map(|projection| location.codes(projection))
                .into_iter()
                .chain(Projection::ALL.map(|projection| location.scales(projection)))
            {
                assert_eq!(range.offset, position);
                assert!(range.offset.is_multiple_of(PAGE_BYTES));
                position += range.length;
            }

            assert_eq!(position, location.payload().length);
            assert_eq!(location.scalars().offset, position);
            assert_eq!(EXPERT_PAYLOAD_BYTES, 1_769_472);
        }
    }

    mod row_offset {
        use super::*;

        #[test]
        fn never_lets_a_row_straddle_a_page() {
            let table = NgramTable {
                recipe: Recipe::Nvfp4,
                offset: 4096 * 3,
                rows: NGRAM_ROWS as u64,
                scale: 1.0,
            };
            for row in (0..5000).chain(NGRAM_ROWS as u64 - 5000..NGRAM_ROWS as u64) {
                let start = table.row_offset(row).unwrap();
                let end = start + NGRAM_ROW_BYTES as u64 - 1;
                assert_eq!(start / PAGE_BYTES, end / PAGE_BYTES, "row {row}");
            }
        }

        #[test]
        fn returns_none_past_the_end() {
            let table = NgramTable {
                recipe: Recipe::Nvfp4,
                offset: 4096,
                rows: 4,
                scale: 1.0,
            };
            assert_eq!(table.row_offset(3), Some(4096 + 3 * 128));
            assert_eq!(table.row_offset(4), None);
        }
    }

    mod ngram {
        use super::*;

        #[test]
        fn returns_rows_and_the_scale() {
            let dir = TestDir::new("ngram-read");
            let path = write_small_pack(&dir);
            let pack = Pack::open_shaped((&path, SMALL)).unwrap();
            let table = pack.ngram();
            assert_eq!(table.rows, 64);
            assert!((table.scale - 0.5).abs() < f32::EPSILON);
            let mut row = [0u8; NGRAM_ROW_BYTES];
            pack.read((table.row_offset(63).unwrap(), &mut row))
                .unwrap();
            assert_eq!(row, [63u8; NGRAM_ROW_BYTES]);
        }
    }

    mod writer {
        use super::*;

        #[test]
        fn refuses_a_tensor_written_short_or_long() {
            let dir = TestDir::new("writer-misuse");
            let spec = TensorSpec {
                name: "t",
                dtype: Dtype::U8,
                shape: &[4],
            };
            let mut writer = new_writer(&dir.0.join("a.gravel"));
            writer.begin_section(SectionKind::Dense).unwrap();
            writer.begin_tensor(spec).unwrap();
            writer.write(&[0; 3]).unwrap();
            assert!(
                writer
                    .end_section()
                    .unwrap_err()
                    .to_string()
                    .contains("short")
            );
            assert!(
                writer
                    .write(&[0; 2])
                    .unwrap_err()
                    .to_string()
                    .contains("overruns")
            );
        }

        #[test]
        fn refuses_bytes_after_a_complete_tensor() {
            let dir = TestDir::new("writer-extra");
            let spec = TensorSpec {
                name: "t",
                dtype: Dtype::U8,
                shape: &[4],
            };
            let mut writer = new_writer(&dir.0.join("a.gravel"));
            writer.begin_section(SectionKind::Dense).unwrap();
            writer.begin_tensor(spec).unwrap();
            writer.write(&[0; 4]).unwrap();
            assert!(
                writer
                    .write(&[0; 1])
                    .unwrap_err()
                    .to_string()
                    .contains("overruns")
            );
        }

        #[test]
        fn refuses_a_section_written_twice() {
            let dir = TestDir::new("writer-twice");
            let mut writer = new_writer(&dir.0.join("a.gravel"));
            writer.begin_section(SectionKind::Mtp).unwrap();
            writer.end_section().unwrap();
            assert!(writer.begin_section(SectionKind::Mtp).is_err());
        }

        #[test]
        fn refuses_to_finish_without_every_section() {
            let dir = TestDir::new("writer-missing");
            let writer = new_writer(&dir.0.join("a.gravel"));
            let error = writer.finish(SMALL.validated).unwrap_err().to_string();
            assert!(error.contains("was not written"), "{error}");
        }
    }

    mod model_name {
        use super::*;

        #[test]
        fn reads_the_stored_name() {
            let dir = TestDir::new("pack-name");
            let pack = Pack::open_shaped((&write_small_pack(&dir), SMALL)).unwrap();
            assert_eq!((pack.version(), pack.model_name()), (2, &small_name()));
        }

        #[test]
        fn is_the_default_in_a_pack_of_version_1() {
            let dir = TestDir::new("pack-name-v1");
            let path = write_small_pack_with((&dir, None));
            set_version((&path, 1));
            let pack = Pack::open_shaped((&path, SMALL)).unwrap();
            assert_eq!(
                (pack.version(), pack.model_name()),
                (1, &ModelName::default())
            );
        }

        #[test]
        fn refuses_a_pack_of_version_2_without_a_name() {
            let dir = TestDir::new("pack-name-missing");
            let path = write_small_pack_with((&dir, None));
            let error = Pack::open_shaped((&path, SMALL)).unwrap_err().to_string();
            assert!(
                error.contains("format version 2 needs gravel/model.json"),
                "{error}"
            );
        }

        #[test]
        fn refuses_a_bad_name() {
            let dir = TestDir::new("pack-name-bad");
            let path =
                write_small_pack_with((&dir, Some(br#"{"id": "Not An Id", "owned_by": "o"}"#)));
            let error = Pack::open_shaped((&path, SMALL)).unwrap_err().to_string();
            assert!(error.contains("a model id has only"), "{error}");
        }
    }
}
