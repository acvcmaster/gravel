//! The `.gravel` pack: one file holding everything the engine loads, laid out for direct I/O.
//!
//! `docs/pack-format.md` is the format's reference. A header page lists the sections, each with
//! its offset, length and checksum. Every section and every tensor starts on a 4 KiB boundary.
//! [`PackWriter`] computes checksums while it writes, so conversion reads the source only once.
//! [`Pack`] returns locations rather than bytes, so callers can use direct I/O or upload to a GPU.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use crate::geometry::{EXPERTS_PER_LAYER, LAYERS, NGRAM_ROW_VALUES, NGRAM_ROWS};
use crate::safetensors::{Dtype, Error, io_error};

/// The first eight bytes of every pack.
pub const PACK_MAGIC: [u8; 8] = *b"GRAVELPK";
/// The format version this code reads and writes.
pub const PACK_VERSION: u32 = 1;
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
/// Offset of the section entries in the header.
const HEADER_ENTRIES_OFFSET: usize = 64;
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
    /// The table starts on a page boundary and 128 divides 4096, so a row never straddles a page.
    #[must_use]
    pub fn row_offset(self, row: u64) -> Option<u64> {
        (row < self.rows).then(|| self.offset + row * NGRAM_ROW_BYTES as u64)
    }
}

/// The dimensions a pack must have. Production code only uses [`PackShape::QWEN4`]; the reduced
/// shape exists so tests can run the whole format without writing 38 GiB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PackShape {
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
        layers: LAYERS,
        experts_per_layer: EXPERTS_PER_LAYER,
        ngram_rows: NGRAM_ROWS,
        validated: ValidationRecord {
            manifest_digest: MANIFEST_DIGEST,
            checkpoint_tensors: CHECKPOINT_TENSORS,
            dflash_tensors: DFLASH_TENSORS,
        },
    };

    /// The expected size of the experts section.
    fn experts_bytes(self) -> u64 {
        (self.layers * self.experts_per_layer * EXPERT_STRIDE) as u64
    }

    /// The expected size of the n-gram table section.
    fn ngram_bytes(self) -> u64 {
        (self.ngram_rows * NGRAM_ROW_BYTES) as u64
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
    /// Whether writes belong to a named tensor, and so are bounded by `tensor_remaining`.
    in_tensor: bool,
    /// Bytes owed to the tensor being written.
    tensor_remaining: u64,
}

impl PackWriter {
    /// Creates the output file, truncating any existing one, and reserves the header page.
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be created or written.
    pub fn create(path: &Path) -> Result<Self, Error> {
        let mut file = File::create(path).map_err(io_error(path))?;
        file.write_all(&[0; PAGE_USIZE]).map_err(io_error(path))?;
        Ok(Self {
            path: path.to_path_buf(),
            file,
            position: PAGE_BYTES,
            sections: Vec::new(),
            directory: Vec::new(),
            open: None,
            in_tensor: false,
            tensor_remaining: 0,
        })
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
            .shape
            .iter()
            .try_fold(spec.dtype.size() as u64, |size, &dim| {
                size.checked_mul(dim as u64)
            })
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
        let header = encode_header((&self.sections, validated));
        self.file
            .write_all_at(&header, 0)
            .map_err(io_error(&self.path))?;
        self.file.sync_all().map_err(io_error(&self.path))?;
        Ok(FinishedPack {
            file_bytes: self.position,
            sections: self.sections,
        })
    }
}

/// Encodes the header page.
fn encode_header((sections, validated): (&[Section], ValidationRecord)) -> [u8; PAGE_USIZE] {
    let mut page = [0u8; PAGE_USIZE];
    page[..8].copy_from_slice(&PACK_MAGIC);
    page[8..12].copy_from_slice(&PACK_VERSION.to_le_bytes());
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
        file.read_exact_at(&mut page, 0).map_err(io_error(path))?;
        let sections = decode_header(path, &page)?;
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
        let table = find_section(&sections, SectionKind::NgramTable);
        let scale_section = find_section(&sections, SectionKind::NgramScale);
        let mut scale = [0u8; 4];
        file.read_exact_at(&mut scale, scale_section.offset)
            .map_err(io_error(path))?;
        let ngram = NgramTable {
            offset: table.offset,
            rows: table.length / NGRAM_ROW_BYTES as u64,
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
        })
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
            offset: section.offset + (index * EXPERT_STRIDE) as u64,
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
        self.file
            .read_exact_at(out, offset)
            .map_err(io_error(&self.path))
    }

    /// Reads one section and compares its checksum.
    ///
    /// # Errors
    ///
    /// Fails if the read fails or the checksum differs.
    pub fn verify_section(&self, section: &Section) -> Result<(), Error> {
        check_section(&self.path, (&self.file, section))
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

/// Validates a header page and decodes its section entries.
fn decode_header(path: &Path, page: &[u8; PAGE_USIZE]) -> Result<Vec<Section>, Error> {
    if page[..8] != PACK_MAGIC {
        return Err(pack_error(path, "not a Gravel pack (bad magic)".to_owned()));
    }

    let (words, _) = page.as_chunks::<4>();
    let version = u32::from_le_bytes(words[2]);
    if version != PACK_VERSION {
        return Err(pack_error(
            path,
            format!("format version {version}, this build reads {PACK_VERSION}"),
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

    entries[..count]
        .iter()
        .map(|entry| decode_section(path, entry))
        .collect()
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
        file.read_exact_at(chunk, section.offset + position)
            .map_err(io_error(path))?;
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
    file.read_exact_at(&mut bytes, section.offset)
        .map_err(io_error(path))?;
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
        layers: 1,
        experts_per_layer: 2,
        ngram_rows: 64,
        validated: ValidationRecord {
            manifest_digest: 7,
            checkpoint_tensors: 8,
            dflash_tensors: 9,
        },
    };

    /// Writes a small valid pack and returns its path.
    fn write_small_pack(dir: &TestDir) -> PathBuf {
        let path = dir.0.join("small.gravel");
        let mut writer = PackWriter::create(&path).unwrap();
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
        for kind in [
            SectionKind::Mtp,
            SectionKind::Vision,
            SectionKind::Dflash,
            SectionKind::Blobs,
        ] {
            writer.begin_section(kind).unwrap();
            writer.end_section().unwrap();
        }

        writer.finish(SMALL.validated).unwrap();
        path
    }

    /// Flips one bit of a file.
    fn flip_bit(path: &Path, offset: u64) {
        let file = File::options().read(true).write(true).open(path).unwrap();
        let mut byte = [0u8];
        file.read_exact_at(&mut byte, offset).unwrap();
        byte[0] ^= 1;
        file.write_all_at(&byte, offset).unwrap();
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
            flip_bit(&path, 8);
            let error = Pack::open_shaped((&path, SMALL)).unwrap_err().to_string();
            assert!(error.contains("format version 0"), "{error}");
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
            let mut writer = PackWriter::create(&dir.0.join("a.gravel")).unwrap();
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
            let mut writer = PackWriter::create(&dir.0.join("a.gravel")).unwrap();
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
            let mut writer = PackWriter::create(&dir.0.join("a.gravel")).unwrap();
            writer.begin_section(SectionKind::Mtp).unwrap();
            writer.end_section().unwrap();
            assert!(writer.begin_section(SectionKind::Mtp).is_err());
        }

        #[test]
        fn refuses_to_finish_without_every_section() {
            let dir = TestDir::new("writer-missing");
            let writer = PackWriter::create(&dir.0.join("a.gravel")).unwrap();
            let error = writer.finish(SMALL.validated).unwrap_err().to_string();
            assert!(error.contains("was not written"), "{error}");
        }
    }
}
