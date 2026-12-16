//! The host tier's work for one layer: `partial[row] = Σ p_e * out_e` over the experts it runs.
//!
//! [`PartialExecutor::run`] takes every expert of a layer at once and works in three passes over the
//! pool: gate and up tiles of all experts, then the hidden vectors, then down tiles. The down pass is
//! split by output rows and each item adds all experts into its own columns of the partial sum, so no
//! reduction follows. Hidden values are rounded to BF16 where the cards and the reference round them, so
//! that a row's output does not depend on the tier that holds its experts. Experts are added in the order given, so a sum does not depend on the threads.

use crate::error::{ExpertError, check_len};
use crate::format::{BLOCK_BYTES, DOWN_BLOCKS, DOWN_ROWS, GATE_UP_BLOCKS, GATE_UP_ROWS};
use crate::pool::{Item, WorkerPool};
use crate::tiled::{self, Hidden, STEP_BYTES, StepInput, TILE_ROWS, TileJob, TileOut};
use gravel_model::geometry::{EXPERT_INTERMEDIATE, HIDDEN};
use std::iter::zip;
use std::sync::atomic::{AtomicU32, Ordering};

/// Bytes of one tile-major matrix: gate, up and down are equally large.
pub const TILED_MATRIX_BYTES: usize = GATE_UP_ROWS / TILE_ROWS * GATE_UP_BLOCKS * STEP_BYTES;
/// Tiles of the gate or up matrix.
const GATE_UP_TILES: usize = GATE_UP_ROWS / TILE_ROWS;
/// Tiles of the down matrix.
const DOWN_TILES: usize = DOWN_ROWS / TILE_ROWS;
/// Tiles of the gate or up matrix in one pool item: 72 KiB of weights.
const GATE_UP_ITEM_TILES: usize = 4;
/// Tiles of the down matrix in one pool item: 36 KiB of weights per expert.
const DOWN_ITEM_TILES: usize = 8;
/// Pool items of one gate or up matrix.
const GATE_UP_ITEMS: usize = GATE_UP_TILES / GATE_UP_ITEM_TILES;
/// Tokens handled at a time when a down tile is added to the partial sum.
const DOWN_TOKENS: usize = 8;

const _: () = assert!(TILED_MATRIX_BYTES == DOWN_TILES * DOWN_BLOCKS * STEP_BYTES);

/// The instruction sets of the byte dot product. All give the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelVariant {
    /// `vpmaddubsw` and `vpmaddwd`, with FMA and F16C, on x86-64.
    Avx2,
    /// `vpdpbusd` of AVX-VNNI, on x86-64.
    AvxVnni,
    /// NEON, on arm64, where every CPU has it.
    Neon,
}

impl KernelVariant {
    /// The variant that the CPU mode and the dense kernels need on this architecture: AVX2 with FMA and F16C on
    /// x86-64, NEON on arm64.
    #[cfg(target_arch = "x86_64")]
    pub const BASELINE: Self = Self::Avx2;
    /// The variant that the CPU mode and the dense kernels need on this architecture: AVX2 with FMA and F16C on
    /// x86-64, NEON on arm64.
    #[cfg(target_arch = "aarch64")]
    pub const BASELINE: Self = Self::Neon;

    /// Whether this CPU can run it.
    #[must_use]
    #[cfg(target_arch = "x86_64")]
    pub fn is_supported(self) -> bool {
        let avx2 = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c");
        match self {
            Self::Avx2 => avx2,
            Self::AvxVnni => avx2 && std::arch::is_x86_feature_detected!("avxvnni"),
            Self::Neon => false,
        }
    }

    /// Whether this CPU can run it.
    #[must_use]
    #[cfg(target_arch = "aarch64")]
    pub fn is_supported(self) -> bool {
        match self {
            Self::Neon => std::arch::is_aarch64_feature_detected!("neon"),
            Self::Avx2 | Self::AvxVnni => false,
        }
    }

    /// What the variant needs, for messages.
    #[must_use]
    pub fn features(self) -> &'static str {
        match self {
            Self::Avx2 => "AVX2, FMA and F16C",
            Self::AvxVnni => "AVX2, FMA, F16C and AVX-VNNI",
            Self::Neon => "NEON on arm64",
        }
    }
}

/// A matrix of input activations, `[rows, 2048]`.
#[derive(Clone, Copy)]
pub enum TokenInputs<'a> {
    /// `f32` activations.
    F32(&'a [f32]),
    /// BF16 activations, as their bit patterns.
    Bf16(&'a [u16]),
}

impl TokenInputs<'_> {
    /// Number of rows in the matrix.
    fn rows(&self) -> Result<usize, ExpertError> {
        let len = match self {
            TokenInputs::F32(values) => values.len(),
            TokenInputs::Bf16(values) => values.len(),
        };
        check_len(("inputs", len), len.next_multiple_of(HIDDEN))?;
        Ok(len / HIDDEN)
    }
}

/// One expert in the layout of a VRAM slot.
#[derive(Clone, Copy, Debug)]
pub struct TiledExpert<'a> {
    /// The steps of gate, up and down.
    matrices: [&'a [[u8; STEP_BYTES]]; 3],
    /// `weight_scale_2` of gate, up and down.
    globals: [f32; 3],
}

impl<'a> TiledExpert<'a> {
    /// Views an expert from its tile-major gate, up and down matrices, one after the other, and their
    /// global scales.
    ///
    /// # Errors
    /// [`ExpertError::BadLength`] if `weights` is not exactly three matrices.
    pub fn new((weights, globals): (&'a [u8], [f32; 3])) -> Result<Self, ExpertError> {
        check_len(("tiled weights", weights.len()), 3 * TILED_MATRIX_BYTES)?;
        let (steps, _) = weights.as_chunks::<STEP_BYTES>();
        let each = TILED_MATRIX_BYTES / STEP_BYTES;
        Ok(Self {
            matrices: [&steps[..each], &steps[each..2 * each], &steps[2 * each..]],
            globals,
        })
    }
}

/// One expert and the rows it serves.
#[derive(Clone, Copy, Debug)]
pub struct ExpertRows<'a> {
    /// The expert.
    pub expert: TiledExpert<'a>,
    /// The window's rows routed to it.
    pub rows: &'a [u32],
    /// The routing weight `p_e` of each row.
    pub weights: &'a [f32],
}

/// The host's share of one layer.
pub struct PartialJob<'a> {
    /// The experts to run. Their order is the order of addition.
    pub experts: &'a [ExpertRows<'a>],
    /// The layer's input, `[rows, 2048]`. Rows that no expert names are never read.
    pub inputs: TokenInputs<'a>,
    /// The partial sum, `[rows, 2048]`. Rows without an expert become zero.
    pub partial: &'a mut [f32],
}

/// The pool, the kernel and the working memory for one layer at a time.
pub struct PartialExecutor {
    /// The worker pool.
    pool: WorkerPool,
    /// True if the byte dot product uses AVX-VNNI.
    vnni: bool,
    /// The most rows of a window.
    max_rows: usize,
    /// The most row and expert pairs of a layer.
    max_pairs: usize,
    /// Inputs as `f32`, `[rows, 2048]`.
    input_floats: Vec<f32>,
    /// Quantized inputs, `[rows, 128]`.
    inputs: Vec<StepInput>,
    /// The factor undoing each input's quantization.
    input_factors: Vec<f32>,
    /// Gate results, `[expert][tile][row]`.
    gate: Vec<TileOut>,
    /// Up results, in the same order.
    up: Vec<TileOut>,
    /// Quantized hidden vectors, `[pair, 32]`.
    hidden: Vec<StepInput>,
    /// The full factor of each pair's down result, with `p_e`.
    hidden_factors: Vec<f32>,
    /// The first pair of each expert, reused.
    starts: Vec<usize>,
    /// Whether each row is named by an expert, reused.
    used: Vec<bool>,
    /// The row of each pair's hidden vector, which is the pair itself.
    identity: Vec<u32>,
}

/// A buffer whose items write disjoint ranges.
pub(crate) struct Shared<T> {
    /// The first element.
    start: *mut T,
    /// The number of elements.
    len: usize,
}

// SAFETY: the pointer is only used through `range`, whose callers keep ranges disjoint.
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T> Shared<T> {
    /// Wraps a slice, which must outlive every use of the result.
    pub(crate) fn new(slice: &mut [T]) -> Self {
        Self {
            start: slice.as_mut_ptr(),
            len: slice.len(),
        }
    }

    /// `count` elements from `first`.
    ///
    /// # Safety
    /// No other live reference may overlap the range, and the source must still be borrowed.
    #[allow(
        clippy::mut_from_ref,
        reason = "exclusivity comes from the caller's disjoint ranges"
    )]
    pub(crate) unsafe fn range(&self, (first, count): (usize, usize)) -> &mut [T] {
        assert!(first <= self.len && count <= self.len - first);
        // SAFETY: the range is in bounds of the allocation, checked above.
        let start = unsafe { self.start.add(first) };
        // SAFETY: the range is in bounds, and exclusive by this function's contract.
        unsafe { std::slice::from_raw_parts_mut(start, count) }
    }
}

/// Remembers the lowest failing index, or `u32::MAX`.
struct FirstFailure(AtomicU32);

impl FirstFailure {
    /// No failure.
    fn new() -> Self {
        Self(AtomicU32::new(u32::MAX))
    }

    /// Records a failure.
    fn record(&self, index: usize) {
        self.0.fetch_min(
            u32::try_from(index).unwrap_or(u32::MAX - 1),
            Ordering::Relaxed,
        );
    }

    /// The error of the recorded failure, if any.
    fn check(self, stage: &'static str) -> Result<(), ExpertError> {
        match self.0.into_inner() {
            u32::MAX => Ok(()),
            token => Err(ExpertError::NonFinite {
                token: token as usize,
                stage,
            }),
        }
    }
}

impl PartialExecutor {
    /// Builds the working memory for windows of up to `max_rows` rows with 8 experts each.
    ///
    /// # Errors
    /// [`ExpertError::Unsupported`] without AVX2, FMA and F16C.
    pub fn new(
        (pool, variant, max_rows): (WorkerPool, KernelVariant, usize),
    ) -> Result<Self, ExpertError> {
        if !variant.is_supported() {
            return Err(ExpertError::Unsupported(variant));
        }

        let max_pairs = max_rows * gravel_model::geometry::EXPERTS_PER_TOKEN;
        Ok(Self {
            pool,
            vnni: variant == KernelVariant::AvxVnni,
            max_rows,
            max_pairs,
            input_floats: vec![0.0; max_rows * HIDDEN],
            inputs: vec![StepInput::ZERO; max_rows * GATE_UP_BLOCKS],
            input_factors: vec![0.0; max_rows],
            gate: vec![[0.0; TILE_ROWS]; max_pairs * GATE_UP_TILES],
            up: vec![[0.0; TILE_ROWS]; max_pairs * GATE_UP_TILES],
            hidden: vec![StepInput::ZERO; max_pairs * DOWN_BLOCKS],
            hidden_factors: vec![0.0; max_pairs],
            starts: Vec::with_capacity(max_pairs),
            used: vec![false; max_rows],
            identity: (0..u32::try_from(max_pairs).unwrap_or(u32::MAX)).collect(),
        })
    }

    /// As [`Self::new`], with AVX-VNNI if this CPU has it. Both give the same bits. VNNI needs fewer
    /// instructions per step and was faster in most single-thread runs on an i9-12900KS. With eight
    /// P-cores and few rows, RAM bandwidth decides and they are equal.
    ///
    /// # Errors
    /// [`ExpertError::Unsupported`] without AVX2, FMA and F16C.
    pub fn detect((pool, max_rows): (WorkerPool, usize)) -> Result<Self, ExpertError> {
        let variant = if KernelVariant::AvxVnni.is_supported() {
            KernelVariant::AvxVnni
        } else {
            KernelVariant::BASELINE
        };
        Self::new((pool, variant, max_rows))
    }

    /// Threads taking part, including the caller.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// The pool, for other work between layers.
    pub fn pool_mut(&mut self) -> &mut WorkerPool {
        &mut self.pool
    }

    /// Checks a job's shapes, fills `starts` and returns its rows and pairs.
    fn check(&mut self, job: &PartialJob<'_>) -> Result<(usize, usize), ExpertError> {
        let rows = job.inputs.rows()?;
        if rows > self.max_rows {
            return Err(ExpertError::TooManyTokens {
                tokens: rows,
                capacity: self.max_rows,
            });
        }

        check_len(("partial sum", job.partial.len()), rows * HIDDEN)?;
        self.starts.clear();
        self.used.fill(false);
        let mut pairs = 0;
        for group in job.experts {
            check_len(("routing weights", group.weights.len()), group.rows.len())?;
            if let Some(row) = group.rows.iter().find(|row| **row as usize >= rows) {
                return Err(ExpertError::BadIndex {
                    what: "row",
                    index: *row as usize,
                    len: rows,
                });
            }

            for row in group.rows {
                self.used[*row as usize] = true;
            }

            self.starts.push(pairs);
            pairs += group.rows.len();
        }

        if pairs > self.max_pairs {
            return Err(ExpertError::TooManyTokens {
                tokens: pairs,
                capacity: self.max_pairs,
            });
        }

        Ok((rows, pairs))
    }

    /// Runs the layer. The caller joins the work.
    ///
    /// # Errors
    /// A shape or index problem, or a value that is not finite, with the row (`input`) or the pair
    /// (`hidden`) it is in. The partial sum is then unspecified.
    pub fn run(&mut self, job: PartialJob<'_>) -> Result<(), ExpertError> {
        let (rows, pairs) = self.check(&job)?;
        let PartialJob {
            experts,
            inputs,
            partial,
        } = job;
        if pairs == 0 {
            partial.fill(0.0);
            return Ok(());
        }

        self.load_inputs((inputs, rows))?;
        self.run_gate_up(experts);
        self.run_hidden(experts)?;
        self.run_down((experts, partial));
        Ok(())
    }

    /// Quantizes every row that an expert names, once.
    fn load_inputs(&mut self, (inputs, rows): (TokenInputs<'_>, usize)) -> Result<(), ExpertError> {
        for row in (0..rows).filter(|row| self.used[*row]) {
            let columns = row * HIDDEN..(row + 1) * HIDDEN;
            let floats = &mut self.input_floats[columns.clone()];
            let source: &[f32] = match inputs {
                TokenInputs::F32(values) => &values[columns],
                TokenInputs::Bf16(values) => {
                    // SAFETY: `new` checked for AVX2.
                    unsafe { tiled::bf16_to_f32((&values[columns], &mut *floats)) };
                    floats
                }
            };
            let steps = &mut self.inputs[row * GATE_UP_BLOCKS..][..GATE_UP_BLOCKS];
            // SAFETY: `new` checked for AVX2 and FMA.
            self.input_factors[row] =
                unsafe { tiled::quantize((source, steps)) }.ok_or(ExpertError::NonFinite {
                    token: row,
                    stage: "input",
                })?;
        }

        Ok(())
    }

    /// Runs the gate and up tiles of every expert.
    fn run_gate_up(&mut self, experts: &[ExpertRows<'_>]) {
        let (vnni, starts, inputs) = (self.vnni, &self.starts, &self.inputs);
        let gate = Shared::new(&mut self.gate);
        let up = Shared::new(&mut self.up);
        let items = experts.len() * 2 * GATE_UP_ITEMS;
        self.pool.run((items, &|item: Item| {
            let expert = item.index / (2 * GATE_UP_ITEMS);
            let matrix = item.index / GATE_UP_ITEMS % 2;
            let group = &experts[expert];
            let count = group.rows.len();
            let first = item.index % GATE_UP_ITEMS * GATE_UP_ITEM_TILES;
            let target = if matrix == 0 { &gate } else { &up };
            for tile in first..first + GATE_UP_ITEM_TILES {
                // SAFETY: each expert, matrix and tile is in one item, and the ranges of different
                // ones do not overlap. The buffers stay borrowed until `run` returns.
                let out =
                    unsafe { target.range((starts[expert] * GATE_UP_TILES + tile * count, count)) };
                run_tile((
                    vnni,
                    TileJob {
                        steps: &group.expert.matrices[matrix][tile * GATE_UP_BLOCKS..]
                            [..GATE_UP_BLOCKS],
                        inputs,
                        tokens: group.rows,
                        out,
                    },
                ));
            }
        }));
    }

    /// Computes and quantizes `silu(gate) * up` of every pair.
    fn run_hidden(&mut self, experts: &[ExpertRows<'_>]) -> Result<(), ExpertError> {
        let (starts, gate, up) = (&self.starts, &self.gate, &self.up);
        let input_factors = &self.input_factors;
        let hidden = Shared::new(&mut self.hidden);
        let factors = Shared::new(&mut self.hidden_factors);
        let failure = FirstFailure::new();
        self.pool.run((experts.len(), &|item: Item| {
            let group = &experts[item.index];
            let (start, count) = (starts[item.index], group.rows.len());
            let globals = group.expert.globals;
            for (position, (row, weight)) in zip(group.rows, group.weights).enumerate() {
                let factor = input_factors[*row as usize];
                let gather = |source: &[TileOut], scale: f32| {
                    let mut column = [0.0f32; EXPERT_INTERMEDIATE];
                    let tiles = source[start * GATE_UP_TILES..].chunks(count);
                    for (target, tile) in zip(column.as_chunks_mut::<TILE_ROWS>().0, tiles) {
                        *target = tile[position].map(|value| value * scale);
                    }

                    column
                };
                let gate = gather(gate, factor * globals[0]);
                let up = gather(up, factor * globals[1]);
                let mut values = [0.0f32; EXPERT_INTERMEDIATE];
                // SAFETY: `new` checked for AVX2 and FMA.
                unsafe {
                    tiled::hidden_bf16(Hidden {
                        gate: &gate,
                        up: &up,
                        out: &mut values,
                    });
                };
                let pair = start + position;
                // SAFETY: each pair belongs to one expert and so to one item.
                let steps = unsafe { hidden.range((pair * DOWN_BLOCKS, DOWN_BLOCKS)) };
                // SAFETY: as above, for this pair's factor.
                let factor = unsafe { factors.range((pair, 1)) };
                // SAFETY: `new` checked for AVX2 and FMA.
                match unsafe { tiled::quantize((&values, steps)) } {
                    Some(scale) => factor[0] = scale * globals[2] * weight,
                    None => failure.record(pair),
                }
            }
        }));
        failure.check("hidden")
    }

    /// Runs the down tiles and adds every expert into the partial sum.
    fn run_down(&mut self, (experts, partial): (&[ExpertRows<'_>], &mut [f32])) {
        let (vnni, starts) = (self.vnni, &self.starts);
        let (hidden, factors, identity) = (&self.hidden, &self.hidden_factors, &self.identity);
        let rows = partial.len() / HIDDEN;
        let target = Shared::new(partial);
        self.pool.run((DOWN_TILES / DOWN_ITEM_TILES, &|item: Item| {
            let tiles = item.index * DOWN_ITEM_TILES..(item.index + 1) * DOWN_ITEM_TILES;
            let columns = |row: usize, tile: usize| (row * HIDDEN + tile * TILE_ROWS, TILE_ROWS);
            for (row, tile) in (0..rows).flat_map(|row| tiles.clone().map(move |tile| (row, tile)))
            {
                // SAFETY: each output column belongs to one tile and so to one item, and only one
                // reference is alive at a time within the item.
                unsafe { target.range(columns(row, tile)) }.fill(0.0);
            }

            for (group, start) in zip(experts, starts) {
                for tile in tiles.clone() {
                    let steps = &group.expert.matrices[2][tile * DOWN_BLOCKS..][..DOWN_BLOCKS];
                    for (chunk, rows) in group.rows.chunks(DOWN_TOKENS).enumerate() {
                        let first = start + chunk * DOWN_TOKENS;
                        let mut sums = [[0.0f32; TILE_ROWS]; DOWN_TOKENS];
                        run_tile((
                            vnni,
                            TileJob {
                                steps,
                                inputs: hidden,
                                tokens: &identity[first..first + rows.len()],
                                out: &mut sums[..rows.len()],
                            },
                        ));
                        for ((row, sums), factor) in zip(zip(rows, &sums), &factors[first..]) {
                            // SAFETY: as above.
                            let out = unsafe { target.range(columns(*row as usize, tile)) };
                            for (value, sum) in zip(out, sums) {
                                *value += sum * factor;
                            }
                        }
                    }
                }
            }
        }));
    }
}

/// Runs one tile on the chosen instruction set.
fn run_tile((vnni, job): (bool, TileJob<'_>)) {
    #[cfg(target_arch = "x86_64")]
    if vnni {
        // SAFETY: `PartialExecutor::new` checked for AVX-VNNI before it set this flag.
        unsafe { tiled::tile_vnni(job) };
        return;
    }

    #[cfg(not(target_arch = "x86_64"))]
    let _ = vnni;
    // SAFETY: `PartialExecutor::new` checked for the architecture's baseline variant (AVX2 and FMA, or NEON).
    unsafe { tiled::tile_base(job) };
}

/// The shape of a checkpoint matrix, for [`tile_matrix`].
#[derive(Clone, Copy, Debug)]
struct RowShape {
    /// Block scales per row.
    blocks: usize,
    /// Tiles of the matrix.
    tiles: usize,
}

/// Rearranges a matrix from row-major codes and scales to tile-major steps.
fn tile_matrix((codes, scales, shape): (&[u8], &[u8], RowShape), out: &mut [u8]) {
    let row_bytes = shape.blocks * BLOCK_BYTES;
    let (steps, _) = out.as_chunks_mut::<STEP_BYTES>();
    for (tile, steps) in (0..shape.tiles).zip(steps.chunks_exact_mut(shape.blocks)) {
        for (pair, rows) in codes[tile * TILE_ROWS * row_bytes..][..TILE_ROWS * row_bytes]
            .chunks_exact(2 * row_bytes)
            .enumerate()
        {
            let (even, odd) = rows.split_at(row_bytes);
            let blocks = zip(even.as_chunks::<8>().0, odd.as_chunks::<8>().0);
            for (step, (even, odd)) in zip(steps.iter_mut(), blocks) {
                let words = step[pair * 16..][..16].as_chunks_mut::<4>().0;
                let units = zip(even.as_chunks::<2>().0, odd.as_chunks::<2>().0);
                for (word, (even, odd)) in zip(words, units) {
                    *word = [even[0], even[1], odd[0], odd[1]];
                }
            }
        }

        let scales = &scales[tile * TILE_ROWS * shape.blocks..][..TILE_ROWS * shape.blocks];
        for (row, scales) in scales.chunks_exact(shape.blocks).enumerate() {
            for (step, scale) in zip(steps.iter_mut(), scales) {
                step[STEP_BYTES - TILE_ROWS + row] = *scale;
            }
        }
    }
}

/// Rearranges one expert's payload from the pack (gate, up and down codes, then their scales) into the
/// tile-major gate, up and down of a slot. Both are [`TILED_MATRIX_BYTES`] times 3 long.
///
/// # Errors
/// [`ExpertError::BadLength`] if either buffer has another size.
pub fn tile_payload((payload, out): (&[u8], &mut [u8])) -> Result<(), ExpertError> {
    check_len(("expert payload", payload.len()), 3 * TILED_MATRIX_BYTES)?;
    check_len(("tiled weights", out.len()), 3 * TILED_MATRIX_BYTES)?;
    let code_bytes = gravel_model::pack::EXPERT_CODES_BYTES;
    let scale_bytes = gravel_model::pack::EXPERT_SCALES_BYTES;
    let (codes, scales) = payload.split_at(3 * code_bytes);
    for (matrix, out) in out
        .as_chunks_mut::<TILED_MATRIX_BYTES>()
        .0
        .iter_mut()
        .enumerate()
    {
        let shape = if matrix == 2 {
            RowShape {
                blocks: DOWN_BLOCKS,
                tiles: DOWN_TILES,
            }
        } else {
            RowShape {
                blocks: GATE_UP_BLOCKS,
                tiles: GATE_UP_TILES,
            }
        };
        tile_matrix(
            (
                &codes[matrix * code_bytes..][..code_bytes],
                &scales[matrix * scale_bytes..][..scale_bytes],
                shape,
            ),
            out,
        );
    }

    Ok(())
}
