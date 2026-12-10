//! The safe batch API of the expert forward pass: `out = down·(silu(gate·x) * (up·x))`.
//!
//! One job is one expert with one or more tokens. Dimensions are checked when an
//! [`ExpertWeights`] is built and when a job starts, so a caller needs no `unsafe`.
//!
//! The integer variants scale each token's input so its peak is `32767` and multiply it by the
//! weights with 32-bit integer accumulation, so the codes are never inflated to `f32`. See
//! [`crate::avx2`] for how rows fold to integers.
//!
//! Accuracy of the integer variants, against the `f64` reference: the input error of one output is
//! at most `sum(|row weights|) * peak(input) / 65534`, plus `f32` rounding of the accumulators. The
//! parity tests state this bound.

use crate::format::{
    Block16, DOWN_BLOCKS, DOWN_CODE_BYTES, DOWN_ROWS, DOWN_SCALE_BYTES, GATE_UP_BLOCKS,
    GATE_UP_CODE_BYTES, GATE_UP_ROWS, GATE_UP_SCALE_BYTES,
};
use crate::pool::{Item, WorkerPool};
use crate::{avx2, scalar};
use gravel_model::geometry::HIDDEN;
use std::cell::UnsafeCell;
use std::iter::zip;
use std::ops::Range;
use std::sync::{Mutex, OnceLock};

/// Rows of the gate or up matrix in one pool item when one expert is split across threads.
const SPLIT_GATE_UP_ROWS: usize = 32;
/// Rows of the down matrix in one pool item when one expert is split across threads.
const SPLIT_DOWN_ROWS: usize = 128;

/// A failure of the expert API.
#[derive(Clone, Debug, thiserror::Error, PartialEq, Eq)]
pub enum ExpertError {
    /// A tensor or buffer does not have the size its shape requires.
    #[error("{what} has {actual} elements, expected {expected}")]
    BadLength {
        /// The buffer that is wrong.
        what: &'static str,
        /// Its length.
        actual: usize,
        /// The required length.
        expected: usize,
    },
    /// A job has more tokens than its scratch was built for.
    #[error("{tokens} tokens exceed the scratch capacity of {capacity}")]
    TooManyTokens {
        /// Tokens in the job.
        tokens: usize,
        /// The capacity of the scratch.
        capacity: usize,
    },
    /// A job has no tokens.
    #[error("a job needs at least one token")]
    NoTokens,
    /// A token index or expert index is outside its table.
    #[error("{what} index {index} is outside a table of {len}")]
    BadIndex {
        /// Which index is wrong.
        what: &'static str,
        /// The index.
        index: usize,
        /// The size of the table.
        len: usize,
    },
    /// An input token, or the intermediate state of one, holds a NaN or an infinity.
    #[error("token {token} has a non-finite {stage} value")]
    NonFinite {
        /// The position of the token in the job.
        token: usize,
        /// `input` or `hidden`.
        stage: &'static str,
    },
    /// The requested kernel variant cannot run on this CPU.
    #[error("the {0:?} kernel needs CPU features this machine lacks")]
    Unsupported(KernelVariant),
}

/// One expert's checkpoint tensors, as stored, before their shapes are checked.
#[derive(Clone, Copy)]
pub struct ExpertParts<'a> {
    /// `gate_proj.weight`, `[512, 1024]`.
    pub gate_codes: &'a [u8],
    /// `gate_proj.weight_scale`, `[512, 128]`.
    pub gate_scales: &'a [u8],
    /// `gate_proj.weight_scale_2`.
    pub gate_global: f32,
    /// `up_proj.weight`, `[512, 1024]`.
    pub up_codes: &'a [u8],
    /// `up_proj.weight_scale`, `[512, 128]`.
    pub up_scales: &'a [u8],
    /// `up_proj.weight_scale_2`.
    pub up_global: f32,
    /// `down_proj.weight`, `[2048, 256]`.
    pub down_codes: &'a [u8],
    /// `down_proj.weight_scale`, `[2048, 32]`.
    pub down_scales: &'a [u8],
    /// `down_proj.weight_scale_2`.
    pub down_global: f32,
}

/// An expert whose tensor shapes have been checked.
#[derive(Clone, Copy)]
pub struct ExpertWeights<'a> {
    /// The checked tensors.
    parts: ExpertParts<'a>,
}

impl<'a> ExpertWeights<'a> {
    /// Checks the size of every tensor.
    ///
    /// # Errors
    /// [`ExpertError::BadLength`] names the first tensor of the wrong size.
    pub fn new(parts: ExpertParts<'a>) -> Result<Self, ExpertError> {
        check_len(("gate codes", parts.gate_codes.len()), GATE_UP_CODE_BYTES)?;
        check_len(
            ("gate scales", parts.gate_scales.len()),
            GATE_UP_SCALE_BYTES,
        )?;
        check_len(("up codes", parts.up_codes.len()), GATE_UP_CODE_BYTES)?;
        check_len(("up scales", parts.up_scales.len()), GATE_UP_SCALE_BYTES)?;
        check_len(("down codes", parts.down_codes.len()), DOWN_CODE_BYTES)?;
        check_len(("down scales", parts.down_scales.len()), DOWN_SCALE_BYTES)?;
        Ok(Self { parts })
    }
}

/// Returns [`ExpertError::BadLength`] unless a length is the expected one.
pub(crate) fn check_len(
    (what, actual): (&'static str, usize),
    expected: usize,
) -> Result<(), ExpertError> {
    if actual != expected {
        return Err(ExpertError::BadLength {
            what,
            actual,
            expected,
        });
    }

    Ok(())
}

/// A matrix of input activations, `[tokens, 2048]` in token order.
#[derive(Clone, Copy)]
pub enum TokenInputs<'a> {
    /// `f32` activations.
    F32(&'a [f32]),
    /// FP16 activations, as their bit patterns.
    F16(&'a [u16]),
    /// BF16 activations, as their bit patterns.
    Bf16(&'a [u16]),
}

impl TokenInputs<'_> {
    /// Number of tokens in the matrix.
    pub(crate) fn tokens(&self) -> Result<usize, ExpertError> {
        let len = match self {
            TokenInputs::F32(values) => values.len(),
            TokenInputs::F16(values) | TokenInputs::Bf16(values) => values.len(),
        };
        if len % HIDDEN != 0 {
            return Err(ExpertError::BadLength {
                what: "token inputs",
                actual: len,
                expected: (len / HIDDEN + 1) * HIDDEN,
            });
        }

        Ok(len / HIDDEN)
    }
}

/// The kernels that exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelVariant {
    /// The per-weight `f64` reference.
    Scalar,
    /// AVX2 and FMA, with each row inflated to `f32` weights. The benchmark baseline.
    Avx2Float,
    /// AVX2 and FMA, integer accumulation through `vpmaddwd` and `vpaddd`.
    Avx2,
    /// As [`KernelVariant::Avx2`], accumulating through the `vpdpwssd` of AVX-VNNI.
    AvxVnni,
}

/// A variant that is known to run on this CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kernel {
    /// The variant. A value of this type only exists if the CPU supports it.
    variant: KernelVariant,
}

impl Kernel {
    /// The production variant for this CPU, detected once and then cached.
    ///
    /// This is [`KernelVariant::Avx2`] even on a CPU with AVX-VNNI. On an i9-12900KS the VNNI path
    /// is equal for one token, which runs the same code, and about 1 to 5% slower for more. Choose it
    /// with [`Self::with_variant`].
    #[must_use]
    pub fn detect() -> Self {
        /// The cached result of the first detection.
        static DETECTED: OnceLock<Kernel> = OnceLock::new();
        *DETECTED.get_or_init(|| {
            let variant = if avx2_supported() {
                KernelVariant::Avx2
            } else {
                KernelVariant::Scalar
            };
            Self { variant }
        })
    }

    /// A specific variant, for parity tests and benchmarks.
    ///
    /// # Errors
    /// [`ExpertError::Unsupported`] if this CPU cannot run it.
    pub fn with_variant(variant: KernelVariant) -> Result<Self, ExpertError> {
        let supported = match variant {
            KernelVariant::Scalar => true,
            KernelVariant::Avx2Float | KernelVariant::Avx2 => avx2_supported(),
            KernelVariant::AvxVnni => avx2_supported() && vnni_supported(),
        };
        if !supported {
            return Err(ExpertError::Unsupported(variant));
        }

        Ok(Self { variant })
    }

    /// The variant this kernel runs.
    #[must_use]
    pub fn variant(self) -> KernelVariant {
        self.variant
    }

    /// Runs one expert for all of its tokens on the calling thread.
    ///
    /// `job.out` receives `[tokens, 2048]` in token order.
    ///
    /// # Errors
    /// A shape problem or a non-finite value, as an [`ExpertError`]. The output is then
    /// unspecified.
    pub fn forward(self, job: ExpertJob<'_>) -> Result<(), ExpertError> {
        let ExpertJob {
            weights,
            inputs,
            tokens,
            out,
            scratch,
        } = job;
        let count = check_job((inputs, tokens), (out.len(), scratch.capacity))?;
        self.load_inputs((inputs, tokens, &mut *scratch))?;
        scratch.set_gate_up_factors((weights, count));
        let gate_rows = 0..GATE_UP_ROWS;
        self.matvec::<GATE_UP_BLOCKS>(scratch.gate_up_job((weights, Pass::Gate, gate_rows, count)));
        let up_rows = 0..GATE_UP_ROWS;
        self.matvec::<GATE_UP_BLOCKS>(scratch.gate_up_job((weights, Pass::Up, up_rows, count)));
        self.finish_hidden((&mut *scratch, weights, count))?;
        let target = match count {
            1 => &mut *out,
            _ => &mut scratch.down_rows[..count * DOWN_ROWS],
        };
        self.matvec::<DOWN_BLOCKS>(MatVec {
            codes: weights.parts.down_codes,
            scales: weights.parts.down_scales,
            ints: &scratch.hidden_ints[..count * DOWN_BLOCKS],
            floats: &scratch.hidden_floats[..count * GATE_UP_ROWS],
            factors: &scratch.down_factors[..count],
            out: target,
        });
        if count > 1 {
            rows_to_tokens((&scratch.down_rows[..count * DOWN_ROWS], count), out);
        }

        Ok(())
    }

    /// Prepares the integer or float form of every input token.
    fn load_inputs(
        self,
        (inputs, picks, scratch): (TokenInputs<'_>, Option<&[u32]>, &mut ExpertScratch),
    ) -> Result<(), ExpertError> {
        let count = picks.map_or(inputs.tokens()?, <[u32]>::len);
        for position in 0..count {
            let token = picks.map_or(position, |picked| picked[position] as usize);
            let columns = token * HIDDEN..(token + 1) * HIDDEN;
            let floats = &mut scratch.input_floats[position * HIDDEN..(position + 1) * HIDDEN];
            let source: &[f32] = match inputs {
                TokenInputs::F32(values) if self.is_integer() => &values[columns],
                TokenInputs::F32(values) => {
                    floats.copy_from_slice(&values[columns]);
                    floats
                }
                TokenInputs::F16(values) => {
                    self.convert_halves((&values[columns], &mut *floats));
                    floats
                }
                TokenInputs::Bf16(values) => {
                    for (value, bits) in zip(floats.iter_mut(), &values[columns]) {
                        *value = f32::from_bits(u32::from(*bits) << 16);
                    }

                    floats
                }
            };
            let ints = &mut scratch.input_ints[position * GATE_UP_BLOCKS..][..GATE_UP_BLOCKS];
            scratch.input_factors[position] =
                self.prepare_vector((source, ints))
                    .ok_or(ExpertError::NonFinite {
                        token: position,
                        stage: "input",
                    })?;
        }

        Ok(())
    }

    /// Checks one vector and quantizes it if this variant uses integers. Returns the factor that
    /// brings a result back to the vector's scale, or `None` if a value is not finite.
    fn prepare_vector(self, (values, ints): (&[f32], &mut [Block16])) -> Option<f32> {
        match self.variant {
            KernelVariant::Scalar => values.iter().all(|value| value.is_finite()).then_some(1.0),
            // SAFETY: a `Kernel` of this variant only exists if AVX2 and FMA were detected.
            KernelVariant::Avx2Float => unsafe { avx2::all_finite(values) }.then_some(1.0),
            // SAFETY: a `Kernel` of these variants only exists if AVX2 and FMA were detected.
            KernelVariant::Avx2 | KernelVariant::AvxVnni => unsafe {
                avx2::quantize((values, ints))
            },
        }
    }

    /// True if this variant works on quantized vectors.
    fn is_integer(self) -> bool {
        matches!(self.variant, KernelVariant::Avx2 | KernelVariant::AvxVnni)
    }

    /// Converts FP16 bit patterns to `f32`.
    fn convert_halves(self, (source, out): (&[u16], &mut [f32])) {
        if self.variant == KernelVariant::Scalar {
            for (half, value) in zip(source, out) {
                *value = scalar::half_to_f32(*half);
            }

            return;
        }

        // SAFETY: a `Kernel` of the remaining variants only exists if F16C was detected.
        unsafe { avx2::halves_to_f32((source, out)) };
    }

    /// Computes the hidden values and prepares them as the input of the down matrix.
    fn finish_hidden(
        self,
        (scratch, weights, count): (&mut ExpertScratch, &ExpertWeights<'_>, usize),
    ) -> Result<(), ExpertError> {
        let len = count * GATE_UP_ROWS;
        let job = Hidden {
            gate: &scratch.gate[..len],
            up: &scratch.up[..len],
            out: &mut scratch.hidden_rows[..len],
        };
        match self.variant {
            KernelVariant::Scalar => scalar::hidden(job),
            // SAFETY: a `Kernel` of the remaining variants only exists if AVX2 and FMA were detected.
            _ => unsafe { avx2::hidden(job) },
        }

        let rows = &scratch.hidden_rows[..len];
        for position in 0..count {
            let column = &mut scratch.hidden_floats[position * GATE_UP_ROWS..][..GATE_UP_ROWS];
            for (value, row) in zip(column.iter_mut(), rows.chunks_exact(count)) {
                *value = row[position];
            }

            let ints = &mut scratch.hidden_ints[position * DOWN_BLOCKS..][..DOWN_BLOCKS];
            let factor = self
                .prepare_vector((column, ints))
                .ok_or(ExpertError::NonFinite {
                    token: position,
                    stage: "hidden",
                })?;
            scratch.down_factors[position] = factor * weights.parts.down_global;
        }

        Ok(())
    }

    /// Runs one matrix for some rows in this variant.
    fn matvec<const BLOCKS: usize>(self, job: MatVec<'_>) {
        match self.variant {
            KernelVariant::Scalar => scalar::matvec::<BLOCKS>(job),
            // SAFETY: a `Kernel` of this variant only exists if AVX2 and FMA were detected.
            KernelVariant::Avx2Float => unsafe { avx2::matvec_float::<BLOCKS>(job) },
            // SAFETY: a `Kernel` of this variant only exists if AVX2 and FMA were detected.
            KernelVariant::Avx2 => unsafe { avx2::matvec_avx2::<BLOCKS>(job) },
            // SAFETY: a `Kernel` of this variant only exists if AVX-VNNI was detected too.
            KernelVariant::AvxVnni => unsafe { avx2::matvec_vnni::<BLOCKS>(job) },
        }
    }
}

/// True if the AVX2 kernels can run.
fn avx2_supported() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
}

/// True if AVX-VNNI can run.
fn vnni_supported() -> bool {
    std::arch::is_x86_feature_detected!("avxvnni")
}

/// Checks a job's tokens and buffers, and returns its token count.
fn check_job(
    (inputs, picks): (TokenInputs<'_>, Option<&[u32]>),
    (out_len, capacity): (usize, usize),
) -> Result<usize, ExpertError> {
    let available = inputs.tokens()?;
    let count = picks.map_or(available, <[u32]>::len);
    if count == 0 {
        return Err(ExpertError::NoTokens);
    }

    if count > capacity {
        return Err(ExpertError::TooManyTokens {
            tokens: count,
            capacity,
        });
    }

    for token in picks.unwrap_or_default() {
        if *token as usize >= available {
            return Err(ExpertError::BadIndex {
                what: "token",
                index: *token as usize,
                len: available,
            });
        }
    }

    check_len(("output", out_len), count * HIDDEN)?;
    Ok(count)
}

/// Rewrites `[rows, tokens]` as `[tokens, rows]`.
fn rows_to_tokens((rows, tokens): (&[f32], usize), out: &mut [f32]) {
    for (position, column) in out.as_chunks_mut::<HIDDEN>().0.iter_mut().enumerate() {
        for (value, row) in zip(column, rows.chunks_exact(tokens)) {
            *value = row[position];
        }
    }
}

/// One matrix times every token's vector, into `out[row][token]`.
pub(crate) struct MatVec<'a> {
    /// The codes of the rows to compute.
    pub codes: &'a [u8],
    /// The scales of the rows to compute.
    pub scales: &'a [u8],
    /// The quantized inputs, `[tokens, blocks]`, for the integer variants.
    pub ints: &'a [Block16],
    /// The inputs, `[tokens, columns]`, for the other variants.
    pub floats: &'a [f32],
    /// The factor of each token's result, which also sets the token count.
    pub factors: &'a [f32],
    /// The output, `[rows, tokens]`.
    pub out: &'a mut [f32],
}

/// `silu(gate) * up`, element by element.
pub(crate) struct Hidden<'a> {
    /// The gate results.
    pub gate: &'a [f32],
    /// The up results.
    pub up: &'a [f32],
    /// The hidden values.
    pub out: &'a mut [f32],
}

/// The first two matrices of an expert.
#[derive(Clone, Copy)]
enum Pass {
    /// `gate_proj`.
    Gate,
    /// `up_proj`.
    Up,
}

/// One expert for a set of tokens, on the calling thread.
pub struct ExpertJob<'a> {
    /// The expert.
    pub weights: &'a ExpertWeights<'a>,
    /// The activation matrix.
    pub inputs: TokenInputs<'a>,
    /// The tokens of `inputs` routed to this expert, or `None` for all of them.
    pub tokens: Option<&'a [u32]>,
    /// The output, `[tokens, 2048]`.
    pub out: &'a mut [f32],
    /// Working memory.
    pub scratch: &'a mut ExpertScratch,
}

/// Working memory of one thread, with a capacity in tokens. Nothing allocates after it is built.
pub struct ExpertScratch {
    /// Tokens this scratch can hold.
    capacity: usize,
    /// Quantized inputs, `[tokens, 128 blocks]`.
    input_ints: Vec<Block16>,
    /// Float inputs, `[tokens, 2048]`.
    input_floats: Vec<f32>,
    /// The factor undoing each input's quantization.
    input_factors: Vec<f32>,
    /// The full factor of each token's gate results.
    gate_factors: Vec<f32>,
    /// The full factor of each token's up results.
    up_factors: Vec<f32>,
    /// The full factor of each token's down results.
    down_factors: Vec<f32>,
    /// Gate results, `[512, tokens]`.
    gate: Vec<f32>,
    /// Up results, `[512, tokens]`.
    up: Vec<f32>,
    /// Hidden values, `[512, tokens]`.
    hidden_rows: Vec<f32>,
    /// Hidden values, `[tokens, 512]`.
    hidden_floats: Vec<f32>,
    /// Quantized hidden values, `[tokens, 32 blocks]`.
    hidden_ints: Vec<Block16>,
    /// Down results, `[2048, tokens]`, when there is more than one token.
    down_rows: Vec<f32>,
}

impl ExpertScratch {
    /// Allocates working memory for up to `capacity` tokens per expert.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let empty_block = Block16([0; 16]);
        Self {
            capacity,
            input_ints: vec![empty_block; capacity * GATE_UP_BLOCKS],
            input_floats: vec![0.0; capacity * HIDDEN],
            input_factors: vec![0.0; capacity],
            gate_factors: vec![0.0; capacity],
            up_factors: vec![0.0; capacity],
            down_factors: vec![0.0; capacity],
            gate: vec![0.0; capacity * GATE_UP_ROWS],
            up: vec![0.0; capacity * GATE_UP_ROWS],
            hidden_rows: vec![0.0; capacity * GATE_UP_ROWS],
            hidden_floats: vec![0.0; capacity * GATE_UP_ROWS],
            hidden_ints: vec![empty_block; capacity * DOWN_BLOCKS],
            down_rows: vec![0.0; capacity * DOWN_ROWS],
        }
    }

    /// Sets the factors of the gate and up passes from the input factors.
    fn set_gate_up_factors(&mut self, (weights, count): (&ExpertWeights<'_>, usize)) {
        for position in 0..count {
            let input = self.input_factors[position];
            self.gate_factors[position] = input * weights.parts.gate_global;
            self.up_factors[position] = input * weights.parts.up_global;
        }
    }

    /// Builds the job of a range of rows of the gate or up matrix, on this thread.
    fn gate_up_job<'a>(
        &'a mut self,
        (weights, pass, rows, count): (&ExpertWeights<'a>, Pass, Range<usize>, usize),
    ) -> MatVec<'a> {
        let parts = weights.parts;
        let (codes, scales, factors, out) = match pass {
            Pass::Gate => (
                parts.gate_codes,
                parts.gate_scales,
                &self.gate_factors,
                &mut self.gate,
            ),
            Pass::Up => (
                parts.up_codes,
                parts.up_scales,
                &self.up_factors,
                &mut self.up,
            ),
        };
        MatVec {
            codes: &codes[rows.start * GATE_UP_BLOCKS * 8..rows.end * GATE_UP_BLOCKS * 8],
            scales: &scales[rows.start * GATE_UP_BLOCKS..rows.end * GATE_UP_BLOCKS],
            ints: &self.input_ints[..count * GATE_UP_BLOCKS],
            floats: &self.input_floats[..count * HIDDEN],
            factors: &factors[..count],
            out: &mut out[rows.start * count..rows.end * count],
        }
    }
}

/// A mutable slice that pool items write to at positions proven disjoint by their callers.
struct SharedSlice {
    /// The first element.
    start: *mut f32,
    /// The number of elements.
    len: usize,
}

// SAFETY: the pointer is only dereferenced through `range`, whose callers keep ranges disjoint
// and within the lifetime of the borrow the slice was built from.
unsafe impl Sync for SharedSlice {}

impl SharedSlice {
    /// Wraps a slice. The slice must outlive every use of the result.
    fn new(slice: &mut [f32]) -> Self {
        Self {
            start: slice.as_mut_ptr(),
            len: slice.len(),
        }
    }

    /// A part of the slice.
    ///
    /// # Safety
    /// No other live reference may overlap `range`, and the source slice must still be borrowed.
    #[allow(
        clippy::mut_from_ref,
        reason = "exclusivity comes from the caller's disjoint ranges"
    )]
    unsafe fn range(&self, range: Range<usize>) -> &mut [f32] {
        assert!(range.start <= range.end && range.end <= self.len);
        // SAFETY: the range is in bounds of the allocation, checked above.
        let start = unsafe { self.start.add(range.start) };
        // SAFETY: the range is in bounds, and exclusive by this function's contract.
        unsafe { std::slice::from_raw_parts_mut(start, range.len()) }
    }
}

/// A per-worker scratch, used only by the worker whose index it has.
struct ScratchCell(UnsafeCell<ExpertScratch>);

// SAFETY: `Item::worker` is unique among running threads, and each cell is only accessed by the
// worker of its index, so no two threads touch a cell at once.
unsafe impl Sync for ScratchCell {}

/// One expert and the tokens routed to it in a layer.
#[derive(Clone, Copy)]
pub struct ExpertTask<'a> {
    /// The index of the expert in [`LayerJob::weights`].
    pub expert: u32,
    /// The tokens of [`LayerJob::inputs`] routed to it.
    pub tokens: &'a [u32],
}

/// The CPU experts of one layer, spread over the pool with one expert per item.
pub struct LayerJob<'a> {
    /// The experts the tasks refer to.
    pub weights: &'a [ExpertWeights<'a>],
    /// The activation matrix of the layer.
    pub inputs: TokenInputs<'a>,
    /// The tasks.
    pub tasks: &'a [ExpertTask<'a>],
    /// The outputs: `[tokens, 2048]` for each task in order, one after the other.
    pub out: &'a mut [f32],
}

/// One expert with its rows spread over the pool, for when experts are fewer than threads.
pub struct SplitJob<'a> {
    /// The expert.
    pub weights: &'a ExpertWeights<'a>,
    /// The activation matrix.
    pub inputs: TokenInputs<'a>,
    /// The tokens of `inputs` to run, or `None` for all of them.
    pub tokens: Option<&'a [u32]>,
    /// The output, `[tokens, 2048]`.
    pub out: &'a mut [f32],
}

/// The pool, the chosen kernel and one scratch per thread.
pub struct Executor {
    /// The worker pool.
    pool: WorkerPool,
    /// The kernel.
    kernel: Kernel,
    /// One scratch per pool thread, the caller's first.
    scratches: Vec<ScratchCell>,
    /// Where each task's output starts, reused across layers.
    offsets: Vec<usize>,
}

impl Executor {
    /// Builds the per-thread working memory for up to `capacity` tokens per expert.
    #[must_use]
    pub fn new((pool, kernel): (WorkerPool, Kernel), capacity: usize) -> Self {
        let scratches = (0..pool.threads())
            .map(|_| ScratchCell(UnsafeCell::new(ExpertScratch::new(capacity))))
            .collect();
        Self {
            pool,
            kernel,
            scratches,
            offsets: Vec::new(),
        }
    }

    /// Threads taking part in the work, including the caller.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// The kernel in use.
    #[must_use]
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// The pool, for work other than experts.
    pub fn pool_mut(&mut self) -> &mut WorkerPool {
        &mut self.pool
    }

    /// Runs a layer's experts. The caller joins the work. With fewer experts than threads, each
    /// expert's rows spread over the pool in turn, so no thread idles. Otherwise each expert is one
    /// pool item: in A-B-B-A runs with as many experts as threads and 8 tokens each, splitting took
    /// about 15 to 20% longer on 4 P-cores and on 16 P-core threads.
    ///
    /// # Errors
    /// A shape or index problem found before anything runs, or the first non-finite value met.
    pub fn run_layer(&mut self, job: LayerJob<'_>) -> Result<(), ExpertError> {
        let LayerJob {
            weights,
            inputs,
            tasks,
            out,
        } = job;
        self.offsets.clear();
        let mut total = 0;
        for task in tasks {
            if task.expert as usize >= weights.len() {
                return Err(ExpertError::BadIndex {
                    what: "expert",
                    index: task.expert as usize,
                    len: weights.len(),
                });
            }

            self.offsets.push(total);
            total += task.tokens.len() * HIDDEN;
        }

        check_len(("layer output", out.len()), total)?;
        if tasks.len() < self.pool.threads() {
            let mut rest = out;
            for task in tasks {
                let (first, others) = rest.split_at_mut(task.tokens.len() * HIDDEN);
                self.run_split(SplitJob {
                    weights: &weights[task.expert as usize],
                    inputs,
                    tokens: Some(task.tokens),
                    out: first,
                })?;
                rest = others;
            }

            return Ok(());
        }

        let shared = SharedSlice::new(out);
        let failure: Mutex<Option<ExpertError>> = Mutex::new(None);
        let (kernel, scratches, offsets) = (self.kernel, &self.scratches, &self.offsets);
        self.pool.run((tasks.len(), &|item: Item| {
            let task = &tasks[item.index];
            let start = offsets[item.index];
            // SAFETY: tasks' output ranges follow one another without overlap, and each item is
            // run once. `out` stays borrowed until `run` returns, after every item has finished.
            let out = unsafe { shared.range(start..start + task.tokens.len() * HIDDEN) };
            // SAFETY: only the thread with this worker index touches this cell, and the pool gives
            // each running thread a distinct index.
            let scratch = unsafe { &mut *scratches[item.worker].0.get() };
            let result = kernel.forward(ExpertJob {
                weights: &weights[task.expert as usize],
                inputs,
                tokens: Some(task.tokens),
                out,
                scratch,
            });
            if let Err(error) = result
                && let Ok(mut slot) = failure.lock()
            {
                slot.get_or_insert(error);
            }
        }));
        match failure.into_inner() {
            Ok(Some(error)) => Err(error),
            _ => Ok(()),
        }
    }

    /// Runs one expert with its rows spread over the pool. The caller joins the work.
    ///
    /// # Errors
    /// A shape problem found before anything runs, or a non-finite value.
    pub fn run_split(&mut self, job: SplitJob<'_>) -> Result<(), ExpertError> {
        let SplitJob {
            weights,
            inputs,
            tokens,
            out,
        } = job;
        let kernel = self.kernel;
        let scratch = self.scratches[0].0.get_mut();
        let count = check_job((inputs, tokens), (out.len(), scratch.capacity))?;
        kernel.load_inputs((inputs, tokens, &mut *scratch))?;
        scratch.set_gate_up_factors((weights, count));
        let chunks = GATE_UP_ROWS / SPLIT_GATE_UP_ROWS;
        {
            let ExpertScratch {
                input_ints,
                input_floats,
                gate_factors,
                up_factors,
                gate,
                up,
                ..
            } = &mut *scratch;
            let gate = SharedSlice::new(gate);
            let up = SharedSlice::new(up);
            let parts = weights.parts;
            self.pool.run((chunks * 2, &|item: Item| {
                let chunk = item.index % chunks;
                let (codes, scales, factors, target) = if item.index < chunks {
                    (parts.gate_codes, parts.gate_scales, &*gate_factors, &gate)
                } else {
                    (parts.up_codes, parts.up_scales, &*up_factors, &up)
                };
                let rows = chunk * SPLIT_GATE_UP_ROWS..(chunk + 1) * SPLIT_GATE_UP_ROWS;
                kernel.matvec::<GATE_UP_BLOCKS>(MatVec {
                    codes: &codes[rows.start * GATE_UP_BLOCKS * 8..rows.end * GATE_UP_BLOCKS * 8],
                    scales: &scales[rows.start * GATE_UP_BLOCKS..rows.end * GATE_UP_BLOCKS],
                    ints: &input_ints[..count * GATE_UP_BLOCKS],
                    floats: &input_floats[..count * HIDDEN],
                    factors: &factors[..count],
                    // SAFETY: each item owns a distinct row range of a distinct pass, and the
                    // buffers stay borrowed until `run` returns.
                    out: unsafe { target.range(rows.start * count..rows.end * count) },
                });
            }));
        }

        kernel.finish_hidden((&mut *scratch, weights, count))?;
        let ExpertScratch {
            hidden_ints,
            hidden_floats,
            down_factors,
            down_rows,
            ..
        } = &mut *scratch;
        let target: &mut [f32] = match count {
            1 => &mut *out,
            _ => &mut down_rows[..count * DOWN_ROWS],
        };
        let shared = SharedSlice::new(target);
        let parts = weights.parts;
        self.pool.run((DOWN_ROWS / SPLIT_DOWN_ROWS, &|item: Item| {
            let rows = item.index * SPLIT_DOWN_ROWS..(item.index + 1) * SPLIT_DOWN_ROWS;
            kernel.matvec::<DOWN_BLOCKS>(MatVec {
                codes: &parts.down_codes[rows.start * DOWN_BLOCKS * 8..rows.end * DOWN_BLOCKS * 8],
                scales: &parts.down_scales[rows.start * DOWN_BLOCKS..rows.end * DOWN_BLOCKS],
                ints: &hidden_ints[..count * DOWN_BLOCKS],
                floats: &hidden_floats[..count * GATE_UP_ROWS],
                factors: &down_factors[..count],
                // SAFETY: each item owns a distinct row range, and the buffer stays borrowed until
                // `run` returns.
                out: unsafe { shared.range(rows.start * count..rows.end * count) },
            });
        }));
        if count > 1 {
            rows_to_tokens((&down_rows[..count * DOWN_ROWS], count), out);
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{ExpertError, ExpertParts, ExpertWeights, HIDDEN, TokenInputs, check_job};

    mod expert_weights_new {
        use super::{ExpertError, ExpertParts, ExpertWeights};

        #[test]
        fn names_the_tensor_with_the_wrong_length() {
            let gate = vec![0; 512 * 1024];
            let scales = vec![0; 512 * 128];
            let result = ExpertWeights::new(ExpertParts {
                gate_codes: &gate,
                gate_scales: &scales,
                gate_global: 1.0,
                up_codes: &gate[1..],
                up_scales: &scales,
                up_global: 1.0,
                down_codes: &[],
                down_scales: &[],
                down_global: 1.0,
            });
            assert!(matches!(
                result,
                Err(ExpertError::BadLength {
                    what: "up codes",
                    ..
                })
            ));
        }
    }

    mod check_job_shapes {
        use super::{ExpertError, HIDDEN, TokenInputs, check_job};

        #[test]
        fn rejects_inputs_that_are_not_whole_tokens() {
            let inputs = vec![0.0; HIDDEN + 1];
            let result = check_job((TokenInputs::F32(&inputs), None), (HIDDEN, 4));
            assert!(matches!(result, Err(ExpertError::BadLength { .. })));
        }

        #[test]
        fn rejects_a_token_outside_the_inputs() {
            let inputs = vec![0.0; HIDDEN];
            let picks = [1];
            let result = check_job((TokenInputs::F32(&inputs), Some(&picks)), (HIDDEN, 4));
            assert!(matches!(result, Err(ExpertError::BadIndex { .. })));
        }

        #[test]
        fn rejects_more_tokens_than_the_scratch_holds() {
            let inputs = vec![0.0; HIDDEN * 2];
            let result = check_job((TokenInputs::F32(&inputs), None), (HIDDEN * 2, 1));
            assert_eq!(
                result,
                Err(ExpertError::TooManyTokens {
                    tokens: 2,
                    capacity: 1
                })
            );
        }

        #[test]
        fn rejects_no_tokens_and_a_short_output() {
            let inputs = vec![0.0; HIDDEN];
            let empty: [u32; 0] = [];
            let none = check_job((TokenInputs::F32(&inputs), Some(&empty)), (0, 4));
            assert_eq!(none, Err(ExpertError::NoTokens));
            let short = check_job((TokenInputs::F32(&inputs), None), (HIDDEN - 1, 4));
            assert!(matches!(short, Err(ExpertError::BadLength { .. })));
        }
    }
}
