//! The embedding lookup, the output head and token selection. See `docs/spec/decode-contract.md`.
//!
//! The steps of a sampled token, in this order: divide the logits by the temperature, keep the `top_k`
//! best, keep the best of those until they hold `top_p` of their probability, renormalize, and
//! take the first whose cumulative probability exceeds the row's random number. Equal logits
//! rank by id, lowest first, so a result depends only on the logits and the random number.

use crate::dense::{Activations, DenseKernels, Linear, LinearShape, MAX_TOKENS, Output, Product};
use crate::params::head::{
    HeadBatchSampleParams, HeadChoice, HeadEmbedParams, HeadGatherParams, HeadSampleParams,
};
use crate::{KernelError, Result};
use gravel_sys::cuda::{Context, DevicePtr, Dims, Function, Module, Stream};

/// The embedding and selection kernels.
pub const HEAD_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/head.cubin"));

/// The name errors carry.
const FAMILY: &str = "head";
/// Threads of every block.
const THREADS: u32 = 256;
/// Ids of one selection.
const CHUNK: u32 = 4096;
/// The vocabulary size.
pub const VOCAB: u32 = 248_320;
/// The most ranks that can be sampled.
pub const MAX_TOP_K: u32 = 64;
/// The most candidates of a row.
pub const MAX_CANDIDATES: u32 = THREADS;
/// The token returned for a row whose best logit is not finite, or whose random number is outside
/// `[0, 1)`: a broken model or caller, which must not turn into text.
pub const INVALID_TOKEN: u32 = u32::MAX;
/// The shape of the output head.
pub const HEAD_SHAPE: LinearShape = LinearShape {
    rows: VOCAB,
    cols: 2048,
};

/// Device bytes of the logits of `rows` rows, aligned to 16 bytes.
#[must_use]
pub fn logits_bytes(rows: u32) -> usize {
    rows as usize * VOCAB as usize * 2
}

/// Device bytes of scratch that sampling `rows` rows needs, aligned to 4 bytes.
#[must_use]
pub fn scratch_bytes(rows: u32) -> usize {
    rows as usize * (VOCAB.div_ceil(CHUNK) * MAX_TOP_K) as usize * 4
}

/// How tokens are chosen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// Divides the logits. 0 always takes the best token, and then `top_k` and `top_p` change nothing.
    pub temperature: f32,
    /// Ranks to keep, 1 to [`MAX_TOP_K`]. Sampling from the whole vocabulary is not supported.
    pub top_k: u32,
    /// Probability to keep, above 0 and at most 1.
    pub top_p: f32,
}

impl Sampling {
    /// The best token.
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
    };

    /// Checks the ranges.
    ///
    /// # Errors
    ///
    /// Fails on a value outside the range its field documents.
    pub fn check(&self) -> Result<()> {
        let temperature = self.temperature.is_finite() && self.temperature >= 0.0;
        let top_k = (1..=MAX_TOP_K).contains(&self.top_k);
        let top_p = self.top_p > 0.0 && self.top_p <= 1.0;
        if temperature && top_k && top_p {
            return Ok(());
        }

        Err(invalid(format!("cannot sample with {self:?}")))
    }
}

/// Tokens whose probabilities to report, for verifying drafts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidates {
    /// Ids, `u32 [rows, per_row]`.
    pub ids: DevicePtr,
    /// Receives FP32 probabilities, `[rows, per_row]`: those the token is sampled with, after the
    /// temperature, top-k and top-p, so 0 for a token they exclude.
    pub probabilities: DevicePtr,
    /// Candidates of each row, 1 to [`MAX_CANDIDATES`].
    pub per_row: u32,
}

/// Where `head_sample` reports what a row samples from, in `u32` words. A row has [`Self::WORDS`] of them.
#[derive(Clone, Copy, Debug)]
pub struct SupportLayout;

impl SupportLayout {
    /// Ranks of a row.
    pub const RANKS: usize = MAX_TOP_K as usize;
    /// The first id. Word 0 is the number of ranks that top-k and top-p keep: 1 at temperature 0, and 0 for a row
    /// whose logits are not finite.
    pub const IDS: usize = 4;
    /// The first probability, FP32. They add up to 1 over the kept ranks and are 0 after them.
    pub const PROBABILITIES: usize = Self::IDS + Self::RANKS;
    /// The first logit, FP32.
    pub const LOGITS: usize = Self::PROBABILITIES + Self::RANKS;
    /// Words of a row.
    pub const WORDS: usize = Self::LOGITS + Self::RANKS;
}

/// Choosing a token for each row of logits.
#[derive(Clone, Copy, Debug)]
pub struct Selection {
    /// BF16 logits from [`HeadKernels::logits`].
    pub logits: DevicePtr,
    /// How to choose.
    pub sampling: Sampling,
    /// FP32 random numbers in `[0, 1)`, `[rows]`. Not read at temperature 0.
    pub uniforms: DevicePtr,
    /// Receives `u32` ids, `[rows]`, or [`INVALID_TOKEN`].
    pub tokens: DevicePtr,
    /// Candidates to report on.
    pub candidates: Option<Candidates>,
    /// Scratch of [`scratch_bytes`].
    pub scratch: DevicePtr,
    /// Rows, 1 to [`MAX_TOKENS`].
    pub rows: u32,
}

/// The rows of a mixed window that get a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choices {
    /// Which rows and how, [`HeadChoice`] `[rows]` in device memory.
    pub table: DevicePtr,
    /// The final mixer's output of the whole window, BF16 `[tokens, 2048]`.
    pub hidden: DevicePtr,
    /// Receives the chosen rows, BF16 `[rows, 2048]`, for [`HeadKernels::logits`].
    pub gathered: DevicePtr,
    /// Chosen rows, 1 to [`MAX_TOKENS`].
    pub rows: u32,
}

/// The choice of a row's token, for the table of [`Choices`].
///
/// # Errors
///
/// Fails if a setting is out of range.
pub fn choice((row, sampling): (u32, Sampling)) -> Result<HeadChoice> {
    sampling.check()?;
    Ok(HeadChoice {
        row,
        top_k: sampling.top_k,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
    })
}

/// An embedding lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lookup {
    /// The embedding in the checkpoint's layout, BF16 `[248320, 2048]`, aligned to 16 bytes, in device
    /// or mapped host memory.
    pub table: DevicePtr,
    /// Ids, `u32 [tokens]`. One outside the vocabulary gives NaN streams.
    pub ids: DevicePtr,
    /// Receives BF16 streams, `[tokens, 4, 2048]`, aligned to 16 bytes.
    pub streams: DevicePtr,
    /// Tokens, 1 to [`MAX_TOKENS`].
    pub tokens: u32,
}

/// One launch of the output head.
#[derive(Clone, Copy, Debug)]
pub struct Logits {
    /// The output head, of [`HEAD_SHAPE`] in either format.
    pub head: Linear,
    /// The final mixer's output, BF16 `[rows, 2048]`.
    pub hidden: DevicePtr,
    /// Receives BF16 logits of [`logits_bytes`].
    pub logits: DevicePtr,
    /// Rows, 1 to [`MAX_TOKENS`].
    pub rows: u32,
}

/// The embedding, head and selection kernels, loaded on one context.
#[derive(Clone, Debug)]
pub struct HeadKernels {
    /// The linear layer kernels.
    dense: DenseKernels,
    /// `head_embed`.
    embed: Function,
    /// `head_shortlist`.
    shortlist: Function,
    /// `head_sample`.
    sample: Function,
    /// `head_sample_batch`.
    sample_batch: Function,
    /// `head_gather`.
    gather: Function,
}

/// Builds an error of this family.
fn invalid(reason: String) -> KernelError {
    KernelError::Invalid {
        kernel: FAMILY,
        reason,
    }
}

/// Checks a row count.
fn check_rows(rows: u32) -> Result<()> {
    if (1..=MAX_TOKENS).contains(&rows) {
        return Ok(());
    }

    Err(invalid(format!("{rows} rows is not 1 to {MAX_TOKENS}")))
}

/// Builds launch dimensions.
fn dims(blocks: u32) -> Dims {
    Dims {
        blocks,
        threads: THREADS,
        shared_bytes: 0,
    }
}

impl HeadKernels {
    /// Loads the kernels on `context`, with linear layers already loaded on it.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects the image or a kernel is missing.
    pub fn load((context, dense): (&Context, &DenseKernels)) -> Result<Self> {
        let module = Module::load(context, HEAD_IMAGE)?;
        Ok(Self {
            dense: dense.clone(),
            embed: module.function("head_embed")?,
            shortlist: module.function("head_shortlist")?,
            sample: module.function("head_sample")?,
            sample_batch: module.function("head_sample_batch")?,
            gather: module.function("head_gather")?,
        })
    }

    /// Returns every kernel with the size of its Rust parameter struct, to check against the sizes
    /// the driver reads from the compiled image.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        vec![
            (&self.embed, size_of::<HeadEmbedParams>()),
            (&self.shortlist, size_of::<HeadSampleParams>()),
            (&self.sample, size_of::<HeadSampleParams>()),
            (&self.sample_batch, size_of::<HeadBatchSampleParams>()),
            (&self.gather, size_of::<HeadGatherParams>()),
        ]
    }

    /// Queues an embedding lookup.
    ///
    /// # Errors
    ///
    /// Fails if the token count is out of range or the driver refuses the launch.
    pub fn embed(&self, (stream, lookup): (&Stream, &Lookup)) -> Result<()> {
        check_rows(lookup.tokens)?;
        let params = HeadEmbedParams {
            table: lookup.table.0,
            ids: lookup.ids.0,
            streams: lookup.streams.0,
        };
        Ok(stream.launch((&self.embed, dims(lookup.tokens), &params))?)
    }

    /// Queues the output head.
    ///
    /// # Errors
    ///
    /// Fails if the weight is not of [`HEAD_SHAPE`], the row count is out of range or the driver
    /// refuses the launch.
    pub fn logits(&self, (stream, request): (&Stream, &Logits)) -> Result<()> {
        if request.head.shape() != HEAD_SHAPE {
            return Err(invalid(format!("head of {:?}", request.head.shape())));
        }

        let product = Product {
            weight: request.head,
            inputs: Activations::Bf16(request.hidden),
            output: Output::Bf16(request.logits),
            tokens: request.rows,
        };
        self.dense.product((stream, &product))
    }

    /// Queues token selection: two launches.
    ///
    /// # Errors
    ///
    /// Fails if the row count, the sampling settings or the candidate count is out of range, or the
    /// driver refuses a launch.
    pub fn select(&self, (stream, selection): (&Stream, &Selection)) -> Result<()> {
        self.select_and_report((stream, selection, DevicePtr::NULL))
    }

    /// Queues token selection and reports, for every row, the best [`SupportLayout::RANKS`] ids with their logits and the
    /// probabilities they are sampled with, best first. `support` is device or mapped host memory of
    /// [`SupportLayout::WORDS`] words per row, or null.
    ///
    /// # Errors
    ///
    /// As [`Self::select`].
    pub fn select_and_report(
        &self,
        (stream, selection, support): (&Stream, &Selection, DevicePtr),
    ) -> Result<()> {
        let params = HeadSampleParams {
            support: support.0,
            ..self.queue_shortlist((stream, selection))?
        };
        Ok(stream.launch((&self.sample, dims(selection.rows), &params))?)
    }

    /// Queues the copy of the chosen rows of a mixed window to one place: one launch.
    ///
    /// # Errors
    ///
    /// Fails if the row count is out of range or the driver refuses the launch.
    pub fn gather(&self, (stream, choices): (&Stream, &Choices)) -> Result<()> {
        check_rows(choices.rows)?;
        let params = HeadGatherParams {
            hidden: choices.hidden.0,
            choices: choices.table.0,
            gathered: choices.gathered.0,
        };
        Ok(stream.launch((&self.gather, dims(choices.rows), &params))?)
    }

    /// As [`Self::select`], with the settings of each row from the table of [`Choices`] instead of the
    /// selection's.
    ///
    /// # Errors
    ///
    /// As [`Self::select`].
    pub fn select_batch(
        &self,
        (stream, selection, table): (&Stream, &Selection, DevicePtr),
    ) -> Result<()> {
        let params = HeadBatchSampleParams {
            selection: self.queue_shortlist((stream, selection))?,
            choices: table.0,
        };
        Ok(stream.launch((&self.sample_batch, dims(selection.rows), &params))?)
    }

    /// Checks a selection and queues its first launch. Returns the parameters of the second, which reports nothing.
    fn queue_shortlist(
        &self,
        (stream, selection): (&Stream, &Selection),
    ) -> Result<HeadSampleParams> {
        check_rows(selection.rows)?;
        selection.sampling.check()?;
        let candidates = selection.candidates;
        if let Some(Candidates { per_row, .. }) = candidates
            && !(1..=MAX_CANDIDATES).contains(&per_row)
        {
            return Err(invalid(format!(
                "{per_row} candidates is not 1 to {MAX_CANDIDATES}"
            )));
        }

        let params = HeadSampleParams {
            logits: selection.logits.0,
            shortlist: selection.scratch.0,
            uniforms: selection.uniforms.0,
            tokens: selection.tokens.0,
            candidates: candidates.map_or(0, |set| set.ids.0),
            probabilities: candidates.map_or(0, |set| set.probabilities.0),
            support: 0,
            candidates_per_row: candidates.map_or(0, |set| set.per_row),
            top_k: selection.sampling.top_k,
            temperature: selection.sampling.temperature,
            top_p: selection.sampling.top_p,
        };
        let chunks = selection.rows * VOCAB.div_ceil(CHUNK);
        stream.launch((&self.shortlist, dims(chunks), &params))?;
        Ok(params)
    }
}

#[cfg(test)]
mod tests {
    use super::{Sampling, scratch_bytes};

    mod sampling_check {
        use super::Sampling;

        /// Whether these settings pass.
        fn check((temperature, top_k, top_p): (f32, u32, f32)) -> bool {
            let sampling = Sampling {
                temperature,
                top_k,
                top_p,
            };
            sampling.check().is_ok()
        }

        #[test]
        fn takes_the_documented_ranges() {
            assert!(Sampling::GREEDY.check().is_ok());
            assert!(check((1.0, 64, 1.0)));
            assert!(check((0.7, 20, 0.95)));
        }

        #[test]
        fn refuses_values_outside_them() {
            assert!(!check((-1.0, 20, 0.9)));
            assert!(!check((f32::NAN, 20, 0.9)));
            assert!(!check((1.0, 0, 0.9)));
            assert!(!check((1.0, 65, 0.9)));
            assert!(!check((1.0, 20, 0.0)));
            assert!(!check((1.0, 20, f32::NAN)));
        }
    }

    mod scratch_bytes_size {
        use super::scratch_bytes;

        #[test]
        fn holds_64_entries_for_each_of_61_chunks() {
            assert_eq!(scratch_bytes(2), 2 * 61 * 64 * 4);
        }
    }
}
