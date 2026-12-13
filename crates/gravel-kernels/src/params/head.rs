//! The parameter structs of the embedding and of token selection.

use super::{FieldLayout, StructLayout};

param_structs! {
    /// Embedding rows to the four streams.
    struct HeadEmbedParams {
        /// BF16 embedding, `[248320, 2048]`, in device or mapped host memory.
        table: u64 => "const unsigned short *",
        /// Token ids, `[tokens]`.
        ids: u64 => "const unsigned *",
        /// BF16 streams, `[tokens, 4, 2048]`.
        streams: u64 => "unsigned short *",
    }

    /// Selecting a token from each row of logits.
    struct HeadSampleParams {
        /// BF16 logits, `[rows, 248320]`.
        logits: u64 => "const unsigned short *",
        /// Scratch: the best entries of every chunk, `[rows, 61, 64]`.
        shortlist: u64 => "unsigned *",
        /// FP32 random numbers in `[0, 1)`, `[rows]`. Not read if the temperature is 0.
        uniforms: u64 => "const float *",
        /// Receives the token ids, `[rows]`.
        tokens: u64 => "unsigned *",
        /// Candidate ids, `[rows, candidates_per_row]`.
        candidates: u64 => "const unsigned *",
        /// Receives the candidates' FP32 probabilities, the same shape.
        probabilities: u64 => "float *",
        /// Receives what each row samples from, `[rows, 196]`, or 0. See `head::SupportLayout`.
        support: u64 => "unsigned *",
        /// Candidates of each row, at most 256, or 0.
        candidates_per_row: u32 => "unsigned",
        /// Ranks that can be sampled, 1 to 64.
        top_k: u32 => "unsigned",
        /// The temperature, or 0 for the best token.
        temperature: f32 => "float",
        /// The probability the sampled ranks must reach.
        top_p: f32 => "float",
    }

    /// How one row of a mixed window gets its token.
    struct HeadChoice {
        /// The window row.
        row: u32 => "unsigned",
        /// Ranks that can be sampled, 1 to 64.
        top_k: u32 => "unsigned",
        /// The temperature, or 0 for the best token.
        temperature: f32 => "float",
        /// The probability the sampled ranks must reach.
        top_p: f32 => "float",
    }

    /// Bringing the rows that get a token together.
    struct HeadGatherParams {
        /// The final mixer's output, BF16 `[tokens, 2048]`.
        hidden: u64 => "const unsigned short *",
        /// The chosen rows, `[rows]`.
        choices: u64 => "const HeadChoice *",
        /// Receives them, BF16 `[rows, 2048]`.
        gathered: u64 => "unsigned short *",
    }

    /// [`HeadSampleParams`] with settings for each row.
    struct HeadBatchSampleParams {
        /// The selection. Its settings are not read.
        selection: HeadSampleParams => "HeadSampleParams",
        /// The settings, `[rows]`.
        choices: u64 => "const HeadChoice *",
    }
}
