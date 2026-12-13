//! Bounded label sets. Every label is an enum or a clamped small integer, never free text.

use std::marker::PhantomData;

/// The largest number of GPUs the metrics can describe.
pub const MAX_GPUS: usize = 8;

/// A value or tuple of values that maps to a fixed set of label combinations.
pub trait LabelSet: Copy {
    /// The number of distinct combinations.
    const CARDINALITY: usize;

    /// The dense index of this combination, below [`Self::CARDINALITY`].
    fn index(self) -> usize;

    /// Appends the `(name, value)` pairs of the combination at `index`.
    fn pairs(index: usize, out: &mut Vec<(&'static str, &'static str)>);

    /// The GPU this combination belongs to, if it carries a GPU label.
    ///
    /// Series of a GPU that has not reported are left out of the exposition.
    fn gpu(index: usize) -> Option<usize>;
}

impl<A: LabelSet, B: LabelSet> LabelSet for (A, B) {
    const CARDINALITY: usize = A::CARDINALITY * B::CARDINALITY;

    #[inline]
    fn index(self) -> usize {
        self.0.index() * B::CARDINALITY + self.1.index()
    }

    fn pairs(index: usize, out: &mut Vec<(&'static str, &'static str)>) {
        A::pairs(index / B::CARDINALITY, out);
        B::pairs(index % B::CARDINALITY, out);
    }

    fn gpu(index: usize) -> Option<usize> {
        A::gpu(index / B::CARDINALITY).or_else(|| B::gpu(index % B::CARDINALITY))
    }
}

/// Declares a label enum and its [`LabelSet`] implementation.
macro_rules! label_enum {
    ($(#[$meta:meta])* $name:ident, $label:literal, { $($(#[$vmeta:meta])* $variant:ident => $text:literal,)+ }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum $name {
            $($(#[$vmeta])* $variant,)+
        }

        impl $name {
            /// Every value, in index order.
            pub const ALL: &'static [Self] = &[$(Self::$variant,)+];

            /// The label value as exposed.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $text,)+
                }
            }
        }

        impl LabelSet for $name {
            const CARDINALITY: usize = Self::ALL.len();

            #[inline]
            fn index(self) -> usize {
                self as usize
            }

            fn pairs(index: usize, out: &mut Vec<(&'static str, &'static str)>) {
                out.push(($label, Self::ALL[index].as_str()));
            }

            fn gpu(_index: usize) -> Option<usize> {
                None
            }
        }
    };
}

label_enum! {
    /// The API surface a request arrived on.
    Api, "api", {
        /// `POST /v1/chat/completions`.
        OpenAiChat => "openai_chat",
        /// `POST /v1/completions`.
        OpenAiCompletions => "openai_completions",
        /// `GET /v1/models`.
        OpenAiModels => "openai_models",
        /// `POST /v1/messages`.
        AnthropicMessages => "anthropic_messages",
        /// `POST /v1/messages/count_tokens`.
        AnthropicCountTokens => "anthropic_count_tokens",
        /// Anything else under `/v1/`, and connections refused at the limit.
        Other => "other",
    }
}

label_enum! {
    /// How a request ended.
    Outcome, "outcome", {
        /// Completed normally.
        Ok => "ok",
        /// Rejected as malformed or unsupported, or an unknown route.
        Invalid => "invalid",
        /// Rejected by the API key check.
        Unauthorized => "unauthorized",
        /// Refused for exceeding a size limit.
        TooLarge => "too_large",
        /// Refused because the connection limit or the backend was saturated.
        Overloaded => "overloaded",
        /// The client went away and the backend was cancelled.
        Cancelled => "cancelled",
        /// The backend or server failed.
        Error => "error",
        /// A stream ended because a tool call it had started streaming proved malformed.
        ToolCallAborted => "tool_call_aborted",
    }
}

label_enum! {
    /// What a token count measures.
    TokenKind, "kind", {
        /// Prompt tokens, including cached ones.
        Prompt => "prompt",
        /// Prompt tokens served from the prefix cache.
        CachedPrompt => "cached_prompt",
        /// Generated tokens, including reasoning.
        Completion => "completion",
        /// Generated tokens that were reasoning.
        Reasoning => "reasoning",
    }
}

label_enum! {
    /// Where the n-gram table is.
    NgramPlace, "location", {
        /// On the SSD, behind a row cache.
        Ssd => "ssd",
        /// In RAM as a whole.
        Ram => "ram",
    }
}

label_enum! {
    /// One stage of the decode and prefill pipelines.
    Stage, "stage", {
        /// Embedding and building the batch.
        Prepare => "prepare",
        /// Attention layers.
        Attention => "attention",
        /// Expert routing.
        Routing => "routing",
        /// Routed expert compute on the main card.
        ExpertsMain => "experts_main",
        /// Routed expert compute on the peer card.
        ExpertsPeer => "experts_peer",
        /// Routed expert compute in RAM.
        ExpertsRam => "experts_ram",
        /// N-gram table access.
        Ngram => "ngram",
        /// The output head.
        Head => "head",
        /// Sampling and acceptance.
        Sampling => "sampling",
        /// Running the drafter.
        Drafting => "drafting",
        /// Committing accepted tokens to the state.
        Commit => "commit",
    }
}

label_enum! {
    /// The drafter that proposed a token.
    Drafter, "drafter", {
        /// `DFlash` 2.
        Dflash2 => "dflash2",
        /// Multi-token prediction.
        Mtp => "mtp",
    }
}

label_enum! {
    /// A place where an expert can run.
    Tier, "tier", {
        /// The main card.
        Main => "main",
        /// The peer card.
        Peer => "peer",
        /// System RAM.
        Ram => "ram",
    }
}

label_enum! {
    /// What a part of the video memory holds.
    VramPurpose, "purpose", {
        /// Dense weights.
        Dense => "dense",
        /// Routed experts.
        Experts => "experts",
        /// Key-value cells.
        Kv => "kv",
        /// The drafter.
        Drafter => "drafter",
        /// Scratch and staging buffers.
        Scratch => "scratch",
    }
}

label_enum! {
    /// The direction of a transfer, seen from the GPU.
    Direction, "direction", {
        /// Towards the GPU.
        Rx => "rx",
        /// Away from the GPU.
        Tx => "tx",
    }
}

label_enum! {
    /// The result of a cache lookup.
    CacheResult, "result", {
        /// Found.
        Hit => "hit",
        /// Not found.
        Miss => "miss",
    }
}

/// Declares a label made of a small integer that is clamped to a fixed range.
macro_rules! label_int {
    ($(#[$meta:meta])* $name:ident, $label:literal, $base:literal, [$($text:literal),+ $(,)?]) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct $name(u8);

        impl $name {
            /// The label values, in index order.
            const VALUES: &'static [&'static str] = &[$($text,)+];

            /// Creates the label, clamping `value` into the range.
            #[must_use]
            #[allow(
                clippy::cast_possible_truncation,
                reason = "the range is far below 256 and the value is clamped to it"
            )]
            pub const fn new(value: usize) -> Self {
                let last = Self::VALUES.len() - 1;
                let index = value.saturating_sub($base);
                Self(if index > last { last as u8 } else { index as u8 })
            }
        }

        impl LabelSet for $name {
            const CARDINALITY: usize = Self::VALUES.len();

            #[inline]
            fn index(self) -> usize {
                usize::from(self.0)
            }

            fn pairs(index: usize, out: &mut Vec<(&'static str, &'static str)>) {
                out.push(($label, Self::VALUES[index]));
            }

            fn gpu(index: usize) -> Option<usize> {
                ($label == "gpu").then_some(index)
            }
        }
    };
}

label_int! {
    /// A GPU index. Larger indexes than [`MAX_GPUS`] share the last value.
    GpuId, "gpu", 0, ["0", "1", "2", "3", "4", "5", "6", "7"]
}

label_int! {
    /// The tokens in a draft window, 1 to 8. Other sizes are clamped to that range.
    WindowSize, "size", 1, ["1", "2", "3", "4", "5", "6", "7", "8"]
}

label_int! {
    /// The zero-based position of a token in a draft window. Later positions share the last value.
    DraftPosition, "position", 0, ["0", "1", "2", "3", "4", "5", "6", "7"]
}

/// One metric per label combination, in a flat array.
#[derive(Debug)]
pub struct Family<L, M> {
    /// The series, by [`LabelSet::index`].
    series: Box<[M]>,
    /// The label type.
    labels: PhantomData<fn(L)>,
}

impl<L: LabelSet, M> Family<L, M> {
    /// Creates a family, building each series with `make`.
    pub fn with(make: impl Fn() -> M) -> Self {
        Self {
            series: (0..L::CARDINALITY).map(|_| make()).collect(),
            labels: PhantomData,
        }
    }

    /// The series of a label combination.
    #[inline]
    pub fn get(&self, labels: L) -> &M {
        &self.series[labels.index()]
    }

    /// Every series with its dense index.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, &M)> {
        self.series.iter().enumerate()
    }
}

impl<L: LabelSet, M: Default> Default for Family<L, M> {
    fn default() -> Self {
        Self::with(M::default)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod label_set {
        use super::*;

        #[test]
        fn tuple_indexes_are_dense_and_round_trip() {
            let mut out = Vec::new();
            let index = (Api::AnthropicMessages, Outcome::Cancelled).index();
            assert!(index < <(Api, Outcome)>::CARDINALITY);
            <(Api, Outcome)>::pairs(index, &mut out);
            assert_eq!(
                out,
                [("api", "anthropic_messages"), ("outcome", "cancelled")]
            );
        }

        #[test]
        fn tuples_find_the_gpu_on_either_side() {
            let index = (GpuId::new(1), VramPurpose::Kv).index();
            assert_eq!(<(GpuId, VramPurpose)>::gpu(index), Some(1));
            let index = (VramPurpose::Kv, GpuId::new(3)).index();
            assert_eq!(<(VramPurpose, GpuId)>::gpu(index), Some(3));
            assert_eq!(Tier::gpu(0), None);
        }
    }

    mod new {
        use super::*;

        #[test]
        fn integer_labels_clamp_to_their_range() {
            assert_eq!(WindowSize::new(0).index(), 0);
            assert_eq!(WindowSize::new(1).index(), 0);
            assert_eq!(WindowSize::new(8).index(), 7);
            assert_eq!(WindowSize::new(1_000).index(), 7);
            assert_eq!(GpuId::new(usize::MAX).index(), MAX_GPUS - 1);
            assert_eq!(DraftPosition::new(0).index(), 0);
        }
    }
}
