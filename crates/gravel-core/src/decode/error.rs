//! What ends a generation.

use crate::experts::card::CardError;
use crate::experts::peer::PeerError;
use crate::experts::placement::PlacementError;
use crate::experts::service::FailureStatus;
use crate::experts::store::StoreError;
use crate::ngram::NgramError;
use crate::ram::RamError;
use crate::vision::TowerError;
use gravel_cpu::{ChoiceError, ExpertError, PoolError, TopologyError};
use gravel_kernels::KernelError;
use gravel_kernels::moe::mailbox::Fault;
use gravel_metrics::units;
use gravel_sys::cuda::CudaError;
use gravel_sys::nvml::NvmlError;
use gravel_sys::pinned::PinError;
use std::time::Duration;

use super::plan::PlanError;

/// A failure of the decode engine. Whatever it is, the window it happened in gave no tokens.
#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    /// The configuration does not fit the card.
    #[error(transparent)]
    Plan(#[from] PlanError),
    /// The driver failed.
    #[error(transparent)]
    Cuda(#[from] CudaError),
    /// The card that is to run the model cannot be used.
    #[error(
        "cannot use card {card}: {source}. Without a usable card the model can run on the CPU alone, much more slowly: \
         --gpu none (docs/spec/cpu-mode.md)"
    )]
    NoCard {
        /// The CUDA ordinal.
        card: u32,
        /// What the driver said.
        source: CudaError,
    },
    /// The pack's weights are in a recipe that this runtime does not run (`AGENTS.md`, "A pack per platform").
    #[error("{0}")]
    WrongRecipe(String),
    /// The CPU mode failed. See `crate::cpu`.
    #[error(transparent)]
    CpuMode(#[from] crate::cpu::CpuError),
    /// A kernel refused a launch.
    #[error(transparent)]
    Kernel(#[from] KernelError),
    /// The card's free memory could not be read.
    #[error(transparent)]
    Nvml(#[from] NvmlError),
    /// The pack could not be read.
    #[error(transparent)]
    Pack(#[from] gravel_model::safetensors::Error),
    /// The experts could not be loaded into RAM.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// The machine has too little free RAM. Nothing was pinned.
    #[error(
        "too little RAM: {} for the experts and the embedding, {} for the snapshots of prefix reuse and {} that must \
         stay free, but only {} are available, {} short",
        units::bytes(*weights as u64),
        units::bytes(*snapshots as u64),
        units::bytes(*keep_free),
        units::bytes(*available),
        units::bytes((*weights as u64 + *snapshots as u64 + keep_free).saturating_sub(*available))
    )]
    NotEnoughRam {
        /// Bytes of the experts and the embedding.
        weights: usize,
        /// Bytes of the snapshots.
        snapshots: usize,
        /// Bytes that must stay available to everything else.
        keep_free: u64,
        /// What the kernel says is available.
        available: u64,
    },
    /// RAM could not be pinned.
    #[error(transparent)]
    Pin(#[from] PinError),
    /// The card's experts or their swaps failed.
    #[error(transparent)]
    Card(#[from] CardError),
    /// The experts cannot be split over the cards as configured.
    #[error(transparent)]
    Placement(#[from] PlacementError),
    /// The second card could not be set up.
    #[error("the second card: {0}")]
    Peer(#[from] PeerError),
    /// The n-gram rows of a window did not arrive.
    #[error(transparent)]
    Ngram(#[from] NgramError),
    /// The vision tower failed.
    #[error(transparent)]
    Vision(#[from] TowerError),
    /// The CPU layout is unknown.
    #[error(transparent)]
    Topology(#[from] TopologyError),
    /// The CPUs cannot be used as configured.
    #[error(transparent)]
    Cpus(#[from] ChoiceError),
    /// The RAM does not hold what is configured. Nothing was loaded.
    #[error(transparent)]
    Ram(#[from] RamError),
    /// The CPU workers could not start.
    #[error(transparent)]
    Pool(#[from] PoolError),
    /// This CPU cannot run experts.
    #[error(transparent)]
    Cpu(#[from] ExpertError),
    /// A tensor is missing from the pack, or is not what the model needs.
    #[error("tensor {name}: {reason}")]
    Tensor {
        /// The tensor.
        name: String,
        /// What is wrong.
        reason: String,
    },
    /// The CPU could not run the experts a layer asked for.
    #[error("the CPU experts of layer {layer} failed: {status:?}")]
    Experts {
        /// The layer.
        layer: usize,
        /// Why.
        status: FailureStatus,
    },
    /// The card gave up waiting for the CPU experts of a layer.
    #[error("the card gave up on the CPU experts of layer {layer}: {fault:?}")]
    Mailbox {
        /// The layer.
        layer: usize,
        /// Why.
        fault: Fault,
    },
    /// The card gave up waiting for n-gram rows.
    #[error("the card gave up waiting for n-gram rows")]
    NgramFault,
    /// The card did not finish a window in time.
    #[error("the card did not finish a window within {0:?}")]
    Stuck(Duration),
    /// A row's logits were not finite, so it has no token.
    #[error("the logits of row {row} at position {position} are not finite")]
    NotFinite {
        /// The window row.
        row: usize,
        /// Its position in the sequence.
        position: usize,
    },
    /// A window has too few or too many tokens.
    #[error("a window of {rows} tokens, outside 1 to {limit}")]
    WindowSize {
        /// The window's tokens.
        rows: usize,
        /// The most.
        limit: usize,
    },
    /// A token outside the vocabulary.
    #[error("token {0} is outside the vocabulary")]
    Token(u32),
    /// The sequence does not fit the configured context.
    #[error("{needed} tokens do not fit the context of {context}")]
    ContextFull {
        /// Tokens the sequence would have.
        needed: usize,
        /// Tokens there is room for.
        context: usize,
    },
    /// Several sequences and a drafter, which do not work together.
    #[error("drafting works with one slot only, not with {0}: use 1 slot, or no drafter")]
    DraftSlots(usize),
    /// A prompt without tokens.
    #[error("the prompt is empty")]
    EmptyPrompt,
    /// A call in the wrong order, which is a bug of the caller.
    #[error("{0}")]
    Misuse(&'static str),
    /// An earlier failure left the engine's memory unknown.
    #[error("the engine failed earlier and has to be loaded again")]
    Broken,
    /// An expert whose gate and up have different `input_scale`s, which the FP4 prompt kernels cannot take.
    #[error(
        "--prompt-fp4 needs one input_scale for gate and up of every expert, but expert {expert} of layer {layer} \
         has {gate:e} and {up:e}: use --prompt-fp4 off"
    )]
    Fp4Scales {
        /// The layer.
        layer: usize,
        /// The expert in it.
        expert: usize,
        /// Gate's `input_scale`.
        gate: f32,
        /// Up's.
        up: f32,
    },
    /// The second card did not answer some exchanges of a prompt pass in time, so the pass is wrong. Passes run without
    /// it from then on.
    #[error(
        "the second card missed the deadline in {0} exchanges of a prompt pass; prompt passes run without it from now on"
    )]
    PeerLate(usize),
}

impl DecodeError {
    /// Whether the card and the host are in order after this failure of a window, so that at most the sequences in
    /// it are lost.
    #[must_use]
    pub fn spares_the_engine(&self) -> bool {
        matches!(
            self,
            Self::Ngram(_)
                | Self::NgramFault
                | Self::Experts { .. }
                | Self::Mailbox { .. }
                | Self::PeerLate(_)
                | Self::NotFinite { .. }
                | Self::Vision(TowerError::Read(_) | TowerError::Tensor(..) | TowerError::Room(..))
        )
    }
}

/// The result of an engine operation.
pub type Result<T> = std::result::Result<T, DecodeError>;
