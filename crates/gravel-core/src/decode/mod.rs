//! The decode engine: the kernels, the expert tiers and the n-gram table as one running model.
//!
//! - [`HostWeights`]: what stays in RAM, for any number of cards.
//! - [`Engine`]: one card running one sequence, window by window. [`Engine::window`] runs 1 to
//!   [`WINDOW_ROWS`] tokens, and [`Engine::commit`] then keeps a prefix of them.
//! - [`PromptSize`]: the sizes of the prompt path, which [`Engine::prompt`] runs long prompts through.
//! - [`Generation`]: a prompt and the tokens after it, one at a time.
//! - [`EngineConfig::snapshots`]: turns on prefix reuse, so that a [`Generation`] runs only the tokens that differ from
//!   the sequence before it. See `docs/spec/prefix-reuse.md`.
//! - [`MemoryPlan`]: what goes where in the card's memory.
//!
//! # Threads
//!
//! One thread loads an engine and runs its windows. It joins the CPU experts, and loading pins it to the
//! core that `decode_pool` gives the caller, so load on the thread that will decode.
//!
//! # Failures
//!
//! A window that fails gives no tokens. If the card and the host are known to be in order afterwards, only
//! the sequence is lost, and [`Engine::begin_sequence`] starts a new one. Otherwise every later call
//! returns [`DecodeError::Broken`].

mod drafting;
mod engine;
mod error;
mod generation;
mod plan;
mod prefix;
mod prompt;
mod snapshots;
mod weights;
mod window;

pub(crate) use drafting::Fed;
pub use engine::{
    Choose, Engine, EngineConfig, HostRequest, HostWeights, PromptRequest, WindowOutput,
    WindowRequest, WindowTiming, open_card, plan_card, probe_card,
};
pub use error::{DecodeError, Result};
pub use generation::{Finish, Generation, GenerationOptions};
pub use plan::{MemoryPlan, PlanError, PlanRequest};
pub use prompt::{MAX_CHUNK, PromptSize};

/// The most tokens of a window.
pub const WINDOW_ROWS: usize = 8;
