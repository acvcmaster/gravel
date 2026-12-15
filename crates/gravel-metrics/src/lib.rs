//! Lock-free counters and histograms, with console and Prometheus output.
//!
//! Every metric of `docs/plan.md` is a typed field of [`Registry`]. Label values are enums or
//! clamped small integers, so the set of series is fixed when the registry is created and an
//! observation is an index computation and one or two relaxed atomic additions. Nothing here
//! allocates or locks on the observation path.

#![forbid(unsafe_code)]

mod console;
mod exposition;
mod history;
mod labels;
mod primitives;
mod registry;
mod table;
pub mod units;

pub use console::{RequestLine, Summary, SummaryTracker, TierPlacement, format_placement};
pub use exposition::CONTENT_TYPE;
pub use history::{
    COARSE_SECONDS, FINE_SECONDS, HISTORY_STEP, History, HistoryView, KEPT_SECONDS, MOST_SERIES,
};
pub use labels::{
    Api, CacheResult, Direction, DraftPosition, Drafter, Family, GpuId, LabelSet, MAX_GPUS,
    NgramPlace, Outcome, Stage, Tier, TokenKind, VramPurpose, WindowSize,
};
pub use primitives::{Buckets, Counter, FloatGauge, Gauge, Histogram, HistogramSnapshot, buckets};
pub use registry::{
    DraftingMetrics, ExpertMetrics, GpuMetrics, GpuSnapshot, MemoryMetrics, NgramMetrics,
    PipelineMetrics, Registry, RequestMetrics,
};
pub use table::{Align, Table};
