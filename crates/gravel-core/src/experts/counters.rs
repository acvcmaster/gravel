//! What happened to the experts, as plain numbers for the metrics. Nothing here depends on
//! `gravel-metrics`: whoever exports them takes a snapshot.

use std::time::Duration;

/// One card's slots and swaps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CardCounters {
    /// Windows finished.
    pub windows: u64,
    /// Rows of those windows.
    pub rows: u64,
    /// Expert evaluations that their routes asked for, by any tier.
    pub evaluations: u64,
    /// Copies into VRAM started, without the initial placement.
    pub copies_started: u64,
    /// Copies that reached the table.
    pub copies_landed: u64,
    /// Bytes those copies moved.
    pub copied_bytes: u64,
    /// Experts the table names now.
    pub resident: u64,
    /// Experts it may name.
    pub capacity: u64,
}

/// The CPU's share.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostCounters {
    /// Requests answered, one per layer and window with misses.
    pub requests: u64,
    /// Requests answered with a failure.
    pub failures: u64,
    /// Experts run, one per request and distinct expert.
    pub experts: u64,
    /// Expert evaluations run, one per expert and row.
    pub evaluations: u64,
    /// Time from seeing a request to its reply, summed.
    pub busy: Duration,
    /// The longest such time.
    pub slowest: Duration,
}

/// Everything about the experts at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertSnapshot {
    /// The main card.
    pub card: CardCounters,
    /// The CPU.
    pub host: HostCounters,
}

impl ExpertSnapshot {
    /// Evaluations that the main card ran: all that were routed, minus the CPU's.
    #[must_use]
    pub fn card_evaluations(&self) -> u64 {
        self.card.evaluations.saturating_sub(self.host.evaluations)
    }
}
