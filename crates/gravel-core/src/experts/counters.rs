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
    /// Those of experts that had been copied at most 200 windows before, and evicted since.
    pub copies_repeated: u64,
    /// Copies started because a window was predicted to use them, before it ran. Counted in `copies_started` too.
    pub copies_predicted: u64,
    /// Those of them whose window used the expert.
    pub copies_predicted_used: u64,
    /// Records of the router ahead that the swap thread read, one per layer but the last and window.
    pub ahead_records: u64,
    /// Experts that those listed, that were neither on the card nor on their way, and that were hotter than the coldest
    /// resident when the window began.
    pub ahead_wanted: u64,
    /// Those of them whose copy could not land before their layer planned.
    pub ahead_late: u64,
    /// Those of them for which no slot was free.
    pub ahead_no_slot: u64,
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

/// The second card's share.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PeerCounters {
    /// Its slots and swaps.
    pub card: CardCounters,
    /// Evaluations that it ran in time.
    pub evaluations: u64,
    /// Evaluations that it was given and that the CPU ran, because it was late. The CPU counts them too.
    pub late_evaluations: u64,
    /// Layers of windows that had work for it.
    pub exchanges: u64,
    /// Those of them in which it missed the deadline.
    pub deadline_misses: u64,
    /// From the main card's doorbell until it saw the reply, summed over the exchanges in time. It includes the main
    /// card's own experts, which run meanwhile.
    pub round_trips: Duration,
    /// The longest of them.
    pub slowest: Duration,
    /// The part of them that the main card spent waiting.
    pub waited: Duration,
    /// On the peer, from seeing a doorbell to the reply.
    pub busy: Duration,
    /// Whether it failed and is not used any more.
    pub is_lost: bool,
    /// Prompt passes that gave it the rows of its experts.
    pub passes: u64,
    /// Their exchanges, one per layer and chunk, also those without work for it.
    pub pass_exchanges: u64,
    /// Those of them in which it missed the deadline, which made their pass fail.
    pub pass_misses: u64,
}

/// Everything about the experts at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertSnapshot {
    /// The main card.
    pub card: CardCounters,
    /// The CPU.
    pub host: HostCounters,
    /// The second card, if there is one.
    pub peer: Option<PeerCounters>,
    /// The cache of experts in RAM and its reads from the SSD, if not all experts are in RAM.
    pub ram: Option<super::cache::CacheCounters>,
}

impl ExpertSnapshot {
    /// Evaluations that the main card ran: all that were routed, minus those of the CPU and the peer.
    #[must_use]
    pub fn card_evaluations(&self) -> u64 {
        self.card
            .evaluations
            .saturating_sub(self.host.evaluations + self.peer_evaluations())
    }

    /// Evaluations that the peer ran in time.
    #[must_use]
    pub fn peer_evaluations(&self) -> u64 {
        self.peer.map_or(0, |peer| peer.evaluations)
    }
}
