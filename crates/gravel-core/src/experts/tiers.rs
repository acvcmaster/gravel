//! The cards that hold experts, behind the calls that the engine makes for one: the main card, and a peer if there
//! is one.

use super::card::{CardError, CardTier};
use super::counters::PeerCounters;
use super::peer::PeerCard;
use super::predict::RouterAhead;
use super::trace::{Ended, RouteTrace, WindowRecord};
use gravel_kernels::moe::peer::PeerLink;
use gravel_sys::cuda::{HostView, Stream};
use std::time::Duration;

/// The main card's tier and the peer. Every call takes the main card's window stream.
pub struct Tiers {
    /// The peer. Dropped first, because it has memory on the main card too.
    peer: Option<PeerCard>,
    /// The main card.
    main: CardTier,
    /// The routes of every window, if they are recorded.
    trace: Option<RouteTrace>,
}

impl Tiers {
    /// Puts them together.
    #[must_use]
    pub fn new((main, peer): (CardTier, Option<PeerCard>)) -> Self {
        Self {
            peer,
            main,
            trace: None,
        }
    }

    /// Records the routes of every window from now on, for [`Self::take_trace`].
    pub fn record_routes(&mut self) {
        self.trace.get_or_insert_with(RouteTrace::default);
    }

    /// Takes the windows recorded since the last call. Empty unless [`Self::record_routes`] was called.
    pub fn take_trace(&mut self) -> Vec<WindowRecord> {
        self.trace.as_mut().map_or_else(Vec::new, RouteTrace::take)
    }

    /// Whether routes are recorded.
    #[must_use]
    pub fn is_recording(&self) -> bool {
        self.trace.is_some()
    }

    /// Records the input of one layer's experts, `[rows, 2048]`, for the window that runs layer by layer, if routes
    /// are recorded.
    pub fn record_input(&mut self, input: Vec<u16>) {
        if let Some(trace) = &mut self.trace {
            trace.record_input(input);
        }
    }

    /// Records a window that ended, if routes are recorded. Call it before [`Self::end_window`], while the tables
    /// are still those that the window saw.
    pub fn record(&mut self, ended: &Ended<'_>) {
        if let Some(trace) = &mut self.trace {
            let peer = self.peer.as_ref().map(|peer| peer.tier().published());
            trace.record((ended, [Some(self.main.published()), peer]));
        }
    }

    /// The main card.
    #[must_use]
    pub fn main(&self) -> &CardTier {
        &self.main
    }

    /// The peer.
    #[must_use]
    pub fn peer(&self) -> Option<&PeerCard> {
        self.peer.as_ref()
    }

    /// The main card, and the peer to change, for a prompt pass.
    pub fn for_pass(&mut self) -> (&CardTier, Option<&mut PeerCard>) {
        (&self.main, self.peer.as_mut())
    }

    /// Ends a prompt pass once the main card's stream is idle: see [`PeerCard::end_pass`].
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card.
    pub fn end_pass(&mut self, stream: &Stream) -> Result<usize, CardError> {
        match &mut self.peer {
            Some(peer) => Ok(peer.end_pass(stream)?),
            None => Ok(0),
        }
    }

    /// What the main card's kernels need to use the peer.
    #[must_use]
    pub fn link(&self) -> Option<PeerLink> {
        self.peer.as_ref().map(PeerCard::link)
    }

    /// The peer's counters.
    #[must_use]
    pub fn peer_counters(&self) -> Option<PeerCounters> {
        self.peer.as_ref().map(PeerCard::counters)
    }

    /// Takes the mean round trip of each window since the last call.
    pub fn take_round_trips(&mut self) -> Vec<Duration> {
        self.peer
            .as_mut()
            .map_or_else(Vec::new, PeerCard::take_round_trips)
    }

    /// Drops the peer's graphs.
    pub fn discard_graphs(&mut self) {
        if let Some(peer) = &mut self.peer {
            peer.discard_graphs();
        }
    }

    /// Stops using the peer, as if it had failed.
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card.
    pub fn disconnect_peer(&mut self, stream: &Stream) -> Result<(), CardError> {
        if let Some(peer) = &mut self.peer {
            peer.lose((stream, &"it was disconnected"))?;
        }

        Ok(())
    }

    /// The boundary before a window: see [`CardTier::begin_window`].
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card. One of the peer only loses the peer, here and below.
    pub fn begin_window(&mut self, stream: &Stream) -> Result<(), CardError> {
        if let Some(trace) = &mut self.trace {
            trace.begin();
        }

        self.main.begin_window(stream)?;
        if let Some(peer) = &mut self.peer {
            peer.begin_window((&self.main, stream))?;
        }

        Ok(())
    }

    /// Tells the main card the tokens of the window that begins: see [`CardTier::begin_tokens`].
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card.
    pub fn begin_tokens(&mut self, (tokens, window): (&[u32], u32)) -> Result<(), CardError> {
        self.main.begin_tokens((tokens, window))
    }

    /// Follows the router ahead on the main card: see [`CardTier::predict_ahead`]. The second card predicts nothing, as
    /// with [`Self::predict`].
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card.
    pub fn predict_ahead(&mut self, ahead: Option<(RouterAhead, usize)>) -> Result<(), CardError> {
        self.main.predict_ahead(ahead)
    }

    /// Predicts the main card's windows: see [`CardTier::predict`]. The second card holds what the main card does
    /// not, so a copy to it could only save the trip there, and it predicts nothing.
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card.
    pub fn predict(&mut self, prediction: Option<(f64, usize)>) -> Result<(), CardError> {
        self.main.predict(prediction)
    }

    /// Queues the peer's part of a window, or of one layer of it. Call it before the main card's launch.
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card.
    pub fn launch_peer(
        &mut self,
        (stream, window, rows, layer): (&Stream, u32, usize, Option<usize>),
    ) -> Result<(), CardError> {
        if let Some(peer) = &mut self.peer {
            peer.launch((stream, window, rows, layer))?;
        }

        Ok(())
    }

    /// The mailboxes that the host has to serve during a window: the given ones, and the peer's fallback.
    pub fn mailboxes<'a>(&'a self, own: &'a HostView) -> impl Iterator<Item = &'a HostView> {
        std::iter::once(own).chain(self.peer.as_ref().map(PeerCard::fallback))
    }

    /// Waits for the peer once the main card's stream is idle.
    ///
    /// # Errors
    ///
    /// Reports a failure of the main card.
    pub fn settle(&mut self, stream: &Stream) -> Result<(), CardError> {
        if let Some(peer) = &mut self.peer {
            peer.settle(stream)?;
        }

        Ok(())
    }

    /// The end of a settled window: see [`CardTier::end_window`].
    ///
    /// # Errors
    ///
    /// Fails on malformed routes, and reports a failure of the main card.
    pub fn end_window(
        &mut self,
        (stream, routes, rows): (&Stream, &[u16], usize),
    ) -> Result<(), CardError> {
        self.main.end_window((routes, rows))?;
        if let Some(peer) = &mut self.peer {
            peer.end_window((stream, routes, rows))?;
        }

        Ok(())
    }
}
