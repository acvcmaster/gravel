//! A record of the routes of every window, for replaying placement and prediction offline.
//!
//! Off unless asked for: [`RouteTrace`] is only kept by an engine on which `record_routes` was called. It costs a
//! copy of the routes and of the tokens per window, and one look into the tables for every route.

use gravel_kernels::moe::NOT_RESIDENT;
use std::time::{Duration, Instant};

/// What ran a route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Runner {
    /// The CPU, because no card held the expert when the window began.
    Host = 0,
    /// The main card.
    Main = 1,
    /// The second card.
    Peer = 2,
}

/// What kind of pass a window was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassKind {
    /// A decode window, drafts included.
    Decode,
    /// The last chunk of a pass of the prompt path, whose routes reach the tiers.
    Prompt,
    /// A window that ran layer by layer, to be looked at.
    Traced,
}

/// One window, as the tiers saw it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowRecord {
    /// What kind of pass it was.
    pub kind: PassKind,
    /// The tokens of its rows, in the order of the rows.
    pub tokens: Vec<u32>,
    /// Its rows.
    pub rows: usize,
    /// The experts of its routes, `[40][rows][8]`.
    pub routes: Vec<u16>,
    /// What ran each route, in the same order, as the tables in force at the window's start had it.
    pub runners: Vec<Runner>,
    /// From the boundary before it to the end of its routes, as the host saw it.
    pub elapsed: Duration,
    /// When it began, from the start of the trace.
    pub began: Duration,
    /// For a window that ran layer by layer, the input of each layer's experts, `[rows, 2048]` BF16 bits. Empty
    /// for others.
    pub inputs: Vec<Vec<u16>>,
}

/// The windows recorded so far.
#[derive(Debug)]
pub struct RouteTrace {
    /// The records.
    records: Vec<WindowRecord>,
    /// When the window that runs now began.
    began: Option<Instant>,
    /// When the trace started.
    start: Instant,
    /// The inputs of the experts of the window that runs layer by layer.
    inputs: Vec<Vec<u16>>,
}

impl Default for RouteTrace {
    fn default() -> Self {
        Self {
            records: Vec::new(),
            began: None,
            start: Instant::now(),
            inputs: Vec::new(),
        }
    }
}

/// What a window ended with, for [`RouteTrace::record`].
pub struct Ended<'a> {
    /// What kind of pass it was.
    pub kind: PassKind,
    /// The tokens of its rows.
    pub tokens: &'a [u32],
    /// The experts of its routes, `[40][rows][8]`.
    pub routes: &'a [u16],
    /// Its rows.
    pub rows: usize,
}

impl RouteTrace {
    /// Notes that a window begins.
    pub fn begin(&mut self) {
        self.began = Some(Instant::now());
    }

    /// Records the input of one layer's experts of the window that runs layer by layer.
    pub fn record_input(&mut self, input: Vec<u16>) {
        self.inputs.push(input);
    }

    /// Records a window that ended, with the tables that its routes saw: the main card's, and the second card's if
    /// there is one.
    pub fn record(&mut self, (ended, tables): (&Ended<'_>, [Option<&[u32]>; 2])) {
        let per_layer = ended.rows * gravel_model::geometry::EXPERTS_PER_TOKEN;
        let runners = ended
            .routes
            .iter()
            .enumerate()
            .map(|(at, expert)| {
                let index = at / per_layer.max(1) * gravel_model::geometry::EXPERTS_PER_LAYER
                    + usize::from(*expert);
                let holds =
                    |table: Option<&[u32]>| table.is_some_and(|table| table[index] != NOT_RESIDENT);
                match (holds(tables[0]), holds(tables[1])) {
                    (true, _) => Runner::Main,
                    (false, true) => Runner::Peer,
                    (false, false) => Runner::Host,
                }
            })
            .collect();
        self.records.push(WindowRecord {
            kind: ended.kind,
            tokens: ended.tokens.to_vec(),
            rows: ended.rows,
            routes: ended.routes.to_vec(),
            runners,
            elapsed: self.began.map_or(Duration::ZERO, |began| began.elapsed()),
            began: self
                .began
                .take()
                .map_or(Duration::ZERO, |began| began - self.start),
            inputs: std::mem::take(&mut self.inputs),
        });
    }

    /// Takes the records made so far.
    pub fn take(&mut self) -> Vec<WindowRecord> {
        std::mem::take(&mut self.records)
    }
}

#[cfg(test)]
mod tests {
    mod record {
        use crate::experts::trace::{Ended, PassKind, RouteTrace, Runner};
        use gravel_kernels::moe::NOT_RESIDENT;

        #[test]
        fn names_the_tier_that_holds_each_route() {
            let mut main = vec![NOT_RESIDENT; 10_240];
            let mut peer = vec![NOT_RESIDENT; 10_240];
            // Layer 0, expert 3 on the main card; layer 1, expert 5 on the peer.
            main[3] = 7;
            peer[256 + 5] = 2;
            let mut routes = vec![0u16; 40 * 8];
            routes[0] = 3;
            routes[8] = 5;
            routes[9] = 3;
            let mut trace = RouteTrace::default();
            trace.begin();
            trace.record((
                &Ended {
                    kind: PassKind::Decode,
                    tokens: &[42],
                    routes: &routes,
                    rows: 1,
                },
                [Some(&main), Some(&peer)],
            ));
            let records = trace.take();
            assert_eq!(records.len(), 1);
            let runners = &records[0].runners;
            assert_eq!(runners[0], Runner::Main);
            assert_eq!(runners[1], Runner::Host);
            assert_eq!(runners[8], Runner::Peer);
            assert_eq!(runners[9], Runner::Host);
            assert_eq!(trace.take(), []);
        }
    }
}
