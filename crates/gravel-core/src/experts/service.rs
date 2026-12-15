//! The miss service: runs the experts a card does not hold, and answers its mailboxes.
//!
//! The thread that launched a window calls [`MissService::serve`] until the window is done. It watches
//! the request words of all layers still to come, because a layer without misses posts nothing. The
//! calling thread joins the CPU work, so nothing is handed over between threads to start a request.
//!
//! **The pool must stay awake during a window:** waking parked workers takes up to hundreds of
//! microseconds. Build it with a spin time longer than a window, and the workers park only when the
//! engine is idle. [`MissService::warm_up`] wakes them at the first window after a pause.

use super::ExpertId;
use super::counters::HostCounters;
use super::store::HostStore;
use gravel_cpu::{
    EngineCpus, ExpertError, ExpertRows, Item, PartialExecutor, PartialJob, PoolConfig, TokenInputs,
};
use gravel_kernels::moe::mailbox::{Mailbox, MailboxLayout, MissEntry, Request, STATUS_OK};
use gravel_model::geometry::{EXPERTS_PER_TOKEN, HIDDEN, LAYERS};
use gravel_sys::cuda::{CudaError, HostView};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Rounds over the request words between questions whether the window is done.
const POLLS_PER_DONE_CHECK: u32 = 16;

/// How long an idle worker spins before it parks: longer than a window, so that workers park only when
/// the engine is idle.
const SPIN: Duration = Duration::from_millis(20);

/// The pool for the miss service, kept awake between the layers of a window. [`gravel_cpu::CpuChoice`] chooses the
/// CPUs: one thread on each P-core that the engine may use, the caller's first. Building the pool pins the
/// calling thread, so build it on the thread that launches windows.
#[must_use]
pub fn decode_pool(cpus: &EngineCpus) -> PoolConfig {
    let cpus = cpus.pool.clone();
    PoolConfig {
        threads: cpus.len(),
        cpus,
        pin_caller: true,
        spin: SPIN,
    }
}

/// The nonzero status of a failed reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum FailureStatus {
    /// The request's rows, entries or experts make no sense.
    BadRequest = 1,
    /// An input or a hidden value is not finite.
    NonFinite = 2,
    /// An expert is not in the store.
    MissingExpert = 3,
    /// The kernels refused the job for another reason, which is a bug.
    Internal = 4,
}

/// What the service did for one window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Served {
    /// Layers answered.
    pub requests: u32,
    /// The first failed layer and its status. The window's results are then invalid.
    pub failure: Option<(usize, FailureStatus)>,
}

/// The CPU side of the mailboxes.
pub struct MissService {
    /// The experts.
    store: Arc<HostStore>,
    /// The workers and the kernel.
    executor: PartialExecutor,
    /// The layout of the mailboxes.
    layout: MailboxLayout,
    /// The most rows of a window.
    max_rows: usize,
    /// The entries of a request.
    entries: Vec<MissEntry>,
    /// The row of each entry.
    rows: Vec<u32>,
    /// The routing weight of each entry.
    weights: Vec<f32>,
    /// The inputs, `[rows, 2048]`.
    inputs: Vec<u16>,
    /// The partial sums, `[rows, 2048]`.
    partial: Vec<f32>,
    /// Which rows a request names.
    named: Vec<bool>,
    /// What happened so far.
    counters: HostCounters,
}

impl MissService {
    /// A service for windows of up to `max_rows` rows, which is also the capacity of the mailboxes.
    #[must_use]
    pub fn new((store, executor, max_rows): (Arc<HostStore>, PartialExecutor, usize)) -> Self {
        let pairs = max_rows * EXPERTS_PER_TOKEN;
        let empty = MissEntry {
            row: 0,
            expert: 0,
            weight: 0.0,
        };
        Self {
            store,
            executor,
            layout: MailboxLayout::new(max_rows),
            max_rows,
            entries: vec![empty; pairs],
            rows: vec![0; pairs],
            weights: vec![0.0; pairs],
            inputs: vec![0; max_rows * HIDDEN],
            partial: vec![0.0; max_rows * HIDDEN],
            named: vec![false; max_rows],
            counters: HostCounters::default(),
        }
    }

    /// The layout of the mailboxes, for allocating them and for the kernels' parameters.
    #[must_use]
    pub fn layout(&self) -> MailboxLayout {
        self.layout
    }

    /// What happened so far.
    #[must_use]
    pub fn counters(&self) -> HostCounters {
        self.counters
    }

    /// Wakes every worker. Cheap when they are awake. Call it just before launching a window.
    pub fn warm_up(&mut self) {
        let threads = self.executor.threads();
        self.executor.pool_mut().run((threads, &|_: Item| {}));
    }

    /// Answers the requests of one window until `done` says it has finished.
    ///
    /// A failed request is answered with its status, and the service goes on, because the card needs
    /// every reply to finish.
    ///
    /// # Errors
    ///
    /// Reports a failure of `done`, such as a failed stream, and then stops.
    pub fn serve(
        &mut self,
        (view, window, done): (&HostView, u32, &mut dyn FnMut() -> Result<bool, CudaError>),
    ) -> Result<Served, CudaError> {
        self.serve_all((&[view], window, done))
    }

    /// As [`Self::serve`], for several regions of mailboxes with the same layout. Each is in the order of the layers,
    /// and they are independent of each other.
    ///
    /// # Errors
    ///
    /// As [`Self::serve`].
    pub fn serve_all(
        &mut self,
        (views, window, done): (
            &[&HostView],
            u32,
            &mut dyn FnMut() -> Result<bool, CudaError>,
        ),
    ) -> Result<Served, CudaError> {
        let mut served = Served::default();
        let mut next = vec![0; views.len()];
        loop {
            for _ in 0..POLLS_PER_DONE_CHECK {
                let posted = views.iter().enumerate().find_map(|(index, view)| {
                    (next[index]..LAYERS).find_map(|layer| {
                        let request = Mailbox::new((view, self.layout, layer)).request(window)?;
                        Some((index, layer, request))
                    })
                });
                let Some((index, layer, request)) = posted else {
                    std::hint::spin_loop();
                    continue;
                };
                let view = views[index];
                next[index] = layer + 1;
                served.requests += 1;
                if let Err(status) = self.answer((view, layer, request)) {
                    served.failure.get_or_insert((layer, status));
                }
            }

            if done()? {
                return Ok(served);
            }
        }
    }

    /// Runs one request and replies.
    fn answer(
        &mut self,
        (view, layer, request): (&HostView, usize, Request),
    ) -> Result<(), FailureStatus> {
        let start = Instant::now();
        let mailbox = Mailbox::new((view, self.layout, layer));
        let result = self.run((mailbox, layer, request));
        let status = result.err().map_or(STATUS_OK, |status| status as u32);
        mailbox.reply((request.window, status));
        let elapsed = start.elapsed();
        self.counters.requests += 1;
        self.counters.failures += u64::from(result.is_err());
        self.counters.busy += elapsed;
        self.counters.slowest = self.counters.slowest.max(elapsed);
        result
    }

    /// Reads a request, runs its experts and writes the partial sums.
    fn run(
        &mut self,
        (mailbox, layer, request): (Mailbox<'_>, usize, Request),
    ) -> Result<(), FailureStatus> {
        let (rows, count) = (request.rows as usize, request.entries as usize);
        if rows == 0 || rows > self.max_rows || count == 0 || count > rows * EXPERTS_PER_TOKEN {
            return Err(FailureStatus::BadRequest);
        }

        let copied = |result: Result<(), CudaError>| result.map_err(|_| FailureStatus::BadRequest);
        let entries = &mut self.entries[..count];
        copied(mailbox.entries(entries))?;
        let grouped = entries
            .windows(2)
            .all(|pair| (pair[0].expert, pair[0].row) < (pair[1].expert, pair[1].row));
        if !grouped || entries.iter().any(|entry| usize::from(entry.row) >= rows) {
            return Err(FailureStatus::BadRequest);
        }

        self.named.fill(false);
        for (index, entry) in entries.iter().enumerate() {
            self.rows[index] = u32::from(entry.row);
            self.weights[index] = entry.weight;
            self.named[usize::from(entry.row)] = true;
        }

        for row in (0..rows).filter(|row| self.named[*row]) {
            let input = &mut self.inputs[row * HIDDEN..][..HIDDEN];
            copied(mailbox.input((row, input)))?;
        }

        let ids = entries
            .chunk_by(|left, right| left.expert == right.expert)
            .map(|group| ExpertId::new((layer, usize::from(group[0].expert))))
            .collect::<Option<Vec<_>>>()
            .ok_or(FailureStatus::BadRequest)?;
        // With a cache, the experts that are not in RAM are read from the SSD here, and none leaves until the job is done.
        let held = self
            .store
            .hold(&ids)
            .map_err(|_| FailureStatus::MissingExpert)?;
        let mut experts = Vec::with_capacity(count);
        let mut start = 0;
        for (group, id) in entries
            .chunk_by(|left, right| left.expert == right.expert)
            .zip(&ids)
        {
            let end = start + group.len();
            experts.push(ExpertRows {
                expert: held.expert(*id).ok_or(FailureStatus::MissingExpert)?,
                rows: &self.rows[start..end],
                weights: &self.weights[start..end],
            });
            start = end;
        }

        self.executor
            .run(PartialJob {
                experts: &experts,
                inputs: TokenInputs::Bf16(&self.inputs[..rows * HIDDEN]),
                partial: &mut self.partial[..rows * HIDDEN],
            })
            .map_err(|error| match error {
                ExpertError::NonFinite { .. } => FailureStatus::NonFinite,
                _ => FailureStatus::Internal,
            })?;
        self.counters.experts += experts.len() as u64;
        self.counters.evaluations += count as u64;
        for row in (0..rows).filter(|row| self.named[*row]) {
            copied(mailbox.write_partial((row, &self.partial[row * HIDDEN..][..HIDDEN])))?;
        }

        Ok(())
    }
}
