//! The routed experts in RAM when not all of them fit: a cache of the hottest, with the rest read from the pack on the SSD.
//!
//! Each place holds one expert in the layout of a VRAM slot, as the whole store does, so the CPU kernels and the copies to a
//! card read the same bytes from either. The design and its numbers are in `docs/spec/ssd-experts.md`.
//!
//! - **Who stays:** a decayed count of uses ([`Heat`], `Decayed` with [`HALF_LIFE`]), counted when the CPU runs an expert,
//!   when it is copied to a card and when a prefetch reads it in. The coldest place that nobody reads is given up for a new expert.
//! - **Reads:** a few threads ([`READERS`]) read whole experts with `O_DIRECT` straight from the pack, in place, and lay them
//!   out as slots. A miss that the CPU waits for goes to the front of their queue, a prefetch to the back.
//! - **Prompt passes:** a pass copies every expert that the card lacks. Those not in RAM are read ahead by the same readers, in
//!   the order of the copies, into [`PASS_BUFFERS`] buffers of their own and not into the cache, which the scan would only
//!   empty of hot experts ([`PassReads`]). They come after the misses that the CPU waits for and before any prefetch.
//! - **Locks:** an index under one mutex says which place holds which expert. Each place has its own read-write lock: readers
//!   take it under the index's mutex, and a place is given up only if its write lock can be had at once, so nobody waits for
//!   a read of the disk while holding the index.

use super::ExpertId;
use super::policy::{Heat, Policy};
use gravel_cpu::tile_payload;
use gravel_kernels::moe::{SLOT_SCALARS, SLOT_STRIDE};
use gravel_model::geometry::EXPERTS_TOTAL;
use gravel_model::pack::{EXPERT_SCALARS_BYTES, Pack};
use gravel_sys::direct_io::{AlignedBuffer, DirectFile, DirectIoError};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, RwLock, RwLockReadGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Bytes of one place: the tiled weights and the six scalars, as a slot has them.
pub const PLACE_BYTES: usize = SLOT_SCALARS + EXPERT_SCALARS_BYTES;
/// What one expert in the cache takes of the RAM, with the allocator's rounding to pages.
pub const PLACE_RAM: usize = SLOT_STRIDE;
/// The fewest places: every expert that one request of the widest window (16 rows, 8 experts each) can name, twice.
pub const MIN_PLACES: usize = 256;
/// Threads that read experts from the SSD. Measured on the development machine's drive (`ssd-experts.md`): 4 reach 96% of
/// what 8 read, at half their latency.
pub const READERS: usize = 4;
/// Experts of a prompt pass that the readers may read ahead of its copies. They keep the readers busy while the copies
/// wait for the card, and take 54 MiB of RAM, once a pass has run. Guessed: a few for each reader and the copies' stager.
pub const PASS_BUFFERS: usize = 32;
/// Bytes of RAM of the buffers of the reads ahead of a prompt pass.
pub const PASS_RAM: usize = PASS_BUFFERS * PLACE_BYTES;
/// Prefetches that may wait at most. More are dropped, because they would arrive too late to matter.
const PREFETCH_QUEUE: usize = 512;
/// Requests of the CPU after which a use counts half, about 6 windows of 40 layers. Replayed on the traces of
/// `expert-prediction.md`: 64 and 256 keep as many experts as LRU does, 2,048 up to 15% fewer (`ssd-experts.md`).
const HALF_LIFE: f64 = 256.0;
/// The index of an expert that is in no place.
const NOWHERE: u32 = u32::MAX;

/// A failure of the cache.
#[derive(Debug, thiserror::Error)]
pub enum CacheError {
    /// The pack could not be read.
    #[error("reading expert {expert} of layer {layer} from the SSD: {source}")]
    Read {
        /// The layer.
        layer: usize,
        /// The expert within the layer.
        expert: usize,
        /// The cause.
        source: DirectIoError,
    },
    /// The pack cannot be read straight from its disk.
    #[error("the experts that do not fit in RAM are read from the pack while the model runs: {0}")]
    Disk(DirectIoError),
    /// A reader thread failed or could not start.
    #[error("the SSD readers of the experts have stopped: {0}")]
    Stopped(String),
    /// The places are too few.
    #[error("{0} places in RAM are fewer than the {MIN_PLACES} that one request may need")]
    TooFew(usize),
    /// The pack has no such expert.
    #[error("the pack has no expert {0}")]
    Missing(usize),
    /// A place has another size than the kernels expect, which is a bug.
    #[error(transparent)]
    Kernel(#[from] gravel_cpu::ExpertError),
}

/// What the cache did, for the metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheCounters {
    /// Places.
    pub places: u64,
    /// Experts asked for that were in RAM.
    pub hits: u64,
    /// Experts asked for that had to be read first, by the CPU's misses and by copies to a card.
    pub misses: u64,
    /// Experts read from the SSD into RAM.
    pub reads: u64,
    /// Experts read from the SSD straight for a copy to a card, past the cache.
    pub direct_reads: u64,
    /// Bytes read from the SSD for experts.
    pub bytes: u64,
    /// Time spent in reads of experts, summed over the readers.
    pub read_time: Duration,
    /// Experts asked for in advance, and read.
    pub prefetched: u64,
    /// Of those, the ones that were asked for while still in RAM.
    pub prefetch_hits: u64,
    /// Prefetches dropped because the queue was full.
    pub prefetch_dropped: u64,
}

/// One expert to read.
#[derive(Clone, Copy, Debug)]
struct Job {
    /// The expert.
    id: ExpertId,
    /// Whether it was asked for in advance.
    is_prefetch: bool,
}

/// What a reader does next.
#[derive(Clone, Copy, Debug)]
enum Work {
    /// Reads an expert into the cache.
    Cache(Job),
    /// Reads the expert at this position of the prompt pass's list into its buffer.
    Pass {
        /// The position in the list.
        at: usize,
        /// The expert.
        id: ExpertId,
    },
}

/// The reads ahead of a prompt pass.
struct PassState {
    /// Which pass this is.
    generation: u64,
    /// The experts to read, in the order of the copies.
    ids: Vec<ExpertId>,
    /// How many of them the readers took.
    issued: usize,
    /// How many of them the copies took.
    taken: usize,
    /// Whether each buffer holds the expert that the copies take next from it.
    ready: [bool; PASS_BUFFERS],
}

/// Which place holds which expert.
struct Index {
    /// The place of each expert, or [`NOWHERE`].
    place_of: Vec<u32>,
    /// The expert in each place.
    held: Vec<Option<ExpertId>>,
    /// Whether the expert in each place was prefetched and not asked for since.
    prefetched: Vec<bool>,
    /// Whether each expert is waiting to be read or being read.
    queued: Vec<bool>,
    /// What to read, misses first.
    jobs: VecDeque<Job>,
    /// Prefetches among the jobs.
    prefetches: usize,
    /// Who deserves a place.
    heat: Heat,
    /// The first failure of a reader, which every later request reports.
    failure: Option<String>,
    /// Whether the cache is being dropped.
    is_closing: bool,
    /// The reads ahead of the prompt pass that runs, if one does.
    pass: Option<PassState>,
    /// Reads of a pass that readers are doing now.
    pass_reads: usize,
    /// The last pass's number.
    passes: u64,
}

impl Index {
    /// Puts an expert at the front of the reads, also one that waits as a prefetch. Nothing changes if it is being read.
    fn urge(&mut self, id: ExpertId) {
        if self.queued[id.index()] {
            let Some(at) = self.jobs.iter().position(|job| job.id == id) else {
                return;
            };
            if let Some(job) = self.jobs.remove(at) {
                self.prefetches -= usize::from(job.is_prefetch);
            }
        }

        self.queued[id.index()] = true;
        self.jobs.push_front(Job {
            id,
            is_prefetch: false,
        });
    }

    /// The next expert of the prompt pass to read, if a buffer is free for it.
    fn next_pass(&mut self) -> Option<Work> {
        let pass = self.pass.as_mut()?;
        if pass.issued >= pass.ids.len() || pass.issued >= pass.taken + PASS_BUFFERS {
            return None;
        }

        let at = pass.issued;
        pass.issued += 1;
        self.pass_reads += 1;
        Some(Work::Pass {
            at,
            id: pass.ids[at],
        })
    }

    /// The prompt pass with this number, if it still runs.
    fn pass_mut(&mut self, generation: u64) -> Option<&mut PassState> {
        self.pass
            .as_mut()
            .filter(|pass| pass.generation == generation)
    }
}

/// Counters that the readers and the users add to.
#[derive(Default)]
struct Counters {
    /// See [`CacheCounters::hits`].
    hits: AtomicU64,
    /// See [`CacheCounters::misses`].
    misses: AtomicU64,
    /// See [`CacheCounters::reads`].
    reads: AtomicU64,
    /// See [`CacheCounters::direct_reads`].
    direct_reads: AtomicU64,
    /// See [`CacheCounters::bytes`].
    bytes: AtomicU64,
    /// See [`CacheCounters::read_time`], in nanoseconds.
    read_nanos: AtomicU64,
    /// See [`CacheCounters::prefetched`].
    prefetched: AtomicU64,
    /// See [`CacheCounters::prefetch_hits`].
    prefetch_hits: AtomicU64,
    /// See [`CacheCounters::prefetch_dropped`].
    prefetch_dropped: AtomicU64,
}

/// What the readers and the users share.
struct Inner {
    /// The pack, opened for `O_DIRECT`.
    file: DirectFile,
    /// The offset of each expert's blob in it.
    offsets: Vec<u64>,
    /// The places, each [`PLACE_BYTES`].
    places: Vec<RwLock<Box<[u8]>>>,
    /// Which place holds which expert, and the queue of reads.
    index: Mutex<Index>,
    /// Signalled when an expert arrived or a reader failed.
    arrived: Condvar,
    /// Signalled when a job was queued.
    queued: Condvar,
    /// Counters.
    counters: Counters,
    /// Whether every reader is still there.
    is_healthy: AtomicBool,
    /// The buffers of the reads ahead of a prompt pass, [`PLACE_BYTES`] each, made when the first pass starts.
    pass_buffers: OnceLock<Vec<Mutex<Box<[u8]>>>>,
}

/// Locks a mutex whose content stays valid even if a holder panicked.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Adds a duration to a counter of nanoseconds.
fn add_time((counter, time): (&AtomicU64, Duration)) {
    counter.fetch_add(
        u64::try_from(time.as_nanos()).unwrap_or(u64::MAX),
        Ordering::Relaxed,
    );
}

/// The experts in RAM and the readers that bring the others.
pub struct ExpertCache {
    /// What the readers share.
    inner: Arc<Inner>,
    /// The readers.
    readers: Vec<JoinHandle<()>>,
}

/// Experts held for reading: none of them leaves the RAM while this lives.
pub struct Held<'a> {
    /// Each expert and its place's bytes, in the order asked.
    places: Vec<(ExpertId, RwLockReadGuard<'a, Box<[u8]>>)>,
}

impl Held<'_> {
    /// The bytes of an expert, laid out as a slot without its padding, if it is among those held.
    #[must_use]
    pub fn bytes(&self, id: ExpertId) -> Option<&[u8]> {
        self.places
            .iter()
            .find(|(held, _)| *held == id)
            .map(|(_, place)| &place[..])
    }
}

impl Inner {
    /// The error of an expert's failed read.
    fn read_error((id, source): (ExpertId, DirectIoError)) -> CacheError {
        CacheError::Read {
            layer: id.layer(),
            expert: id.expert(),
            source,
        }
    }

    /// Reads one expert's blob from the SSD into `buffer` on this thread, and lays it out as a place in `out`. The pack's
    /// codes and scales are the checkpoint's; only their order changes, as for the whole store.
    fn read(
        &self,
        (id, buffer, out): (ExpertId, &mut AlignedBuffer, &mut [u8]),
    ) -> Result<(), CacheError> {
        let offset = *self
            .offsets
            .get(id.index())
            .ok_or(CacheError::Missing(id.index()))?;
        let start = Instant::now();
        self.file
            .read_exact_at((offset, buffer))
            .map_err(|error| Self::read_error((id, error)))?;
        add_time((&self.counters.read_nanos, start.elapsed()));
        self.counters
            .bytes
            .fetch_add(buffer.len() as u64, Ordering::Relaxed);
        let blob = buffer.as_slice();
        tile_payload((&blob[..SLOT_SCALARS], &mut out[..SLOT_SCALARS]))?;
        out[SLOT_SCALARS..PLACE_BYTES].copy_from_slice(&blob[SLOT_SCALARS..PLACE_BYTES]);
        Ok(())
    }

    /// Reads the expert at position `at` of the prompt pass into its buffer, and says that it is there.
    fn read_ahead(&self, (at, id, buffer): (usize, ExpertId, &mut AlignedBuffer)) {
        let read = self.pass_buffers.get().map_or_else(
            || {
                Err(CacheError::Stopped(
                    "a pass read without buffers".to_owned(),
                ))
            },
            |buffers| {
                let mut target = lock(&buffers[at % PASS_BUFFERS]);
                self.read((id, buffer, &mut target[..]))
            },
        );
        let mut index = lock(&self.index);
        index.pass_reads -= 1;
        match read {
            Ok(()) => {
                self.counters.direct_reads.fetch_add(1, Ordering::Relaxed);
                // Only the pass that asked can be there: a new one starts once no read of an earlier one is left.
                if let Some(pass) = index.pass.as_mut() {
                    pass.ready[at % PASS_BUFFERS] = true;
                }
            }
            Err(error) => {
                index.failure.get_or_insert_with(|| error.to_string());
            }
        }

        drop(index);
        self.arrived.notify_all();
    }

    /// Puts an expert that was read into the coldest free place, and returns whether it found one. A place that someone
    /// reads is not given up.
    fn insert(&self, (job, bytes): (Job, &[u8])) -> bool {
        let mut index = lock(&self.index);
        let mut victim: Option<(usize, f64)> = None;
        for (place, held) in index.held.iter().enumerate() {
            let score = held.map_or(f64::NEG_INFINITY, |id| index.heat.score(id));
            if victim.is_some_and(|(_, best)| best <= score) {
                continue;
            }

            if self.places[place].try_write().is_ok() {
                victim = Some((place, score));
            }

            if score == f64::NEG_INFINITY && victim.is_some() {
                break;
            }
        }

        let Some((place, _)) = victim else {
            return false;
        };
        let Ok(mut target) = self.places[place].try_write() else {
            return false;
        };
        target[..bytes.len()].copy_from_slice(bytes);
        drop(target);
        if let Some(old) = index.held[place].replace(job.id) {
            index.place_of[old.index()] = NOWHERE;
        }

        index.place_of[job.id.index()] = u32::try_from(place).unwrap_or(NOWHERE);
        index.prefetched[place] = job.is_prefetch;
        index.queued[job.id.index()] = false;
        // A miss was counted as a use when it was asked for. A prefetch counts as one now, so that it is not the first to go.
        if job.is_prefetch {
            index.heat.touch(job.id);
        }

        true
    }

    /// Takes the next job, or `None` once the cache closes: a miss that the CPU waits for, else a read ahead of the prompt
    /// pass, else a prefetch.
    fn next_job(&self) -> Option<Work> {
        let mut index = lock(&self.index);
        loop {
            if index.is_closing {
                return None;
            }

            if index.jobs.front().is_some_and(|job| !job.is_prefetch)
                && let Some(job) = index.jobs.pop_front()
            {
                return Some(Work::Cache(job));
            }

            if let Some(work) = index.next_pass() {
                return Some(work);
            }

            if let Some(job) = index.jobs.pop_front() {
                index.prefetches -= usize::from(job.is_prefetch);
                return Some(Work::Cache(job));
            }

            index = self
                .queued
                .wait(index)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Reads what is queued until the cache closes.
    fn serve(&self) {
        let mut buffer = AlignedBuffer::new(SLOT_STRIDE);
        let mut place = vec![0u8; PLACE_BYTES];
        while let Some(work) = self.next_job() {
            let job = match work {
                Work::Cache(job) => job,
                Work::Pass { at, id } => {
                    self.read_ahead((at, id, &mut buffer));
                    continue;
                }
            };
            let read = self.read((job.id, &mut buffer, &mut place));
            if let Err(error) = read {
                let mut index = lock(&self.index);
                index.failure.get_or_insert_with(|| error.to_string());
                index.queued[job.id.index()] = false;
                drop(index);
                self.arrived.notify_all();
                continue;
            }

            self.counters.reads.fetch_add(1, Ordering::Relaxed);
            self.counters
                .prefetched
                .fetch_add(u64::from(job.is_prefetch), Ordering::Relaxed);
            // Every place may be read at this moment; then try again shortly, which cannot last, as readers hold places
            // only while they run experts or copy them.
            while !self.insert((job, &place)) {
                std::thread::sleep(Duration::from_micros(50));
                if lock(&self.index).is_closing {
                    return;
                }
            }

            self.arrived.notify_all();
        }
    }
}

/// How to fill the cache at the start.
pub struct CacheRequest<'a> {
    /// The pack.
    pub pack: &'a Pack,
    /// Places.
    pub places: usize,
    /// The experts to read first, most wanted first. Those beyond the places are read when needed.
    pub order: &'a [ExpertId],
    /// Threads that fill it at the start.
    pub threads: usize,
    /// Experts that the pack has: those of the layers loaded.
    pub experts: usize,
}

impl ExpertCache {
    /// Opens the pack with `O_DIRECT`, fills the places with the first experts of the order, and starts the readers.
    ///
    /// # Errors
    ///
    /// Fails if the places are fewer than [`MIN_PLACES`], the pack is on a rotational disk or cannot be read, or a reader
    /// cannot start.
    pub fn new(request: &CacheRequest<'_>) -> Result<Self, CacheError> {
        if request.places < MIN_PLACES {
            return Err(CacheError::TooFew(request.places));
        }

        let opened = DirectFile::open(request.pack.path());
        let file = opened.map_err(CacheError::Disk)?;
        let offsets = ExpertId::all()
            .take(request.experts)
            .map(|id| {
                request
                    .pack
                    .expert((id.layer(), id.expert()))
                    .map(|location| location.offset)
                    .ok_or(CacheError::Missing(id.index()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let places = request.places.min(request.experts);
        let first: Vec<ExpertId> = request
            .order
            .iter()
            .copied()
            .filter(|id| id.index() < request.experts)
            .take(places)
            .collect();
        let heat = Heat::new(Policy::Decayed {
            half_life: HALF_LIFE,
        })
        .with_order(request.order);
        let inner = Arc::new(Inner {
            file,
            offsets,
            places: (0..places)
                .map(|_| RwLock::new(vec![0u8; PLACE_BYTES].into_boxed_slice()))
                .collect(),
            index: Mutex::new(Index {
                place_of: vec![NOWHERE; EXPERTS_TOTAL],
                held: vec![None; places],
                prefetched: vec![false; places],
                queued: vec![false; EXPERTS_TOTAL],
                jobs: VecDeque::new(),
                prefetches: 0,
                heat,
                failure: None,
                is_closing: false,
                pass: None,
                pass_reads: 0,
                passes: 0,
            }),
            arrived: Condvar::new(),
            queued: Condvar::new(),
            counters: Counters::default(),
            is_healthy: AtomicBool::new(true),
            pass_buffers: OnceLock::new(),
        });
        fill((&inner, &first, request.threads))?;
        let readers = (0..READERS)
            .map(|number| {
                let inner = Arc::clone(&inner);
                std::thread::Builder::new()
                    .name(format!("gravel-experts-{number}"))
                    .spawn(move || {
                        inner.serve();
                        inner.is_healthy.store(false, Ordering::Release);
                        inner.arrived.notify_all();
                    })
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| CacheError::Stopped(error.to_string()))?;
        Ok(Self { inner, readers })
    }

    /// Places.
    #[must_use]
    pub fn places(&self) -> usize {
        self.inner.places.len()
    }

    /// Whether an expert is in RAM now. It may leave at any time unless it is held.
    #[must_use]
    pub fn contains(&self, id: ExpertId) -> bool {
        lock(&self.inner.index).place_of.get(id.index()) != Some(&NOWHERE)
    }

    /// Holds experts for reading, and reads first those that are not in RAM, ahead of any prefetch. Counts one use of
    /// each, and one request of the CPU.
    ///
    /// # Errors
    ///
    /// Fails if an expert cannot be read, or the readers have stopped.
    pub fn hold(&self, ids: &[ExpertId]) -> Result<Held<'_>, CacheError> {
        let inner = &*self.inner;
        let mut places = Vec::with_capacity(ids.len());
        let mut index = lock(&inner.index);
        index.heat.advance(1);
        let mut first = true;
        loop {
            let mut missing = false;
            for id in ids {
                if places.iter().any(|(held, _)| held == id) {
                    continue;
                }

                if first {
                    index.heat.touch(*id);
                }

                let place = index.place_of.get(id.index()).copied().unwrap_or(NOWHERE);
                if place == NOWHERE {
                    missing = true;
                    if first {
                        inner.counters.misses.fetch_add(1, Ordering::Relaxed);
                    }

                    // Also later: an expert that arrived may have left again before this thread looked, when another read
                    // took its place, and then nobody would read it again.
                    if first || !index.queued[id.index()] {
                        index.urge(*id);
                        inner.queued.notify_one();
                    }

                    continue;
                }

                let place = place as usize;
                if first {
                    inner.counters.hits.fetch_add(1, Ordering::Relaxed);
                }

                if std::mem::take(&mut index.prefetched[place]) {
                    inner.counters.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                }

                // Nobody holds a place's write lock while the index says that it holds an expert, beyond a moment of
                // `insert`, which also holds the index: this cannot wait.
                let guard = inner.places[place]
                    .read()
                    .unwrap_or_else(PoisonError::into_inner);
                places.push((*id, guard));
            }

            first = false;
            if !missing {
                return Ok(Held { places });
            }

            if let Some(failure) = &index.failure {
                return Err(CacheError::Stopped(failure.clone()));
            }

            if !inner.is_healthy.load(Ordering::Acquire) {
                return Err(CacheError::Stopped("a reader ended".to_owned()));
            }

            index = inner
                .arrived
                .wait(index)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Asks for experts in advance, without waiting: those not in RAM and not on their way are read after every miss
    /// that waits. Counts no use.
    pub fn prefetch(&self, ids: &[ExpertId]) {
        let inner = &*self.inner;
        let mut index = lock(&inner.index);
        let mut added = false;
        for id in ids {
            let is_away = index.place_of.get(id.index()) == Some(&NOWHERE);
            if !is_away || index.queued[id.index()] {
                continue;
            }

            if index.prefetches >= PREFETCH_QUEUE {
                inner
                    .counters
                    .prefetch_dropped
                    .fetch_add(1, Ordering::Relaxed);
                continue;
            }

            index.queued[id.index()] = true;
            index.prefetches += 1;
            index.jobs.push_back(Job {
                id: *id,
                is_prefetch: true,
            });
            added = true;
        }

        if added {
            inner.queued.notify_all();
        }
    }

    /// Makes experts the first to give up their places, below any that were used: those that a card holds, which the CPU
    /// does not run.
    pub fn demote(&self, ids: &[ExpertId]) {
        lock(&self.inner.index).heat.forget(ids);
    }

    /// Writes an expert, laid out as a slot without its padding, into `out`: from RAM if it is there, or else read from the
    /// SSD on this thread into `buffer`, past the cache. Counts one use. Returns whether it was in RAM.
    ///
    /// # Errors
    ///
    /// Fails if the expert cannot be read.
    pub fn copy_out(
        &self,
        (id, out, buffer): (ExpertId, &mut [u8], &mut AlignedBuffer),
    ) -> Result<bool, CacheError> {
        let inner = &*self.inner;
        {
            let mut index = lock(&inner.index);
            index.heat.touch(id);
            let place = index.place_of.get(id.index()).copied().unwrap_or(NOWHERE);
            if place != NOWHERE {
                let place = place as usize;
                index.prefetched[place] = false;
                let guard = inner.places[place]
                    .read()
                    .unwrap_or_else(PoisonError::into_inner);
                drop(index);
                out[..PLACE_BYTES].copy_from_slice(&guard[..]);
                inner.counters.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(true);
            }
        }

        inner.counters.misses.fetch_add(1, Ordering::Relaxed);
        inner.read((id, buffer, &mut out[..PLACE_BYTES]))?;
        inner.counters.direct_reads.fetch_add(1, Ordering::Relaxed);
        Ok(false)
    }

    /// Starts reading ahead, on the readers, the experts of a prompt pass that are not in RAM now, in the order of `ids`,
    /// which is the order of its copies. Any earlier pass's reads end. The handle gives them to the copies.
    #[must_use]
    pub fn read_ahead(&self, ids: &[ExpertId]) -> PassReads {
        let inner = &*self.inner;
        inner.pass_buffers.get_or_init(|| {
            (0..PASS_BUFFERS)
                .map(|_| Mutex::new(vec![0u8; PLACE_BYTES].into_boxed_slice()))
                .collect()
        });
        let mut index = lock(&inner.index);
        index.pass = None;
        // The buffers are the new pass's only once no reader writes into them for an earlier one.
        while index.pass_reads > 0 && inner.is_healthy.load(Ordering::Acquire) {
            index = inner
                .arrived
                .wait(index)
                .unwrap_or_else(PoisonError::into_inner);
        }

        let ids = ids
            .iter()
            .copied()
            .filter(|id| index.place_of.get(id.index()) == Some(&NOWHERE))
            .collect();
        index.passes += 1;
        let generation = index.passes;
        index.pass = Some(PassState {
            generation,
            ids,
            issued: 0,
            taken: 0,
            ready: [false; PASS_BUFFERS],
        });
        drop(index);
        inner.queued.notify_all();
        PassReads {
            inner: Arc::clone(&self.inner),
            generation,
        }
    }

    /// What happened so far.
    #[must_use]
    pub fn counters(&self) -> CacheCounters {
        let counters = &self.inner.counters;
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        CacheCounters {
            places: self.inner.places.len() as u64,
            hits: load(&counters.hits),
            misses: load(&counters.misses),
            reads: load(&counters.reads),
            direct_reads: load(&counters.direct_reads),
            bytes: load(&counters.bytes),
            read_time: Duration::from_nanos(load(&counters.read_nanos)),
            prefetched: load(&counters.prefetched),
            prefetch_hits: load(&counters.prefetch_hits),
            prefetch_dropped: load(&counters.prefetch_dropped),
        }
    }
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        lock(&self.inner.index).is_closing = true;
        self.inner.queued.notify_all();
        for reader in self.readers.drain(..) {
            drop(reader.join());
        }
    }
}

/// The reads ahead of one prompt pass, from [`ExpertCache::read_ahead`]. They end when this is dropped.
pub struct PassReads {
    /// What the readers share.
    inner: Arc<Inner>,
    /// Which pass this is.
    generation: u64,
}

impl std::fmt::Debug for PassReads {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PassReads")
            .field("generation", &self.generation)
            .finish_non_exhaustive()
    }
}

impl PassReads {
    /// Writes an expert, laid out as a slot without its padding, into `out`, if it is the next that this pass reads ahead,
    /// waiting for its read. Counts one use and one miss. Returns whether it was; if not, the caller copies it otherwise.
    ///
    /// # Errors
    ///
    /// Fails if a read failed, or the readers have stopped.
    pub fn take(&self, (id, out): (ExpertId, &mut [u8])) -> Result<bool, CacheError> {
        let inner = &*self.inner;
        let Some(buffers) = inner.pass_buffers.get() else {
            return Ok(false);
        };
        let mut index = lock(&inner.index);
        let buffer = loop {
            let Some(pass) = index.pass_mut(self.generation) else {
                return Ok(false);
            };
            if pass.ids.get(pass.taken) != Some(&id) {
                return Ok(false);
            }

            let buffer = pass.taken % PASS_BUFFERS;
            if pass.ready[buffer] {
                break buffer;
            }

            if let Some(failure) = &index.failure {
                return Err(CacheError::Stopped(failure.clone()));
            }

            if !inner.is_healthy.load(Ordering::Acquire) {
                return Err(CacheError::Stopped("a reader ended".to_owned()));
            }

            index = inner
                .arrived
                .wait(index)
                .unwrap_or_else(PoisonError::into_inner);
        };
        index.heat.touch(id);
        drop(index);
        out[..PLACE_BYTES].copy_from_slice(&lock(&buffers[buffer])[..]);
        inner.counters.misses.fetch_add(1, Ordering::Relaxed);
        if let Some(pass) = lock(&inner.index).pass_mut(self.generation) {
            pass.ready[buffer] = false;
            pass.taken += 1;
        }

        inner.queued.notify_all();
        Ok(true)
    }
}

impl Drop for PassReads {
    fn drop(&mut self) {
        let mut index = lock(&self.inner.index);
        if index.pass_mut(self.generation).is_some() {
            index.pass = None;
        }
    }
}

/// Fills the first places with `first` on `threads` threads, which may use every CPU because nothing else runs yet.
fn fill((inner, first, threads): (&Inner, &[ExpertId], usize)) -> Result<(), CacheError> {
    let next = Mutex::new(first.iter().enumerate());
    let run = || -> Result<(), CacheError> {
        let mut buffer = AlignedBuffer::new(SLOT_STRIDE);
        loop {
            let Some((place, id)) = lock(&next).next() else {
                return Ok(());
            };
            let mut target = inner.places[place]
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            inner.read((*id, &mut buffer, &mut target[..]))?;
            drop(target);
            let mut index = lock(&inner.index);
            index.held[place] = Some(*id);
            index.place_of[id.index()] = u32::try_from(place).unwrap_or(NOWHERE);
        }
    };
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.max(1)).map(|_| scope.spawn(run)).collect();
        workers
            .into_iter()
            .try_for_each(|worker| match worker.join() {
                Ok(result) => result,
                Err(panic) => std::panic::resume_unwind(panic),
            })
    })?;
    inner.counters.bytes.store(0, Ordering::Relaxed);
    inner.counters.read_nanos.store(0, Ordering::Relaxed);
    Ok(())
}
