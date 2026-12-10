//! A fixed pool for per-layer batches: the caller publishes `n` items and joins the work.
//!
//! This is not a general scheduler. One word holds `epoch | item count | next item`, and a thread
//! claims an item with a `fetch_add` on it, so a claim is either valid for the current batch or
//! visibly past its end. A claim made on a batch keeps that batch alive, because `run` does not
//! return until every item has reported in, so the job pointers read after a claim are current.
//!
//! Idle workers spin for a set time and then sleep on a futex. Lost wake-ups are excluded by a
//! Dekker pattern over `SeqCst` operations. A sleeper registers in `sleepers` and then rechecks the
//! batch word; the caller publishes the batch word and then reads `sleepers`. One of them must see
//! the other. The generation word closes the remaining gap between the recheck and the wait.

use crate::topology::{TopologyError, pin_current_thread};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Bits of the batch word holding the next item.
const INDEX_BITS: u32 = 20;
/// Bits of the batch word holding the item count.
const COUNT_BITS: u32 = 20;
/// The mask of the index or the count.
const FIELD_MASK: u64 = (1 << INDEX_BITS) - 1;
/// The largest number of items in one batch. Overshoot by claiming threads must not reach the
/// count field, so the index field leaves room above this for every possible thread.
pub const MAX_ITEMS: usize = 1 << (INDEX_BITS - 1);
/// `pause` iterations between looks at the clock while spinning.
const SPINS_PER_CLOCK_CHECK: u32 = 32;
/// `pause` iterations the caller waits for stragglers before yielding the CPU.
const JOIN_SPINS_BEFORE_YIELD: u32 = 4096;

/// A failure building a pool.
#[derive(Debug, thiserror::Error)]
pub enum PoolError {
    /// The layout or a pin failed.
    #[error(transparent)]
    Topology(#[from] TopologyError),
    /// A worker thread could not start.
    #[error("cannot start a worker: {0}")]
    Spawn(std::io::Error),
    /// A pool needs a thread, the caller at least.
    #[error("a pool needs at least one thread")]
    NoThreads,
}

/// How a pool is built.
#[derive(Clone, Debug)]
pub struct PoolConfig {
    /// Threads including the caller, when `cpus` is empty.
    pub threads: usize,
    /// Logical CPUs to pin to, the caller's first. Empty leaves every thread unpinned.
    pub cpus: Vec<usize>,
    /// Whether to pin the calling thread to the first CPU.
    pub pin_caller: bool,
    /// How long an idle worker spins before it sleeps.
    pub spin: Duration,
}

/// One item of a batch, as seen by the thread that runs it.
#[derive(Clone, Copy, Debug)]
pub struct Item {
    /// The position of the item in the batch.
    pub index: usize,
    /// The running thread: 0 is the caller, and the index is unique among running threads.
    pub worker: usize,
}

/// A counter on its own cache line.
#[repr(align(64))]
struct Padded<T>(T);

/// Calls the closure behind `data` for one item.
type Trampoline = unsafe fn(*const (), Item);

/// State shared by the caller and the workers.
struct Shared {
    /// `epoch << 40 | count << 20 | next`.
    batch: Padded<AtomicU64>,
    /// Items finished in the current batch.
    done: Padded<AtomicUsize>,
    /// The futex word: changes whenever a batch or a shutdown is published.
    generation: Padded<AtomicU32>,
    /// Workers on their way to sleep or asleep.
    sleepers: Padded<AtomicU32>,
    /// The closure of the current batch.
    job_data: AtomicPtr<()>,
    /// The trampoline of the current batch, as an address.
    job_call: AtomicUsize,
    /// Whether an item panicked in this batch.
    panicked: AtomicBool,
    /// Workers should exit.
    shutdown: AtomicBool,
    /// How long a worker spins before sleeping.
    spin: Duration,
    /// Futex waits that were entered, for tests and benchmarks.
    parks: AtomicU64,
}

/// A fixed set of threads. `run` takes `&mut self`, so batches never overlap.
pub struct WorkerPool {
    /// State shared with the workers.
    shared: Arc<Shared>,
    /// The workers.
    handles: Vec<JoinHandle<()>>,
    /// The epoch of the last batch.
    epoch: u64,
}

impl WorkerPool {
    /// Starts the workers, each pinned as configured.
    ///
    /// # Errors
    /// [`PoolError`] if a thread cannot start or the kernel refuses a pin of the caller. A worker
    /// that cannot pin itself is reported here too, and no pool is returned.
    pub fn new(config: &PoolConfig) -> Result<Self, PoolError> {
        let threads = match config.cpus.len() {
            0 => config.threads,
            pinned => pinned,
        };
        if threads == 0 {
            return Err(PoolError::NoThreads);
        }

        if config.pin_caller
            && let Some(cpu) = config.cpus.first()
        {
            pin_current_thread(*cpu)?;
        }

        let shared = Arc::new(Shared {
            batch: Padded(AtomicU64::new(0)),
            done: Padded(AtomicUsize::new(0)),
            generation: Padded(AtomicU32::new(0)),
            sleepers: Padded(AtomicU32::new(0)),
            job_data: AtomicPtr::new(std::ptr::null_mut()),
            job_call: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            spin: config.spin,
            parks: AtomicU64::new(0),
        });
        let mut pool = Self {
            shared,
            handles: Vec::with_capacity(threads - 1),
            epoch: 0,
        };
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        for worker in 1..threads {
            let shared = Arc::clone(&pool.shared);
            let cpu = config.cpus.get(worker).copied();
            let started = started_tx.clone();
            let handle = std::thread::Builder::new()
                .name(format!("gravel-cpu-{worker}"))
                .spawn(move || {
                    let pinned = cpu.map_or(Ok(()), pin_current_thread);
                    let failed = pinned.is_err();
                    let sent = started.send(pinned);
                    drop(started);
                    if !failed && sent.is_ok() {
                        worker_loop(&shared, worker);
                    }
                })
                .map_err(PoolError::Spawn)?;
            pool.handles.push(handle);
        }

        drop(started_tx);
        for outcome in started_rx {
            outcome?;
        }

        Ok(pool)
    }

    /// Threads taking part, including the caller.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.handles.len() + 1
    }

    /// Futex waits entered so far by all workers.
    #[must_use]
    pub fn parks(&self) -> u64 {
        self.shared.parks.load(Ordering::Relaxed)
    }

    /// Runs `body` once for each index below `items`. The calling thread takes part as worker 0,
    /// and returns after every item has finished, so `body` may borrow from the caller's stack.
    ///
    /// # Panics
    /// If `items` exceeds [`MAX_ITEMS`], or to continue a panic from `body` once all items have
    /// finished.
    pub fn run<F: Fn(Item) + Sync>(&mut self, (items, body): (usize, &F)) {
        assert!(items <= MAX_ITEMS, "{items} items exceed {MAX_ITEMS}");
        if items == 0 {
            return;
        }

        let shared = &*self.shared;
        shared.done.0.store(0, Ordering::Relaxed);
        shared.panicked.store(false, Ordering::Relaxed);
        shared.job_data.store(
            std::ptr::from_ref(body).cast_mut().cast(),
            Ordering::Relaxed,
        );
        shared
            .job_call
            .store(trampoline::<F> as *const () as usize, Ordering::Relaxed);
        self.epoch += 1;
        let word = (self.epoch << (INDEX_BITS + COUNT_BITS)) | ((items as u64) << INDEX_BITS);
        shared.batch.0.store(word, Ordering::SeqCst);
        shared.generation.0.fetch_add(1, Ordering::SeqCst);
        let sleeping = shared.sleepers.0.load(Ordering::SeqCst);
        if sleeping != 0 && items > 1 {
            let wanted = u32::try_from(items - 1).unwrap_or(u32::MAX).min(sleeping);
            futex_wake((&shared.generation.0, wanted));
        }

        drain(shared, 0);
        let mut spins = 0u32;
        while shared.done.0.load(Ordering::Acquire) != items {
            std::hint::spin_loop();
            spins += 1;
            if spins == JOIN_SPINS_BEFORE_YIELD {
                std::thread::yield_now();
                spins = 0;
            }
        }

        if shared.panicked.load(Ordering::Acquire) {
            resume_unwind(Box::new("a pool item panicked"));
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.generation.0.fetch_add(1, Ordering::SeqCst);
        futex_wake((&self.shared.generation.0, u32::MAX >> 1));
        for handle in self.handles.drain(..) {
            drop(handle.join());
        }
    }
}

/// Casts the pointer back to the closure and calls it.
///
/// # Safety
/// `data` must point to a live `F`.
unsafe fn trampoline<F: Fn(Item) + Sync>(data: *const (), item: Item) {
    // SAFETY: `run` stored a reference to an `F` here, and keeps it alive until all items are done.
    let body = unsafe { &*data.cast::<F>() };
    body(item);
}

/// True if a batch word has an unclaimed item.
fn has_items(word: u64) -> bool {
    (word & FIELD_MASK) < ((word >> INDEX_BITS) & FIELD_MASK)
}

/// Claims and runs items until the current batch has none left.
fn drain(shared: &Shared, worker: usize) {
    while has_items(shared.batch.0.load(Ordering::Acquire)) {
        let word = shared.batch.0.fetch_add(1, Ordering::AcqRel);
        if !has_items(word) {
            return;
        }

        let index = (word & FIELD_MASK) as usize;
        let data = shared.job_data.load(Ordering::Relaxed);
        let call = shared.job_call.load(Ordering::Relaxed) as *const ();
        // SAFETY: the address was stored by `run` from a `Trampoline`, and the claim above
        // guarantees that this is the current batch's value, which it cannot replace before this
        // item has reported in.
        let call = unsafe { std::mem::transmute::<*const (), Trampoline>(call) };
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: as above, `run` keeps the closure behind `data` alive until `done` counts
            // this item, which happens below.
            unsafe { call(data.cast_const(), Item { index, worker }) };
        }));
        if let Err(payload) = outcome {
            shared.panicked.store(true, Ordering::Release);
            drop(payload);
        }

        shared.done.0.fetch_add(1, Ordering::Release);
    }
}

/// The body of a worker thread.
fn worker_loop(shared: &Shared, worker: usize) {
    loop {
        drain(shared, worker);
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }

        if spin_for_work(shared) {
            continue;
        }

        let generation = shared.generation.0.load(Ordering::SeqCst);
        shared.sleepers.0.fetch_add(1, Ordering::SeqCst);
        let idle = !has_items(shared.batch.0.load(Ordering::SeqCst))
            && !shared.shutdown.load(Ordering::SeqCst);
        if idle {
            shared.parks.fetch_add(1, Ordering::Relaxed);
            futex_wait((&shared.generation.0, generation));
        }

        shared.sleepers.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Spins until there is work or a shutdown, up to the configured time. True if something appeared.
fn spin_for_work(shared: &Shared) -> bool {
    if shared.spin.is_zero() {
        return false;
    }

    let start = Instant::now();
    loop {
        for _ in 0..SPINS_PER_CLOCK_CHECK {
            if has_items(shared.batch.0.load(Ordering::Relaxed))
                || shared.shutdown.load(Ordering::Relaxed)
            {
                return true;
            }

            std::hint::spin_loop();
        }

        if start.elapsed() >= shared.spin {
            return false;
        }
    }
}

/// Sleeps while the futex word still holds the expected value.
fn futex_wait((word, expected): (&AtomicU32, u32)) {
    // SAFETY: the word outlives the call, and the kernel only reads it. A null timeout waits until
    // a wake, a signal or a value mismatch, all of which the caller's loop handles.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
            expected,
            std::ptr::null::<libc::timespec>(),
        )
    };
}

/// Wakes up to `count` threads waiting on the futex word.
fn futex_wake((word, count): (&AtomicU32, u32)) {
    // SAFETY: the word outlives the call. Wake only uses its address as a key.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG,
            count,
        )
    };
}

#[cfg(test)]
mod tests {
    use super::{Item, MAX_ITEMS, PoolConfig, WorkerPool, has_items};
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    /// An unpinned pool.
    fn pool(threads: usize, spin: Duration) -> WorkerPool {
        WorkerPool::new(&PoolConfig {
            threads,
            cpus: Vec::new(),
            pin_caller: false,
            spin,
        })
        .unwrap()
    }

    mod has_items_word {
        use super::has_items;

        #[test]
        fn compares_next_to_count() {
            assert!(has_items(2 << 20));
            assert!(!has_items((2 << 20) | 2));
            assert!(!has_items((2 << 20) | 3));
        }
    }

    mod run {
        use super::{AtomicU32, AtomicUsize, Duration, Instant, Item, MAX_ITEMS, Ordering, pool};

        /// Waits for all threads to arrive at the batch, proving each was awake for it.
        fn rendezvous(arrived: &AtomicUsize, expected: usize) {
            arrived.fetch_add(1, Ordering::AcqRel);
            let deadline = Instant::now() + Duration::from_secs(20);
            while arrived.load(Ordering::Acquire) < expected {
                assert!(Instant::now() < deadline, "a worker was not woken");
                std::hint::spin_loop();
            }
        }

        #[test]
        fn runs_each_item_exactly_once_over_many_batches() {
            let mut pool = pool(8, Duration::from_micros(20));
            let mut state = 1u64;
            for _ in 0..20_000 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let items = (state >> 58) as usize + 1;
                let counts: Vec<AtomicU32> = (0..items).map(|_| AtomicU32::new(0)).collect();
                pool.run((items, &|item: Item| {
                    counts[item.index].fetch_add(1, Ordering::Relaxed);
                }));
                assert!(
                    counts
                        .iter()
                        .all(|count| count.load(Ordering::Relaxed) == 1)
                );
            }
        }

        #[test]
        fn wakes_every_parked_worker_every_time() {
            let threads = 6;
            for spin in [0, 3, 50] {
                let mut pool = pool(threads, Duration::from_micros(spin));
                let mut state = 7u64;
                for round in 0..4000 {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    // Pauses near the spin limit race the sleep path against the publication.
                    let pause = if round % 64 == 0 {
                        300
                    } else {
                        (state >> 57) % 80
                    };
                    let start = Instant::now();
                    while start.elapsed() < Duration::from_micros(pause) {
                        std::hint::spin_loop();
                    }

                    let arrived = AtomicUsize::new(0);
                    pool.run((threads, &|_: Item| rendezvous(&arrived, threads)));
                }
            }
        }

        #[test]
        fn parks_workers_when_idle_and_wakes_them() {
            let threads = 4;
            let mut pool = pool(threads, Duration::from_micros(10));
            std::thread::sleep(Duration::from_millis(50));
            assert!(pool.parks() >= 3);
            let arrived = AtomicUsize::new(0);
            pool.run((threads, &|_: Item| rendezvous(&arrived, threads)));
        }

        #[test]
        fn gives_running_threads_distinct_worker_indexes() {
            let threads = 5;
            let mut pool = pool(threads, Duration::from_micros(50));
            let arrived = AtomicUsize::new(0);
            let seen: Vec<AtomicU32> = (0..threads).map(|_| AtomicU32::new(0)).collect();
            pool.run((threads, &|item: Item| {
                seen[item.worker].fetch_add(1, Ordering::Relaxed);
                rendezvous(&arrived, threads);
            }));
            assert!(seen.iter().all(|count| count.load(Ordering::Relaxed) == 1));
        }

        #[test]
        fn the_caller_alone_can_finish_a_batch() {
            let mut pool = pool(1, Duration::ZERO);
            let count = AtomicU32::new(0);
            pool.run((100, &|item: Item| {
                assert_eq!(item.worker, 0);
                count.fetch_add(1, Ordering::Relaxed);
            }));
            assert_eq!(count.load(Ordering::Relaxed), 100);
        }

        #[test]
        fn accepts_an_empty_batch() {
            let mut pool = pool(3, Duration::ZERO);
            pool.run((0, &|_: Item| panic!("no item should run")));
        }

        #[test]
        fn continues_a_panic_after_all_items_finished() {
            let mut pool = pool(4, Duration::from_micros(10));
            let finished = AtomicU32::new(0);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pool.run((32, &|item: Item| {
                    assert_ne!(item.index, 5, "planned");

                    finished.fetch_add(1, Ordering::Relaxed);
                }));
            }));
            assert!(result.is_err());
            assert_eq!(finished.load(Ordering::Relaxed), 31);
            let count = AtomicU32::new(0);
            pool.run((8, &|_: Item| {
                count.fetch_add(1, Ordering::Relaxed);
            }));
            assert_eq!(count.load(Ordering::Relaxed), 8);
        }

        #[test]
        #[should_panic(expected = "exceed")]
        fn refuses_more_items_than_the_word_holds() {
            let mut pool = pool(1, Duration::ZERO);
            pool.run((MAX_ITEMS + 1, &|_: Item| {}));
        }

        #[test]
        fn shuts_down_while_workers_are_parked_or_spinning() {
            for spin in [0, 1000] {
                for _ in 0..50 {
                    drop(pool(4, Duration::from_micros(spin)));
                }
            }
        }
    }
}
