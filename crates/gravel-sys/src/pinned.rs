//! Pinned, GPU-visible host memory with exact accounting.
//!
//! Every byte goes through one [`PinPool`], which holds the owner's budget and counts what is pinned
//! right now. A request that the budget or the driver cannot honour fails with the numbers;
//! nothing is ever pinned partially or shrunk silently.

use crate::cuda::{Context, HostView, check, ffi};
use gravel_metrics::units;
use std::ffi::c_void;
use std::fs;
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// A limit in bytes for an error, in which 0 means that it could not be read.
fn known(bytes: u64) -> String {
    match bytes {
        0 => "unknown".to_owned(),
        _ => units::limit(bytes),
    }
}

/// Alignment of pinned regions, so transparent huge pages can back them.
const HUGE_PAGE: usize = 2 << 20;

/// A refused or failed pin. Every variant carries the numbers needed to act on it.
#[derive(Debug, thiserror::Error)]
pub enum PinError {
    /// The request exceeds what this pool was allowed.
    #[error(
        "pinning {} refused: {} of the {} budget are already pinned",
        units::bytes(*requested as u64),
        units::bytes(*pinned as u64),
        units::bytes(*budget as u64)
    )]
    OverBudget {
        /// Bytes asked for.
        requested: usize,
        /// Bytes this pool holds now.
        pinned: usize,
        /// The pool's limit.
        budget: usize,
    },
    /// The host could not provide the address space.
    #[error("mmap of {} failed: {source}", units::bytes(*requested as u64))]
    Map {
        /// Bytes asked for.
        requested: usize,
        /// The operating system's error.
        source: std::io::Error,
    },
    /// The driver refused to pin the region.
    #[error(
        "the driver could not pin {} with {} already pinned by this pool, {} of RAM available and {} \
         RLIMIT_MEMLOCK: {source}",
        units::bytes(*requested as u64),
        units::bytes(*pinned as u64),
        known(available_kib.saturating_mul(1024)),
        known(*locked_limit)
    )]
    Register {
        /// Bytes asked for.
        requested: usize,
        /// Bytes this pool holds now.
        pinned: usize,
        /// `MemAvailable`, in KiB, or 0 if unreadable.
        available_kib: u64,
        /// The soft locked-memory limit, or 0 if unreadable.
        locked_limit: u64,
        /// The driver's error.
        source: crate::cuda::CudaError,
    },
    /// A size calculation overflowed.
    #[error("a pin of {} overflows when rounded to pages", units::bytes(*.0 as u64))]
    TooLarge(usize),
}

/// What a pool holds right now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinReport {
    /// The pool's limit in bytes.
    pub budget: usize,
    /// Bytes pinned now, rounded up to whole pages, exactly as registered with the driver.
    pub pinned: usize,
    /// The most ever pinned at once.
    pub peak: usize,
    /// Live regions.
    pub regions: usize,
}

/// The counters shared by a pool and its regions.
#[derive(Debug)]
struct PoolState {
    /// The limit in bytes.
    budget: usize,
    /// Bytes pinned now.
    pinned: AtomicUsize,
    /// The most ever pinned at once.
    peak: AtomicUsize,
    /// Live regions.
    regions: AtomicUsize,
}

/// A budget for pinned memory.
#[derive(Clone, Debug)]
pub struct PinPool(Arc<PoolState>);

/// Rounds a byte count up to a multiple of the huge page size.
fn round_to_huge_page(bytes: usize) -> Option<usize> {
    Some(bytes.checked_add(HUGE_PAGE - 1)? & !(HUGE_PAGE - 1))
}

/// Reads `MemAvailable` from `/proc/meminfo`, in KiB. 0 if it cannot be read.
#[must_use]
pub fn available_kib() -> u64 {
    fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| {
            let line = text
                .lines()
                .find(|line| line.starts_with("MemAvailable:"))?;
            line.split_whitespace().nth(1)?.parse().ok()
        })
        .unwrap_or(0)
}

/// Reads the soft `RLIMIT_MEMLOCK` in bytes, `u64::MAX` for none. 0 if it cannot be read.
#[must_use]
pub fn locked_limit() -> u64 {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `limit` is a valid out-pointer for the duration of the call.
    match unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &raw mut limit) } {
        0 => limit.rlim_cur,
        _ => 0,
    }
}

impl PinPool {
    /// Creates a pool that may pin at most `budget` bytes.
    #[must_use]
    pub fn new(budget: usize) -> Self {
        Self(Arc::new(PoolState {
            budget,
            pinned: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            regions: AtomicUsize::new(0),
        }))
    }

    /// Returns what this pool holds right now.
    #[must_use]
    pub fn report(&self) -> PinReport {
        PinReport {
            budget: self.0.budget,
            pinned: self.0.pinned.load(Ordering::Acquire),
            peak: self.0.peak.load(Ordering::Acquire),
            regions: self.0.regions.load(Ordering::Acquire),
        }
    }

    /// Pins `bytes` of zeroed host memory for the host to fill, with the same accounting as
    /// [`Self::pin`]. No device address of it exists, so plain slices are sound.
    ///
    /// # Errors
    ///
    /// As [`Self::pin`].
    pub fn pin_bytes(&self, request: (&Context, usize)) -> Result<PinnedBytes, PinError> {
        Ok(PinnedBytes(self.pin(request)?))
    }

    /// Takes `bytes` from the budget, or says why not.
    fn reserve(&self, bytes: usize) -> Result<(), PinError> {
        let refused = |pinned| PinError::OverBudget {
            requested: bytes,
            pinned,
            budget: self.0.budget,
        };
        self.0
            .pinned
            .try_update(Ordering::AcqRel, Ordering::Acquire, |pinned| {
                pinned
                    .checked_add(bytes)
                    .filter(|total| *total <= self.0.budget)
            })
            .map_err(refused)?;
        Ok(())
    }

    /// Pins `bytes` of new zeroed host memory, rounded up to a 2 MiB multiple, and maps it for
    /// every context. The returned region's [`PinnedRegion::len`] is the exact amount accounted.
    /// `context` is any live context; the mapping is portable across all of them.
    ///
    /// # Errors
    ///
    /// Fails if the pool's budget would be exceeded, or if the host or the driver cannot provide
    /// the memory. Nothing stays pinned or reserved on failure.
    pub fn pin(&self, (context, bytes): (&Context, usize)) -> Result<PinnedRegion, PinError> {
        let rounded = round_to_huge_page(bytes).ok_or(PinError::TooLarge(bytes))?;
        self.reserve(rounded)?;
        let unreserve = || {
            self.0.pinned.fetch_sub(rounded, Ordering::AcqRel);
        };

        let mapping = match Mapping::new(rounded) {
            Ok(mapping) => mapping,
            Err(source) => {
                unreserve();
                return Err(PinError::Map {
                    requested: rounded,
                    source,
                });
            }
        };

        let registered = context.make_current().and_then(|()| {
            // SAFETY: the mapping is valid for `rounded` bytes and outlives the registration, which
            // `PinnedRegion::drop` removes before unmapping.
            let code = unsafe {
                ffi::cuMemHostRegister_v2(
                    mapping.start.cast(),
                    rounded,
                    ffi::HOST_PORTABLE | ffi::HOST_DEVICEMAP,
                )
            };
            check(("cuMemHostRegister", code))
        });
        if let Err(source) = registered {
            unreserve();
            return Err(PinError::Register {
                requested: rounded,
                pinned: self.0.pinned.load(Ordering::Acquire),
                available_kib: available_kib(),
                locked_limit: locked_limit(),
                source,
            });
        }

        let pinned = self.0.pinned.load(Ordering::Acquire);
        self.0.peak.fetch_max(pinned, Ordering::AcqRel);
        self.0.regions.fetch_add(1, Ordering::AcqRel);
        Ok(PinnedRegion {
            pool: self.clone(),
            context: context.clone(),
            view: HostView {
                pointer: mapping.start,
                bytes: rounded,
            },
            _mapping: mapping,
        })
    }
}

/// An anonymous private mapping aligned to 2 MiB, unmapped on drop.
#[derive(Debug)]
pub(crate) struct Mapping {
    /// The aligned start.
    start: *mut u8,
    /// The whole mapping's start, including alignment slack.
    base: *mut c_void,
    /// The whole mapping's length.
    length: usize,
}

// SAFETY: the mapping is plain process memory, owned by this value.
unsafe impl Send for Mapping {}
// SAFETY: as above; this type exposes no access to the memory.
unsafe impl Sync for Mapping {}

impl Mapping {
    /// Maps `bytes` aligned to 2 MiB and asks for huge pages, which keeps the IOMMU and the driver's
    /// page tables small. Huge pages are advice: the region works without them.
    pub(crate) fn new(bytes: usize) -> std::io::Result<Self> {
        Self::map((bytes, 0))
    }

    /// Like [`Mapping::new`], but reserves no RAM or swap for the range, so that a sparse table larger than both can be
    /// mapped and only the pages it touches take memory. Under the default overcommit rule Linux refuses an ordinary
    /// private mapping larger than the RAM and swap there are.
    pub(crate) fn sparse(bytes: usize) -> std::io::Result<Self> {
        Self::map((bytes, libc::MAP_NORESERVE))
    }

    /// Maps `bytes` aligned to 2 MiB with extra `mmap` flags, and asks for huge pages.
    fn map((bytes, flags): (usize, libc::c_int)) -> std::io::Result<Self> {
        let length = bytes + HUGE_PAGE;
        // SAFETY: a null hint with an anonymous private mapping touches no existing memory.
        let base = unsafe {
            libc::mmap(
                ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | flags,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }

        let slack = base.cast::<u8>().align_offset(HUGE_PAGE);
        // SAFETY: `slack` is below 2 MiB, so the result stays inside the mapping.
        let start = unsafe { base.cast::<u8>().add(slack) };
        // SAFETY: the range lies in the mapping just created, and the advice cannot fail unsoundly.
        let _ = unsafe { libc::madvise(start.cast(), bytes, libc::MADV_HUGEPAGE) };
        Ok(Self {
            start,
            base,
            length,
        })
    }

    /// The aligned start, valid for the bytes asked for.
    pub(crate) fn start(&self) -> *mut u8 {
        self.start
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: this value owns exactly this mapping and unmaps it once.
        let _ = unsafe { libc::munmap(self.base, self.length) };
    }
}

/// Host memory pinned by the driver and mapped for every context. Unpinned and released on drop.
#[derive(Debug)]
pub struct PinnedRegion {
    /// The pool to give the bytes back to.
    pool: PinPool,
    /// The context to unregister through.
    context: Context,
    /// The memory.
    view: HostView,
    /// Owns the address range; dropped after the registration is removed.
    _mapping: Mapping,
}

impl PinnedRegion {
    /// Returns the memory.
    #[must_use]
    pub fn view(&self) -> &HostView {
        &self.view
    }

    /// Returns the size in bytes, which is the amount this region holds from the pool.
    #[must_use]
    pub fn len(&self) -> usize {
        self.view.len()
    }

    /// Returns whether the region has no bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.view.is_empty()
    }
}

impl Drop for PinnedRegion {
    fn drop(&mut self) {
        if self.context.make_current().is_ok() {
            // SAFETY: this value registered this range and removes the registration once.
            let _ = unsafe { ffi::cuMemHostUnregister(self.view.pointer.cast()) };
        }

        self.pool
            .0
            .pinned
            .fetch_sub(self.view.bytes, Ordering::AcqRel);
        self.pool.0.regions.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Pinned memory owned by the host while it is filled. [`Self::freeze`] makes it readable by copies.
#[derive(Debug)]
pub struct PinnedBytes(PinnedRegion);

impl PinnedBytes {
    /// Returns the bytes.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the mapping is valid and initialized (zeroed by the kernel) for its length, the
        // borrow is exclusive, and no device address of it was ever handed out.
        unsafe { slice::from_raw_parts_mut(self.0.view.pointer, self.0.view.bytes) }
    }

    /// Makes the memory immutable for the rest of its life.
    #[must_use]
    pub fn freeze(self) -> FrozenRegion {
        FrozenRegion(Arc::new(FrozenOwner {
            region: self.0,
            readers: Mutex::new(Vec::new()),
        }))
    }
}

/// The owner of frozen memory.
#[derive(Debug)]
struct FrozenOwner {
    /// The memory.
    region: PinnedRegion,
    /// The contexts that may have a copy in flight.
    readers: Mutex<Vec<Context>>,
}

impl Drop for FrozenOwner {
    fn drop(&mut self) {
        let readers = self
            .readers
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        for context in readers.iter() {
            let _ = context.synchronize();
        }
    }
}

/// Pinned memory that nothing writes any more. Cloning shares it, and it lends plain slices while
/// asynchronous copies read it. Dropping the last owner waits for copies in flight.
#[derive(Clone, Debug)]
pub struct FrozenRegion(Arc<FrozenOwner>);

impl FrozenRegion {
    /// Returns the bytes.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        let view = &self.0.region.view;
        // SAFETY: the mapping is valid and initialized for its length, and nothing can write it: no
        // device address or exclusive borrow of it exists after `freeze`.
        unsafe { slice::from_raw_parts(view.pointer, view.bytes) }
    }

    /// Returns a range to copy from, or `None` if it does not fit. The range shares ownership.
    #[must_use]
    pub fn range(&self, (offset, bytes): (usize, usize)) -> Option<FrozenRange> {
        let end = offset.checked_add(bytes)?;
        (end <= self.as_slice().len()).then(|| FrozenRange {
            region: self.clone(),
            offset,
            bytes,
        })
    }
}

/// A range of a [`FrozenRegion`], the source of an asynchronous copy.
#[derive(Clone, Debug)]
pub struct FrozenRange {
    /// The memory.
    region: FrozenRegion,
    /// Offset into it.
    offset: usize,
    /// Length.
    bytes: usize,
}

impl FrozenRange {
    /// Returns the bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.region.as_slice()[self.offset..self.offset + self.bytes]
    }

    /// Records that `context` may read this region until it is next idle.
    pub(crate) fn keep_until_idle(&self, context: &Context) {
        let mut readers = self
            .region
            .0
            .readers
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !readers.iter().any(|known| known.is_same(context)) {
            readers.push(context.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{HUGE_PAGE, PinError, PinPool, round_to_huge_page};
    use crate::cuda::{Context, Device};
    use std::sync::atomic::Ordering;

    mod round_to_huge_page_sizes {
        use super::{HUGE_PAGE, round_to_huge_page};

        #[test]
        fn rounds_up_and_reports_overflow() {
            assert_eq!(round_to_huge_page(1), Some(HUGE_PAGE));
            assert_eq!(round_to_huge_page(HUGE_PAGE), Some(HUGE_PAGE));
            assert_eq!(round_to_huge_page(usize::MAX), None);
        }
    }

    mod pin_pool {
        use super::{Context, Device, HUGE_PAGE, Ordering, PinError, PinPool};

        #[test]
        #[ignore = "needs a GPU"]
        fn accounts_exactly_and_gives_back_on_drop() {
            let context = Context::new(&Device::get(0).unwrap()).unwrap();
            let pool = PinPool::new(4 * HUGE_PAGE);
            let first = pool.pin((&context, 1)).unwrap();
            assert_eq!(first.len(), HUGE_PAGE);
            let second = pool.pin((&context, HUGE_PAGE + 1)).unwrap();
            assert_eq!(pool.report().pinned, 3 * HUGE_PAGE);
            assert_eq!(pool.report().regions, 2);
            drop(second);
            assert_eq!(pool.report().pinned, HUGE_PAGE);
            assert_eq!(pool.report().peak, 3 * HUGE_PAGE);
            first.view().atomic_u32(4).store(9, Ordering::Release);
            assert_ne!(context.device_pointer(first.view()).unwrap().0, 0);
        }

        #[test]
        #[ignore = "needs a GPU"]
        fn ordered_copies_land_in_order_and_survive_the_sources() {
            for ordinal in 0..2 {
                let context = Context::new(&Device::get(ordinal).unwrap()).unwrap();
                let pool = PinPool::new(64 << 20);
                let stream = context.stream().unwrap();
                let buffer = context.alloc(32 << 20).unwrap();
                let mut bytes = pool.pin_bytes((&context, 32 << 20)).unwrap();
                bytes.as_mut_slice().fill(7);
                let frozen = bytes.freeze();
                assert!(frozen.range((32 << 20, 1)).is_none());
                let range = frozen.range((0, 32 << 20)).unwrap();
                stream.copy_frozen((&buffer, 0, &range)).unwrap();
                // Queued behind a long copy, so it must be staged before its source changes.
                let mut table = [9u32; 64];
                stream.write((&buffer, 0, table.as_slice())).unwrap();
                table.fill(0);
                drop((range, frozen));
                assert_eq!(pool.report().pinned, 0, "the last owner unpins");
                stream.sync().unwrap();
                let mut back = vec![0u8; 32 << 20];
                buffer.read((0, back.as_mut_slice())).unwrap();
                assert!(
                    back[..256]
                        .iter()
                        .enumerate()
                        .all(|(at, b)| *b == [9, 0, 0, 0][at % 4])
                );
                assert!(back[256..].iter().all(|byte| *byte == 7));
                assert_eq!(table[0], 0);
            }
        }

        #[test]
        #[ignore = "needs a GPU"]
        fn host_copies_are_refused_during_capture_and_allowed_after() {
            let context = Context::new(&Device::get(0).unwrap()).unwrap();
            let (stream, other) = (context.stream().unwrap(), context.stream().unwrap());
            let buffer = context.alloc(64).unwrap();
            let capture = stream.begin_capture().unwrap();
            let refused = stream.write((&buffer, 0, &[1u32])).unwrap_err();
            assert!(matches!(refused, crate::cuda::CudaError::CopyInCapture));
            drop(capture);
            let event = context.event().unwrap();
            other.write((&buffer, 0, &[5u32])).unwrap();
            event.record(&other).unwrap();
            stream.wait_event(&event).unwrap();
            stream.write((&buffer, 4, &[6u32])).unwrap();
            stream.sync().unwrap();
            let mut back = [0u32; 2];
            buffer.read((0, &mut back)).unwrap();
            assert_eq!(back, [5, 6]);
        }

        #[test]
        #[ignore = "needs a GPU"]
        fn refuses_over_budget_with_the_numbers_and_keeps_nothing() {
            let context = Context::new(&Device::get(0).unwrap()).unwrap();
            let pool = PinPool::new(HUGE_PAGE);
            let error = pool.pin((&context, HUGE_PAGE + 1)).unwrap_err();
            assert!(matches!(
                error,
                PinError::OverBudget {
                    requested,
                    pinned: 0,
                    budget: HUGE_PAGE,
                } if requested == 2 * HUGE_PAGE
            ));
            assert_eq!(pool.report().pinned, 0);
            assert_eq!(pool.report().regions, 0);
        }
    }
}
