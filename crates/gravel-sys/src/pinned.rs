//! Pinned, GPU-visible host memory with exact accounting.
//!
//! Every byte goes through one [`PinPool`], which holds the owner's budget and counts what is pinned
//! right now. A request that the budget or the driver cannot honour fails with the numbers;
//! nothing is ever pinned partially or shrunk silently.

use crate::cuda::{Context, HostView, check, ffi};
use std::ffi::c_void;
use std::fs;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Alignment of pinned regions, so transparent huge pages can back them.
const HUGE_PAGE: usize = 2 << 20;

/// A refused or failed pin. Every variant carries the numbers needed to act on it.
#[derive(Debug, thiserror::Error)]
pub enum PinError {
    /// The request exceeds what this pool was allowed.
    #[error(
        "pinning {requested} B refused: {pinned} B of the {budget} B budget are already pinned"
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
    #[error("mmap of {requested} B failed: {source}")]
    Map {
        /// Bytes asked for.
        requested: usize,
        /// The operating system's error.
        source: std::io::Error,
    },
    /// The driver refused to pin the region.
    #[error(
        "the driver could not pin {requested} B with {pinned} B already pinned by this pool, \
         {available_kib} KiB of RAM available and {locked_limit} B RLIMIT_MEMLOCK: {source}"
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
    #[error("a pin of {0} B overflows when rounded to pages")]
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

/// Reads `MemAvailable` from `/proc/meminfo`, in KiB.
fn available_kib() -> u64 {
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

/// Reads the soft `RLIMIT_MEMLOCK`.
fn locked_limit() -> u64 {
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
struct Mapping {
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
    fn new(bytes: usize) -> std::io::Result<Self> {
        let length = bytes + HUGE_PAGE;
        // SAFETY: a null hint with an anonymous private mapping touches no existing memory.
        let base = unsafe {
            libc::mmap(
                ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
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
