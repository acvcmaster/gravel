//! Anonymous mappings, the RAM available and the locked-memory limit, from `mmap`, `/proc/meminfo` and `getrlimit`.

use std::ffi::c_void;
use std::fs;
use std::ptr;

/// Alignment of mappings, so transparent huge pages can back them.
const HUGE_PAGE: usize = 2 << 20;

/// Reads `MemAvailable` from `/proc/meminfo`, in bytes, or `None` if it cannot be read.
pub(crate) fn available_bytes() -> Option<u64> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    let line = text
        .lines()
        .find(|line| line.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

/// Reads the soft `RLIMIT_MEMLOCK` in bytes, `u64::MAX` for none. 0 if it cannot be read.
pub(crate) fn locked_limit() -> u64 {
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
