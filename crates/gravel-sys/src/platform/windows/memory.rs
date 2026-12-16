//! Committed memory from `VirtualAlloc`, the RAM available from `GlobalMemoryStatusEx`, and no locked-memory limit.

use std::ffi::c_void;
use std::ptr;

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

/// Alignment of mappings, as on Linux, where it lets huge pages back them.
const HUGE_PAGE: usize = 2 << 20;

/// The smaller of `ullAvailPhys` and `ullAvailPageFile` of `GlobalMemoryStatusEx`, in bytes, or `None` if it cannot be
/// read. `ullAvailPhys`, like `MemAvailable` on Linux, counts the cache that can be dropped (the standby list).
/// `ullAvailPageFile` is what this process can still commit (the commit limit, RAM plus page file, less the commit
/// charge of all processes). Windows has no overcommit, so every allocation here is committed in full when it is made
/// ([`Mapping::new`], and the memory the CUDA driver pins), and RAM that cannot be committed cannot be used.
pub(crate) fn available_bytes() -> Option<u64> {
    let mut status = MEMORYSTATUSEX {
        dwLength: u32::try_from(size_of::<MEMORYSTATUSEX>()).ok()?,
        ..MEMORYSTATUSEX::default()
    };
    // SAFETY: `status` is a valid out-structure with its length set, for the duration of the call.
    match unsafe { GlobalMemoryStatusEx(&raw mut status) } {
        0 => None,
        _ => Some(status.ullAvailPhys.min(status.ullAvailPageFile)),
    }
}

/// No limit: Windows does not count what the CUDA driver pins or what overlapped reads lock against a per-process
/// limit like `RLIMIT_MEMLOCK`. (`VirtualLock` has one, the minimum working set, but nothing here uses it.)
pub(crate) fn locked_limit() -> u64 {
    u64::MAX
}

/// Committed, zeroed memory aligned to 2 MiB, released on drop.
#[derive(Debug)]
pub(crate) struct Mapping {
    /// The aligned start.
    start: *mut u8,
    /// The reservation's start, including alignment slack.
    base: *mut c_void,
}

// SAFETY: the memory is plain process memory, owned by this value.
unsafe impl Send for Mapping {}
// SAFETY: as above; this type exposes no access to the memory.
unsafe impl Sync for Mapping {}

impl Mapping {
    /// Reserves `bytes` and 2 MiB more of address space, and commits the 2 MiB aligned `bytes` inside it. Committing
    /// counts the bytes against the RAM and the page file, but takes RAM only for pages that are touched. Large pages
    /// need a privilege that ordinary users do not have, so they are not asked for.
    pub(crate) fn new(bytes: usize) -> std::io::Result<Self> {
        let length = bytes
            .checked_add(HUGE_PAGE)
            .ok_or(std::io::ErrorKind::InvalidInput)?;
        // SAFETY: a null address asks for a new reservation, which touches no existing memory.
        let base = unsafe { VirtualAlloc(ptr::null(), length, MEM_RESERVE, PAGE_READWRITE) };
        if base.is_null() {
            return Err(std::io::Error::last_os_error());
        }

        let slack = base.cast::<u8>().align_offset(HUGE_PAGE);
        let mapping = Self {
            start: base.cast::<u8>().wrapping_add(slack),
            base,
        };
        // SAFETY: the range lies inside the reservation just made, since `slack` is below 2 MiB.
        let committed =
            unsafe { VirtualAlloc(mapping.start.cast(), bytes, MEM_COMMIT, PAGE_READWRITE) };
        if committed.is_null() {
            return Err(std::io::Error::last_os_error());
        }

        Ok(mapping)
    }

    /// The same as [`Mapping::new`]: Windows has no overcommit, so a range cannot be committed without counting it.
    pub(crate) fn sparse(bytes: usize) -> std::io::Result<Self> {
        Self::new(bytes)
    }

    /// The aligned start, valid for the bytes asked for.
    pub(crate) fn start(&self) -> *mut u8 {
        self.start
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: this value owns exactly this reservation and releases it once, with a size of 0 as the call requires.
        let _ = unsafe { VirtualFree(self.base, 0, MEM_RELEASE) };
    }
}
