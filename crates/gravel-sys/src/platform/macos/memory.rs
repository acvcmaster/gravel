//! Anonymous mappings, the RAM available and the locked-memory limit, from `mmap`, `host_statistics64` and
//! `getrlimit`.
//!
//! On a Mac the GPU and the CPU share this RAM, so the same figure bounds both (`docs/spec/macos.md`).

use std::ffi::c_void;
use std::ptr;

unsafe extern "C" {
    /// The host port of this task, from the Mach interface of `libSystem` (deprecated in `libc` in favour of another
    /// crate, which this one does not take for one function).
    fn mach_host_self() -> libc::mach_port_t;
}

/// Alignment of mappings, as on Linux. Apple Silicon has no huge pages for user memory; 2 MiB is a multiple of its
/// 16 KiB pages.
const ALIGNMENT: usize = 2 << 20;

/// The memory that can be had without swapping: free, inactive, purgeable and speculative pages, in bytes, or `None`
/// if the system does not say. Compressed pages are not counted.
pub(crate) fn available_bytes() -> Option<u64> {
    // SAFETY: an all-zero `vm_statistics64` is valid, and is filled by the call.
    let mut counts: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: the call takes no arguments and returns this task's host port.
    let host = unsafe { mach_host_self() };
    // SAFETY: the host port is this task's, and `counts` holds `count` integers, which the call fills.
    let status = unsafe {
        libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            (&raw mut counts).cast(),
            &raw mut count,
        )
    };
    if status != libc::KERN_SUCCESS {
        return None;
    }

    // SAFETY: `vm_page_size` is a constant that the system sets before any code runs.
    let page = u64::try_from(unsafe { libc::vm_page_size }).ok()?;
    let pages = u64::from(counts.free_count)
        + u64::from(counts.inactive_count)
        + u64::from(counts.purgeable_count)
        + u64::from(counts.speculative_count);
    Some(pages.saturating_mul(page))
}

/// Reads the soft `RLIMIT_MEMLOCK` in bytes, `u64::MAX` for none. 0 if it cannot be read. Nothing is pinned on macOS.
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
    /// Maps `bytes` aligned to 2 MiB.
    pub(crate) fn new(bytes: usize) -> std::io::Result<Self> {
        Self::map(bytes)
    }

    /// As [`Mapping::new`]: macOS reserves nothing for an anonymous mapping, so only the pages touched take memory.
    pub(crate) fn sparse(bytes: usize) -> std::io::Result<Self> {
        Self::map(bytes)
    }

    /// Maps `bytes` aligned to 2 MiB.
    fn map(bytes: usize) -> std::io::Result<Self> {
        let length = bytes + ALIGNMENT;
        // SAFETY: a null hint with an anonymous private mapping touches no existing memory.
        let base = unsafe {
            libc::mmap(
                ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }

        let slack = base.cast::<u8>().align_offset(ALIGNMENT);
        // SAFETY: `slack` is below 2 MiB, so the result stays inside the mapping.
        let start = unsafe { base.cast::<u8>().add(slack) };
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
