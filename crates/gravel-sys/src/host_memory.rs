//! Large ordinary memory of the host, which no card sees.

use std::slice;

use crate::platform::memory::Mapping;

/// The RAM available, in bytes: `MemAvailable` of `/proc/meminfo` on Linux; on Windows, which has no overcommit, the
/// smaller of the free RAM and what can still be committed (`ullAvailPhys` and `ullAvailPageFile` of
/// `GlobalMemoryStatusEx`). `None` if it cannot be read.
#[must_use]
pub fn available_bytes() -> Option<u64> {
    crate::platform::memory::available_bytes()
}

/// Zeroed memory for a large table, aligned to 2 MiB and backed by huge pages where the system has them. A random
/// access then rarely misses the TLB as well as the caches. It is not pinned, and takes RAM only where it was touched.
#[derive(Debug)]
pub struct HostMemory {
    /// Owns the address range.
    mapping: Mapping,
    /// Bytes of it that may be used.
    bytes: usize,
}

impl HostMemory {
    /// Maps `bytes` of zeroed memory. On Linux only address space is taken, and no RAM or swap is reserved, so this
    /// succeeds even if the RAM is not there. Windows has no overcommit: the bytes are committed, which counts them
    /// against the RAM and the page file but takes RAM only where they are touched, so more than both is refused.
    ///
    /// # Errors
    ///
    /// The operating system's refusal, also of 0 bytes and of more than there is address space.
    pub fn new(bytes: usize) -> std::io::Result<Self> {
        if bytes == 0 || isize::try_from(bytes).is_err() {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }

        Ok(Self {
            mapping: Mapping::sparse(bytes)?,
            bytes,
        })
    }

    /// The bytes.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: the mapping is valid and initialized (zeroed by the kernel) for `bytes`, and only `as_mut_slice`
        // writes it, which borrows this value exclusively.
        unsafe { slice::from_raw_parts(self.mapping.start(), self.bytes) }
    }

    /// The bytes, to fill.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as in `as_slice`, and the borrow is exclusive.
        unsafe { slice::from_raw_parts_mut(self.mapping.start(), self.bytes) }
    }
}

#[cfg(test)]
mod tests {
    mod new {
        use super::super::HostMemory;

        #[test]
        fn gives_zeroed_aligned_memory_of_the_exact_size() {
            let mut memory = HostMemory::new(5_000_000).unwrap();
            assert_eq!(memory.as_slice().len(), 5_000_000);
            assert_eq!(memory.as_slice().as_ptr().align_offset(2 << 20), 0);
            assert!(memory.as_slice().iter().all(|byte| *byte == 0));
            assert!(super::super::available_bytes().unwrap() > 0);
            memory.as_mut_slice()[4_999_999] = 7;
            assert_eq!(memory.as_slice().last(), Some(&7));
        }

        #[test]
        #[cfg(target_os = "linux")]
        fn maps_more_than_the_ram_and_swap_without_touching_it() {
            // Strict overcommit (mode 2) refuses this by design, whatever the flags.
            let strict = std::fs::read_to_string("/proc/sys/vm/overcommit_memory")
                .is_ok_and(|mode| mode.trim() == "2");
            if strict {
                return;
            }

            let memory = HostMemory::new(1 << 40).unwrap();
            assert_eq!(memory.as_slice().len(), 1 << 40);
        }

        #[test]
        fn refuses_sizes_that_cannot_exist() {
            for bytes in [0, usize::MAX, 1 << 60] {
                assert!(HostMemory::new(bytes).is_err(), "{bytes}");
            }
        }
    }
}
