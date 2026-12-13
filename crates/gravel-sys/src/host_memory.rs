//! Large ordinary memory of the host, which no card sees.

use std::slice;

use crate::pinned::Mapping;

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
    /// Maps `bytes` of zeroed memory. Only address space is taken, so this succeeds even if the RAM is not there.
    ///
    /// # Errors
    ///
    /// The operating system's refusal, also of 0 bytes and of more than there is address space.
    pub fn new(bytes: usize) -> std::io::Result<Self> {
        if bytes == 0 || isize::try_from(bytes).is_err() {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }

        Ok(Self {
            mapping: Mapping::new(bytes)?,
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
            memory.as_mut_slice()[4_999_999] = 7;
            assert_eq!(memory.as_slice().last(), Some(&7));
        }

        #[test]
        fn refuses_sizes_that_cannot_exist() {
            for bytes in [0, usize::MAX, 1 << 60] {
                assert!(HostMemory::new(bytes).is_err(), "{bytes}");
            }
        }
    }
}
