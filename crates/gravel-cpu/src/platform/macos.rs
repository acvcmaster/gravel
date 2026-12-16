//! macOS on Apple Silicon: the layout from `sysctl hw.perflevel*`, quality-of-service classes in place of affinity,
//! and `os_sync_wait_on_address` in place of futexes (macOS 14.4 and later).
//!
//! macOS cannot pin a thread to a core on Apple Silicon. A thread that would be pinned to performance cores asks for
//! the class `USER_INTERACTIVE`, which the scheduler keeps on them, and one that would be confined to efficiency cores
//! asks for `UTILITY`. That is a request, not a guarantee, so an explicit list of CPUs is refused (`NO_AFFINITY`), and
//! "never on core 0" holds only as "one performance core is left to the system" (`docs/spec/macos.md`).

use std::ffi::CString;
use std::sync::atomic::AtomicU32;

use super::perf_levels::{census_of_levels, only_efficiency};
use crate::topology::{Census, TopologyError};

/// True: this system cannot pin a thread to chosen CPUs, so a choice of CPUs is refused.
pub(crate) const NO_AFFINITY: bool = true;

/// An integer of `sysctlbyname`, or `None` if the system has no such name.
fn sysctl_number(name: &str) -> Option<usize> {
    let key = CString::new(name).ok()?;
    let mut value: libc::c_int = 0;
    let mut size = size_of::<libc::c_int>();
    // SAFETY: the name is NUL-terminated, and the output pointer and size describe `value`.
    let status = unsafe {
        libc::sysctlbyname(
            key.as_ptr(),
            (&raw mut value).cast(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    match (status, usize::try_from(value)) {
        (0, Ok(value)) if size == size_of::<libc::c_int>() => Some(value),
        _ => None,
    }
}

/// The performance and efficiency cores: level 0 is the fastest, the others are counted as efficiency cores.
fn levels() -> Result<(usize, usize), TopologyError> {
    let missing = |name: &str| TopologyError::Read {
        path: format!("sysctl {name}"),
        source: std::io::Error::other("no such value"),
    };
    let count = sysctl_number("hw.nperflevels").unwrap_or(1);
    let performance = match count {
        0 | 1 => sysctl_number("hw.physicalcpu").ok_or_else(|| missing("hw.physicalcpu"))?,
        _ => sysctl_number("hw.perflevel0.physicalcpu")
            .ok_or_else(|| missing("hw.perflevel0.physicalcpu"))?,
    };
    let efficiency = (1..count)
        .map(|level| {
            let name = format!("hw.perflevel{level}.physicalcpu");
            sysctl_number(&name).ok_or_else(|| missing(&name))
        })
        .sum::<Result<usize, TopologyError>>()?;
    Ok((performance, efficiency))
}

/// The layout of this machine, numbered as [`census_of_levels`] says.
pub(crate) fn census() -> Result<Census, TopologyError> {
    levels().map(census_of_levels)
}

/// Every core: macOS does not limit a process to some of them.
pub(crate) fn current_affinity() -> Result<Vec<usize>, TopologyError> {
    let (performance, efficiency) = levels()?;
    Ok((0..performance + efficiency).collect())
}

/// Asks the scheduler to run the calling thread on performance cores, or on efficiency cores if every CPU of the list
/// is one. A thread started later does not inherit it.
pub(crate) fn set_affinity(cpus: &[usize]) -> Result<(), TopologyError> {
    let Some(first) = cpus.first().copied() else {
        return Err(TopologyError::Pin {
            cpu: 0,
            source: std::io::Error::other("an empty list of CPUs"),
        });
    };
    let (performance, _) = levels()?;
    let class = if only_efficiency((cpus, performance)) {
        libc::qos_class_t::QOS_CLASS_UTILITY
    } else {
        libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE
    };
    // SAFETY: the class is a valid constant and the relative priority 0 is in range.
    let status = unsafe { libc::pthread_set_qos_class_self_np(class, 0) };
    if status != 0 {
        return Err(TopologyError::Pin {
            cpu: first,
            source: std::io::Error::from_raw_os_error(status),
        });
    }

    Ok(())
}

/// Sleeps while the word still holds the expected value.
pub(crate) fn futex_wait((word, expected): (&AtomicU32, u32)) {
    // SAFETY: the word outlives the call and is 4 bytes; the system only reads it. A wake, an interruption or a
    // value mismatch all return, which the caller's loop handles.
    unsafe {
        libc::os_sync_wait_on_address(
            word.as_ptr().cast(),
            u64::from(expected),
            size_of::<u32>(),
            libc::OS_SYNC_WAIT_ON_ADDRESS_NONE,
        )
    };
}

/// Wakes one thread waiting on the word, or all of them if more than one is asked for.
pub(crate) fn futex_wake((word, count): (&AtomicU32, u32)) {
    let address = word.as_ptr().cast();
    let flags = libc::OS_SYNC_WAKE_BY_ADDRESS_NONE;
    match count {
        // SAFETY: the word outlives the call; waking only uses its address as a key, and fails harmlessly with
        // `ENOENT` when nobody waits.
        1 => unsafe { libc::os_sync_wake_by_address_any(address, size_of::<u32>(), flags) },
        // SAFETY: as above.
        _ => unsafe { libc::os_sync_wake_by_address_all(address, size_of::<u32>(), flags) },
    };
}
