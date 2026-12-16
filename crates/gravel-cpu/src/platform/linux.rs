//! Linux: the layout from sysfs, affinity through `sched_setaffinity`, and futexes.

use std::path::Path;
use std::sync::atomic::AtomicU32;

use crate::topology::{Census, TopologyError};

/// False: this system pins threads to the CPUs chosen.
pub(crate) const NO_AFFINITY: bool = false;

/// The layout of this machine, from sysfs.
pub(crate) fn census() -> Result<Census, TopologyError> {
    Census::from_sysfs(Path::new("/sys/devices"))
}

/// The CPUs the calling thread may use now.
pub(crate) fn current_affinity() -> Result<Vec<usize>, TopologyError> {
    // SAFETY: an all-zero `cpu_set_t` is a valid empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: the pointer and size describe the local set, and pid 0 is the calling thread.
    let status = unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &raw mut set) };
    if status != 0 {
        return Err(TopologyError::Affinity(std::io::Error::last_os_error()));
    }

    Ok((0..8 * size_of::<libc::cpu_set_t>())
        // SAFETY: the index is below the number of bits of the set.
        .filter(|cpu| unsafe { libc::CPU_ISSET(*cpu, &set) })
        .collect())
}

/// Lets the calling thread, and the threads it starts from now on, run only on these logical CPUs.
pub(crate) fn set_affinity(cpus: &[usize]) -> Result<(), TopologyError> {
    // SAFETY: an all-zero `cpu_set_t` is a valid empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for cpu in cpus {
        // SAFETY: `CPU_SET` checks the index against the size of the set and writes inside it.
        unsafe { libc::CPU_SET(*cpu, &mut set) };
    }

    // SAFETY: the pointer and size describe the local set, and pid 0 is the calling thread.
    let status =
        unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &raw const set) };
    if status != 0 {
        return Err(TopologyError::Pin {
            cpu: cpus.first().copied().unwrap_or_default(),
            source: std::io::Error::last_os_error(),
        });
    }

    Ok(())
}

/// Sleeps while the futex word still holds the expected value.
pub(crate) fn futex_wait((word, expected): (&AtomicU32, u32)) {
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
pub(crate) fn futex_wake((word, count): (&AtomicU32, u32)) {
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
