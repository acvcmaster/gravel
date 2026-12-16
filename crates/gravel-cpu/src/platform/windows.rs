//! Windows: the layout from `GetLogicalProcessorInformationEx`, affinity through `SetThreadGroupAffinity`, and
//! `WaitOnAddress` in place of futexes.

use std::sync::atomic::AtomicU32;

use windows_sys::Win32::Foundation::{ERROR_INSUFFICIENT_BUFFER, GetLastError};
use windows_sys::Win32::System::SystemInformation::{
    GROUP_AFFINITY, GetLogicalProcessorInformationEx, RelationProcessorCore,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentThread, GetThreadGroupAffinity, INFINITE, SetThreadGroupAffinity, WaitOnAddress,
    WakeByAddressAll, WakeByAddressSingle,
};

use super::records::{census_of, cpus_of_mask, mask_of_cpus, parse_cores};
use crate::topology::{Census, TopologyError};

/// False: this system pins threads to the CPUs chosen.
pub(crate) const NO_AFFINITY: bool = false;

/// The error of a query that Windows answered with something this cannot read.
fn unreadable(what: &str) -> TopologyError {
    TopologyError::Read {
        path: what.to_owned(),
        source: std::io::Error::other("an answer of an unexpected form"),
    }
}

/// The layout of this machine, from its processor cores.
pub(crate) fn census() -> Result<Census, TopologyError> {
    let what = "GetLogicalProcessorInformationEx(RelationProcessorCore)";
    let failed = |source| TopologyError::Read {
        path: what.to_owned(),
        source,
    };
    let mut length = 0u32;
    // SAFETY: a null buffer of length 0 asks for the length needed, which the call writes to `length`.
    let sized = unsafe {
        GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            std::ptr::null_mut(),
            &raw mut length,
        )
    };
    // SAFETY: no other call intervenes.
    if sized != 0 || unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER {
        return Err(failed(std::io::Error::last_os_error()));
    }

    // Records hold 64-bit masks, so the buffer is aligned to 8 bytes.
    let mut buffer = vec![0u64; (length as usize).div_ceil(8)];
    // SAFETY: the buffer is valid and aligned for `length` bytes, which the call fills with records.
    let filled = unsafe {
        GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            buffer.as_mut_ptr().cast(),
            &raw mut length,
        )
    };
    if filled == 0 {
        return Err(failed(std::io::Error::last_os_error()));
    }

    let bytes: Vec<u8> = buffer.iter().flat_map(|word| word.to_le_bytes()).collect();
    let cores = parse_cores(&bytes[..(length as usize).min(bytes.len())])
        .ok_or_else(|| unreadable(what))?;
    Ok(census_of(&cores))
}

/// The CPUs the calling thread may use now: those of its group affinity.
pub(crate) fn current_affinity() -> Result<Vec<usize>, TopologyError> {
    let mut affinity = GROUP_AFFINITY::default();
    // SAFETY: returns the pseudo-handle of the calling thread, which needs no closing.
    let thread = unsafe { GetCurrentThread() };
    // SAFETY: the pseudo-handle of this thread, and a valid out-structure for the call.
    let status = unsafe { GetThreadGroupAffinity(thread, &raw mut affinity) };
    if status == 0 {
        return Err(TopologyError::Affinity(std::io::Error::last_os_error()));
    }

    Ok(cpus_of_mask((affinity.Group, affinity.Mask as u64)))
}

/// Lets the calling thread run only on these logical CPUs, which must be in one processor group. Unlike on Linux,
/// threads it starts later do not inherit this.
pub(crate) fn set_affinity(cpus: &[usize]) -> Result<(), TopologyError> {
    let first = cpus.first().copied().unwrap_or_default();
    let (group, mask) = mask_of_cpus(cpus).ok_or_else(|| TopologyError::Pin {
        cpu: first,
        source: std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "a thread runs in one processor group of up to 64 CPUs, and the list is empty or spans more",
        ),
    })?;
    let affinity = GROUP_AFFINITY {
        Mask: usize::try_from(mask).unwrap_or(usize::MAX),
        Group: group,
        Reserved: [0; 3],
    };
    // SAFETY: returns the pseudo-handle of the calling thread, which needs no closing.
    let thread = unsafe { GetCurrentThread() };
    // SAFETY: the pseudo-handle of this thread, and a valid structure; the previous affinity is not wanted.
    let status =
        unsafe { SetThreadGroupAffinity(thread, &raw const affinity, std::ptr::null_mut()) };
    if status == 0 {
        return Err(TopologyError::Pin {
            cpu: first,
            source: std::io::Error::last_os_error(),
        });
    }

    Ok(())
}

/// Sleeps while the word still holds the expected value. Like a futex, it may also return without a wake, which the
/// caller's loop handles.
pub(crate) fn futex_wait((word, expected): (&AtomicU32, u32)) {
    // SAFETY: both addresses are valid for 4 bytes through the call, and Windows only reads them.
    unsafe {
        WaitOnAddress(
            word.as_ptr().cast_const().cast(),
            (&raw const expected).cast(),
            size_of::<u32>(),
            INFINITE,
        )
    };
}

/// Wakes one thread waiting on the word, or all of them for any larger count.
pub(crate) fn futex_wake((word, count): (&AtomicU32, u32)) {
    let address = word.as_ptr().cast_const().cast();
    match count {
        0 => {}
        // SAFETY: the word outlives the call, which only uses its address as a key.
        1 => unsafe { WakeByAddressSingle(address) },
        // SAFETY: as above.
        _ => unsafe { WakeByAddressAll(address) },
    }
}
