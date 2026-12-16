//! Windows: I/O completion ports, `FILE_FLAG_NO_BUFFERING`, storage ioctls, `VirtualAlloc` and console control events.

use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};

pub(crate) mod disk;
pub(crate) mod file;
pub(crate) mod library;
pub(crate) mod memory;
pub(crate) mod random;
pub(crate) mod ring;
pub(crate) mod signals;
pub(crate) mod stdout;

/// A text as a NUL-terminated UTF-16 string, as the wide functions of Windows take it.
pub(crate) fn wide(text: &OsStr) -> Vec<u16> {
    text.encode_wide().chain([0]).collect()
}

/// A UTF-16 buffer that a function filled, up to its first NUL.
pub(crate) fn from_wide(buffer: &[u16]) -> String {
    let end = buffer
        .iter()
        .position(|unit| *unit == 0)
        .unwrap_or(buffer.len());
    String::from_utf16_lossy(&buffer[..end])
}

/// A handle that this value owns and closes on drop.
pub(crate) struct OwnedHandle(HANDLE);

impl OwnedHandle {
    /// Takes a handle that a function returned, or the last error if it is null or `INVALID_HANDLE_VALUE`.
    pub(crate) fn new(handle: HANDLE) -> std::io::Result<Self> {
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            return Err(std::io::Error::last_os_error());
        }

        Ok(Self(handle))
    }

    /// The handle, valid while this value lives.
    pub(crate) fn raw(&self) -> HANDLE {
        self.0
    }
}

// SAFETY: a kernel handle may be used and closed from any thread.
unsafe impl Send for OwnedHandle {}
// SAFETY: as above; the functions this crate calls with it are safe to call concurrently.
unsafe impl Sync for OwnedHandle {}

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        // SAFETY: this value owns the handle and closes it once.
        unsafe { CloseHandle(self.0) };
    }
}

#[cfg(test)]
mod tests {
    mod wide_strings {
        use super::super::{from_wide, wide};
        use std::ffi::OsStr;

        #[test]
        fn round_trip_with_a_nul_at_the_end() {
            let encoded = wide(OsStr::new("C:\\é"));
            assert_eq!(encoded.last(), Some(&0));
            assert_eq!(from_wide(&encoded), "C:\\é");
            assert_eq!(from_wide(&[u16::from(b'a'), 0, u16::from(b'b')]), "a");
        }
    }
}
