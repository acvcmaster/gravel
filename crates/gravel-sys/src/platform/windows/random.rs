//! Random bytes from `ProcessPrng`, the generator that the standard library also uses on Windows.

use windows_sys::Win32::Security::Cryptography::ProcessPrng;

/// Fills `buffer` from `ProcessPrng`, which Microsoft documents as always succeeding.
pub(crate) fn fill(buffer: &mut [u8]) -> std::io::Result<()> {
    // SAFETY: the pointer and length describe `buffer`, which is valid for writes for the whole call.
    let filled = unsafe { ProcessPrng(buffer.as_mut_ptr(), buffer.len()) };
    if filled == 0 {
        return Err(std::io::Error::other("ProcessPrng gave no random bytes"));
    }

    Ok(())
}
