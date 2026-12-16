//! Shared libraries through `LoadLibraryExW` and `GetProcAddress`.
//!
//! Only the system directory is searched for a bare name, never the current or the program's directory, so that a
//! file planted there cannot stand in for the driver.

use std::ffi::{CStr, OsStr, c_void};

use windows_sys::Win32::Foundation::HMODULE;
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};

use super::wide;

/// A shared library that stays open for the life of the process, because its functions are kept.
pub(crate) struct Library {
    /// The module handle.
    handle: HMODULE,
    /// The file that was opened.
    file: &'static str,
}

impl Library {
    /// Opens the first of these files that can be opened: a bare name from the system directory, a full path as it is.
    ///
    /// # Errors
    ///
    /// The reason for each file, if none can be.
    pub(crate) fn open(files: &[&'static str]) -> Result<Self, String> {
        let mut reasons = Vec::new();
        for file in files {
            let flags = if file.contains('\\') {
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32
            } else {
                LOAD_LIBRARY_SEARCH_SYSTEM32
            };
            let name = wide(OsStr::new(file));
            // SAFETY: the name is NUL-terminated and lives through the call; no file handle is passed.
            let handle = unsafe { LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), flags) };
            if !handle.is_null() {
                return Ok(Self { handle, file });
            }

            reasons.push(format!("{file}: {}", std::io::Error::last_os_error()));
        }

        Err(reasons.join("; "))
    }

    /// The address of a function, by its name with a NUL at the end.
    ///
    /// # Errors
    ///
    /// If the library has no such symbol.
    pub(crate) fn symbol(&self, name: &str) -> Result<*mut c_void, String> {
        let name = CStr::from_bytes_with_nul(name.as_bytes()).map_err(|error| error.to_string())?;
        // SAFETY: the module is loaded and the name is a NUL-terminated string that lives through the call.
        let address = unsafe { GetProcAddress(self.handle, name.as_ptr().cast()) };
        match address {
            Some(function) => Ok(function as *mut c_void),
            None => Err(format!(
                "{} has no {}: {}",
                self.file,
                name.to_string_lossy(),
                std::io::Error::last_os_error()
            )),
        }
    }
}

/// The CUDA driver's library, which the display driver installs in the system directory.
pub(crate) const CUDA: &[&str] = &["nvcuda.dll"];
/// NVML: in the system directory since the R460 drivers, and in NVSMI before.
pub(crate) const NVML: &[&str] = &[
    "nvml.dll",
    "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll",
];

/// The files of AMD's HIP runtime, in the order tried (`docs/spec/amd.md`).
pub(crate) const HIP: &[&str] = &["amdhip64_7.dll", "amdhip64_6.dll"];

#[cfg(test)]
mod tests {
    mod open {
        use super::super::Library;

        #[test]
        fn finds_a_function_of_kernel32_and_names_what_is_missing() {
            let library = Library::open(&["kernel32.dll"]).unwrap();
            assert!(library.symbol("GetTickCount64\0").is_ok());
            let missing = library.symbol("no_such_function_here\0").unwrap_err();
            assert!(missing.contains("no_such_function_here"), "{missing}");
            let error = Library::open(&["gravel-not-there.dll"]).err().unwrap();
            assert!(error.contains("gravel-not-there.dll"), "{error}");
        }
    }
}
