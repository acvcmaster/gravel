//! Shared libraries through `dlopen` and `dlsym`. macOS has no NVIDIA driver, so the lists of the CUDA driver's and
//! NVML's files are empty and opening them says so.

use std::ffi::{CStr, CString, c_void};

/// A shared library that stays open for the life of the process, because its functions are kept.
pub(crate) struct Library {
    /// The handle of `dlopen`.
    handle: *mut c_void,
    /// The file that was opened.
    file: &'static str,
}

/// The message of the last failure of `dlopen` or `dlsym`.
fn last_error() -> String {
    // SAFETY: `dlerror` takes no arguments; it returns null or a NUL-terminated string valid until the next call.
    let text = unsafe { libc::dlerror() };
    if text.is_null() {
        return "unknown reason".to_owned();
    }

    // SAFETY: as above, the string is valid here.
    unsafe { CStr::from_ptr(text) }
        .to_string_lossy()
        .into_owned()
}

impl Library {
    /// Opens the first of these files that can be opened.
    ///
    /// # Errors
    ///
    /// The reason for each file, if none can be, and that macOS has no NVIDIA driver if the list is empty.
    pub(crate) fn open(files: &[&'static str]) -> Result<Self, String> {
        if files.is_empty() {
            return Err("macOS has no NVIDIA driver; the Mac's GPU runs through MLX".to_owned());
        }

        let mut reasons = Vec::new();
        for file in files {
            let name = CString::new(*file).map_err(|error| error.to_string())?;
            // SAFETY: the name is a NUL-terminated string that lives through the call.
            let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !handle.is_null() {
                return Ok(Self { handle, file });
            }

            reasons.push(last_error());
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
        // SAFETY: the handle is open and the name is a NUL-terminated string that lives through the call.
        let address = unsafe { libc::dlsym(self.handle, name.as_ptr()) };
        if address.is_null() {
            return Err(format!(
                "{} has no {}: {}",
                self.file,
                name.to_string_lossy(),
                last_error()
            ));
        }

        Ok(address)
    }
}

/// The files of the CUDA driver's library: none on macOS.
pub(crate) const CUDA: &[&str] = &[];
/// The files of NVML: none on macOS.
pub(crate) const NVML: &[&str] = &[];
/// No HIP runtime on macOS: AMD cards run on Linux (`docs/spec/amd.md`).
pub(crate) const HIP: &[&str] = &[];

#[cfg(test)]
mod tests {
    use super::{CUDA, Library};

    mod open {
        use super::{CUDA, Library};

        #[test]
        fn finds_a_function_of_the_c_library_and_names_what_is_missing() {
            let library = Library::open(&["/usr/lib/libSystem.B.dylib"]).unwrap();
            assert!(library.symbol("strlen\0").is_ok());
            let missing = library.symbol("no_such_function_here\0").unwrap_err();
            assert!(missing.contains("no_such_function_here"), "{missing}");
            let error = Library::open(&["libgravel-not-there.dylib"]).err().unwrap();
            assert!(error.contains("libgravel-not-there.dylib"), "{error}");
        }

        #[test]
        fn says_that_there_is_no_nvidia_driver() {
            let error = Library::open(CUDA).err().unwrap();
            assert!(error.contains("no NVIDIA driver"), "{error}");
        }
    }
}
