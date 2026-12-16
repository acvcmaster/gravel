//! Shared libraries through `dlopen` and `dlsym`.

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
    /// The reason for each file, if none can be.
    pub(crate) fn open(files: &[&'static str]) -> Result<Self, String> {
        let mut reasons = Vec::new();
        let opened = files.iter().find_map(|file| {
            let name = CString::new(*file)
                .inspect_err(|error| reasons.push(error.to_string()))
                .ok()?;
            // SAFETY: the name is a NUL-terminated string that lives through the call.
            let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if handle.is_null() {
                reasons.push(last_error());
                return None;
            }

            Some(Self {
                handle,
                file: *file,
            })
        });
        opened.ok_or_else(|| reasons.join("; "))
    }

    /// The address of a function, by its name with a NUL at the end.
    ///
    /// # Errors
    ///
    /// If the library has no such symbol.
    pub(crate) fn symbol(&self, name: &str) -> Result<*mut c_void, String> {
        let name = CStr::from_bytes_with_nul(name.as_bytes()).map_err(|error| error.to_string())?;
        // An earlier failure is cleared, so that the message below is about this lookup.
        // SAFETY: `dlerror` takes no arguments; its result is not needed here.
        let _ = unsafe { libc::dlerror() };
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

/// The files of the CUDA driver's library, in the order tried.
pub(crate) const CUDA: &[&str] = &["libcuda.so.1", "libcuda.so"];
/// The files of NVML, in the order tried.
pub(crate) const NVML: &[&str] = &["libnvidia-ml.so.1", "libnvidia-ml.so"];

/// The files of AMD's HIP runtime, in the order tried (`docs/spec/amd.md`).
pub(crate) const HIP: &[&str] = &["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"];

#[cfg(test)]
mod tests {
    use super::Library;

    mod open {
        use super::Library;

        #[test]
        fn finds_a_function_of_the_c_library_and_names_what_is_missing() {
            let library = Library::open(&["libc.so.6"]).unwrap();
            assert!(library.symbol("strlen\0").is_ok());
            let missing = library.symbol("no_such_function_here\0").unwrap_err();
            assert!(missing.contains("no_such_function_here"), "{missing}");
            let error = Library::open(&["libgravel-not-there.so"]).err().unwrap();
            assert!(error.contains("libgravel-not-there.so"), "{error}");
        }
    }
}
