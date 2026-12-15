//! Shared libraries of the driver, opened when they are first needed instead of linked.
//!
//! A binary linked to `libcuda` and `libnvidia-ml` does not even start on a machine without the NVIDIA driver, and the CPU mode
//! (`--gpu none`) has to run there. So the functions are looked up at run time, once, and a call to a library that is not
//! there returns the code that its module gives for it, which the module's error turns into a message with the reason.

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

/// Declares the functions of a shared library that is opened at run time, as `unsafe fn`s of the same names and signatures.
/// Each gives the value after its `=` if the library or one of its functions cannot be found, and `load_error` says why.
macro_rules! dynamic_api {
    (
        library $files:expr;
        $(
            $(#[$meta:meta])*
            pub fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty = $missing:expr;
        )*
    ) => {
        /// The library's functions, as found in it.
        #[allow(non_snake_case, reason = "the names of the C functions")]
        struct Api {
            $(
                $(#[$meta])*
                $name: unsafe extern "C" fn($($ty),*) -> $ret,
            )*
        }

        /// Opens the library and finds its functions, once. The error says why they cannot be had.
        fn api() -> std::result::Result<&'static Api, &'static str> {
            /// The outcome of the first call.
            static API: std::sync::OnceLock<std::result::Result<Api, String>> =
                std::sync::OnceLock::new();
            API.get_or_init(|| {
                let library = crate::dynamic::Library::open($files)?;
                Ok(Api {
                    $(
                        $name: {
                            let symbol = library.symbol(concat!(stringify!($name), "\0"))?;
                            // SAFETY: the symbol is the C function of this name, with the signature that the library's
                            // header declares and that is written above.
                            unsafe {
                                std::mem::transmute::<
                                    *mut std::ffi::c_void,
                                    unsafe extern "C" fn($($ty),*) -> $ret,
                                >(symbol)
                            }
                        },
                    )*
                })
            })
            .as_ref()
            .map_err(String::as_str)
        }

        /// Why the library cannot be used, if it cannot.
        #[must_use]
        pub fn load_error() -> Option<&'static str> {
            api().err()
        }

        $(
            $(#[$meta])*
            ///
            /// # Safety
            ///
            /// As for the C function.
            #[allow(non_snake_case, reason = "the names of the C functions")]
            #[allow(clippy::too_many_arguments, reason = "the signature of a C function, which is not ours")]
            pub unsafe fn $name($($arg: $ty),*) -> $ret {
                match api() {
                    // SAFETY: the caller keeps the C function's contract.
                    Ok(api) => unsafe { (api.$name)($($arg),*) },
                    Err(_) => $missing,
                }
            }
        )*
    };
}

pub(crate) use dynamic_api;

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
