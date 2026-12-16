//! Shared libraries of the driver, opened when they are first needed instead of linked.
//!
//! A binary linked to `libcuda` and `libnvidia-ml` does not even start on a machine without the NVIDIA driver, and the CPU mode
//! (`--gpu none`) has to run there. So the functions are looked up at run time, once, and a call to a library that is not
//! there returns the code that its module gives for it, which the module's error turns into a message with the reason.

pub(crate) use crate::platform::library::Library;

/// The files of the CUDA driver's library, in the order tried.
pub(crate) const CUDA: &[&str] = crate::platform::library::CUDA;
/// The files of NVML, in the order tried.
pub(crate) const NVML: &[&str] = crate::platform::library::NVML;
/// The files of AMD's HIP runtime, in the order tried.
pub(crate) const HIP: &[&str] = crate::platform::library::HIP;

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
