//! Safe RAII wrappers over the CUDA driver API, which also serve AMD cards through HIP.
//!
//! A card is NVIDIA's or AMD's ([`Vendor`]). HIP's runtime API maps one to one onto the driver calls made here, so
//! [`crate::hip`] implements them over HIP, and every call goes to the library of the vendor of the process's cards: the
//! first [`Context`] decides it, and a context on the other vendor's card is refused. Device queries go to the device's
//! own vendor, so every card can be listed. See `docs/spec/amd.md`.
//!
//! Every handle keeps its [`Context`] alive, so destruction order cannot go wrong. Calls make the
//! owning context current on the calling thread first, at the cost of one thread-local comparison
//! when it already is.
//!
//! Kernel launches are safe functions in the host's terms: a bad device pointer in a parameter
//! struct raises `CUDA_ERROR_ILLEGAL_ADDRESS` from the stream, rather than undefined behaviour in
//! the host, except through memory deliberately mapped to the GPU, which the host only reaches
//! through [`HostView`] with atomic or copying accessors.

use crate::pinned::FrozenRange;
use std::cell::Cell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Declares the driver's functions once: as the CUDA driver's, opened at run time (`nv`), and as functions of the same
/// names and signatures that call the CUDA driver or, for AMD cards, [`crate::hip::cu`] (see [`vendor`]).
macro_rules! driver_api {
    (
        $(
            $(#[$meta:meta])*
            pub fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty = $missing:expr;
        )*
    ) => {
        /// The CUDA driver's functions, opened at run time.
        pub(crate) mod nv {
            #[allow(clippy::wildcard_imports, reason = "the types of the declarations, which are the parent's")]
            use super::*;

            crate::dynamic::dynamic_api! {
                library crate::dynamic::CUDA;
                $(
                    $(#[$meta])*
                    pub fn $name($($arg: $ty),*) -> $ret = $missing;
                )*
            }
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
                match super::vendor() {
                    // SAFETY: the caller keeps the C function's contract.
                    super::Vendor::Nvidia => unsafe { nv::$name($($arg),*) },
                    // SAFETY: as above; `hip::cu` keeps the same contract over HIP.
                    super::Vendor::Amd => unsafe { crate::hip::cu::$name($($arg),*) },
                }
            }
        )*

        /// Why the library of the current vendor cannot be used, if it cannot.
        #[must_use]
        pub fn load_error() -> Option<&'static str> {
            match super::vendor() {
                super::Vendor::Nvidia => nv::load_error(),
                super::Vendor::Amd => crate::hip::load_error(),
            }
        }
    };
}

/// Raw declarations from `cuda.h`, using the versioned symbols its macros select.
pub(crate) mod ffi {
    use std::ffi::{c_char, c_float, c_int, c_uint, c_ulonglong, c_void};

    /// A `CUresult` code.
    pub type CuResult = c_int;
    /// An opaque driver handle.
    pub type Handle = *mut c_void;

    /// `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`.
    pub const ATTRIBUTE_SM_COUNT: c_int = 16;
    /// `CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH`.
    pub const ATTRIBUTE_BUS_WIDTH: c_int = 37;
    /// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR`.
    pub const ATTRIBUTE_CAPABILITY_MAJOR: c_int = 75;
    /// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR`.
    pub const ATTRIBUTE_CAPABILITY_MINOR: c_int = 76;
    /// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`.
    pub const ATTRIBUTE_SHARED_PER_BLOCK_OPTIN: c_int = 97;
    /// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`.
    pub const FUNC_MAX_DYNAMIC_SHARED: c_int = 8;
    /// `CU_MEMHOSTALLOC_PORTABLE` and `CU_MEMHOSTREGISTER_PORTABLE`.
    pub const HOST_PORTABLE: c_uint = 0x01;
    /// `CU_MEMHOSTALLOC_DEVICEMAP` and `CU_MEMHOSTREGISTER_DEVICEMAP`.
    pub const HOST_DEVICEMAP: c_uint = 0x02;
    /// `CU_STREAM_NON_BLOCKING`.
    pub const STREAM_NON_BLOCKING: c_uint = 0x1;
    /// `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`.
    pub const CAPTURE_THREAD_LOCAL: c_int = 1;
    /// `CUDA_ERROR_NOT_READY`.
    pub const ERROR_NOT_READY: CuResult = 600;
    /// What a call returns if the driver's library cannot be loaded. No `CUresult` has this value.
    pub const NOT_LOADED: CuResult = -1;

    driver_api! {
        /// `cuInit`.
        pub fn cuInit(flags: c_uint) -> CuResult = NOT_LOADED;
        /// `cuDriverGetVersion`.
        pub fn cuDriverGetVersion(version: *mut c_int) -> CuResult = NOT_LOADED;
        /// `cuGetErrorString`.
        pub fn cuGetErrorString(error: CuResult, text: *mut *const c_char) -> CuResult = NOT_LOADED;
        /// `cuDeviceGetCount`.
        pub fn cuDeviceGetCount(count: *mut c_int) -> CuResult = NOT_LOADED;
        /// `cuDeviceGet`.
        pub fn cuDeviceGet(device: *mut c_int, ordinal: c_int) -> CuResult = NOT_LOADED;
        /// `cuDeviceGetName`.
        pub fn cuDeviceGetName(name: *mut c_char, len: c_int, device: c_int) -> CuResult = NOT_LOADED;
        /// `cuDeviceTotalMem`.
        pub fn cuDeviceTotalMem_v2(bytes: *mut usize, device: c_int) -> CuResult = NOT_LOADED;
        /// `cuDeviceGetAttribute`.
        pub fn cuDeviceGetAttribute(value: *mut c_int, attribute: c_int, device: c_int)
        -> CuResult = NOT_LOADED;
        /// `cuDeviceGetPCIBusId`.
        pub fn cuDeviceGetPCIBusId(id: *mut c_char, len: c_int, device: c_int) -> CuResult = NOT_LOADED;
        /// `cuMemGetInfo`.
        pub fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CuResult = NOT_LOADED;
        /// `cuCtxCreate`.
        pub fn cuCtxCreate_v4(
            context: *mut Handle,
            params: *mut c_void,
            flags: c_uint,
            device: c_int,
        ) -> CuResult = NOT_LOADED;
        /// `cuCtxDestroy`.
        pub fn cuCtxDestroy_v2(context: Handle) -> CuResult = NOT_LOADED;
        /// `cuCtxSetCurrent`.
        pub fn cuCtxSetCurrent(context: Handle) -> CuResult = NOT_LOADED;
        /// `cuMemAlloc`.
        pub fn cuMemAlloc_v2(pointer: *mut u64, bytes: usize) -> CuResult = NOT_LOADED;
        /// `cuMemFree`.
        pub fn cuMemFree_v2(pointer: u64) -> CuResult = NOT_LOADED;
        /// `cuMemHostAlloc`.
        pub fn cuMemHostAlloc(pointer: *mut *mut c_void, bytes: usize, flags: c_uint) -> CuResult = NOT_LOADED;
        /// `cuMemFreeHost`.
        pub fn cuMemFreeHost(pointer: *mut c_void) -> CuResult = NOT_LOADED;
        /// `cuMemHostRegister`.
        pub fn cuMemHostRegister_v2(pointer: *mut c_void, bytes: usize, flags: c_uint) -> CuResult = NOT_LOADED;
        /// `cuMemHostUnregister`.
        pub fn cuMemHostUnregister(pointer: *mut c_void) -> CuResult = NOT_LOADED;
        /// `cuMemHostGetDevicePointer`.
        pub fn cuMemHostGetDevicePointer_v2(
            device_pointer: *mut u64,
            pointer: *mut c_void,
            flags: c_uint,
        ) -> CuResult = NOT_LOADED;
        /// `cuMemcpyHtoD`.
        pub fn cuMemcpyHtoD_v2(target: u64, source: *const c_void, bytes: usize) -> CuResult = NOT_LOADED;
        /// `cuMemcpyDtoH`.
        pub fn cuMemcpyDtoH_v2(target: *mut c_void, source: u64, bytes: usize) -> CuResult = NOT_LOADED;
        /// `cuMemcpyHtoDAsync`.
        pub fn cuMemcpyHtoDAsync_v2(
            target: u64,
            source: *const c_void,
            bytes: usize,
            stream: Handle,
        ) -> CuResult = NOT_LOADED;
        /// `cuStreamWaitEvent`.
        pub fn cuStreamWaitEvent(stream: Handle, event: Handle, flags: c_uint) -> CuResult = NOT_LOADED;
        /// `cuCtxSynchronize`.
        pub fn cuCtxSynchronize() -> CuResult = NOT_LOADED;
        /// `cuModuleLoadData`.
        pub fn cuModuleLoadData(module: *mut Handle, image: *const c_void) -> CuResult = NOT_LOADED;
        /// `cuModuleUnload`.
        pub fn cuModuleUnload(module: Handle) -> CuResult = NOT_LOADED;
        /// `cuModuleGetFunction`.
        pub fn cuModuleGetFunction(
            function: *mut Handle,
            module: Handle,
            name: *const c_char,
        ) -> CuResult = NOT_LOADED;
        /// `cuFuncGetParamInfo`.
        pub fn cuFuncGetParamInfo(
            function: Handle,
            index: usize,
            offset: *mut usize,
            size: *mut usize,
        ) -> CuResult = NOT_LOADED;
        /// `cuFuncSetAttribute`.
        pub fn cuFuncSetAttribute(function: Handle, attribute: c_int, value: c_int) -> CuResult = NOT_LOADED;
        /// `cuStreamCreate`.
        pub fn cuStreamCreate(stream: *mut Handle, flags: c_uint) -> CuResult = NOT_LOADED;
        /// `cuStreamDestroy`.
        pub fn cuStreamDestroy_v2(stream: Handle) -> CuResult = NOT_LOADED;
        /// `cuStreamSynchronize`.
        pub fn cuStreamSynchronize(stream: Handle) -> CuResult = NOT_LOADED;
        /// `cuStreamQuery`.
        pub fn cuStreamQuery(stream: Handle) -> CuResult = NOT_LOADED;
        /// `cuLaunchKernel`.
        pub fn cuLaunchKernel(
            function: Handle,
            grid_x: c_uint,
            grid_y: c_uint,
            grid_z: c_uint,
            block_x: c_uint,
            block_y: c_uint,
            block_z: c_uint,
            shared_bytes: c_uint,
            stream: Handle,
            params: *mut *mut c_void,
            extra: *mut *mut c_void,
        ) -> CuResult = NOT_LOADED;
        /// `cuEventCreate`.
        pub fn cuEventCreate(event: *mut Handle, flags: c_uint) -> CuResult = NOT_LOADED;
        /// `cuEventRecord`.
        pub fn cuEventRecord(event: Handle, stream: Handle) -> CuResult = NOT_LOADED;
        /// `cuEventSynchronize`.
        pub fn cuEventSynchronize(event: Handle) -> CuResult = NOT_LOADED;
        /// `cuEventQuery`.
        pub fn cuEventQuery(event: Handle) -> CuResult = NOT_LOADED;
        /// `cuEventDestroy`.
        pub fn cuEventDestroy_v2(event: Handle) -> CuResult = NOT_LOADED;
        /// `cuEventElapsedTime`.
        pub fn cuEventElapsedTime_v2(ms: *mut c_float, start: Handle, end: Handle) -> CuResult = NOT_LOADED;
        /// `cuStreamBeginCapture`.
        pub fn cuStreamBeginCapture_v2(stream: Handle, mode: c_int) -> CuResult = NOT_LOADED;
        /// `cuStreamEndCapture`.
        pub fn cuStreamEndCapture(stream: Handle, graph: *mut Handle) -> CuResult = NOT_LOADED;
        /// `cuGraphInstantiate`.
        pub fn cuGraphInstantiateWithFlags(
            exec: *mut Handle,
            graph: Handle,
            flags: c_ulonglong,
        ) -> CuResult = NOT_LOADED;
        /// `cuGraphLaunch`.
        pub fn cuGraphLaunch(exec: Handle, stream: Handle) -> CuResult = NOT_LOADED;
        /// `cuGraphExecDestroy`.
        pub fn cuGraphExecDestroy(exec: Handle) -> CuResult = NOT_LOADED;
        /// `cuGraphDestroy`.
        pub fn cuGraphDestroy(graph: Handle) -> CuResult = NOT_LOADED;
    }
}

/// `cuDriverGetVersion` alone, from its own lookup: a driver too old for [`ffi`]'s newest entry point still answers
/// it, so the refusal can say which CUDA version the driver has.
#[allow(
    dead_code,
    reason = "the macro also writes `load_error`, which only the full table needs"
)]
mod version_ffi {
    use std::ffi::c_int;

    /// What the call returns if the library cannot be loaded, as in [`super::ffi`].
    const NOT_LOADED: super::ffi::CuResult = super::ffi::NOT_LOADED;
    crate::dynamic::dynamic_api! {
        library crate::dynamic::CUDA;
        /// `cuDriverGetVersion`.
        pub fn cuDriverGetVersion(version: *mut c_int) -> super::ffi::CuResult = NOT_LOADED;
    }
}

/// The oldest driver that has every entry point Gravel loads, as `cuDriverGetVersion` reports it
/// (`1000 * major + 10 * minor`): `cuEventElapsedTime_v2` arrived with CUDA 12.8, in driver release 570, which
/// also covers Pascal and Volta (their last driver branch is 580). From NVIDIA's API documentation; no driver this
/// old was run here.
pub const MIN_DRIVER_API: u32 = 12_080;

/// A CUDA version as `cuDriverGetVersion` reports it, in words: `12080` is `12.8`.
#[must_use]
pub fn version_text(version: u32) -> String {
    format!("{}.{}", version / 1000, version % 1000 / 10)
}

/// The maker of a card, which decides the library its calls go to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vendor {
    /// NVIDIA, through the CUDA driver.
    Nvidia,
    /// AMD, through the HIP runtime.
    Amd,
}

impl std::fmt::Display for Vendor {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Nvidia => "NVIDIA",
            Self::Amd => "AMD",
        })
    }
}

/// The vendor of the cards this process computes on, set by its first [`Context`].
static PROCESS_VENDOR: OnceLock<Vendor> = OnceLock::new();

thread_local! {
    /// The vendor of the device whose query this thread is making, which overrides [`PROCESS_VENDOR`] for it.
    static QUERY_VENDOR: Cell<Option<Vendor>> = const { Cell::new(None) };
}

/// The vendor whose library a driver call goes to: the queried device's, else the process's, else NVIDIA, which is
/// what every call went to before AMD cards existed here.
fn vendor() -> Vendor {
    QUERY_VENDOR
        .get()
        .or_else(|| PROCESS_VENDOR.get().copied())
        .unwrap_or(Vendor::Nvidia)
}

/// Runs `call` with the driver calls of this thread going to `vendor`'s library.
fn as_vendor<R>((vendor, call): (Vendor, impl FnOnce() -> R)) -> R {
    let before = QUERY_VENDOR.replace(Some(vendor));
    let result = call();
    QUERY_VENDOR.set(before);
    result
}

/// An error from the driver or from a check these wrappers make before calling it.
#[derive(Debug, thiserror::Error)]
pub enum CudaError {
    /// The driver returned a failure code.
    #[error("{call} failed with CUDA error {code}: {message}")]
    Driver {
        /// The API call that failed.
        call: &'static str,
        /// The `CUresult` code.
        code: i32,
        /// The driver's description of the code.
        message: String,
    },
    /// A copy would leave the bounds of its buffer.
    #[error("copy of {bytes} B at offset {offset} does not fit a buffer of {capacity} B")]
    OutOfBounds {
        /// Offset of the copy.
        offset: usize,
        /// Length of the copy.
        bytes: usize,
        /// Size of the buffer.
        capacity: usize,
    },
    /// The parameter struct does not have the size the compiled kernel declares.
    #[error("kernel {kernel} takes {expected} B of parameters, but the struct has {actual} B")]
    ParamSize {
        /// Kernel name.
        kernel: String,
        /// Size in the compiled kernel.
        expected: usize,
        /// Size of the Rust struct.
        actual: usize,
    },
    /// The module image is not a complete ELF file.
    #[error("module image of {0} B is not a complete CUDA ELF binary")]
    BadImage(usize),
    /// A name contained a NUL byte.
    #[error("name {0:?} contains a NUL byte")]
    BadName(String),
    /// A host copy was queued on a stream being captured, where it would run after the borrow ends.
    #[error("host copies cannot be captured into a graph")]
    CopyInCapture,
    /// A dimension does not fit the driver's parameter type.
    #[error("value {0} does not fit the driver's parameter type")]
    TooLarge(usize),
    /// The driver is older than the entry points Gravel loads.
    #[error(
        "the NVIDIA driver supports CUDA {}, and Gravel needs CUDA {} or later (driver release 570 or later): {missing}",
        version_text(*found),
        version_text(MIN_DRIVER_API)
    )]
    DriverTooOld {
        /// The version the driver reports.
        found: u32,
        /// Why the full set of entry points did not load.
        missing: String,
    },
    /// A context on one vendor's card, in a process that already computes on the other's.
    #[error(
        "this process computes on {process} cards and cannot also open the {asked} card {ordinal}"
    )]
    MixedVendors {
        /// The vendor of the process's first context.
        process: Vendor,
        /// The vendor of the card asked for.
        asked: Vendor,
        /// The card's ordinal.
        ordinal: u32,
    },
}

/// The result of a CUDA operation.
pub type Result<T> = std::result::Result<T, CudaError>;

/// Turns a `CUresult` into a [`Result`], fetching the driver's message on failure.
pub(crate) fn check((call, code): (&'static str, ffi::CuResult)) -> Result<()> {
    if code == 0 {
        return Ok(());
    }

    if code == ffi::NOT_LOADED {
        let library = match vendor() {
            Vendor::Nvidia => "the CUDA driver's library",
            Vendor::Amd => "the HIP runtime's library",
        };
        return Err(CudaError::Driver {
            call,
            code,
            message: format!(
                "{library} cannot be loaded ({})",
                ffi::load_error().unwrap_or("unknown reason")
            ),
        });
    }

    if vendor() == Vendor::Amd {
        return Err(CudaError::Driver {
            call,
            code,
            message: format!("HIP runtime: {}", crate::hip::describe(code)),
        });
    }

    let mut text: *const c_char = ptr::null();
    // SAFETY: `text` is a valid out-pointer for the duration of the call.
    let status = unsafe { ffi::cuGetErrorString(code, &raw mut text) };
    if status != 0 || text.is_null() {
        return Err(CudaError::Driver {
            call,
            code,
            message: String::from("unknown error"),
        });
    }

    // SAFETY: on success the driver returns a static NUL-terminated string.
    let message = unsafe { CStr::from_ptr(text) };
    let message = message.to_string_lossy().into_owned();
    Err(CudaError::Driver {
        call,
        code,
        message,
    })
}

/// Initializes the driver API once per process; later calls return the first outcome.
///
/// # Errors
///
/// Fails if the driver cannot be initialized, for example with no NVIDIA kernel module loaded.
pub fn init() -> Result<()> {
    let (nvidia, amd) = statuses();
    if nvidia == 0 || amd == 0 {
        return Ok(());
    }

    if let Some(too_old) = nvidia_too_old() {
        return Err(too_old);
    }

    as_vendor((Vendor::Nvidia, || check(("cuInit", nvidia))))
}

/// An NVIDIA driver whose library opens but lacks an entry point Gravel loads, because it is older than
/// [`MIN_DRIVER_API`]; `cuDriverGetVersion` alone still answers, so the refusal names its CUDA version.
fn nvidia_too_old() -> Option<CudaError> {
    let missing = as_vendor((Vendor::Nvidia, ffi::load_error))?;
    let mut version: c_int = 0;
    // SAFETY: `version` is a valid out-pointer for the duration of the call.
    let code = unsafe { version_ffi::cuDriverGetVersion(&raw mut version) };
    let found = u32::try_from(version).unwrap_or(0);
    (code == 0 && found < MIN_DRIVER_API).then(|| CudaError::DriverTooOld {
        found,
        missing: missing.to_owned(),
    })
}

/// The status of the first `cuInit` and of the first `hipInit`, which may each fail for want of the library or a card.
fn statuses() -> (ffi::CuResult, ffi::CuResult) {
    /// The statuses of the first calls.
    static STATUS: OnceLock<(ffi::CuResult, ffi::CuResult)> = OnceLock::new();
    *STATUS.get_or_init(|| {
        // SAFETY: `cuInit` takes no pointers, and flags must be 0.
        let init = || unsafe { ffi::cuInit(0) };
        (
            as_vendor((Vendor::Nvidia, init)),
            as_vendor((Vendor::Amd, init)),
        )
    })
}

/// The number of cards of one vendor whose library initialized, 0 for one that did not.
fn count_of(vendor: Vendor) -> Result<u32> {
    let (nvidia, amd) = statuses();
    let status = match vendor {
        Vendor::Nvidia => nvidia,
        Vendor::Amd => amd,
    };
    if status != 0 {
        return Ok(0);
    }

    as_vendor((vendor, || {
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid out-pointer for the duration of the call.
        let code = unsafe { ffi::cuDeviceGetCount(&raw mut count) };
        check(("cuDeviceGetCount", code))?;
        Ok(u32::try_from(count).unwrap_or(0))
    }))
}

/// Returns the version of AMD's HIP runtime, as `10,000,000 * major + 100,000 * minor + patch`.
///
/// # Errors
///
/// Fails if the runtime cannot be loaded or initialized.
pub fn hip_version() -> Result<u32> {
    init()?;
    as_vendor((Vendor::Amd, || {
        let mut version: c_int = 0;
        // SAFETY: `version` is a valid out-pointer for the duration of the call.
        let code = unsafe { ffi::cuDriverGetVersion(&raw mut version) };
        check(("hipRuntimeGetVersion", code))?;
        Ok(u32::try_from(version).unwrap_or(0))
    }))
}

/// Returns the newest CUDA version the driver supports, as `1000 * major + 10 * minor`.
///
/// # Errors
///
/// Fails if the driver cannot be initialized or queried.
pub fn driver_version() -> Result<u32> {
    init()?;
    as_vendor((Vendor::Nvidia, || {
        let mut version: c_int = 0;
        // SAFETY: `version` is a valid out-pointer for the duration of the call.
        let code = unsafe { ffi::cuDriverGetVersion(&raw mut version) };
        check(("cuDriverGetVersion", code))?;
        Ok(u32::try_from(version).unwrap_or(0))
    }))
}

/// Returns the number of cards: NVIDIA's, then AMD's, which is the order of their ordinals.
///
/// # Errors
///
/// Fails if neither library can be initialized, or one that was cannot be queried.
pub fn device_count() -> Result<u32> {
    init()?;
    Ok(count_of(Vendor::Nvidia)? + count_of(Vendor::Amd)?)
}

/// One physical GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Device {
    /// The driver's device handle.
    handle: c_int,
    /// The ordinal this device was opened by: NVIDIA's cards first, then AMD's.
    ordinal: u32,
    /// Who made it, which decides the library its calls go to.
    vendor: Vendor,
}

impl Device {
    /// Opens the device with this ordinal: NVIDIA's cards come first, then AMD's.
    ///
    /// # Errors
    ///
    /// Fails if the ordinal does not exist.
    pub fn get(ordinal: u32) -> Result<Self> {
        init()?;
        let nvidia = count_of(Vendor::Nvidia)?;
        let (vendor, local) = if ordinal < nvidia || count_of(Vendor::Amd)? == 0 {
            (Vendor::Nvidia, ordinal)
        } else {
            (Vendor::Amd, ordinal - nvidia)
        };
        let index = c_int::try_from(local).map_err(|_| CudaError::TooLarge(ordinal as usize))?;
        as_vendor((vendor, || {
            let mut handle: c_int = 0;
            // SAFETY: `handle` is a valid out-pointer for the duration of the call.
            let code = unsafe { ffi::cuDeviceGet(&raw mut handle, index) };
            check(("cuDeviceGet", code))?;
            Ok(Self {
                handle,
                ordinal,
                vendor,
            })
        }))
    }

    /// Returns the ordinal.
    #[must_use]
    pub fn ordinal(&self) -> u32 {
        self.ordinal
    }

    /// Returns who made the card.
    #[must_use]
    pub fn vendor(&self) -> Vendor {
        self.vendor
    }

    /// Returns the AMD architecture name, such as `gfx1100`, without feature suffixes; `None` for an NVIDIA card.
    ///
    /// # Errors
    ///
    /// Fails if the runtime query fails.
    pub fn gfx_name(&self) -> Result<Option<String>> {
        if self.vendor == Vendor::Nvidia {
            return Ok(None);
        }

        as_vendor((Vendor::Amd, || {
            crate::hip::arch_name(self.handle)
                .map(Some)
                .or_else(|code| check(("hipGetDeviceProperties", code)).map(|()| None))
        }))
    }

    /// Returns the rate of the constant wall clock that AMD kernels time waits with, in kHz; `None` for an NVIDIA card.
    ///
    /// # Errors
    ///
    /// Fails if the runtime query fails.
    pub fn wall_clock_khz(&self) -> Result<Option<u32>> {
        if self.vendor == Vendor::Nvidia {
            return Ok(None);
        }

        as_vendor((Vendor::Amd, || {
            match crate::hip::attribute((self.handle, crate::hip::ffi::ATTRIBUTE_WALL_CLOCK_RATE)) {
                Ok(rate) => Ok(Some(u32::try_from(rate).unwrap_or(0))),
                Err(code) => check(("hipDeviceGetAttribute", code)).map(|()| None),
            }
        }))
    }

    /// Returns the marketing name.
    ///
    /// # Errors
    ///
    /// Fails if the driver query fails.
    pub fn name(&self) -> Result<String> {
        let mut text = [0 as c_char; 256];
        as_vendor((self.vendor, || {
            // SAFETY: the buffer is writable for the length passed.
            let code = unsafe { ffi::cuDeviceGetName(text.as_mut_ptr(), 256, self.handle) };
            check(("cuDeviceGetName", code))
        }))?;
        // SAFETY: on success the driver wrote a NUL-terminated string into the buffer.
        Ok(unsafe { CStr::from_ptr(text.as_ptr()) }
            .to_string_lossy()
            .into_owned())
    }

    /// Returns the total memory in bytes.
    ///
    /// # Errors
    ///
    /// Fails if the driver query fails.
    pub fn total_memory(&self) -> Result<usize> {
        let mut bytes = 0usize;
        as_vendor((self.vendor, || {
            // SAFETY: `bytes` is a valid out-pointer for the duration of the call.
            let code = unsafe { ffi::cuDeviceTotalMem_v2(&raw mut bytes, self.handle) };
            check(("cuDeviceTotalMem", code))
        }))?;
        Ok(bytes)
    }

    /// Returns the number of streaming multiprocessors.
    ///
    /// # Errors
    ///
    /// Fails if the driver query fails.
    pub fn sm_count(&self) -> Result<u32> {
        self.attribute(ffi::ATTRIBUTE_SM_COUNT)
    }

    /// Returns the compute capability, such as `(12, 0)` for Blackwell.
    ///
    /// # Errors
    ///
    /// Fails if the driver query fails.
    pub fn compute_capability(&self) -> Result<(u32, u32)> {
        Ok((
            self.attribute(ffi::ATTRIBUTE_CAPABILITY_MAJOR)?,
            self.attribute(ffi::ATTRIBUTE_CAPABILITY_MINOR)?,
        ))
    }

    /// Returns the most shared memory one block may use when its kernel asks for it, in bytes: 48 KiB on Pascal,
    /// 96 KiB on Volta, 64 KiB on Turing, 99 KiB on the cards here.
    ///
    /// # Errors
    ///
    /// Fails if the driver query fails.
    pub fn shared_per_block_optin(&self) -> Result<u32> {
        self.attribute(ffi::ATTRIBUTE_SHARED_PER_BLOCK_OPTIN)
    }

    /// Returns the width of the memory bus, in bits.
    ///
    /// # Errors
    ///
    /// Fails if the driver query fails.
    pub fn bus_width(&self) -> Result<u32> {
        self.attribute(ffi::ATTRIBUTE_BUS_WIDTH)
    }

    /// Reads an attribute that is a count.
    fn attribute(&self, attribute: c_int) -> Result<u32> {
        let mut value: c_int = 0;
        as_vendor((self.vendor, || {
            // SAFETY: `value` is a valid out-pointer for the duration of the call.
            let code = unsafe { ffi::cuDeviceGetAttribute(&raw mut value, attribute, self.handle) };
            check(("cuDeviceGetAttribute", code))
        }))?;
        Ok(u32::try_from(value).unwrap_or(0))
    }

    /// Returns the PCI bus identifier, which also addresses this card in NVML.
    ///
    /// # Errors
    ///
    /// Fails if the driver query fails.
    pub fn pci_bus_id(&self) -> Result<String> {
        let mut text = [0 as c_char; 64];
        as_vendor((self.vendor, || {
            // SAFETY: the buffer is writable for the length passed.
            let code = unsafe { ffi::cuDeviceGetPCIBusId(text.as_mut_ptr(), 64, self.handle) };
            check(("cuDeviceGetPCIBusId", code))
        }))?;
        // SAFETY: on success the driver wrote a NUL-terminated string into the buffer.
        Ok(unsafe { CStr::from_ptr(text.as_ptr()) }
            .to_string_lossy()
            .into_owned())
    }
}

thread_local! {
    /// The id of the [`Context`] this thread last made current, 0 for none.
    static CURRENT_CONTEXT: Cell<u64> = const { Cell::new(0) };
}

/// The source of unique context ids, so a reused handle value cannot look current.
static NEXT_CONTEXT_ID: AtomicU64 = AtomicU64::new(1);

/// The owner of a driver context.
#[derive(Debug)]
struct ContextOwner {
    /// The driver handle.
    handle: ffi::Handle,
    /// A process-unique id, never reused.
    id: u64,
    /// The device this context runs on.
    device: Device,
    /// The device's compute capability, read once when the context was created.
    capability: (u32, u32),
}

// SAFETY: a driver context is a process-wide object usable from any thread once made current.
unsafe impl Send for ContextOwner {}
// SAFETY: as above; the driver serializes concurrent calls on one context.
unsafe impl Sync for ContextOwner {}

impl Drop for ContextOwner {
    fn drop(&mut self) {
        // SAFETY: this owner is the only destroyer of the handle, and every object made from the
        // context holds an `Arc` of it, so none outlives this call.
        let _ = unsafe { ffi::cuCtxDestroy_v2(self.handle) };
        if CURRENT_CONTEXT.get() == self.id {
            CURRENT_CONTEXT.set(0);
        }
    }
}

/// A driver context on one device. Cloning shares it.
#[derive(Clone, Debug)]
pub struct Context(Arc<ContextOwner>);

impl Context {
    /// Creates a context on `device`.
    ///
    /// # Errors
    ///
    /// Fails if the driver cannot create a context, for example with the device out of memory.
    pub fn new(device: &Device) -> Result<Self> {
        let process = *PROCESS_VENDOR.get_or_init(|| device.vendor);
        if process != device.vendor {
            return Err(CudaError::MixedVendors {
                process,
                asked: device.vendor,
                ordinal: device.ordinal,
            });
        }

        let capability = device.compute_capability()?;
        let mut handle: ffi::Handle = ptr::null_mut();
        // SAFETY: `handle` is a valid out-pointer, and null params request a regular context.
        let code =
            unsafe { ffi::cuCtxCreate_v4(&raw mut handle, ptr::null_mut(), 0, device.handle) };
        check(("cuCtxCreate", code))?;
        let id = NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed);
        CURRENT_CONTEXT.set(id);
        Ok(Self(Arc::new(ContextOwner {
            handle,
            id,
            device: *device,
            capability,
        })))
    }

    /// Returns whether both values are the same driver context.
    #[must_use]
    pub fn is_same(&self, other: &Self) -> bool {
        self.0.id == other.0.id
    }

    /// Returns the device of this context.
    #[must_use]
    pub fn device(&self) -> Device {
        self.0.device
    }

    /// Returns the compute capability of the device, such as `(12, 0)`, as read when the context was created. For an
    /// AMD card it is HIP's, such as `(11, 0)` for gfx1100.
    #[must_use]
    pub fn compute_capability(&self) -> (u32, u32) {
        self.0.capability
    }

    /// Returns who made the card.
    #[must_use]
    pub fn vendor(&self) -> Vendor {
        self.0.device.vendor
    }

    /// Returns the bytes free and in all on the card.
    ///
    /// # Errors
    ///
    /// Fails if the driver query fails.
    pub fn memory_info(&self) -> Result<(usize, usize)> {
        self.make_current()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: both out-pointers are valid for the duration of the call.
        let code = unsafe { ffi::cuMemGetInfo_v2(&raw mut free, &raw mut total) };
        check(("cuMemGetInfo", code))?;
        Ok((free, total))
    }

    /// Makes this context current on the calling thread.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects the context.
    pub fn make_current(&self) -> Result<()> {
        if CURRENT_CONTEXT.get() == self.0.id {
            return Ok(());
        }

        // SAFETY: the handle is alive, since `self` holds its owner.
        let code = unsafe { ffi::cuCtxSetCurrent(self.0.handle) };
        check(("cuCtxSetCurrent", code))?;
        CURRENT_CONTEXT.set(self.0.id);
        Ok(())
    }

    /// Allocates device memory.
    ///
    /// # Errors
    ///
    /// Fails if the card has no room for it.
    pub fn alloc(&self, bytes: usize) -> Result<DeviceBuffer> {
        self.make_current()?;
        let mut pointer = 0u64;
        // SAFETY: `pointer` is a valid out-pointer for the duration of the call.
        let code = unsafe { ffi::cuMemAlloc_v2(&raw mut pointer, bytes) };
        check(("cuMemAlloc", code))?;
        Ok(DeviceBuffer {
            context: self.clone(),
            pointer: DevicePtr(pointer),
            bytes,
        })
    }

    /// Allocates pinned host memory that this and every other context can map.
    ///
    /// For memory with accounting and a clear refusal, use [`crate::pinned`] instead; this call is
    /// for small driver-owned regions such as doorbells.
    ///
    /// # Errors
    ///
    /// Fails if the driver cannot pin the memory.
    pub fn alloc_mapped_host(&self, bytes: usize) -> Result<MappedHost> {
        self.make_current()?;
        let mut pointer: *mut c_void = ptr::null_mut();
        // SAFETY: `pointer` is a valid out-pointer for the duration of the call.
        let code = unsafe {
            ffi::cuMemHostAlloc(
                &raw mut pointer,
                bytes,
                ffi::HOST_PORTABLE | ffi::HOST_DEVICEMAP,
            )
        };
        check(("cuMemHostAlloc", code))?;
        Ok(MappedHost {
            context: self.clone(),
            view: HostView {
                pointer: pointer.cast(),
                bytes,
            },
        })
    }

    /// Creates a stream that does not synchronize with the legacy default stream.
    ///
    /// # Errors
    ///
    /// Fails if the driver cannot create a stream.
    pub fn stream(&self) -> Result<Stream> {
        self.make_current()?;
        let mut handle: ffi::Handle = ptr::null_mut();
        // SAFETY: `handle` is a valid out-pointer for the duration of the call.
        let code = unsafe { ffi::cuStreamCreate(&raw mut handle, ffi::STREAM_NON_BLOCKING) };
        check(("cuStreamCreate", code))?;
        Ok(Stream {
            context: self.clone(),
            handle,
            capturing: AtomicBool::new(false),
        })
    }

    /// Waits until all work queued on this context has finished.
    ///
    /// # Errors
    ///
    /// Reports any failure of the queued work.
    pub fn synchronize(&self) -> Result<()> {
        self.make_current()?;
        // SAFETY: the call takes no arguments and acts on the context made current above.
        let code = unsafe { ffi::cuCtxSynchronize() };
        check(("cuCtxSynchronize", code))
    }

    /// Creates an event with timing enabled.
    ///
    /// # Errors
    ///
    /// Fails if the driver cannot create an event.
    pub fn event(&self) -> Result<Event> {
        self.make_current()?;
        let mut handle: ffi::Handle = ptr::null_mut();
        // SAFETY: `handle` is a valid out-pointer for the duration of the call.
        let code = unsafe { ffi::cuEventCreate(&raw mut handle, 0) };
        check(("cuEventCreate", code))?;
        Ok(Event {
            context: self.clone(),
            handle,
        })
    }

    /// Returns the address at which this context's device sees mapped host memory.
    ///
    /// # Errors
    ///
    /// Fails if `view` was not mapped with the device-map flag.
    pub fn device_pointer(&self, view: &HostView) -> Result<DevicePtr> {
        self.make_current()?;
        let mut pointer = 0u64;
        // SAFETY: `pointer` is a valid out-pointer, and the driver validates the host address.
        let code =
            unsafe { ffi::cuMemHostGetDevicePointer_v2(&raw mut pointer, view.pointer.cast(), 0) };
        check(("cuMemHostGetDevicePointer", code))?;
        Ok(DevicePtr(pointer))
    }
}

/// An address in a GPU's virtual address space, as passed to kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct DevicePtr(pub u64);

impl DevicePtr {
    /// The null device pointer.
    pub const NULL: Self = Self(0);

    /// Returns this address moved forward by `bytes`.
    #[must_use]
    pub fn offset(self, bytes: usize) -> Self {
        Self(self.0 + bytes as u64)
    }
}

mod sealed {
    //! Keeps [`super::Pod`] closed to this crate.

    /// The seal.
    pub trait Sealed {}
}

/// Plain data for which every bit pattern is valid and no padding exists.
pub trait Pod: Copy + sealed::Sealed {}

/// Implements [`Pod`] for primitive types.
macro_rules! impl_pod {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {}
        impl Pod for $t {}
    )*};
}

impl_pod!(u8, u16, u32, u64, i8, i16, i32, i64, f32, f64);

/// Waits for the current context's default stream, on which the blocking copies run.
///
/// `cuMemcpyHtoD` from pageable memory may return once the bytes are staged, before the DMA to the
/// device finishes. [`Stream`]s do not synchronize with the default stream, so without this wait a
/// kernel launched right after an upload reads the old bytes: measured on a 16 KiB upload, in two
/// launches out of three.
fn wait_for_default_stream() -> Result<()> {
    // SAFETY: a null handle names the default stream of the current context.
    let code = unsafe { ffi::cuStreamSynchronize(ptr::null_mut()) };
    check(("cuStreamSynchronize", code))
}

/// Device memory, freed on drop.
#[derive(Debug)]
pub struct DeviceBuffer {
    /// Keeps the context alive.
    context: Context,
    /// The allocation.
    pointer: DevicePtr,
    /// Its size.
    bytes: usize,
}

// SAFETY: the buffer holds a device address and a context, both usable from any thread.
unsafe impl Send for DeviceBuffer {}
// SAFETY: as above; methods take the driver's own lock.
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    /// Returns the device address.
    #[must_use]
    pub fn ptr(&self) -> DevicePtr {
        self.pointer
    }

    /// Returns the size in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes
    }

    /// Returns whether the buffer has no bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    /// Checks a byte range against the size of this buffer.
    fn check_range(&self, (offset, bytes): (usize, usize)) -> Result<()> {
        match offset.checked_add(bytes) {
            Some(end) if end <= self.bytes => Ok(()),
            _ => Err(CudaError::OutOfBounds {
                offset,
                bytes,
                capacity: self.bytes,
            }),
        }
    }

    /// Copies `data` to this buffer at byte `offset`, waiting until it lands.
    ///
    /// # Errors
    ///
    /// Fails if the range does not fit or the driver reports a copy failure.
    pub fn write<T: Pod>(&self, (offset, data): (usize, &[T])) -> Result<()> {
        let bytes = size_of_val(data);
        self.check_range((offset, bytes))?;
        self.context.make_current()?;
        // SAFETY: the source is valid for `bytes`, and the range was checked against this buffer.
        let code = unsafe {
            ffi::cuMemcpyHtoD_v2(self.pointer.0 + offset as u64, data.as_ptr().cast(), bytes)
        };
        check(("cuMemcpyHtoD", code))?;
        wait_for_default_stream()
    }

    /// Copies parameter structs to this buffer at byte `offset`, waiting until they land. This is for
    /// tables that kernels read, so unlike [`Self::write`] it takes any `Copy` type: the bytes only
    /// leave the host, and the driver copies them as opaque memory.
    ///
    /// # Errors
    ///
    /// Fails if the range does not fit or the driver reports a copy failure.
    pub fn write_structs<T: Copy>(&self, (offset, data): (usize, &[T])) -> Result<()> {
        let bytes = size_of_val(data);
        self.check_range((offset, bytes))?;
        self.context.make_current()?;
        // SAFETY: the source is valid for `bytes`, and the range was checked against this buffer.
        let code = unsafe {
            ffi::cuMemcpyHtoD_v2(self.pointer.0 + offset as u64, data.as_ptr().cast(), bytes)
        };
        check(("cuMemcpyHtoD", code))?;
        wait_for_default_stream()
    }

    /// Copies from this buffer at byte `offset` to `data`, waiting until it lands.
    ///
    /// # Errors
    ///
    /// Fails if the range does not fit or the driver reports a copy failure.
    pub fn read<T: Pod>(&self, (offset, data): (usize, &mut [T])) -> Result<()> {
        let bytes = size_of_val(data);
        self.check_range((offset, bytes))?;
        self.context.make_current()?;
        // SAFETY: the target is valid for `bytes`, every bit pattern is valid for `T: Pod`, and
        // the range was checked against this buffer.
        let code = unsafe {
            ffi::cuMemcpyDtoH_v2(
                data.as_mut_ptr().cast(),
                self.pointer.0 + offset as u64,
                bytes,
            )
        };
        check(("cuMemcpyDtoH", code))
    }
}

/// A byte range of host-mapped memory, the source or target of a direct copy-engine transfer.
#[derive(Clone, Copy, Debug)]
pub struct HostRange<'a> {
    /// The mapped region.
    pub view: &'a HostView,
    /// Offset into the region.
    pub offset: usize,
    /// Bytes in the range.
    pub bytes: usize,
}

impl DeviceBuffer {
    /// Copies pinned host memory to this buffer at byte `offset`, waiting until it lands. The copy
    /// engine reads the pages directly, with no staging buffer.
    ///
    /// # Errors
    ///
    /// Fails if either range does not fit or the driver reports a copy failure.
    pub fn copy_from_host(&self, (offset, source): (usize, HostRange<'_>)) -> Result<()> {
        self.check_range((offset, source.bytes))?;
        source.view.check_range((source.offset, source.bytes))?;
        self.context.make_current()?;
        // SAFETY: the range was checked, so the offset stays inside the region.
        let start = unsafe { source.view.pointer.add(source.offset) };
        // SAFETY: both ranges were checked, and the region is mapped for this device.
        let code = unsafe {
            ffi::cuMemcpyHtoD_v2(self.pointer.0 + offset as u64, start.cast(), source.bytes)
        };
        check(("cuMemcpyHtoD", code))
    }

    /// Copies from this buffer at byte `offset` to pinned host memory, waiting until it lands.
    ///
    /// # Errors
    ///
    /// Fails if either range does not fit or the driver reports a copy failure.
    pub fn copy_to_host(&self, (offset, target): (usize, HostRange<'_>)) -> Result<()> {
        self.check_range((offset, target.bytes))?;
        target.view.check_range((target.offset, target.bytes))?;
        self.context.make_current()?;
        // SAFETY: the range was checked, so the offset stays inside the region.
        let start = unsafe { target.view.pointer.add(target.offset) };
        // SAFETY: both ranges were checked, and the region is mapped for this device.
        let code = unsafe {
            ffi::cuMemcpyDtoH_v2(start.cast(), self.pointer.0 + offset as u64, target.bytes)
        };
        check(("cuMemcpyDtoH", code))
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.context.make_current().is_ok() {
            // SAFETY: this buffer owns the allocation and frees it once.
            let _ = unsafe { ffi::cuMemFree_v2(self.pointer.0) };
        }
    }
}

/// Host memory the GPU can reach, seen from the host.
///
/// A GPU may touch this memory at any moment, so the host never gets a plain reference to it:
/// only atomics and copies.
#[derive(Debug)]
pub struct HostView {
    /// Start of the region.
    pub(crate) pointer: *mut u8,
    /// Its size.
    pub(crate) bytes: usize,
}

// SAFETY: the view only exposes atomics and copies, which are valid from any thread.
unsafe impl Send for HostView {}
// SAFETY: as above.
unsafe impl Sync for HostView {}

impl HostView {
    /// Returns the size in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes
    }

    /// Returns whether the region has no bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    /// Returns the `u32` at this byte offset as an atomic, the way to run a doorbell.
    ///
    /// # Panics
    ///
    /// Panics if the offset is misaligned or out of bounds, since that is always a program bug.
    #[must_use]
    pub fn atomic_u32(&self, offset: usize) -> &AtomicU32 {
        assert!(
            offset.is_multiple_of(4) && offset + 4 <= self.bytes,
            "bad doorbell offset {offset}"
        );
        // SAFETY: the offset was checked in bounds and aligned, the region lives as long as
        // `self`, and the GPU only reaches it with atomic-sized word accesses or as data the host
        // reads with no ordering assumption other than the atomic's.
        let word = unsafe { self.pointer.add(offset) };
        // SAFETY: as above; the pointer is aligned and valid for the lifetime of `self`.
        unsafe { AtomicU32::from_ptr(word.cast()) }
    }

    /// Copies `data` into the region at byte `offset`.
    ///
    /// # Errors
    ///
    /// Fails if the range does not fit.
    pub fn write<T: Pod>(&self, (offset, data): (usize, &[T])) -> Result<()> {
        let bytes = size_of_val(data);
        self.check_range((offset, bytes))?;
        // SAFETY: the range was checked, so the offset stays inside the region.
        let target = unsafe { self.pointer.add(offset) };
        // SAFETY: the range was checked, and the source cannot overlap, as no Rust reference to
        // this region exists other than atomics.
        unsafe { ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), target, bytes) };
        Ok(())
    }

    /// Copies from the region at byte `offset` into `data`.
    ///
    /// # Errors
    ///
    /// Fails if the range does not fit.
    pub fn read<T: Pod>(&self, (offset, data): (usize, &mut [T])) -> Result<()> {
        let bytes = size_of_val(data);
        self.check_range((offset, bytes))?;
        // SAFETY: the range was checked, so the offset stays inside the region.
        let source = unsafe { self.pointer.add(offset) };
        // SAFETY: the range was checked, the target is exclusive, and every bit pattern is valid
        // for `T: Pod`.
        unsafe { ptr::copy_nonoverlapping(source, data.as_mut_ptr().cast(), bytes) };
        Ok(())
    }

    /// Checks a byte range against the size of this region.
    fn check_range(&self, (offset, bytes): (usize, usize)) -> Result<()> {
        match offset.checked_add(bytes) {
            Some(end) if end <= self.bytes => Ok(()),
            _ => Err(CudaError::OutOfBounds {
                offset,
                bytes,
                capacity: self.bytes,
            }),
        }
    }
}

/// Pinned host memory allocated by the driver and mapped for every context, freed on drop.
#[derive(Debug)]
pub struct MappedHost {
    /// Keeps the allocating context alive.
    context: Context,
    /// The region.
    view: HostView,
}

impl MappedHost {
    /// Returns the region.
    #[must_use]
    pub fn view(&self) -> &HostView {
        &self.view
    }
}

impl Drop for MappedHost {
    fn drop(&mut self) {
        if self.context.make_current().is_ok() {
            // SAFETY: this value owns the allocation and frees it once.
            let _ = unsafe { ffi::cuMemFreeHost(self.view.pointer.cast()) };
        }
    }
}

/// The owner of a loaded module.
#[derive(Debug)]
struct ModuleOwner {
    /// Keeps the context alive.
    context: Context,
    /// The driver handle.
    handle: ffi::Handle,
}

// SAFETY: a module is immutable once loaded and usable from any thread with its context current.
unsafe impl Send for ModuleOwner {}
// SAFETY: as above.
unsafe impl Sync for ModuleOwner {}

impl Drop for ModuleOwner {
    fn drop(&mut self) {
        if self.context.make_current().is_ok() {
            // SAFETY: this owner unloads the module once, and each `Function` holds an `Arc`.
            let _ = unsafe { ffi::cuModuleUnload(self.handle) };
        }
    }
}

/// A loaded kernel module.
#[derive(Clone, Debug)]
pub struct Module(Arc<ModuleOwner>);

/// Checks that `image` is a complete little-endian ELF64 file, as `cuModuleLoadData` takes no length.
fn is_complete_elf(image: &[u8]) -> bool {
    let field = |offset: usize, width: usize| -> Option<u64> {
        let bytes = image.get(offset..offset + width)?;
        Some(
            bytes
                .iter()
                .rev()
                .fold(0u64, |value, byte| value << 8 | u64::from(*byte)),
        )
    };
    let parsed = || -> Option<bool> {
        let section_table = field(40, 8)?;
        let entry_size = field(58, 2)?;
        let entries = field(60, 2)?;
        Some(section_table + entry_size * entries <= image.len() as u64)
    };
    image.starts_with(b"\x7fELF\x02\x01") && parsed().unwrap_or(false)
}

impl Module {
    /// Loads a compiled CUDA binary (cubin).
    ///
    /// # Errors
    ///
    /// Fails if `image` is not a complete ELF file, or the driver rejects it, for example when it
    /// was built for another architecture.
    pub fn load(context: &Context, image: &[u8]) -> Result<Self> {
        if !is_complete_elf(image) {
            return Err(CudaError::BadImage(image.len()));
        }

        context.make_current()?;
        let mut handle: ffi::Handle = ptr::null_mut();
        // SAFETY: the image was checked to be an ELF file wholly inside the slice, and the driver
        // copies what it needs before returning.
        let code = unsafe { ffi::cuModuleLoadData(&raw mut handle, image.as_ptr().cast()) };
        check(("cuModuleLoadData", code))?;
        Ok(Self(Arc::new(ModuleOwner {
            context: context.clone(),
            handle,
        })))
    }

    /// Looks up a kernel by name.
    ///
    /// # Errors
    ///
    /// Fails if the module has no kernel of that name.
    pub fn function(&self, name: &str) -> Result<Function> {
        let text = CString::new(name).map_err(|_| CudaError::BadName(name.to_owned()))?;
        self.0.context.make_current()?;
        let mut handle: ffi::Handle = ptr::null_mut();
        // SAFETY: `handle` is a valid out-pointer and `text` is NUL-terminated.
        let code =
            unsafe { ffi::cuModuleGetFunction(&raw mut handle, self.0.handle, text.as_ptr()) };
        check(("cuModuleGetFunction", code))?;

        let (mut offset, mut size) = (0usize, 0usize);
        // SAFETY: both out-pointers are valid, and the function came from a live module.
        let info = unsafe { ffi::cuFuncGetParamInfo(handle, 0, &raw mut offset, &raw mut size) };
        Ok(Function {
            _module: self.clone(),
            handle,
            name: name.to_owned(),
            param_bytes: if info == 0 { size } else { 0 },
        })
    }

    /// Looks up a kernel by name, and allows its launches up to `bytes` of dynamic shared memory, above the default
    /// of 48 KiB.
    ///
    /// # Errors
    ///
    /// Fails if the module has no kernel of that name, or the card has less shared memory per block than that.
    pub fn function_with_shared(&self, (name, bytes): (&str, u32)) -> Result<Function> {
        let function = self.function(name)?;
        let value = c_int::try_from(bytes).unwrap_or(c_int::MAX);
        // SAFETY: the function came from this live module, whose context `function` made current.
        let code = unsafe {
            ffi::cuFuncSetAttribute(function.handle, ffi::FUNC_MAX_DYNAMIC_SHARED, value)
        };
        check(("cuFuncSetAttribute", code))?;
        Ok(function)
    }
}

/// A kernel in a loaded module.
#[derive(Clone, Debug)]
pub struct Function {
    /// Keeps the module alive.
    _module: Module,
    /// The driver handle.
    handle: ffi::Handle,
    /// The kernel name, for errors.
    name: String,
    /// Size of the kernel's one parameter as compiled; 0 for a kernel without parameters.
    param_bytes: usize,
}

// SAFETY: a function handle is immutable and usable from any thread with its context current.
unsafe impl Send for Function {}
// SAFETY: as above.
unsafe impl Sync for Function {}

impl Function {
    /// Returns the size of the parameter struct in the compiled kernel, read from the driver.
    #[must_use]
    pub fn param_bytes(&self) -> usize {
        self.param_bytes
    }

    /// Returns the kernel name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// The dimensions of a launch: a one-dimensional grid of one-dimensional blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    /// Number of blocks.
    pub blocks: u32,
    /// Threads per block.
    pub threads: u32,
    /// Bytes of dynamic shared memory per block.
    pub shared_bytes: u32,
}

/// A stream of GPU work, destroyed on drop.
#[derive(Debug)]
pub struct Stream {
    /// Keeps the context alive.
    context: Context,
    /// The driver handle.
    handle: ffi::Handle,
    /// Whether a [`Capture`] is open, in which host copies are refused.
    capturing: AtomicBool,
}

// SAFETY: a stream handle is usable from any thread with its context current, and the driver
// serializes submissions.
unsafe impl Send for Stream {}
// SAFETY: as above.
unsafe impl Sync for Stream {}

impl Stream {
    /// Queues a kernel. `params` is copied by the driver before this returns, and must have the
    /// layout the kernel was compiled against, which the size check approximates and the generated
    /// header guarantees.
    ///
    /// # Errors
    ///
    /// Fails if the parameter size differs from the compiled kernel's, or the driver rejects the
    /// launch.
    pub fn launch<P: Copy>(&self, (function, dims, params): (&Function, Dims, &P)) -> Result<()> {
        if function.param_bytes != size_of::<P>() {
            return Err(CudaError::ParamSize {
                kernel: function.name.clone(),
                expected: function.param_bytes,
                actual: size_of::<P>(),
            });
        }

        self.context.make_current()?;
        let mut parameter = ptr::from_ref(params).cast_mut().cast::<c_void>();
        // SAFETY: the handles are alive through `self` and `function`, the single-entry parameter
        // array points at a value of the size the kernel declares, and the driver copies it.
        let code = unsafe {
            ffi::cuLaunchKernel(
                function.handle,
                dims.blocks,
                1,
                1,
                dims.threads,
                1,
                1,
                dims.shared_bytes,
                self.handle,
                &raw mut parameter,
                ptr::null_mut(),
            )
        };
        check(("cuLaunchKernel", code))
    }

    /// Refuses host copies while this stream is being captured: a captured copy would read the host
    /// address every time the graph runs, after the borrow that made it valid has ended.
    fn check_copy(&self) -> Result<()> {
        if self.capturing.load(Ordering::Acquire) {
            return Err(CudaError::CopyInCapture);
        }

        self.context.make_current()
    }

    /// Queues a copy of `data` to `target` at byte `offset`, ordered with this stream's launches.
    ///
    /// The driver stages pageable memory before this returns, so `data` may be changed at once. It
    /// is meant for small tables that change between windows.
    ///
    /// # Errors
    ///
    /// Fails if the range does not fit, the stream is being captured, or the driver refuses.
    pub fn write<T: Copy>(
        &self,
        (target, offset, data): (&DeviceBuffer, usize, &[T]),
    ) -> Result<()> {
        let bytes = size_of_val(data);
        target.check_range((offset, bytes))?;
        self.check_copy()?;
        // SAFETY: the source is valid for `bytes` until the driver has staged it, which it does
        // before returning for pageable memory, and the target range was checked.
        let code = unsafe {
            ffi::cuMemcpyHtoDAsync_v2(
                target.pointer.0 + offset as u64,
                data.as_ptr().cast(),
                bytes,
                self.handle,
            )
        };
        check(("cuMemcpyHtoDAsync", code))
    }

    /// Queues a copy of frozen pinned memory to `target` at byte `offset`, ordered with this
    /// stream's launches, and returns without waiting. The region stays pinned until it lands.
    ///
    /// # Errors
    ///
    /// Fails if the range does not fit, the stream is being captured, or the driver refuses.
    pub fn copy_frozen(
        &self,
        (target, offset, source): (&DeviceBuffer, usize, &FrozenRange),
    ) -> Result<()> {
        let bytes = source.bytes().len();
        target.check_range((offset, bytes))?;
        self.check_copy()?;
        source.keep_until_idle(&self.context);
        // SAFETY: the region is pinned and immutable, and its owner synchronizes this context before
        // unpinning it, so the source outlives the copy. The target range was checked.
        let code = unsafe {
            ffi::cuMemcpyHtoDAsync_v2(
                target.pointer.0 + offset as u64,
                source.bytes().as_ptr().cast(),
                bytes,
                self.handle,
            )
        };
        check(("cuMemcpyHtoDAsync", code))
    }

    /// Queues a copy of `bytes` of pinned host memory at `source` to `target` at byte `offset`, and returns without
    /// waiting. [`crate::staging::StagingRing`] is the safe way to it.
    ///
    /// # Safety
    ///
    /// `source` must be pinned memory, valid for `bytes`, that nobody writes and that stays pinned until the copy has
    /// landed.
    pub(crate) unsafe fn copy_pinned(
        &self,
        (target, offset, source, bytes): (&DeviceBuffer, usize, *const u8, usize),
    ) -> Result<()> {
        target.check_range((offset, bytes))?;
        self.check_copy()?;
        // SAFETY: the caller keeps the source valid and pinned until the copy lands, and the target range was checked.
        let code = unsafe {
            ffi::cuMemcpyHtoDAsync_v2(
                target.pointer.0 + offset as u64,
                source.cast(),
                bytes,
                self.handle,
            )
        };
        check(("cuMemcpyHtoDAsync", code))
    }

    /// Makes everything queued on this stream from now on wait for `event`, without blocking the
    /// host. The event may be recorded on another stream of the same context.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn wait_event(&self, event: &Event) -> Result<()> {
        self.context.make_current()?;
        // SAFETY: both handles are alive through their owners, and flags must be 0.
        let code = unsafe { ffi::cuStreamWaitEvent(self.handle, event.handle, 0) };
        check(("cuStreamWaitEvent", code))
    }

    /// Waits until everything queued on this stream has finished.
    ///
    /// # Errors
    ///
    /// Reports any failure of the queued work, such as an illegal device address.
    pub fn sync(&self) -> Result<()> {
        self.context.make_current()?;
        // SAFETY: the handle is alive through `self`.
        let code = unsafe { ffi::cuStreamSynchronize(self.handle) };
        check(("cuStreamSynchronize", code))
    }

    /// Returns whether everything queued on this stream has finished, without waiting.
    ///
    /// # Errors
    ///
    /// Reports any failure of the queued work.
    pub fn is_idle(&self) -> Result<bool> {
        self.context.make_current()?;
        // SAFETY: the handle is alive through `self`.
        let code = unsafe { ffi::cuStreamQuery(self.handle) };
        if code == ffi::ERROR_NOT_READY {
            return Ok(false);
        }

        check(("cuStreamQuery", code))?;
        Ok(true)
    }

    /// Starts capturing this stream's launches into a graph. Nothing runs until the graph does.
    ///
    /// # Errors
    ///
    /// Fails if the stream cannot enter capture mode.
    pub fn begin_capture(&self) -> Result<Capture<'_>> {
        self.context.make_current()?;
        // SAFETY: the handle is alive through `self`.
        let code = unsafe { ffi::cuStreamBeginCapture_v2(self.handle, ffi::CAPTURE_THREAD_LOCAL) };
        check(("cuStreamBeginCapture", code))?;
        self.capturing.store(true, Ordering::Release);
        Ok(Capture {
            stream: self,
            ended: false,
        })
    }

    /// Runs an instantiated graph on this stream.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects the launch.
    pub fn launch_graph(&self, graph: &GraphExec) -> Result<()> {
        self.context.make_current()?;
        // SAFETY: both handles are alive through their owners.
        let code = unsafe { ffi::cuGraphLaunch(graph.handle, self.handle) };
        check(("cuGraphLaunch", code))
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.context.make_current().is_ok() {
            // SAFETY: this value destroys the stream once; the driver finishes queued work first.
            let _ = unsafe { ffi::cuStreamDestroy_v2(self.handle) };
        }
    }
}

/// A stream in capture mode. Dropping it without [`Capture::end`] discards the capture.
#[derive(Debug)]
pub struct Capture<'a> {
    /// The stream being captured.
    stream: &'a Stream,
    /// Whether the capture has been ended.
    ended: bool,
}

impl Capture<'_> {
    /// Ends the capture and returns the graph of what the stream recorded.
    ///
    /// # Errors
    ///
    /// Fails if the capture was invalidated, for example by an unsupported call during it.
    pub fn end(mut self) -> Result<Graph> {
        self.ended = true;
        self.stream.capturing.store(false, Ordering::Release);
        self.stream.context.make_current()?;
        let mut handle: ffi::Handle = ptr::null_mut();
        // SAFETY: `handle` is a valid out-pointer, and the stream is alive and capturing.
        let code = unsafe { ffi::cuStreamEndCapture(self.stream.handle, &raw mut handle) };
        check(("cuStreamEndCapture", code))?;
        Ok(Graph {
            context: self.stream.context.clone(),
            handle,
        })
    }
}

impl Drop for Capture<'_> {
    fn drop(&mut self) {
        if self.ended {
            return;
        }

        self.stream.capturing.store(false, Ordering::Release);
        if self.stream.context.make_current().is_err() {
            return;
        }

        let mut handle: ffi::Handle = ptr::null_mut();
        // SAFETY: `handle` is a valid out-pointer, and the stream is alive and capturing.
        let code = unsafe { ffi::cuStreamEndCapture(self.stream.handle, &raw mut handle) };
        if code == 0 && !handle.is_null() {
            // SAFETY: the graph was just returned to us and nothing else holds it.
            let _ = unsafe { ffi::cuGraphDestroy(handle) };
        }
    }
}

/// A captured graph, destroyed on drop.
#[derive(Debug)]
pub struct Graph {
    /// Keeps the context alive.
    context: Context,
    /// The driver handle.
    handle: ffi::Handle,
}

// SAFETY: a graph handle is usable from any thread with its context current.
unsafe impl Send for Graph {}

impl Graph {
    /// Builds the executable form of this graph.
    ///
    /// # Errors
    ///
    /// Fails if the driver cannot instantiate the graph.
    pub fn instantiate(&self) -> Result<GraphExec> {
        self.context.make_current()?;
        let mut handle: ffi::Handle = ptr::null_mut();
        // SAFETY: `handle` is a valid out-pointer, and the graph is alive through `self`.
        let code = unsafe { ffi::cuGraphInstantiateWithFlags(&raw mut handle, self.handle, 0) };
        check(("cuGraphInstantiate", code))?;
        Ok(GraphExec {
            context: self.context.clone(),
            handle,
        })
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        if self.context.make_current().is_ok() {
            // SAFETY: this value destroys the graph once.
            let _ = unsafe { ffi::cuGraphDestroy(self.handle) };
        }
    }
}

/// An instantiated graph, destroyed on drop.
#[derive(Debug)]
pub struct GraphExec {
    /// Keeps the context alive.
    context: Context,
    /// The driver handle.
    handle: ffi::Handle,
}

// SAFETY: an executable graph handle is usable from any thread with its context current.
unsafe impl Send for GraphExec {}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if self.context.make_current().is_ok() {
            // SAFETY: this value destroys the graph once; the driver finishes queued runs first.
            let _ = unsafe { ffi::cuGraphExecDestroy(self.handle) };
        }
    }
}

/// A point in a stream, usable for waiting and GPU-side timing. Destroyed on drop.
#[derive(Debug)]
pub struct Event {
    /// Keeps the context alive.
    context: Context,
    /// The driver handle.
    handle: ffi::Handle,
}

// SAFETY: an event handle is usable from any thread with its context current.
unsafe impl Send for Event {}
// SAFETY: as above.
unsafe impl Sync for Event {}

impl Event {
    /// Records this event at the current end of `stream`.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects the event or stream.
    pub fn record(&self, stream: &Stream) -> Result<()> {
        self.context.make_current()?;
        // SAFETY: both handles are alive through their owners.
        let code = unsafe { ffi::cuEventRecord(self.handle, stream.handle) };
        check(("cuEventRecord", code))
    }

    /// Waits until the stream reaches this event.
    ///
    /// # Errors
    ///
    /// Reports any failure of the work before the event.
    pub fn wait(&self) -> Result<()> {
        self.context.make_current()?;
        // SAFETY: the handle is alive through `self`.
        let code = unsafe { ffi::cuEventSynchronize(self.handle) };
        check(("cuEventSynchronize", code))
    }

    /// Returns whether the stream has passed this event, without waiting.
    ///
    /// # Errors
    ///
    /// Reports any failure of the work before the event.
    pub fn is_done(&self) -> Result<bool> {
        self.context.make_current()?;
        // SAFETY: the handle is alive through `self`.
        let code = unsafe { ffi::cuEventQuery(self.handle) };
        if code == ffi::ERROR_NOT_READY {
            return Ok(false);
        }

        check(("cuEventQuery", code))?;
        Ok(true)
    }

    /// Returns the GPU time in milliseconds from `earlier` to this event, both already passed.
    ///
    /// # Errors
    ///
    /// Fails if either event has not completed.
    pub fn elapsed_ms_since(&self, earlier: &Self) -> Result<f32> {
        self.context.make_current()?;
        let mut ms = 0f32;
        // SAFETY: `ms` is a valid out-pointer, and both handles are alive through their owners.
        let code = unsafe { ffi::cuEventElapsedTime_v2(&raw mut ms, earlier.handle, self.handle) };
        check(("cuEventElapsedTime", code))?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if self.context.make_current().is_ok() {
            // SAFETY: this value destroys the event once.
            let _ = unsafe { ffi::cuEventDestroy_v2(self.handle) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Context, CudaError, Device, HostRange, Module, check, device_count, is_complete_elf,
    };

    mod version_text {
        use super::super::{CudaError, MIN_DRIVER_API, version_text};

        #[test]
        fn writes_major_and_minor() {
            assert_eq!(version_text(12_080), "12.8");
            assert_eq!(version_text(13_000), "13.0");
            assert_eq!(version_text(MIN_DRIVER_API), "12.8");
        }

        #[test]
        fn a_driver_too_old_is_refused_with_both_versions() {
            let error = CudaError::DriverTooOld {
                found: 12_060,
                missing: String::from("no symbol cuEventElapsedTime_v2"),
            };
            let text = error.to_string();
            assert!(text.contains("CUDA 12.6"), "{text}");
            assert!(text.contains("CUDA 12.8 or later"), "{text}");
            assert!(text.contains("cuEventElapsedTime_v2"), "{text}");
        }
    }

    mod check_result {
        use super::{CudaError, check};

        #[test]
        fn passes_zero_and_names_the_call_on_failure() {
            assert!(check(("x", 0)).is_ok());
            let error = check(("cuTest", 1)).unwrap_err();
            assert!(matches!(error, CudaError::Driver { code: 1, .. }));
            assert!(error.to_string().contains("cuTest"));
        }
    }

    mod is_complete_elf_images {
        use super::is_complete_elf;

        #[test]
        fn refuses_garbage_and_truncated_images() {
            assert!(!is_complete_elf(b"not an elf"));
            assert!(!is_complete_elf(b"\x7fELF\x02\x01"));
            let mut image = vec![0u8; 64];
            image[..6].copy_from_slice(b"\x7fELF\x02\x01");
            image[40] = 64;
            image[58] = 64;
            image[60] = 1;
            assert!(!is_complete_elf(&image));
            image.resize(128, 0);
            assert!(is_complete_elf(&image));
        }
    }

    mod device_info {
        use super::{Device, device_count};

        #[test]
        #[ignore = "needs a GPU"]
        fn reports_name_memory_and_sm_count_for_every_card() {
            let count = device_count().unwrap();
            assert!(count >= 1);
            for ordinal in 0..count {
                let device = Device::get(ordinal).unwrap();
                assert!(device.name().unwrap().contains("RTX"));
                assert!(device.total_memory().unwrap() > 1 << 30);
                assert!(device.sm_count().unwrap() >= 1);
                assert!(device.pci_bus_id().unwrap().contains(':'));
            }
        }
    }

    mod module_load {
        use super::{Context, CudaError, Device, Module};

        #[test]
        #[ignore = "needs a GPU"]
        fn refuses_a_bad_image_without_calling_the_driver() {
            let context = Context::new(&Device::get(0).unwrap()).unwrap();
            let error = Module::load(&context, b"junk").unwrap_err();
            assert!(matches!(error, CudaError::BadImage(4)));
        }
    }

    mod device_buffer {
        use super::{Context, CudaError, Device};

        #[test]
        #[ignore = "needs a GPU"]
        fn round_trips_data_and_refuses_out_of_bounds_copies() {
            let context = Context::new(&Device::get(0).unwrap()).unwrap();
            let buffer = context.alloc(16).unwrap();
            buffer.write((4, &[1u32, 2, 3])).unwrap();
            let mut back = [0u32; 3];
            buffer.read((4, &mut back)).unwrap();
            assert_eq!(back, [1, 2, 3]);
            let error = buffer.write((8, &[1u32, 2, 3])).unwrap_err();
            assert!(matches!(error, CudaError::OutOfBounds { .. }));
        }
    }

    mod mapped_host {
        use super::{Context, Device, HostRange};
        use std::sync::atomic::Ordering;

        #[test]
        #[ignore = "needs a GPU"]
        fn maps_on_every_context_and_copies() {
            let first = Context::new(&Device::get(0).unwrap()).unwrap();
            let second = Context::new(&Device::get(1).unwrap()).unwrap();
            let host = first.alloc_mapped_host(4096).unwrap();
            assert_ne!(first.device_pointer(host.view()).unwrap().0, 0);
            assert_ne!(second.device_pointer(host.view()).unwrap().0, 0);
            host.view().write((0, &[7u32])).unwrap();
            assert_eq!(host.view().atomic_u32(0).load(Ordering::Acquire), 7);

            let buffer = first.alloc(4096).unwrap();
            let range = HostRange {
                view: host.view(),
                offset: 0,
                bytes: 4,
            };
            buffer.copy_from_host((8, range)).unwrap();
            host.view().write((0, &[0u32])).unwrap();
            buffer.copy_to_host((8, range)).unwrap();
            assert_eq!(host.view().atomic_u32(0).load(Ordering::Acquire), 7);
        }
    }
}
