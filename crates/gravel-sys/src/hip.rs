//! AMD cards through the HIP runtime, `libamdhip64`, opened at run time as the CUDA driver is.
//!
//! The safe types of [`crate::cuda`] serve both vendors. HIP's runtime API maps one to one onto the CUDA driver calls they
//! make, so [`cu`] implements those calls, with their CUDA names and signatures, over HIP; `cuda::ffi` sends each call to
//! the CUDA driver or to [`cu`] by the vendor of the process's cards. See `docs/spec/amd.md`.

use std::collections::HashMap;
use std::ffi::{CStr, c_int};
use std::sync::{Mutex, PoisonError};

use crate::code_object;

/// The HIP runtime's functions.
#[allow(
    clippy::missing_docs_in_private_items,
    reason = "each function is documented by its HIP name"
)]
pub(crate) mod ffi {
    use std::ffi::{c_char, c_float, c_int, c_uint, c_ulonglong, c_void};

    /// A `hipError_t` code.
    pub type HipResult = c_int;
    /// An opaque runtime handle.
    pub type Handle = *mut c_void;

    /// What a call returns if the runtime's library cannot be loaded. No `hipError_t` has this value.
    pub const NOT_LOADED: HipResult = -1;
    /// `hipErrorInvalidValue`.
    pub const ERROR_INVALID_VALUE: HipResult = 1;
    /// `hipErrorNotSupported`.
    pub const ERROR_NOT_SUPPORTED: HipResult = 801;
    /// `hipDeviceAttributeMultiprocessorCount`.
    pub const ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 63;
    /// `hipDeviceAttributeMemoryBusWidth`.
    pub const ATTRIBUTE_MEMORY_BUS_WIDTH: c_int = 59;
    /// `hipDeviceAttributeComputeCapabilityMajor`.
    pub const ATTRIBUTE_CAPABILITY_MAJOR: c_int = 23;
    /// `hipDeviceAttributeComputeCapabilityMinor`.
    pub const ATTRIBUTE_CAPABILITY_MINOR: c_int = 61;
    /// `hipDeviceAttributeSharedMemPerBlockOptin`.
    pub const ATTRIBUTE_SHARED_OPTIN: c_int = 75;
    /// `hipDeviceAttributeWallClockRate`, in kHz.
    pub const ATTRIBUTE_WALL_CLOCK_RATE: c_int = 10017;
    /// `hipHostMallocCoherent`: fine-grained host memory, whose writes the card and the host see without a flush.
    pub const HOST_MALLOC_COHERENT: c_uint = 0x4000_0000;
    /// The size of `hipDeviceProp_tR0600` in `ROCm` 7.2, with room to spare for later minor versions.
    pub const PROPERTIES_BYTES: usize = 4096;
    /// The offset of `gcnArchName` in `hipDeviceProp_tR0600` (`ROCm` 7.2 headers, `offsetof`).
    pub const PROPERTIES_ARCH_NAME: usize = 1160;

    crate::dynamic::dynamic_api! {
        library crate::dynamic::HIP;
        /// `hipInit`.
        pub fn hipInit(flags: c_uint) -> HipResult = NOT_LOADED;
        /// `hipRuntimeGetVersion`.
        pub fn hipRuntimeGetVersion(version: *mut c_int) -> HipResult = NOT_LOADED;
        /// `hipGetErrorString`.
        pub fn hipGetErrorString(error: HipResult) -> *const c_char = std::ptr::null();
        /// `hipGetDeviceCount`.
        pub fn hipGetDeviceCount(count: *mut c_int) -> HipResult = NOT_LOADED;
        /// `hipDeviceGet`.
        pub fn hipDeviceGet(device: *mut c_int, ordinal: c_int) -> HipResult = NOT_LOADED;
        /// `hipDeviceGetName`.
        pub fn hipDeviceGetName(name: *mut c_char, len: c_int, device: c_int) -> HipResult = NOT_LOADED;
        /// `hipDeviceTotalMem`.
        pub fn hipDeviceTotalMem(bytes: *mut usize, device: c_int) -> HipResult = NOT_LOADED;
        /// `hipDeviceGetAttribute`.
        pub fn hipDeviceGetAttribute(value: *mut c_int, attribute: c_int, device: c_int) -> HipResult = NOT_LOADED;
        /// `hipDeviceGetPCIBusId`.
        pub fn hipDeviceGetPCIBusId(id: *mut c_char, len: c_int, device: c_int) -> HipResult = NOT_LOADED;
        /// `hipGetDeviceProperties`, the layout of `ROCm` 6 and later.
        pub fn hipGetDevicePropertiesR0600(properties: *mut c_void, device: c_int) -> HipResult = NOT_LOADED;
        /// `hipSetDevice`.
        pub fn hipSetDevice(device: c_int) -> HipResult = NOT_LOADED;
        /// `hipMemGetInfo`.
        pub fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> HipResult = NOT_LOADED;
        /// `hipMalloc`.
        pub fn hipMalloc(pointer: *mut *mut c_void, bytes: usize) -> HipResult = NOT_LOADED;
        /// `hipFree`.
        pub fn hipFree(pointer: *mut c_void) -> HipResult = NOT_LOADED;
        /// `hipHostMalloc`.
        pub fn hipHostMalloc(pointer: *mut *mut c_void, bytes: usize, flags: c_uint) -> HipResult = NOT_LOADED;
        /// `hipHostFree`.
        pub fn hipHostFree(pointer: *mut c_void) -> HipResult = NOT_LOADED;
        /// `hipHostRegister`.
        pub fn hipHostRegister(pointer: *mut c_void, bytes: usize, flags: c_uint) -> HipResult = NOT_LOADED;
        /// `hipHostUnregister`.
        pub fn hipHostUnregister(pointer: *mut c_void) -> HipResult = NOT_LOADED;
        /// `hipHostGetDevicePointer`.
        pub fn hipHostGetDevicePointer(
            device_pointer: *mut *mut c_void,
            pointer: *mut c_void,
            flags: c_uint,
        ) -> HipResult = NOT_LOADED;
        /// `hipMemcpyHtoD`.
        pub fn hipMemcpyHtoD(target: *mut c_void, source: *const c_void, bytes: usize) -> HipResult = NOT_LOADED;
        /// `hipMemcpyDtoH`.
        pub fn hipMemcpyDtoH(target: *mut c_void, source: *mut c_void, bytes: usize) -> HipResult = NOT_LOADED;
        /// `hipMemcpyHtoDAsync`.
        pub fn hipMemcpyHtoDAsync(
            target: *mut c_void,
            source: *const c_void,
            bytes: usize,
            stream: Handle,
        ) -> HipResult = NOT_LOADED;
        /// `hipStreamWaitEvent`.
        pub fn hipStreamWaitEvent(stream: Handle, event: Handle, flags: c_uint) -> HipResult = NOT_LOADED;
        /// `hipDeviceSynchronize`.
        pub fn hipDeviceSynchronize() -> HipResult = NOT_LOADED;
        /// `hipModuleLoadData`.
        pub fn hipModuleLoadData(module: *mut Handle, image: *const c_void) -> HipResult = NOT_LOADED;
        /// `hipModuleUnload`.
        pub fn hipModuleUnload(module: Handle) -> HipResult = NOT_LOADED;
        /// `hipModuleGetFunction`.
        pub fn hipModuleGetFunction(function: *mut Handle, module: Handle, name: *const c_char) -> HipResult = NOT_LOADED;
        /// `hipStreamCreateWithFlags`.
        pub fn hipStreamCreateWithFlags(stream: *mut Handle, flags: c_uint) -> HipResult = NOT_LOADED;
        /// `hipStreamDestroy`.
        pub fn hipStreamDestroy(stream: Handle) -> HipResult = NOT_LOADED;
        /// `hipStreamSynchronize`.
        pub fn hipStreamSynchronize(stream: Handle) -> HipResult = NOT_LOADED;
        /// `hipStreamQuery`.
        pub fn hipStreamQuery(stream: Handle) -> HipResult = NOT_LOADED;
        /// `hipModuleLaunchKernel`.
        pub fn hipModuleLaunchKernel(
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
        ) -> HipResult = NOT_LOADED;
        /// `hipEventCreateWithFlags`.
        pub fn hipEventCreateWithFlags(event: *mut Handle, flags: c_uint) -> HipResult = NOT_LOADED;
        /// `hipEventRecord`.
        pub fn hipEventRecord(event: Handle, stream: Handle) -> HipResult = NOT_LOADED;
        /// `hipEventSynchronize`.
        pub fn hipEventSynchronize(event: Handle) -> HipResult = NOT_LOADED;
        /// `hipEventQuery`.
        pub fn hipEventQuery(event: Handle) -> HipResult = NOT_LOADED;
        /// `hipEventDestroy`.
        pub fn hipEventDestroy(event: Handle) -> HipResult = NOT_LOADED;
        /// `hipEventElapsedTime`.
        pub fn hipEventElapsedTime(ms: *mut c_float, start: Handle, end: Handle) -> HipResult = NOT_LOADED;
        /// `hipStreamBeginCapture`.
        pub fn hipStreamBeginCapture(stream: Handle, mode: c_int) -> HipResult = NOT_LOADED;
        /// `hipStreamEndCapture`.
        pub fn hipStreamEndCapture(stream: Handle, graph: *mut Handle) -> HipResult = NOT_LOADED;
        /// `hipGraphInstantiateWithFlags`.
        pub fn hipGraphInstantiateWithFlags(exec: *mut Handle, graph: Handle, flags: c_ulonglong) -> HipResult = NOT_LOADED;
        /// `hipGraphLaunch`.
        pub fn hipGraphLaunch(exec: Handle, stream: Handle) -> HipResult = NOT_LOADED;
        /// `hipGraphExecDestroy`.
        pub fn hipGraphExecDestroy(exec: Handle) -> HipResult = NOT_LOADED;
        /// `hipGraphDestroy`.
        pub fn hipGraphDestroy(graph: Handle) -> HipResult = NOT_LOADED;
    }
}

/// The explicit parameter sizes of the kernels of each loaded module, by module handle, then by kernel name.
static MODULE_PARAMETERS: Mutex<Option<HashMap<usize, HashMap<String, usize>>>> = Mutex::new(None);
/// The explicit parameter size of each looked-up function, by function handle.
static FUNCTION_PARAMETERS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

/// Runs `change` on one of the tables above.
fn with_table<K, V, R>(
    (table, change): (
        &Mutex<Option<HashMap<K, V>>>,
        impl FnOnce(&mut HashMap<K, V>) -> R,
    ),
) -> R {
    let mut guard = table.lock().unwrap_or_else(PoisonError::into_inner);
    change(guard.get_or_insert_with(HashMap::new))
}

/// The CUDA driver calls of [`crate::cuda`], with their names and signatures, over HIP. Each keeps the CUDA call's
/// contract; the codes returned are HIP's, which [`error_text`] describes.
#[allow(
    non_snake_case,
    clippy::too_many_arguments,
    reason = "the names and signatures of the CUDA driver functions these stand in for"
)]
pub(crate) mod cu {
    use std::ffi::{c_char, c_float, c_int, c_uint, c_ulonglong, c_void};
    use std::ptr;

    use super::ffi::{self, Handle, HipResult};
    use super::{FUNCTION_PARAMETERS, MODULE_PARAMETERS, code_object, with_table};

    /// The CUDA attribute numbers `cuda` reads, and HIP's for the same.
    const ATTRIBUTES: [(c_int, c_int); 5] = [
        (16, ffi::ATTRIBUTE_MULTIPROCESSOR_COUNT),
        (37, ffi::ATTRIBUTE_MEMORY_BUS_WIDTH),
        (75, ffi::ATTRIBUTE_CAPABILITY_MAJOR),
        (76, ffi::ATTRIBUTE_CAPABILITY_MINOR),
        (97, ffi::ATTRIBUTE_SHARED_OPTIN),
    ];
    /// `CU_MEMHOSTALLOC_DEVICEMAP`, the same bit as `hipHostMallocMapped`.
    const HOST_DEVICEMAP: c_uint = 0x02;
    /// The most LDS a workgroup may use on every RDNA card, without opting in.
    const LDS_BYTES: c_int = 65_536;

    /// `cuInit`.
    pub unsafe fn cuInit(_flags: c_uint) -> HipResult {
        // SAFETY: takes no pointers; flags must be 0.
        unsafe { ffi::hipInit(0) }
    }

    /// `cuDriverGetVersion`: HIP's runtime version, `10,000,000 * major + 100,000 * minor + patch`.
    pub unsafe fn cuDriverGetVersion(version: *mut c_int) -> HipResult {
        // SAFETY: the caller passes a valid out-pointer.
        unsafe { ffi::hipRuntimeGetVersion(version) }
    }

    /// `cuGetErrorString`.
    pub unsafe fn cuGetErrorString(error: HipResult, text: *mut *const c_char) -> HipResult {
        if super::load_error().is_some() {
            return ffi::NOT_LOADED;
        }

        // SAFETY: takes no pointers and returns a static string or null.
        let found = unsafe { ffi::hipGetErrorString(error) };
        if found.is_null() {
            return ffi::ERROR_INVALID_VALUE;
        }

        // SAFETY: the caller passes a valid out-pointer.
        unsafe { *text = found };
        0
    }

    /// `cuDeviceGetCount`.
    pub unsafe fn cuDeviceGetCount(count: *mut c_int) -> HipResult {
        // SAFETY: the caller passes a valid out-pointer.
        unsafe { ffi::hipGetDeviceCount(count) }
    }

    /// `cuDeviceGet`.
    pub unsafe fn cuDeviceGet(device: *mut c_int, ordinal: c_int) -> HipResult {
        // SAFETY: the caller passes a valid out-pointer.
        unsafe { ffi::hipDeviceGet(device, ordinal) }
    }

    /// `cuDeviceGetName`.
    pub unsafe fn cuDeviceGetName(name: *mut c_char, len: c_int, device: c_int) -> HipResult {
        // SAFETY: the caller passes a buffer writable for `len` bytes.
        unsafe { ffi::hipDeviceGetName(name, len, device) }
    }

    /// `cuDeviceTotalMem`.
    pub unsafe fn cuDeviceTotalMem_v2(bytes: *mut usize, device: c_int) -> HipResult {
        // SAFETY: the caller passes a valid out-pointer.
        unsafe { ffi::hipDeviceTotalMem(bytes, device) }
    }

    /// `cuDeviceGetAttribute`, for the attributes `cuda` reads.
    pub unsafe fn cuDeviceGetAttribute(
        value: *mut c_int,
        attribute: c_int,
        device: c_int,
    ) -> HipResult {
        let Some(&(_, hip)) = ATTRIBUTES.iter().find(|(cuda, _)| *cuda == attribute) else {
            return ffi::ERROR_NOT_SUPPORTED;
        };

        // SAFETY: the caller passes a valid out-pointer.
        unsafe { ffi::hipDeviceGetAttribute(value, hip, device) }
    }

    /// `cuDeviceGetPCIBusId`.
    pub unsafe fn cuDeviceGetPCIBusId(id: *mut c_char, len: c_int, device: c_int) -> HipResult {
        // SAFETY: the caller passes a buffer writable for `len` bytes.
        unsafe { ffi::hipDeviceGetPCIBusId(id, len, device) }
    }

    /// `cuMemGetInfo`, of the current device.
    pub unsafe fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> HipResult {
        // SAFETY: the caller passes valid out-pointers.
        unsafe { ffi::hipMemGetInfo(free, total) }
    }

    /// `cuCtxCreate`: HIP's primary context of the device, made current. The handle encodes the device.
    pub unsafe fn cuCtxCreate_v4(
        context: *mut Handle,
        _params: *mut c_void,
        _flags: c_uint,
        device: c_int,
    ) -> HipResult {
        // SAFETY: takes no pointers.
        let code = unsafe { ffi::hipSetDevice(device) };
        if code == 0 {
            let encoded = usize::try_from(device).unwrap_or(0) + 1;
            // SAFETY: the caller passes a valid out-pointer.
            unsafe { *context = ptr::without_provenance_mut(encoded) };
        }

        code
    }

    /// `cuCtxDestroy`: the primary context lives as long as the process.
    pub unsafe fn cuCtxDestroy_v2(_context: Handle) -> HipResult {
        0
    }

    /// `cuCtxSetCurrent`.
    pub unsafe fn cuCtxSetCurrent(context: Handle) -> HipResult {
        let device = c_int::try_from(context.addr().saturating_sub(1)).unwrap_or(c_int::MAX);
        // SAFETY: takes no pointers.
        unsafe { ffi::hipSetDevice(device) }
    }

    /// `cuMemAlloc`.
    pub unsafe fn cuMemAlloc_v2(pointer: *mut u64, bytes: usize) -> HipResult {
        let mut found: *mut c_void = ptr::null_mut();
        // SAFETY: `found` is a valid out-pointer.
        let code = unsafe { ffi::hipMalloc(&raw mut found, bytes) };
        // SAFETY: the caller passes a valid out-pointer.
        unsafe { *pointer = found.expose_provenance() as u64 };
        code
    }

    /// `cuMemFree`.
    pub unsafe fn cuMemFree_v2(pointer: u64) -> HipResult {
        // SAFETY: the caller passes memory from `cuMemAlloc_v2`.
        unsafe { ffi::hipFree(ptr::with_exposed_provenance_mut(address(pointer))) }
    }

    /// `cuMemHostAlloc`. Mapped memory is allocated fine-grained (coherent), since the card polls words the host
    /// writes and the other way round.
    pub unsafe fn cuMemHostAlloc(
        pointer: *mut *mut c_void,
        bytes: usize,
        flags: c_uint,
    ) -> HipResult {
        let coherent = if flags & HOST_DEVICEMAP == 0 {
            0
        } else {
            ffi::HOST_MALLOC_COHERENT
        };
        // SAFETY: the caller passes a valid out-pointer; the portable and mapped bits are HIP's too.
        unsafe { ffi::hipHostMalloc(pointer, bytes, flags | coherent) }
    }

    /// `cuMemFreeHost`.
    pub unsafe fn cuMemFreeHost(pointer: *mut c_void) -> HipResult {
        // SAFETY: the caller passes memory from `cuMemHostAlloc`.
        unsafe { ffi::hipHostFree(pointer) }
    }

    /// `cuMemHostRegister`. The portable and mapped bits are HIP's too; registered memory is fine-grained.
    pub unsafe fn cuMemHostRegister_v2(
        pointer: *mut c_void,
        bytes: usize,
        flags: c_uint,
    ) -> HipResult {
        // SAFETY: the caller passes memory it owns for `bytes`.
        unsafe { ffi::hipHostRegister(pointer, bytes, flags) }
    }

    /// `cuMemHostUnregister`.
    pub unsafe fn cuMemHostUnregister(pointer: *mut c_void) -> HipResult {
        // SAFETY: the caller passes registered memory.
        unsafe { ffi::hipHostUnregister(pointer) }
    }

    /// `cuMemHostGetDevicePointer`.
    pub unsafe fn cuMemHostGetDevicePointer_v2(
        device_pointer: *mut u64,
        pointer: *mut c_void,
        flags: c_uint,
    ) -> HipResult {
        let mut found: *mut c_void = ptr::null_mut();
        // SAFETY: `found` is a valid out-pointer and the caller passes mapped memory.
        let code = unsafe { ffi::hipHostGetDevicePointer(&raw mut found, pointer, flags) };
        // SAFETY: the caller passes a valid out-pointer.
        unsafe { *device_pointer = found.expose_provenance() as u64 };
        code
    }

    /// A device address as HIP's pointer type.
    fn address(pointer: u64) -> usize {
        usize::try_from(pointer).unwrap_or(usize::MAX)
    }

    /// `cuMemcpyHtoD`.
    pub unsafe fn cuMemcpyHtoD_v2(target: u64, source: *const c_void, bytes: usize) -> HipResult {
        // SAFETY: the caller passes a device range and a host range of `bytes`.
        unsafe {
            ffi::hipMemcpyHtoD(
                ptr::with_exposed_provenance_mut(address(target)),
                source,
                bytes,
            )
        }
    }

    /// `cuMemcpyDtoH`.
    pub unsafe fn cuMemcpyDtoH_v2(target: *mut c_void, source: u64, bytes: usize) -> HipResult {
        // SAFETY: the caller passes a host range and a device range of `bytes`.
        unsafe {
            ffi::hipMemcpyDtoH(
                target,
                ptr::with_exposed_provenance_mut(address(source)),
                bytes,
            )
        }
    }

    /// `cuMemcpyHtoDAsync`.
    pub unsafe fn cuMemcpyHtoDAsync_v2(
        target: u64,
        source: *const c_void,
        bytes: usize,
        stream: Handle,
    ) -> HipResult {
        // SAFETY: as for the CUDA call.
        unsafe {
            ffi::hipMemcpyHtoDAsync(
                ptr::with_exposed_provenance_mut(address(target)),
                source,
                bytes,
                stream,
            )
        }
    }

    /// `cuStreamWaitEvent`.
    pub unsafe fn cuStreamWaitEvent(stream: Handle, event: Handle, flags: c_uint) -> HipResult {
        // SAFETY: the caller passes live handles.
        unsafe { ffi::hipStreamWaitEvent(stream, event, flags) }
    }

    /// `cuCtxSynchronize`.
    pub unsafe fn cuCtxSynchronize() -> HipResult {
        // SAFETY: takes no pointers.
        unsafe { ffi::hipDeviceSynchronize() }
    }

    /// `cuModuleLoadData`. Also reads the kernels' parameter sizes from the code object, for `cuFuncGetParamInfo`.
    pub unsafe fn cuModuleLoadData(module: *mut Handle, image: *const c_void) -> HipResult {
        // SAFETY: the caller passes a complete ELF file (`cuda::Module::load` checks it), so its 64-byte header is
        // readable, and the size the header gives is within the file.
        let header = unsafe { std::slice::from_raw_parts(image.cast::<u8>(), 64) };
        let Some(size) = code_object::elf_size(header) else {
            return ffi::ERROR_INVALID_VALUE;
        };
        // SAFETY: as above, the whole file is readable.
        let bytes = unsafe { std::slice::from_raw_parts(image.cast::<u8>(), size) };
        // SAFETY: as for the CUDA call.
        let code = unsafe { ffi::hipModuleLoadData(module, image) };
        if code == 0 {
            let sizes = code_object::parameter_sizes(bytes).unwrap_or_default();
            // SAFETY: on success the runtime wrote the handle.
            let handle = unsafe { *module }.addr();
            with_table((&MODULE_PARAMETERS, |table| table.insert(handle, sizes)));
        }

        code
    }

    /// `cuModuleUnload`.
    pub unsafe fn cuModuleUnload(module: Handle) -> HipResult {
        with_table((&MODULE_PARAMETERS, |table| table.remove(&module.addr())));
        // SAFETY: the caller passes a live module.
        unsafe { ffi::hipModuleUnload(module) }
    }

    /// `cuModuleGetFunction`.
    pub unsafe fn cuModuleGetFunction(
        function: *mut Handle,
        module: Handle,
        name: *const c_char,
    ) -> HipResult {
        // SAFETY: as for the CUDA call.
        let code = unsafe { ffi::hipModuleGetFunction(function, module, name) };
        if code == 0 {
            // SAFETY: the caller passes a NUL-terminated name.
            let text = unsafe { std::ffi::CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned();
            let size = with_table((&MODULE_PARAMETERS, |table| {
                table
                    .get(&module.addr())
                    .and_then(|sizes| sizes.get(&text).copied())
            }));
            // SAFETY: on success the runtime wrote the handle.
            let handle = unsafe { *function }.addr();
            with_table((&FUNCTION_PARAMETERS, |table| {
                table.insert(handle, size.unwrap_or(0))
            }));
        }

        code
    }

    /// `cuFuncGetParamInfo` for the only parameter Gravel's kernels have, from the code object's metadata.
    pub unsafe fn cuFuncGetParamInfo(
        function: Handle,
        index: usize,
        offset: *mut usize,
        size: *mut usize,
    ) -> HipResult {
        let found = with_table((&FUNCTION_PARAMETERS, |table| {
            table.get(&function.addr()).copied()
        }));
        match found {
            Some(bytes) if index == 0 && bytes > 0 => {
                // SAFETY: the caller passes valid out-pointers.
                unsafe { *offset = 0 };
                // SAFETY: as above.
                unsafe { *size = bytes };
                0
            }
            _ => ffi::ERROR_INVALID_VALUE,
        }
    }

    /// `cuFuncSetAttribute` for the dynamic shared memory limit: every RDNA workgroup may use 64 KiB of LDS without
    /// opting in, and none more.
    pub unsafe fn cuFuncSetAttribute(
        _function: Handle,
        _attribute: c_int,
        value: c_int,
    ) -> HipResult {
        if value <= LDS_BYTES {
            0
        } else {
            ffi::ERROR_INVALID_VALUE
        }
    }

    /// `cuStreamCreate`.
    pub unsafe fn cuStreamCreate(stream: *mut Handle, flags: c_uint) -> HipResult {
        // SAFETY: the caller passes a valid out-pointer; the non-blocking bit is HIP's too.
        unsafe { ffi::hipStreamCreateWithFlags(stream, flags) }
    }

    /// `cuStreamDestroy`.
    pub unsafe fn cuStreamDestroy_v2(stream: Handle) -> HipResult {
        // SAFETY: the caller passes a live stream.
        unsafe { ffi::hipStreamDestroy(stream) }
    }

    /// `cuStreamSynchronize`.
    pub unsafe fn cuStreamSynchronize(stream: Handle) -> HipResult {
        // SAFETY: the caller passes a live stream.
        unsafe { ffi::hipStreamSynchronize(stream) }
    }

    /// `cuStreamQuery`. `hipErrorNotReady` is 600, as `CUDA_ERROR_NOT_READY` is.
    pub unsafe fn cuStreamQuery(stream: Handle) -> HipResult {
        // SAFETY: the caller passes a live stream.
        unsafe { ffi::hipStreamQuery(stream) }
    }

    /// `cuLaunchKernel`.
    pub unsafe fn cuLaunchKernel(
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
    ) -> HipResult {
        // SAFETY: as for the CUDA call.
        unsafe {
            ffi::hipModuleLaunchKernel(
                function,
                grid_x,
                grid_y,
                grid_z,
                block_x,
                block_y,
                block_z,
                shared_bytes,
                stream,
                params,
                extra,
            )
        }
    }

    /// `cuEventCreate`. The disable-timing bit is HIP's too.
    pub unsafe fn cuEventCreate(event: *mut Handle, flags: c_uint) -> HipResult {
        // SAFETY: the caller passes a valid out-pointer.
        unsafe { ffi::hipEventCreateWithFlags(event, flags) }
    }

    /// `cuEventRecord`.
    pub unsafe fn cuEventRecord(event: Handle, stream: Handle) -> HipResult {
        // SAFETY: the caller passes live handles.
        unsafe { ffi::hipEventRecord(event, stream) }
    }

    /// `cuEventSynchronize`.
    pub unsafe fn cuEventSynchronize(event: Handle) -> HipResult {
        // SAFETY: the caller passes a live event.
        unsafe { ffi::hipEventSynchronize(event) }
    }

    /// `cuEventQuery`.
    pub unsafe fn cuEventQuery(event: Handle) -> HipResult {
        // SAFETY: the caller passes a live event.
        unsafe { ffi::hipEventQuery(event) }
    }

    /// `cuEventDestroy`.
    pub unsafe fn cuEventDestroy_v2(event: Handle) -> HipResult {
        // SAFETY: the caller passes a live event.
        unsafe { ffi::hipEventDestroy(event) }
    }

    /// `cuEventElapsedTime`.
    pub unsafe fn cuEventElapsedTime_v2(ms: *mut c_float, start: Handle, end: Handle) -> HipResult {
        // SAFETY: the caller passes a valid out-pointer and live events.
        unsafe { ffi::hipEventElapsedTime(ms, start, end) }
    }

    /// `cuStreamBeginCapture`. The thread-local mode is 1 in both.
    pub unsafe fn cuStreamBeginCapture_v2(stream: Handle, mode: c_int) -> HipResult {
        // SAFETY: the caller passes a live stream.
        unsafe { ffi::hipStreamBeginCapture(stream, mode) }
    }

    /// `cuStreamEndCapture`.
    pub unsafe fn cuStreamEndCapture(stream: Handle, graph: *mut Handle) -> HipResult {
        // SAFETY: the caller passes a live stream and a valid out-pointer.
        unsafe { ffi::hipStreamEndCapture(stream, graph) }
    }

    /// `cuGraphInstantiateWithFlags`.
    pub unsafe fn cuGraphInstantiateWithFlags(
        exec: *mut Handle,
        graph: Handle,
        flags: c_ulonglong,
    ) -> HipResult {
        // SAFETY: the caller passes a valid out-pointer and a live graph.
        unsafe { ffi::hipGraphInstantiateWithFlags(exec, graph, flags) }
    }

    /// `cuGraphLaunch`.
    pub unsafe fn cuGraphLaunch(exec: Handle, stream: Handle) -> HipResult {
        // SAFETY: the caller passes live handles.
        unsafe { ffi::hipGraphLaunch(exec, stream) }
    }

    /// `cuGraphExecDestroy`.
    pub unsafe fn cuGraphExecDestroy(exec: Handle) -> HipResult {
        // SAFETY: the caller passes a live executable graph.
        unsafe { ffi::hipGraphExecDestroy(exec) }
    }

    /// `cuGraphDestroy`.
    pub unsafe fn cuGraphDestroy(graph: Handle) -> HipResult {
        // SAFETY: the caller passes a live graph.
        unsafe { ffi::hipGraphDestroy(graph) }
    }
}

/// Why the HIP runtime cannot be used, if it cannot.
#[must_use]
pub fn load_error() -> Option<&'static str> {
    ffi::load_error()
}

/// The HIP runtime's description of a code.
pub(crate) fn error_text(code: c_int) -> Option<String> {
    // SAFETY: takes no pointers and returns a static NUL-terminated string or null.
    let text = unsafe { ffi::hipGetErrorString(code) };
    if text.is_null() {
        return None;
    }

    // SAFETY: as above.
    Some(
        unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned(),
    )
}

/// The gfx name of a device, such as `gfx1100`, without the feature suffixes (`:sramecc-:xnack-`).
pub(crate) fn arch_name(device: c_int) -> Result<String, c_int> {
    let mut properties = vec![0u64; ffi::PROPERTIES_BYTES / 8];
    // SAFETY: the buffer is larger than `hipDeviceProp_tR0600` and aligned for it.
    let code = unsafe { ffi::hipGetDevicePropertiesR0600(properties.as_mut_ptr().cast(), device) };
    if code != 0 {
        return Err(code);
    }

    let bytes: Vec<u8> = properties
        .iter()
        .flat_map(|word| word.to_ne_bytes())
        .collect();
    Ok(parse_arch_name(
        &bytes[ffi::PROPERTIES_ARCH_NAME..ffi::PROPERTIES_ARCH_NAME + 256],
    ))
}

/// The gfx name in a NUL-terminated `gcnArchName` field, without its feature suffixes.
fn parse_arch_name(field: &[u8]) -> String {
    let end = field
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(field.len());
    let text = String::from_utf8_lossy(&field[..end]);
    text.split(':').next().unwrap_or_default().to_owned()
}

/// Reads a device attribute by HIP's number.
pub(crate) fn attribute((device, attribute): (c_int, c_int)) -> Result<i64, c_int> {
    let mut value: c_int = 0;
    // SAFETY: `value` is a valid out-pointer for the duration of the call.
    let code = unsafe { ffi::hipDeviceGetAttribute(&raw mut value, attribute, device) };
    if code == 0 {
        Ok(i64::from(value))
    } else {
        Err(code)
    }
}

/// The name of an error code for messages, when the runtime gives none.
pub(crate) fn describe(code: c_int) -> String {
    error_text(code).unwrap_or_else(|| String::from("unknown error"))
}

#[cfg(test)]
mod tests {
    mod parse_arch_name {
        use super::super::parse_arch_name;

        #[test]
        fn drops_the_feature_suffixes() {
            let mut field = [0u8; 256];
            field[..22].copy_from_slice(b"gfx1100:sramecc-:xnack");
            assert_eq!(parse_arch_name(&field), "gfx1100");
            assert_eq!(parse_arch_name(b"gfx1030\0junk"), "gfx1030");
        }
    }

    mod load_error {
        #[test]
        fn says_why_when_the_runtime_is_missing_and_nothing_otherwise() {
            if let Some(reason) = super::super::load_error() {
                assert!(reason.contains("amdhip64"), "{reason}");
            }
        }
    }
}
