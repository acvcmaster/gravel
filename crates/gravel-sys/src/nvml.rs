//! `NVML` telemetry: utilization, power, clocks, temperature, memory and the `PCIe` link.

use std::ffi::{CStr, CString, c_char, c_int, c_uint};
use std::fs;
use std::ptr;

/// Raw declarations from `nvml.h`.
mod ffi {
    use std::ffi::{c_char, c_int, c_uint, c_void};

    /// An opaque device handle.
    pub type Handle = *mut c_void;

    /// `nvmlUtilization_t`.
    #[derive(Default)]
    #[repr(C)]
    pub struct Utilization {
        /// Percent of time a kernel was running.
        pub gpu: c_uint,
        /// Percent of time device memory was accessed.
        pub memory: c_uint,
    }

    /// `nvmlMemory_t`.
    #[derive(Default)]
    #[repr(C)]
    pub struct Memory {
        /// Total bytes.
        pub total: u64,
        /// Free bytes.
        pub free: u64,
        /// Used bytes.
        pub used: u64,
    }

    /// `NVML_ERROR_LIBRARY_NOT_FOUND`, which a call returns if the library cannot be loaded.
    pub const LIBRARY_NOT_FOUND: c_int = 12;
    /// `NVML_CLOCK_GRAPHICS`.
    pub const CLOCK_GRAPHICS: c_int = 0;
    /// `NVML_CLOCK_SM`.
    pub const CLOCK_SM: c_int = 1;
    /// `NVML_CLOCK_MEM`.
    pub const CLOCK_MEM: c_int = 2;
    /// `NVML_TEMPERATURE_GPU`.
    pub const TEMPERATURE_GPU: c_int = 0;
    /// `NVML_PCIE_UTIL_TX_BYTES`.
    pub const PCIE_TX: c_int = 0;
    /// `NVML_PCIE_UTIL_RX_BYTES`.
    pub const PCIE_RX: c_int = 1;

    crate::dynamic::dynamic_api! {
        library &["libnvidia-ml.so.1", "libnvidia-ml.so"];
        /// `nvmlInit`.
        pub fn nvmlInit_v2() -> c_int = LIBRARY_NOT_FOUND;
        /// `nvmlShutdown`.
        pub fn nvmlShutdown() -> c_int = LIBRARY_NOT_FOUND;
        /// `nvmlSystemGetDriverVersion`.
        pub fn nvmlSystemGetDriverVersion(version: *mut c_char, length: c_uint) -> c_int = LIBRARY_NOT_FOUND;
        /// `nvmlErrorString`.
        pub fn nvmlErrorString(result: c_int) -> *const c_char = std::ptr::null();
        /// `nvmlDeviceGetHandleByPciBusId`.
        pub fn nvmlDeviceGetHandleByPciBusId_v2(id: *const c_char, device: *mut Handle) -> c_int = LIBRARY_NOT_FOUND;
        /// `nvmlDeviceGetUtilizationRates`.
        pub fn nvmlDeviceGetUtilizationRates(device: Handle, value: *mut Utilization) -> c_int = LIBRARY_NOT_FOUND;
        /// `nvmlDeviceGetPowerUsage`.
        pub fn nvmlDeviceGetPowerUsage(device: Handle, milliwatts: *mut c_uint) -> c_int = LIBRARY_NOT_FOUND;
        /// `nvmlDeviceGetEnforcedPowerLimit`.
        pub fn nvmlDeviceGetEnforcedPowerLimit(device: Handle, milliwatts: *mut c_uint) -> c_int = LIBRARY_NOT_FOUND;
        /// `nvmlDeviceGetClockInfo`.
        pub fn nvmlDeviceGetClockInfo(device: Handle, kind: c_int, mhz: *mut c_uint) -> c_int = LIBRARY_NOT_FOUND;
        /// `nvmlDeviceGetTemperature`.
        pub fn nvmlDeviceGetTemperature(
            device: Handle,
            sensor: c_int,
            celsius: *mut c_uint,
        ) -> c_int = LIBRARY_NOT_FOUND;
        /// `nvmlDeviceGetMemoryInfo`.
        pub fn nvmlDeviceGetMemoryInfo(device: Handle, value: *mut Memory) -> c_int = LIBRARY_NOT_FOUND;
        /// `nvmlDeviceGetCurrPcieLinkGeneration`.
        pub fn nvmlDeviceGetCurrPcieLinkGeneration(device: Handle, value: *mut c_uint) -> c_int = LIBRARY_NOT_FOUND;
        /// `nvmlDeviceGetCurrPcieLinkWidth`.
        pub fn nvmlDeviceGetCurrPcieLinkWidth(device: Handle, value: *mut c_uint) -> c_int = LIBRARY_NOT_FOUND;
        /// `nvmlDeviceGetMaxPcieLinkGeneration`.
        pub fn nvmlDeviceGetMaxPcieLinkGeneration(device: Handle, value: *mut c_uint) -> c_int = LIBRARY_NOT_FOUND;
        /// `nvmlDeviceGetMaxPcieLinkWidth`.
        pub fn nvmlDeviceGetMaxPcieLinkWidth(device: Handle, value: *mut c_uint) -> c_int = LIBRARY_NOT_FOUND;
        /// `nvmlDeviceGetPcieThroughput`.
        pub fn nvmlDeviceGetPcieThroughput(device: Handle, kind: c_int, kib: *mut c_uint) -> c_int = LIBRARY_NOT_FOUND;
    }
}

/// An error from NVML.
#[derive(Debug, thiserror::Error)]
pub enum NvmlError {
    /// NVML returned a failure code.
    #[error("{call} failed with NVML error {code}: {message}")]
    Library {
        /// The API call that failed.
        call: &'static str,
        /// The `nvmlReturn_t` code.
        code: i32,
        /// NVML's description of the code.
        message: String,
    },
    /// A PCI bus identifier contained a NUL byte.
    #[error("PCI bus id {0:?} contains a NUL byte")]
    BadBusId(String),
}

/// The result of an NVML operation.
pub type Result<T> = std::result::Result<T, NvmlError>;

/// Turns an `nvmlReturn_t` into a [`Result`].
fn check((call, code): (&'static str, c_int)) -> Result<()> {
    if code == 0 {
        return Ok(());
    }

    // SAFETY: `nvmlErrorString` takes any code.
    let text = unsafe { ffi::nvmlErrorString(code) };
    let message = if text.is_null() {
        format!(
            "the library cannot be loaded ({})",
            ffi::load_error().unwrap_or("unknown reason")
        )
    } else {
        // SAFETY: the returned pointer is a static NUL-terminated string.
        unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned()
    };
    Err(NvmlError::Library {
        call,
        code,
        message,
    })
}

/// An initialized NVML library, shut down on drop. NVML counts these itself.
#[derive(Debug)]
pub struct Nvml(());

impl Nvml {
    /// Initializes NVML.
    ///
    /// # Errors
    ///
    /// Fails if the driver is not loaded.
    pub fn init() -> Result<Self> {
        // SAFETY: `nvmlInit_v2` takes no arguments and may be called repeatedly.
        let code = unsafe { ffi::nvmlInit_v2() };
        check(("nvmlInit", code))?;
        Ok(Self(()))
    }

    /// Returns the driver's version.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn driver_version(&self) -> Result<String> {
        /// `NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE`.
        const LENGTH: c_uint = 80;
        let mut text = [0 as c_char; LENGTH as usize];
        // SAFETY: the buffer is writable for the length passed.
        let code = unsafe { ffi::nvmlSystemGetDriverVersion(text.as_mut_ptr(), LENGTH) };
        check(("nvmlSystemGetDriverVersion", code))?;
        // SAFETY: on success the library wrote a NUL-terminated string into the buffer.
        let text = unsafe { CStr::from_ptr(text.as_ptr()) };
        Ok(text.to_string_lossy().into_owned())
    }

    /// Opens the card with this PCI bus identifier, as from
    /// [`crate::cuda::Device::pci_bus_id`]. CUDA ordinals and NVML indexes need not agree, so this
    /// is the only safe way between the two.
    ///
    /// # Errors
    ///
    /// Fails if no card has that identifier.
    pub fn gpu(&self, pci_bus_id: &str) -> Result<Gpu<'_>> {
        let id =
            CString::new(pci_bus_id).map_err(|_| NvmlError::BadBusId(pci_bus_id.to_owned()))?;
        let mut handle: ffi::Handle = ptr::null_mut();
        // SAFETY: `id` is NUL-terminated and `handle` is a valid out-pointer.
        let code = unsafe { ffi::nvmlDeviceGetHandleByPciBusId_v2(id.as_ptr(), &raw mut handle) };
        check(("nvmlDeviceGetHandleByPciBusId", code))?;
        Ok(Gpu {
            _nvml: self,
            handle,
            pci_bus_id: pci_bus_id.to_owned(),
        })
    }
}

impl Drop for Nvml {
    fn drop(&mut self) {
        // SAFETY: this value holds one successful `nvmlInit_v2`, and each `Gpu` borrows it.
        let _ = unsafe { ffi::nvmlShutdown() };
    }
}

/// One instantaneous reading of a card. All of these return in microseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Telemetry {
    /// Percent of the last sample period with a kernel running.
    pub gpu_utilization: u32,
    /// Percent of the last sample period with device memory being accessed.
    pub memory_utilization: u32,
    /// Board power in milliwatts.
    pub power_mw: u32,
    /// The power limit in force, in milliwatts.
    pub power_limit_mw: u32,
    /// Graphics clock in MHz.
    pub graphics_clock_mhz: u32,
    /// SM clock in MHz.
    pub sm_clock_mhz: u32,
    /// Memory clock in MHz.
    pub memory_clock_mhz: u32,
    /// Die temperature in degrees Celsius.
    pub temperature_c: u32,
    /// Used device memory in bytes.
    pub memory_used: u64,
    /// Total device memory in bytes.
    pub memory_total: u64,
    /// The `PCIe` link state.
    pub link: PcieLink,
}

/// The state of a `PCIe` link. The generation drops at idle, so read it under load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PcieLink {
    /// Current generation.
    pub generation: u32,
    /// Current width in lanes.
    pub width: u32,
    /// Highest generation the card and platform support.
    pub max_generation: u32,
    /// Highest width the card and platform support.
    pub max_width: u32,
}

/// `PCIe` traffic over `NVML`'s 20 ms sampling window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PcieThroughput {
    /// Traffic from the card, in KiB/s.
    pub tx_kib_s: u32,
    /// Traffic to the card, in KiB/s.
    pub rx_kib_s: u32,
}

/// A card opened through NVML.
#[derive(Debug)]
pub struct Gpu<'a> {
    /// Keeps the library initialized.
    _nvml: &'a Nvml,
    /// The device handle.
    handle: ffi::Handle,
    /// The bus identifier, used for the sysfs cross-check.
    pci_bus_id: String,
}

/// Reads a `c_uint` through an NVML getter.
macro_rules! read_uint {
    ($call:literal, $function:ident, $handle:expr $(, $argument:expr)?) => {{
        let mut value: c_uint = 0;
        // SAFETY: `value` is a valid out-pointer and the handle is alive through `self`.
        let code = unsafe { ffi::$function($handle $(, $argument)?, &raw mut value) };
        check(($call, code))?;
        value
    }};
}

impl Gpu<'_> {
    /// Reads the current state of the card.
    ///
    /// # Errors
    ///
    /// Fails if any one reading fails.
    pub fn sample(&self) -> Result<Telemetry> {
        let mut utilization = ffi::Utilization::default();
        // SAFETY: the out-pointer is valid and the handle is alive through `self`.
        let code = unsafe { ffi::nvmlDeviceGetUtilizationRates(self.handle, &raw mut utilization) };
        check(("nvmlDeviceGetUtilizationRates", code))?;
        let mut memory = ffi::Memory::default();
        // SAFETY: the out-pointer is valid and the handle is alive through `self`.
        let code = unsafe { ffi::nvmlDeviceGetMemoryInfo(self.handle, &raw mut memory) };
        check(("nvmlDeviceGetMemoryInfo", code))?;

        Ok(Telemetry {
            gpu_utilization: utilization.gpu,
            memory_utilization: utilization.memory,
            power_mw: read_uint!(
                "nvmlDeviceGetPowerUsage",
                nvmlDeviceGetPowerUsage,
                self.handle
            ),
            power_limit_mw: read_uint!(
                "nvmlDeviceGetEnforcedPowerLimit",
                nvmlDeviceGetEnforcedPowerLimit,
                self.handle
            ),
            graphics_clock_mhz: read_uint!(
                "nvmlDeviceGetClockInfo",
                nvmlDeviceGetClockInfo,
                self.handle,
                ffi::CLOCK_GRAPHICS
            ),
            sm_clock_mhz: read_uint!(
                "nvmlDeviceGetClockInfo",
                nvmlDeviceGetClockInfo,
                self.handle,
                ffi::CLOCK_SM
            ),
            memory_clock_mhz: read_uint!(
                "nvmlDeviceGetClockInfo",
                nvmlDeviceGetClockInfo,
                self.handle,
                ffi::CLOCK_MEM
            ),
            temperature_c: read_uint!(
                "nvmlDeviceGetTemperature",
                nvmlDeviceGetTemperature,
                self.handle,
                ffi::TEMPERATURE_GPU
            ),
            memory_used: memory.used,
            memory_total: memory.total,
            link: self.link()?,
        })
    }

    /// Reads the `PCIe` link state.
    ///
    /// # Errors
    ///
    /// Fails if any one reading fails.
    pub fn link(&self) -> Result<PcieLink> {
        Ok(PcieLink {
            generation: read_uint!(
                "nvmlDeviceGetCurrPcieLinkGeneration",
                nvmlDeviceGetCurrPcieLinkGeneration,
                self.handle
            ),
            width: read_uint!(
                "nvmlDeviceGetCurrPcieLinkWidth",
                nvmlDeviceGetCurrPcieLinkWidth,
                self.handle
            ),
            max_generation: read_uint!(
                "nvmlDeviceGetMaxPcieLinkGeneration",
                nvmlDeviceGetMaxPcieLinkGeneration,
                self.handle
            ),
            max_width: read_uint!(
                "nvmlDeviceGetMaxPcieLinkWidth",
                nvmlDeviceGetMaxPcieLinkWidth,
                self.handle
            ),
        })
    }

    /// Reads `PCIe` traffic. Each direction blocks for `NVML`'s 20 ms sampling window, so this does not
    /// belong on a hot path.
    ///
    /// # Errors
    ///
    /// Fails if either reading fails.
    pub fn pcie_throughput(&self) -> Result<PcieThroughput> {
        Ok(PcieThroughput {
            tx_kib_s: read_uint!(
                "nvmlDeviceGetPcieThroughput",
                nvmlDeviceGetPcieThroughput,
                self.handle,
                ffi::PCIE_TX
            ),
            rx_kib_s: read_uint!(
                "nvmlDeviceGetPcieThroughput",
                nvmlDeviceGetPcieThroughput,
                self.handle,
                ffi::PCIE_RX
            ),
        })
    }

    /// Reads the link state the kernel's PCI core reports, as a check independent of NVML. Returns
    /// the speed text (such as `"16.0 GT/s PCIe"`) and the width, or `None` if sysfs has no entry.
    #[must_use]
    pub fn sysfs_link(&self) -> Option<(String, u32)> {
        let root = format!("/sys/bus/pci/devices/{}", sysfs_bus_id(&self.pci_bus_id));
        let speed = fs::read_to_string(format!("{root}/current_link_speed")).ok()?;
        let width = fs::read_to_string(format!("{root}/current_link_width")).ok()?;
        Some((speed.trim().to_owned(), width.trim().parse().ok()?))
    }
}

/// Converts a driver bus id (`00000000:05:00.0`) to its sysfs form (`0000:05:00.0`).
fn sysfs_bus_id(bus_id: &str) -> String {
    let lower = bus_id.to_lowercase();
    match lower.split_once(':') {
        Some((domain, rest)) if domain.len() > 4 => {
            format!("{}:{rest}", &domain[domain.len() - 4..])
        }
        _ => lower,
    }
}

#[cfg(test)]
mod tests {
    use super::{Nvml, sysfs_bus_id};
    use crate::cuda::Device;

    mod sysfs_bus_id_form {
        use super::sysfs_bus_id;

        #[test]
        fn shortens_the_domain_and_lowers_case() {
            assert_eq!(sysfs_bus_id("00000000:0A:00.0"), "0000:0a:00.0");
            assert_eq!(sysfs_bus_id("0000:05:00.0"), "0000:05:00.0");
        }
    }

    mod gpu_sample {
        use super::{Device, Nvml};

        #[test]
        #[ignore = "needs a GPU"]
        fn reads_plausible_values_on_every_card() {
            let nvml = Nvml::init().unwrap();
            for ordinal in 0..2 {
                let device = Device::get(ordinal).unwrap();
                let gpu = nvml.gpu(&device.pci_bus_id().unwrap()).unwrap();
                let telemetry = gpu.sample().unwrap();
                assert!(telemetry.power_limit_mw > 50_000);
                assert!(telemetry.memory_total > 1 << 30);
                assert!(telemetry.temperature_c > 0);
                assert!(telemetry.link.width >= 1);
                assert!(telemetry.link.max_generation >= telemetry.link.generation);
                assert!(gpu.sysfs_link().is_some());
                gpu.pcie_throughput().unwrap();
            }
        }
    }
}
