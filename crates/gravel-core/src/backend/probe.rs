//! Reads a card's sensors into the metrics.

use std::time::{SystemTime, UNIX_EPOCH};

use gravel_metrics::{GpuSnapshot, Registry};
use gravel_sys::cuda::{Device, Vendor, init};
use gravel_sys::nvml::{Nvml, Telemetry};

use crate::decode::DecodeError;

/// A card's sensors.
#[derive(Debug)]
pub struct GpuProbe {
    /// The library; `None` for an AMD card, which has no NVML and so no readings here yet (`docs/spec/amd.md`).
    nvml: Option<Nvml>,
    /// The card's address, which both libraries agree on.
    bus_id: String,
    /// The CUDA ordinal, which the metrics use.
    card: u32,
}

impl GpuProbe {
    /// Finds a card by its CUDA ordinal.
    ///
    /// # Errors
    ///
    /// Fails if the card does not exist or the driver refuses.
    pub fn open(card: u32) -> Result<Self, DecodeError> {
        init()?;
        let device = Device::get(card)?;
        let nvml = match device.vendor() {
            Vendor::Nvidia => Some(Nvml::init()?),
            Vendor::Amd => None,
        };
        Ok(Self {
            nvml,
            bus_id: device.pci_bus_id()?,
            card,
        })
    }

    /// Takes one reading, without the traffic, so that it takes no time.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn sample(&self) -> Result<Telemetry, DecodeError> {
        let nvml = self.nvml.as_ref().ok_or(DecodeError::Misuse(
            "an AMD card has no sensor readings here yet",
        ))?;
        Ok(nvml.gpu(&self.bus_id)?.sample()?)
    }

    /// Records one reading, without the `PCIe` traffic. It takes some tens of microseconds.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn record(&self, metrics: &Registry) -> Result<(), DecodeError> {
        if self.nvml.is_none() {
            return Ok(());
        }

        let sample = self.sample()?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let bytes = |value: u64| i64::try_from(value).unwrap_or(i64::MAX);
        metrics.record_gpu(&GpuSnapshot {
            gpu: self.gpu(),
            utilization_percent: f64::from(sample.gpu_utilization),
            power_watts: f64::from(sample.power_mw) / 1e3,
            power_limit_watts: f64::from(sample.power_limit_mw) / 1e3,
            sampled_seconds: now.as_secs_f64(),
            graphics_clock_mhz: f64::from(sample.graphics_clock_mhz),
            memory_clock_mhz: f64::from(sample.memory_clock_mhz),
            temperature_celsius: f64::from(sample.temperature_c),
            memory_used_bytes: bytes(sample.memory_used),
            memory_total_bytes: bytes(sample.memory_total),
        });
        Ok(())
    }

    /// Records the `PCIe` traffic. The driver counts it for 20 ms in each direction, so this takes some tens of
    /// milliseconds, most of them waiting.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn record_traffic(&self, metrics: &Registry) -> Result<(), DecodeError> {
        let Some(nvml) = &self.nvml else {
            return Ok(());
        };
        let traffic = nvml.gpu(&self.bus_id)?.pcie_throughput()?;
        let rate = |kib_s: u32| f64::from(kib_s) * 1024.0;
        metrics.record_pcie((self.gpu(), [rate(traffic.rx_kib_s), rate(traffic.tx_kib_s)]));
        Ok(())
    }

    /// The card's index in the metrics.
    fn gpu(&self) -> usize {
        usize::try_from(self.card).unwrap_or(usize::MAX)
    }
}
