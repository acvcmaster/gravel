//! Reads a card's sensors into the metrics.

use std::time::{SystemTime, UNIX_EPOCH};

use gravel_metrics::{GpuSnapshot, Registry};
use gravel_sys::cuda::{Device, init};
use gravel_sys::nvml::{Nvml, Telemetry};

use crate::decode::DecodeError;

/// A card's sensors.
#[derive(Debug)]
pub struct GpuProbe {
    /// The library.
    nvml: Nvml,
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
        Ok(Self {
            nvml: Nvml::init()?,
            bus_id: Device::get(card)?.pci_bus_id()?,
            card,
        })
    }

    /// Takes one reading, without the traffic, so that it takes no time.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn sample(&self) -> Result<Telemetry, DecodeError> {
        Ok(self.nvml.gpu(&self.bus_id)?.sample()?)
    }

    /// Records one reading. It takes some tens of milliseconds, for the `PCIe` counters.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn record(&self, metrics: &Registry) -> Result<(), DecodeError> {
        let gpu = self.nvml.gpu(&self.bus_id)?;
        let sample = gpu.sample()?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let traffic = gpu.pcie_throughput()?;
        let bytes = |value: u64| i64::try_from(value).unwrap_or(i64::MAX);
        metrics.record_gpu(&GpuSnapshot {
            gpu: usize::try_from(self.card).unwrap_or(usize::MAX),
            utilization_percent: f64::from(sample.gpu_utilization),
            power_watts: f64::from(sample.power_mw) / 1e3,
            power_limit_watts: f64::from(sample.power_limit_mw) / 1e3,
            sampled_seconds: now.as_secs_f64(),
            graphics_clock_mhz: f64::from(sample.graphics_clock_mhz),
            memory_clock_mhz: f64::from(sample.memory_clock_mhz),
            temperature_celsius: f64::from(sample.temperature_c),
            pcie_rx_bytes_per_second: f64::from(traffic.rx_kib_s) * 1024.0,
            pcie_tx_bytes_per_second: f64::from(traffic.tx_kib_s) * 1024.0,
            memory_used_bytes: bytes(sample.memory_used),
            memory_total_bytes: bytes(sample.memory_total),
        });
        Ok(())
    }
}
