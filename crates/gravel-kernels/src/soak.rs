//! Finds damaged device memory: a pattern that depends on the address is written once and read back on the card.
//!
//! The engine does not use this. `examples/soak.rs` does, beside kernels of the engine.

use crate::params::soak::SoakParams;
use crate::{KernelError, Result};
use gravel_sys::cuda::{Context, DeviceBuffer, Dims, Function, Module, Stream};

/// The kernels.
const SOAK_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/soak.cubin"));
/// Threads of a block, as in `kernels/nvidia/sm_120/soak.cu`.
const THREADS: u32 = 256;
/// Bytes that a block covers.
const BLOCK_BYTES: usize = 1 << 20;
/// Differences that are reported with their place.
const ENTRIES: usize = 63;
/// Words of a report.
const REPORT_WORDS: usize = 4 * (ENTRIES + 1);

/// A word that is not what was written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Difference {
    /// The word's index in the region.
    pub index: u64,
    /// What was read.
    pub found: u32,
    /// What was written.
    pub expected: u32,
}

/// What a check found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Words that differ.
    pub count: u32,
    /// The first of them to be noticed, at most 63, in no order.
    pub first: Vec<Difference>,
}

impl Report {
    /// Reads the words that the kernel left.
    fn from_words(words: &[u32]) -> Self {
        let count = words.first().copied().unwrap_or(0);
        let reported = usize::try_from(count).unwrap_or(usize::MAX).min(ENTRIES);
        let first = words
            .as_chunks::<4>()
            .0
            .iter()
            .skip(1)
            .take(reported)
            .map(|[low, high, found, expected]| Difference {
                index: u64::from(*low) | u64::from(*high) << 32,
                found: *found,
                expected: *expected,
            })
            .collect();
        Self { count, first }
    }
}

/// A region with a pattern.
#[derive(Debug)]
pub struct Region {
    /// The memory.
    data: DeviceBuffer,
    /// Receives the report.
    report: DeviceBuffer,
    /// Changes the pattern.
    seed: u32,
}

impl Region {
    /// Allocates a region of this many bytes, rounded down to whole MiB. It has no pattern before [`SoakKernels::fill`].
    ///
    /// # Errors
    ///
    /// Fails if the size is below 1 MiB or the card has no room.
    pub fn new(context: &Context, bytes: usize) -> Result<Self> {
        let bytes = bytes / BLOCK_BYTES * BLOCK_BYTES;
        if bytes == 0 {
            return Err(KernelError::Invalid {
                kernel: "soak",
                reason: "the region is smaller than 1 MiB".to_owned(),
            });
        }

        Ok(Self {
            data: context.alloc(bytes)?,
            report: context.alloc(REPORT_WORDS * 4)?,
            seed: 0,
        })
    }

    /// The memory, for tests that damage it.
    #[must_use]
    pub fn data(&self) -> &DeviceBuffer {
        &self.data
    }

    /// Reads what the last check found. The stream must be idle.
    ///
    /// # Errors
    ///
    /// Fails if the copy does.
    pub fn report(&self) -> Result<Report> {
        let mut words = [0u32; REPORT_WORDS];
        self.report.read((0, words.as_mut_slice()))?;
        Ok(Report::from_words(&words))
    }

    /// The parameters of a launch.
    fn params(&self) -> SoakParams {
        SoakParams {
            data: self.data.ptr().0,
            report: self.report.ptr().0,
            words: (self.data.len() / 4) as u64,
            seed: self.seed,
            reserved: 0,
        }
    }

    /// The dimensions of a launch.
    fn dims(&self) -> Result<Dims> {
        let blocks =
            u32::try_from(self.data.len() / BLOCK_BYTES).map_err(|_| KernelError::Invalid {
                kernel: "soak",
                reason: format!("{} B are too many", self.data.len()),
            })?;
        Ok(Dims {
            blocks,
            threads: THREADS,
            shared_bytes: 0,
        })
    }
}

/// The kernels, loaded on one context.
#[derive(Clone, Debug)]
pub struct SoakKernels {
    /// `soak_fill`.
    fill: Function,
    /// `soak_check`.
    check: Function,
}

impl SoakKernels {
    /// Loads the kernels.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects the image.
    pub fn load(context: &Context) -> Result<Self> {
        let module = Module::load(context, SOAK_IMAGE)?;
        Ok(Self {
            fill: module.function("soak_fill")?,
            check: module.function("soak_check")?,
        })
    }

    /// Returns every kernel with the size of its Rust parameter struct.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        vec![
            (&self.fill, size_of::<SoakParams>()),
            (&self.check, size_of::<SoakParams>()),
        ]
    }

    /// Queues writing the pattern of a seed.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn fill(&self, (stream, region, seed): (&Stream, &mut Region, u32)) -> Result<()> {
        region.seed = seed;
        Ok(stream.launch((&self.fill, region.dims()?, &region.params()))?)
    }

    /// Queues reading the pattern back. [`Region::report`] then says what differs.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses a copy or the launch.
    pub fn check(&self, (stream, region): (&Stream, &Region)) -> Result<()> {
        stream.write((&region.report, 0, [0u32; 4].as_slice()))?;
        Ok(stream.launch((&self.check, region.dims()?, &region.params()))?)
    }
}

#[cfg(test)]
mod tests {
    mod from_words {
        use super::super::{Difference, REPORT_WORDS, Report};

        #[test]
        fn reads_the_places_and_stops_where_the_report_is_full() {
            let mut words = vec![0u32; REPORT_WORDS];
            assert_eq!(Report::from_words(&words), Report::default());
            words[0] = 1;
            words[4..8].copy_from_slice(&[5, 1, 7, 6]);
            let report = Report::from_words(&words);
            let expected = Difference {
                index: (1 << 32) + 5,
                found: 7,
                expected: 6,
            };
            assert_eq!(report.first, [expected]);
            words[0] = 1000;
            let report = Report::from_words(&words);
            assert_eq!((report.count, report.first.len()), (1000, 63));
        }
    }
}
