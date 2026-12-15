//! Every routed expert in pinned RAM, each laid out exactly as a VRAM slot.
//!
//! The pack keeps the checkpoint's row order, so loading rearranges each expert into tiles once. A swap
//! into VRAM is then one contiguous copy, and the CPU kernels read the same bytes.

use super::ExpertId;
use gravel_cpu::topology::confine_current_thread;
use gravel_cpu::{ExpertError, TiledExpert, Topology, tile_payload};
use gravel_kernels::moe::{SLOT_SCALARS, SLOT_STRIDE};
use gravel_metrics::units;
use gravel_model::geometry::{EXPERTS_PER_LAYER, LAYERS};
use gravel_model::pack::{EXPERT_SCALARS_BYTES, Pack};
use gravel_sys::cuda::Context;
use gravel_sys::pinned::{FrozenRange, FrozenRegion, PinError, PinPool};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Alignment that `O_DIRECT` needs for buffers and offsets.
pub(crate) const DIRECT_ALIGN: usize = 4096;

/// A failure loading the experts.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// The machine has too little free RAM. Nothing was pinned.
    #[error(
        "the experts need {} of pinned RAM and {} must stay free, but only {} are available, {} short",
        units::bytes(*needed),
        units::bytes(*keep_free),
        units::bytes(*available),
        units::bytes((needed + keep_free).saturating_sub(*available))
    )]
    NotEnoughRam {
        /// Bytes to pin.
        needed: u64,
        /// Bytes that must stay available to everything else.
        keep_free: u64,
        /// What the kernel says is available.
        available: u64,
    },
    /// `/proc/meminfo` could not be read, so the space cannot be checked.
    #[error("cannot read MemAvailable from /proc/meminfo")]
    UnknownRam,
    /// The pool or the driver refused.
    #[error(transparent)]
    Pin(#[from] PinError),
    /// The pack could not be read.
    #[error("reading expert {expert} of layer {layer} from {path}: {source}")]
    Read {
        /// The layer.
        layer: usize,
        /// The expert within the layer.
        expert: usize,
        /// The pack.
        path: String,
        /// The cause.
        source: std::io::Error,
    },
    /// The pack has no such layers.
    #[error("cannot load {0} layers: the model has 1 to 40")]
    Layers(usize),
    /// An expert has a scalar that is not a positive number.
    #[error("expert {expert} of layer {layer} has the scalars {scalars:?}")]
    Scalars {
        /// The layer.
        layer: usize,
        /// The expert within the layer.
        expert: usize,
        /// Gate global, gate input, up global, up input, down global, down input.
        scalars: [f32; 6],
    },
    /// A slot has another size than the kernels expect, which is a bug.
    #[error(transparent)]
    Kernel(#[from] ExpertError),
}

/// What to load and where.
pub struct LoadRequest<'a> {
    /// The pack.
    pub pack: &'a Pack,
    /// Any live context. The memory is pinned for every card.
    pub context: &'a Context,
    /// The budget for pinned memory.
    pub pool: &'a PinPool,
    /// Layers to load, from the first. The engine loads all 40; tests load fewer.
    pub layers: usize,
    /// Bytes of RAM that must stay available after pinning.
    pub keep_free: u64,
    /// Threads reading and rearranging.
    pub threads: usize,
}

/// How long the parts of a load took.
#[derive(Clone, Copy, Debug)]
pub struct LoadReport {
    /// Bytes pinned, exactly as accounted.
    pub pinned: usize,
    /// Mapping, zeroing and registering the memory.
    pub pin_time: Duration,
    /// Reading the pack and rearranging, together.
    pub fill_time: Duration,
}

/// The experts, immutable from here on.
#[derive(Debug)]
pub struct HostStore {
    /// The pinned memory, one slot of [`SLOT_STRIDE`] bytes per expert.
    region: FrozenRegion,
    /// `weight_scale_2` of gate, up and down of each expert.
    globals: Vec<[f32; 3]>,
    /// How the load went.
    report: LoadReport,
}

/// Reads `MemAvailable` in bytes.
pub(crate) fn available_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text
        .lines()
        .find(|line| line.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

/// Refuses a load that would leave too little RAM.
fn check_ram((needed, keep_free, available): (u64, u64, u64)) -> Result<(), StoreError> {
    if needed.saturating_add(keep_free) > available {
        return Err(StoreError::NotEnoughRam {
            needed,
            keep_free,
            available,
        });
    }

    Ok(())
}

/// Reads one expert directly from the disk and lays it out as a slot. Returns its six scalars.
pub(crate) fn fill_slot(
    (pack, file, id): (&Pack, &File, ExpertId),
    (buffer, slot): (&mut [u8], &mut [u8]),
) -> Result<[f32; 6], StoreError> {
    let failed = |source: std::io::Error| StoreError::Read {
        layer: id.layer(),
        expert: id.expert(),
        path: pack.path().display().to_string(),
        source,
    };
    let location = pack
        .expert((id.layer(), id.expert()))
        .ok_or(StoreError::Layers(id.layer() + 1))?;
    file.read_exact_at(buffer, location.offset)
        .map_err(failed)?;
    tile_payload((&buffer[..SLOT_SCALARS], &mut slot[..SLOT_SCALARS]))?;
    let raw = &buffer[SLOT_SCALARS..SLOT_SCALARS + EXPERT_SCALARS_BYTES];
    slot[SLOT_SCALARS..SLOT_SCALARS + EXPERT_SCALARS_BYTES].copy_from_slice(raw);
    let mut scalars = [0.0f32; 6];
    for (scalar, bytes) in scalars.iter_mut().zip(raw.as_chunks::<4>().0) {
        *scalar = f32::from_le_bytes(*bytes);
    }

    if !scalars
        .iter()
        .all(|value| value.is_finite() && *value > 0.0)
    {
        return Err(StoreError::Scalars {
            layer: id.layer(),
            expert: id.expert(),
            scalars,
        });
    }

    Ok(scalars)
}

impl HostStore {
    /// Bytes of RAM that the experts of some layers take.
    #[must_use]
    pub const fn bytes(layers: usize) -> usize {
        layers * EXPERTS_PER_LAYER * SLOT_STRIDE
    }

    /// Pins the memory and fills it from the pack. The pack is read with `O_DIRECT`, because a copy of
    /// it in the page cache would compete with the pinned memory.
    ///
    /// # Errors
    ///
    /// [`StoreError::NotEnoughRam`] before anything is pinned if the experts do not fit, and any
    /// refusal of the pool or the driver. Nothing stays pinned after a failure.
    pub fn load(request: &LoadRequest<'_>) -> Result<Self, StoreError> {
        let LoadRequest {
            pack,
            context,
            pool,
            layers,
            keep_free,
            threads,
        } = *request;
        if layers == 0 || layers > LAYERS {
            return Err(StoreError::Layers(layers));
        }

        let bytes = Self::bytes(layers);
        let available = available_bytes().ok_or(StoreError::UnknownRam)?;
        check_ram((bytes as u64, keep_free, available))?;
        let start = Instant::now();
        let mut memory = pool.pin_bytes((context, bytes))?;
        let pin_time = start.elapsed();
        let start = Instant::now();
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(pack.path())
            .map_err(|source| StoreError::Read {
                layer: 0,
                expert: 0,
                path: pack.path().display().to_string(),
                source,
            })?;
        let mut globals = vec![[0.0f32; 3]; layers * EXPERTS_PER_LAYER];
        {
            let (slots, _) = memory.as_mut_slice().as_chunks_mut::<SLOT_STRIDE>();
            let work = Mutex::new(ExpertId::all().zip(slots.iter_mut().zip(&mut globals)));
            let next = || work.lock().unwrap_or_else(PoisonError::into_inner).next();
            // Nothing else runs yet, so loading may use every CPU, even if the caller was confined to a few.
            let everywhere = Topology::detect().map(|topology| topology.all());
            let run = || -> Result<(), StoreError> {
                if let Ok(cpus) = &everywhere {
                    drop(confine_current_thread(cpus));
                }

                let mut buffer = vec![0u8; SLOT_STRIDE + DIRECT_ALIGN];
                let start = buffer.as_ptr().align_offset(DIRECT_ALIGN);
                let buffer = &mut buffer[start..start + SLOT_STRIDE];
                while let Some((id, (slot, globals))) = next() {
                    let scalars = fill_slot((pack, &file, id), (buffer, slot))?;
                    *globals = [scalars[0], scalars[2], scalars[4]];
                }

                Ok(())
            };
            std::thread::scope(|scope| {
                let workers: Vec<_> = (0..threads.max(1)).map(|_| scope.spawn(run)).collect();
                workers
                    .into_iter()
                    .try_for_each(|worker| match worker.join() {
                        Ok(result) => result,
                        Err(panic) => std::panic::resume_unwind(panic),
                    })
            })?;
        }

        let report = LoadReport {
            pinned: pool.report().pinned,
            pin_time,
            fill_time: start.elapsed(),
        };
        Ok(Self {
            region: memory.freeze(),
            globals,
            report,
        })
    }

    /// How the load went.
    #[must_use]
    pub fn report(&self) -> LoadReport {
        self.report
    }

    /// Whether an expert was loaded. Always true after loading all 40 layers.
    #[must_use]
    pub fn holds(&self, id: ExpertId) -> bool {
        id.index() < self.globals.len()
    }

    /// An expert's weights for the CPU kernels, or `None` if it was not loaded.
    #[must_use]
    pub fn expert(&self, id: ExpertId) -> Option<TiledExpert<'_>> {
        let globals = *self.globals.get(id.index())?;
        let weights = &self.region.as_slice()[id.index() * SLOT_STRIDE..][..SLOT_SCALARS];
        TiledExpert::new((weights, globals)).ok()
    }

    /// An expert's six scalars, in the pack's order: gate global and input, up global and input, down global and input.
    /// `None` if it was not loaded.
    #[must_use]
    pub fn scalars(&self, id: ExpertId) -> Option<[f32; 6]> {
        if !self.holds(id) {
            return None;
        }

        let bytes = &self.region.as_slice()[id.index() * SLOT_STRIDE + SLOT_SCALARS..][..24];
        let mut scalars = [0.0f32; 6];
        for (scalar, word) in scalars.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *scalar = f32::from_le_bytes(*word);
        }

        Some(scalars)
    }

    /// An expert's slot, weights and scalars, as the source of a copy to a card.
    #[must_use]
    pub fn slot(&self, id: ExpertId) -> Option<FrozenRange> {
        if !self.holds(id) {
            return None;
        }

        self.region.range((
            id.index() * SLOT_STRIDE,
            SLOT_SCALARS + EXPERT_SCALARS_BYTES,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{StoreError, check_ram};

    mod check_ram_space {
        use super::{StoreError, check_ram};

        #[test]
        fn counts_what_must_stay_free_and_reports_the_numbers() {
            assert!(check_ram((10, 5, 15)).is_ok());
            let refused = check_ram((10, 5, 14)).unwrap_err();
            assert!(matches!(
                refused,
                StoreError::NotEnoughRam {
                    needed: 10,
                    keep_free: 5,
                    available: 14
                }
            ));
            assert!(check_ram((u64::MAX, 5, 14)).is_err());
        }
    }
}
