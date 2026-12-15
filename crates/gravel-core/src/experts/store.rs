//! The routed experts in RAM, each laid out exactly as a VRAM slot.
//!
//! The pack keeps the checkpoint's row order, so loading rearranges each expert into tiles once. A swap
//! into VRAM is then one contiguous copy, and the CPU kernels read the same bytes.
//!
//! Either all 10,240 experts are in pinned RAM, as before there was a choice, or only as many as fit, in a cache
//! ([`super::cache`]) with the rest read from the pack on the SSD when needed (`docs/spec/ssd-experts.md`). The copies of
//! experts that are not in pinned RAM reach a card through a [`Stager`].

use super::ExpertId;
use super::cache::{
    CacheCounters, CacheError, CacheRequest, ExpertCache, Held, PLACE_BYTES, PassReads,
};
use gravel_cpu::topology::confine_current_thread;
use gravel_cpu::{ExpertError, TiledExpert, Topology, tile_payload};
use gravel_kernels::moe::{SLOT_SCALARS, SLOT_STRIDE};
use gravel_metrics::units;
use gravel_model::geometry::{EXPERTS_PER_LAYER, LAYERS};
use gravel_model::pack::{EXPERT_SCALARS_BYTES, Pack};
use gravel_sys::cuda::{Context, DeviceBuffer, Stream};
use gravel_sys::direct_io::AlignedBuffer;
use gravel_sys::pinned::{FrozenRange, FrozenRegion, PinError, PinPool};
use gravel_sys::staging::{StagingError, StagingRing};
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
    /// The cache of experts or its reads from the SSD failed.
    #[error(transparent)]
    Cache(#[from] CacheError),
    /// A copy through pinned staging memory failed.
    #[error(transparent)]
    Staging(#[from] StagingError),
}

/// How many experts the RAM holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertShare {
    /// All of them, pinned, as before there was a choice.
    All,
    /// This many, at least [`super::cache::MIN_PLACES`], in a cache that is not pinned. The others are read from the SSD.
    Cached(usize),
}

impl ExpertShare {
    /// Bytes of RAM that the experts of some layers take in this share.
    #[must_use]
    pub const fn bytes(self, layers: usize) -> usize {
        match self {
            Self::All => HostStore::bytes(layers),
            Self::Cached(places) => places * super::cache::PLACE_RAM,
        }
    }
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

/// What to load of the experts beside a [`LoadRequest`] when not all of them fit.
pub struct CachedRequest<'a> {
    /// Places in RAM.
    pub places: usize,
    /// The experts to read first, most wanted first.
    pub order: &'a [ExpertId],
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

/// Where the experts are.
enum Tier {
    /// All of them in pinned memory, one slot of [`SLOT_STRIDE`] bytes per expert, immutable.
    Pinned(FrozenRegion),
    /// The hottest in a cache, the rest on the SSD.
    Cached(ExpertCache),
}

/// The experts.
pub struct HostStore {
    /// Where they are.
    tier: Tier,
    /// `weight_scale_2` of gate, up and down of each expert.
    globals: Vec<[f32; 3]>,
    /// The six scalars of each expert, in the pack's order.
    scalars: Vec<[f32; 6]>,
    /// The pool that pins staging memory for copies of experts that are not pinned, or `None` if all are.
    staging: Option<PinPool>,
    /// How the load went.
    report: LoadReport,
}

impl std::fmt::Debug for HostStore {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HostStore")
            .field("experts", &self.globals.len())
            .field("in_ram", &self.ram_places())
            .finish_non_exhaustive()
    }
}

/// Experts held for the CPU kernels: none of them leaves the RAM while this lives.
pub struct HeldExperts<'a> {
    /// The store.
    store: &'a HostStore,
    /// The places of a cache, or `None` if all experts are pinned.
    held: Option<Held<'a>>,
}

impl HeldExperts<'_> {
    /// An expert's weights for the CPU kernels, or `None` if it was not loaded or not held.
    #[must_use]
    pub fn expert(&self, id: ExpertId) -> Option<TiledExpert<'_>> {
        let Some(held) = &self.held else {
            return self.store.expert(id);
        };
        let globals = *self.store.globals.get(id.index())?;
        TiledExpert::new((&held.bytes(id)?[..SLOT_SCALARS], globals)).ok()
    }
}

/// Pinned memory through which experts that are not pinned are copied to one card, and a buffer for reading them.
pub struct Stager {
    /// The pieces.
    ring: StagingRing,
    /// The buffer for reads that go past the cache.
    buffer: AlignedBuffer,
    /// The reads ahead of the prompt pass that copies through this, if one runs.
    reads: Option<PassReads>,
}

impl Stager {
    /// Ends the reads ahead of a prompt pass, if any.
    pub fn end_reads(&mut self) {
        self.reads = None;
    }
}

/// Pieces of a stager. A copy of an expert that is in RAM takes about 70 to 250 us on the link, so this covers a few
/// hundred microseconds of copies before the host waits for one to land. Guessed.
pub const STAGING_PIECES: usize = 8;

/// What [`HostStore::copy_to`] copies with, and where to: the expert and the stager, then the stream, the slots and the
/// byte in them.
pub type CopyRequest<'a> = (
    (ExpertId, Option<&'a mut Stager>),
    (&'a Stream, &'a DeviceBuffer, usize),
);

/// Bytes of RAM that one [`Stager`] takes, pinned and not.
#[must_use]
pub const fn stager_bytes() -> usize {
    (STAGING_PIECES * PLACE_BYTES).next_multiple_of(2 << 20) + SLOT_STRIDE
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

/// Reads the scalars of the first `experts` experts from the pack, and refuses any that is not a positive number.
fn read_scalars((pack, experts): (&Pack, usize)) -> Result<Vec<[f32; 6]>, StoreError> {
    ExpertId::all()
        .take(experts)
        .map(|id| {
            let failed = |source: gravel_model::safetensors::Error| StoreError::Read {
                layer: id.layer(),
                expert: id.expert(),
                path: pack.path().display().to_string(),
                source: std::io::Error::other(source.to_string()),
            };
            let location = pack
                .expert((id.layer(), id.expert()))
                .ok_or(StoreError::Layers(id.layer() + 1))?;
            let read = pack.expert_scalars(location).map_err(failed)?;
            let scalars = [
                read.gate.global_scale,
                read.gate.input_scale,
                read.up.global_scale,
                read.up.input_scale,
                read.down.global_scale,
                read.down.input_scale,
            ];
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
        })
        .collect()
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
        let mut all_scalars = vec![[0.0f32; 6]; layers * EXPERTS_PER_LAYER];
        {
            let (slots, _) = memory.as_mut_slice().as_chunks_mut::<SLOT_STRIDE>();
            let work = Mutex::new(
                ExpertId::all().zip(
                    slots
                        .iter_mut()
                        .zip(globals.iter_mut().zip(&mut all_scalars)),
                ),
            );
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
                while let Some((id, (slot, (globals, all)))) = next() {
                    let scalars = fill_slot((pack, &file, id), (buffer, slot))?;
                    *globals = [scalars[0], scalars[2], scalars[4]];
                    *all = scalars;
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
            tier: Tier::Pinned(memory.freeze()),
            globals,
            scalars: all_scalars,
            staging: None,
            report,
        })
    }

    /// Fills a cache of `cached.places` experts, the first of `cached.order`, and reads the scalars of all of them. The
    /// rest stay on the SSD, so the pack has to be on one. Pins nothing but what [`Self::stager`] takes later from `pool`.
    ///
    /// # Errors
    ///
    /// Fails if the pack is on a rotational disk or cannot be read, an expert has a scalar that is not a positive number,
    /// or the places are too few.
    pub fn load_cached(
        (request, cached): (&LoadRequest<'_>, &CachedRequest<'_>),
    ) -> Result<Self, StoreError> {
        let LoadRequest {
            pack,
            pool,
            layers,
            threads,
            ..
        } = *request;
        Self::cached(((pack, layers, threads), cached, Some(pool.clone())))
    }

    /// [`Self::load_cached`] for the CPU mode, which has no card and therefore pins nothing: a cache of `cached.places`
    /// experts of all layers, filled on `threads` threads, with the rest on the SSD. It copies to no card.
    ///
    /// # Errors
    ///
    /// As [`Self::load_cached`].
    pub fn load_cached_alone(
        (pack, cached, threads): (&Pack, &CachedRequest<'_>, usize),
    ) -> Result<Self, StoreError> {
        Self::cached(((pack, LAYERS, threads), cached, None))
    }

    /// Fills a cache for some layers, and keeps the pool that pins staging memory, if there is one.
    fn cached(
        ((pack, layers, threads), cached, staging): (
            (&Pack, usize, usize),
            &CachedRequest<'_>,
            Option<PinPool>,
        ),
    ) -> Result<Self, StoreError> {
        if layers == 0 || layers > LAYERS {
            return Err(StoreError::Layers(layers));
        }

        let start = Instant::now();
        let experts = layers * EXPERTS_PER_LAYER;
        let scalars = read_scalars((pack, experts))?;
        let cache = ExpertCache::new(&CacheRequest {
            pack,
            places: cached.places,
            order: cached.order,
            threads,
            experts,
        })?;
        Ok(Self {
            tier: Tier::Cached(cache),
            globals: scalars
                .iter()
                .map(|scalars| [scalars[0], scalars[2], scalars[4]])
                .collect(),
            scalars,
            staging,
            report: LoadReport {
                pinned: 0,
                pin_time: Duration::ZERO,
                fill_time: start.elapsed(),
            },
        })
    }

    /// Experts that the RAM holds: all of them, or the places of the cache.
    #[must_use]
    pub fn ram_places(&self) -> usize {
        match &self.tier {
            Tier::Pinned(_) => self.globals.len(),
            Tier::Cached(cache) => cache.places(),
        }
    }

    /// Whether every expert is in pinned RAM, as before there was a choice.
    #[must_use]
    pub fn is_pinned(&self) -> bool {
        matches!(self.tier, Tier::Pinned(_))
    }

    /// Whether an expert is in RAM now. One in a cache may leave it at any time unless it is held.
    #[must_use]
    pub fn in_ram(&self, id: ExpertId) -> bool {
        match &self.tier {
            Tier::Pinned(_) => self.holds(id),
            Tier::Cached(cache) => self.holds(id) && cache.contains(id),
        }
    }

    /// Holds experts for the CPU kernels, reading those that are not in RAM first, ahead of any prefetch.
    ///
    /// # Errors
    ///
    /// Fails if an expert cannot be read from the SSD.
    pub fn hold(&self, ids: &[ExpertId]) -> Result<HeldExperts<'_>, StoreError> {
        let held = match &self.tier {
            Tier::Pinned(_) => None,
            Tier::Cached(cache) => Some(cache.hold(ids)?),
        };
        Ok(HeldExperts { store: self, held })
    }

    /// The hook for prediction: asks for experts that will probably be needed soon, without waiting. Those not in RAM are
    /// read from the SSD into it, after the reads that the CPU waits for. Nothing happens when all experts are pinned. Any
    /// thread may call it.
    pub fn prefetch(&self, ids: &[ExpertId]) {
        if let Tier::Cached(cache) = &self.tier {
            cache.prefetch(ids);
        }
    }

    /// Makes experts the first to leave the RAM: those that the cards hold, which the CPU does not run.
    pub fn demote(&self, ids: &[ExpertId]) {
        if let Tier::Cached(cache) = &self.tier {
            cache.demote(ids);
        }
    }

    /// What the cache did so far, or `None` if all experts are pinned.
    #[must_use]
    pub fn cache_counters(&self) -> Option<CacheCounters> {
        match &self.tier {
            Tier::Pinned(_) => None,
            Tier::Cached(cache) => Some(cache.counters()),
        }
    }

    /// Pinned staging memory for copies to cards of the context, or `None` if every expert is pinned and needs none.
    ///
    /// # Errors
    ///
    /// Fails if the memory cannot be pinned.
    pub fn stager(&self, context: &Context) -> Result<Option<Stager>, StoreError> {
        let Some(pool) = &self.staging else {
            return Ok(None);
        };
        let ring = StagingRing::new((pool, context, (STAGING_PIECES, PLACE_BYTES)))?;
        Ok(Some(Stager {
            ring,
            buffer: AlignedBuffer::new(SLOT_STRIDE),
            reads: None,
        }))
    }

    /// Starts reading ahead, on the readers of the cache, the experts of `ids` that are not in RAM, in that order, for the
    /// copies through `stager` that follow in the same order: [`Self::copy_to`] then takes them as they arrive instead of
    /// reading each on its own thread. Ends any earlier reads of the stager. Nothing happens when all experts are pinned.
    pub fn read_ahead(&self, (stager, ids): (&mut Stager, &[ExpertId])) {
        stager.end_reads();
        if let Tier::Cached(cache) = &self.tier {
            let loaded: Vec<ExpertId> = ids.iter().copied().filter(|id| self.holds(*id)).collect();
            stager.reads = Some(cache.read_ahead(&loaded));
        }
    }

    /// Queues a copy of an expert's slot to `target` at byte `offset` on `stream`: straight from pinned RAM, or through the
    /// stager, from the reads ahead of a prompt pass ([`Self::read_ahead`]), the cache or else the SSD. Returns without
    /// waiting for the copy, but a read from the SSD is waited for here.
    ///
    /// # Errors
    ///
    /// Fails if the expert was not loaded, cannot be read, or a stager is needed and missing, and reports a failure of the
    /// copy.
    pub fn copy_to(
        &self,
        ((id, stager), (stream, target, offset)): CopyRequest<'_>,
    ) -> Result<(), StoreError> {
        let missing = || StoreError::Layers(id.layer() + 1);
        match &self.tier {
            Tier::Pinned(_) => {
                let source = self.slot(id).ok_or_else(missing)?;
                stream
                    .copy_frozen((target, offset, &source))
                    .map_err(StagingError::from)?;
            }
            Tier::Cached(cache) => {
                if !self.holds(id) {
                    return Err(missing());
                }

                let stager = stager.ok_or(StoreError::Cache(CacheError::Stopped(
                    "a copy of an expert that is not pinned needs staging memory".to_owned(),
                )))?;
                let Stager {
                    ring,
                    buffer,
                    reads,
                } = stager;
                let (piece, bytes) = ring.next_free()?;
                let ahead = match reads {
                    Some(reads) => reads.take((id, &mut *bytes))?,
                    None => false,
                };
                if !ahead {
                    cache.copy_out((id, bytes, buffer))?;
                }

                ring.copy((stream, (piece, PLACE_BYTES), (target, offset)))?;
            }
        }

        Ok(())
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

    /// An expert's weights for the CPU kernels, or `None` if it was not loaded or is not pinned. [`Self::hold`] gives any.
    #[must_use]
    pub fn expert(&self, id: ExpertId) -> Option<TiledExpert<'_>> {
        let globals = *self.globals.get(id.index())?;
        let Tier::Pinned(region) = &self.tier else {
            return None;
        };
        let weights = &region.as_slice()[id.index() * SLOT_STRIDE..][..SLOT_SCALARS];
        TiledExpert::new((weights, globals)).ok()
    }

    /// An expert's six scalars, in the pack's order: gate global and input, up global and input, down global and input.
    /// `None` if it was not loaded.
    #[must_use]
    pub fn scalars(&self, id: ExpertId) -> Option<[f32; 6]> {
        self.scalars.get(id.index()).copied()
    }

    /// An expert's slot, weights and scalars, as the source of a copy to a card, or `None` if it was not loaded or is not
    /// pinned. [`Self::copy_to`] copies any expert.
    #[must_use]
    pub fn slot(&self, id: ExpertId) -> Option<FrozenRange> {
        let Tier::Pinned(region) = &self.tier else {
            return None;
        };
        if !self.holds(id) {
            return None;
        }

        region.range((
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
