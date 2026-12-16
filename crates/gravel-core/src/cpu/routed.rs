//! The routed experts of the CPU mode: all of them in RAM, or as many as `--expert-ram` gives in the cache of
//! [`crate::experts::cache`], with the rest read from the pack on the SSD when a layer needs them (`docs/spec/ssd-experts.md`).
//!
//! Both give the CPU kernels the same bytes, laid out as a VRAM slot, so the bits do not depend on where an expert came from.

use gravel_cpu::TiledExpert;
use gravel_model::geometry::EXPERTS_TOTAL;
use gravel_model::pack::Pack;

use super::experts::CpuExperts;
use crate::decode::DecodeError;
use crate::experts::ExpertId;
use crate::experts::cache::CacheCounters;
use crate::experts::store::{CachedRequest, ExpertShare, HeldExperts, HostStore};

/// Where the routed experts are.
pub(super) enum RoutedExperts {
    /// All of them in RAM.
    All(CpuExperts),
    /// The hottest in a cache that is not pinned, the rest on the SSD.
    Cached(HostStore),
}

/// The experts of one layer, held for the CPU kernels: none of them leaves the RAM while this lives.
pub(super) enum HeldRouted<'a> {
    /// All experts are in RAM.
    All(&'a CpuExperts),
    /// Those held in the cache.
    Cached(HeldExperts<'a>),
}

impl RoutedExperts {
    /// Reads them: all with `O_DIRECT`, or a cache of them filled in the interleaved order (every layer alike), on
    /// `threads` threads. Whether they fit, and whether the pack is on an SSD when some stay there, is for the caller to
    /// check first.
    ///
    /// # Errors
    ///
    /// Fails if the memory cannot be had or the pack cannot be read, or an expert has a scalar that is not a positive
    /// number.
    pub fn load((pack, share, threads): (&Pack, ExpertShare, usize)) -> Result<Self, DecodeError> {
        match share {
            ExpertShare::All => Ok(Self::All(CpuExperts::load((pack, threads))?)),
            ExpertShare::Cached(places) => {
                let order = ExpertId::interleaved();
                let cached = CachedRequest {
                    places,
                    order: &order,
                };
                Ok(Self::Cached(HostStore::load_cached_alone((
                    pack, &cached, threads,
                ))?))
            }
        }
    }

    /// Experts in RAM.
    pub fn in_ram(&self) -> usize {
        match self {
            Self::All(_) => EXPERTS_TOTAL,
            Self::Cached(store) => store.ram_places(),
        }
    }

    /// What the cache did so far, or `None` if all experts are in RAM.
    pub fn counters(&self) -> Option<CacheCounters> {
        match self {
            Self::All(_) => None,
            Self::Cached(store) => store.cache_counters(),
        }
    }

    /// Holds some experts of a layer, reading those that are not in RAM first.
    ///
    /// # Errors
    ///
    /// Fails if the layer or an expert does not exist, or an expert cannot be read from the SSD.
    pub fn hold(&self, (layer, experts): (usize, &[usize])) -> Result<HeldRouted<'_>, DecodeError> {
        let store = match self {
            Self::All(all) => return Ok(HeldRouted::All(all)),
            Self::Cached(store) => store,
        };
        let ids = experts
            .iter()
            .map(|expert| ExpertId::new((layer, *expert)))
            .collect::<Option<Vec<ExpertId>>>()
            .ok_or(DecodeError::Misuse("no such expert"))?;
        Ok(HeldRouted::Cached(store.hold(&ids)?))
    }
}

impl HeldRouted<'_> {
    /// An expert's weights for the CPU kernels.
    ///
    /// # Errors
    ///
    /// Fails if the layer or the expert does not exist, or it was not held.
    pub fn expert(&self, (layer, expert): (usize, usize)) -> Result<TiledExpert<'_>, DecodeError> {
        match self {
            Self::All(all) => all.expert((layer, expert)),
            Self::Cached(held) => {
                let id =
                    ExpertId::new((layer, expert)).ok_or(DecodeError::Misuse("no such expert"))?;
                held.expert(id)
                    .ok_or(DecodeError::Misuse("an expert that was not held"))
            }
        }
    }
}
