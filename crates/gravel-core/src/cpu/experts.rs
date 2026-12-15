//! Every routed expert in ordinary RAM, each in the layout of a VRAM slot, which is what the CPU kernels read.
//!
//! The same as [`crate::experts::store::HostStore`], without a card: nothing is pinned.

use std::sync::{Mutex, PoisonError};

use gravel_cpu::topology::confine_current_thread;
use gravel_cpu::{TiledExpert, Topology};
use gravel_kernels::moe::{SLOT_SCALARS, SLOT_STRIDE};
use gravel_model::geometry::EXPERTS_TOTAL;
use gravel_model::pack::Pack;
use gravel_sys::direct_io::DirectFile;
use gravel_sys::host_memory::HostMemory;

use crate::decode::DecodeError;
use crate::experts::ExpertId;
use crate::experts::store::{DIRECT_ALIGN, StoreError, fill_slot};

/// The experts, immutable once loaded.
pub(super) struct CpuExperts {
    /// One slot of [`SLOT_STRIDE`] bytes per expert, in the order of [`ExpertId::index`].
    memory: HostMemory,
    /// `weight_scale_2` of gate, up and down of each expert.
    globals: Vec<[f32; 3]>,
}

impl CpuExperts {
    /// Bytes of RAM that they take.
    pub const BYTES: u64 = (EXPERTS_TOTAL * SLOT_STRIDE) as u64;
    /// Bytes that one loading thread takes beyond them: a buffer of one slot for direct reads, and its alignment.
    pub const LOAD_BYTES_PER_THREAD: u64 = (SLOT_STRIDE + DIRECT_ALIGN) as u64;

    /// Reads them with `O_DIRECT` on `threads` threads, which may use every CPU because nothing else runs yet. Whether
    /// they fit is for the caller to check first.
    ///
    /// # Errors
    ///
    /// Fails if the memory cannot be had or the pack cannot be read, or an expert has a scalar that is not a positive
    /// number.
    pub fn load((pack, threads): (&Pack, usize)) -> Result<Self, DecodeError> {
        let failed = |source: std::io::Error| StoreError::Read {
            layer: 0,
            expert: 0,
            path: pack.path().display().to_string(),
            source,
        };
        let mut memory = HostMemory::new(EXPERTS_TOTAL * SLOT_STRIDE).map_err(failed)?;
        // Read once, so a rotational disk is allowed: the n-gram table refuses one where it matters.
        let direct = DirectFile::open_on_any_disk(pack.path())
            .map_err(|error| failed(std::io::Error::other(error)))?;
        let file = direct.file();
        let mut globals = vec![[0.0f32; 3]; EXPERTS_TOTAL];
        {
            let (slots, _) = memory.as_mut_slice().as_chunks_mut::<SLOT_STRIDE>();
            let work = Mutex::new(ExpertId::all().zip(slots.iter_mut().zip(&mut globals)));
            let next = || work.lock().unwrap_or_else(PoisonError::into_inner).next();
            let everywhere = Topology::detect().map(|topology| topology.all());
            let run = || -> Result<(), StoreError> {
                if let Ok(cpus) = &everywhere {
                    drop(confine_current_thread(cpus));
                }

                let mut buffer = vec![0u8; SLOT_STRIDE + DIRECT_ALIGN];
                let start = buffer.as_ptr().align_offset(DIRECT_ALIGN);
                let buffer = &mut buffer[start..start + SLOT_STRIDE];
                while let Some((id, (slot, globals))) = next() {
                    let scalars = fill_slot((pack, file, id), (buffer, slot))?;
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

        Ok(Self { memory, globals })
    }

    /// An expert's weights for the CPU kernels.
    ///
    /// # Errors
    ///
    /// Fails if the layer or the expert does not exist.
    pub fn expert(&self, (layer, expert): (usize, usize)) -> Result<TiledExpert<'_>, DecodeError> {
        let id = ExpertId::new((layer, expert)).ok_or(DecodeError::Misuse("no such expert"))?;
        let weights = &self.memory.as_slice()[id.index() * SLOT_STRIDE..][..SLOT_SCALARS];
        Ok(TiledExpert::new((weights, self.globals[id.index()]))?)
    }
}
