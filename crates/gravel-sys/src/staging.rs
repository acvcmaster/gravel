//! Pinned buffers that are filled by the host and copied to a card again and again.
//!
//! [`crate::pinned::FrozenRegion`] is the source of copies of memory that never changes. A [`StagingRing`] is for
//! memory that does: each piece is lent to the host only once the copy that last read it has landed, which an event
//! on the copy's stream says. The routed experts that are not in pinned RAM reach the cards through one.

use crate::cuda::{Context, CudaError, DeviceBuffer, Event, Stream};
use crate::pinned::{PinError, PinPool, PinnedRegion};
use std::slice;

/// A failure of a staging ring.
#[derive(Debug, thiserror::Error)]
pub enum StagingError {
    /// The memory could not be pinned.
    #[error(transparent)]
    Pin(#[from] PinError),
    /// The driver failed.
    #[error(transparent)]
    Cuda(#[from] CudaError),
    /// A copy names a piece or a length that the ring does not have.
    #[error(
        "piece {piece} and {bytes} bytes do not fit a ring of {pieces} pieces of {piece_bytes} bytes"
    )]
    Range {
        /// The piece.
        piece: usize,
        /// Bytes to copy.
        bytes: usize,
        /// Pieces in the ring.
        pieces: usize,
        /// Bytes of each.
        piece_bytes: usize,
    },
}

/// Pinned pieces of equal size, each with the event of the last copy that read it.
#[derive(Debug)]
pub struct StagingRing {
    /// The memory, `pieces * piece_bytes` and the rounding of the pool.
    region: PinnedRegion,
    /// Bytes of each piece.
    piece_bytes: usize,
    /// The event of each piece's last copy, recorded on that copy's stream.
    events: Vec<Event>,
    /// Whether a copy was queued from each piece since it was last seen to land.
    pending: Vec<bool>,
    /// The piece that [`Self::next_free`] lends next.
    next: usize,
}

impl StagingRing {
    /// Pins `pieces` pieces of `piece_bytes` from `pool`, mapped for every context, with events of `context`. The copies
    /// must go to streams of that context.
    ///
    /// # Errors
    ///
    /// Fails if the pool or the driver refuses.
    pub fn new(
        (pool, context, (pieces, piece_bytes)): (&PinPool, &Context, (usize, usize)),
    ) -> Result<Self, StagingError> {
        let bytes = pieces.max(1).saturating_mul(piece_bytes);
        let region = pool.pin((context, bytes))?;
        let events = (0..pieces.max(1))
            .map(|_| context.event())
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            region,
            piece_bytes,
            pending: vec![false; events.len()],
            events,
            next: 0,
        })
    }

    /// Pieces in the ring.
    #[must_use]
    pub fn pieces(&self) -> usize {
        self.events.len()
    }

    /// Bytes of each piece.
    #[must_use]
    pub fn piece_bytes(&self) -> usize {
        self.piece_bytes
    }

    /// Waits until the next piece in turn has no copy in flight, and lends it for filling with its index.
    ///
    /// # Errors
    ///
    /// Reports a failure of the work before the piece's last copy.
    pub fn next_free(&mut self) -> Result<(usize, &mut [u8]), StagingError> {
        let piece = self.next;
        self.next = (self.next + 1) % self.events.len();
        if self.pending[piece] {
            self.events[piece].wait()?;
            self.pending[piece] = false;
        }

        let view = self.region.view();
        let start = piece * self.piece_bytes;
        // SAFETY: the piece lies inside the mapping.
        let first = unsafe { view.pointer.add(start) };
        // SAFETY: the mapping is valid and initialized (zeroed) for its length. The borrow is exclusive through
        // `&mut self`, and no copy reads the piece any more: its last one has landed. No device address of the region
        // is ever handed out.
        let bytes = unsafe { slice::from_raw_parts_mut(first, self.piece_bytes) };
        Ok((piece, bytes))
    }

    /// Queues a copy of the first `bytes` of a piece to `target` at byte `offset`, on `stream`, and returns without
    /// waiting. The piece is lent again only once this copy has landed.
    ///
    /// # Errors
    ///
    /// Fails if the piece or a range does not fit, the stream is being captured, or the driver refuses.
    pub fn copy(
        &mut self,
        (stream, (piece, bytes), (target, offset)): (
            &Stream,
            (usize, usize),
            (&DeviceBuffer, usize),
        ),
    ) -> Result<(), StagingError> {
        if piece >= self.events.len() || bytes > self.piece_bytes {
            return Err(StagingError::Range {
                piece,
                bytes,
                pieces: self.events.len(),
                piece_bytes: self.piece_bytes,
            });
        }

        let view = self.region.view();
        // SAFETY: the piece lies inside the mapping.
        let start = unsafe { view.pointer.add(piece * self.piece_bytes) };
        // SAFETY: the source is pinned and stays so until `Drop` has seen this copy land, and the host writes it only
        // after the event recorded below has passed.
        unsafe { stream.copy_pinned((target, offset, start.cast_const(), bytes))? };
        self.events[piece].record(stream)?;
        self.pending[piece] = true;
        Ok(())
    }
}

impl Drop for StagingRing {
    fn drop(&mut self) {
        // The memory is unpinned after this, so every copy from it must have landed.
        for (event, pending) in self.events.iter().zip(&self.pending) {
            if *pending {
                let _ = event.wait();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::StagingRing;
    use crate::cuda::{Context, Device};
    use crate::pinned::PinPool;

    mod next_free {
        use super::{Context, Device, PinPool, StagingRing};

        #[test]
        #[ignore = "needs a GPU"]
        fn lends_a_piece_again_only_after_its_copy_landed() {
            let context = Context::new(&Device::get(0).unwrap()).unwrap();
            let pool = PinPool::new(8 << 20);
            let stream = context.stream().unwrap();
            let target = context.alloc(3 << 20).unwrap();
            let mut ring = StagingRing::new((&pool, &context, (2, 1 << 20))).unwrap();
            for round in 0..3u8 {
                let (piece, bytes) = ring.next_free().unwrap();
                bytes.fill(round + 1);
                ring.copy((
                    &stream,
                    (piece, 1 << 20),
                    (&target, usize::from(round) << 20),
                ))
                .unwrap();
            }

            stream.sync().unwrap();
            let mut back = vec![0u8; 3 << 20];
            target.read((0, back.as_mut_slice())).unwrap();
            for (round, chunk) in back.chunks(1 << 20).enumerate() {
                assert!(chunk.iter().all(|byte| usize::from(*byte) == round + 1));
            }

            let refused = ring.copy((&stream, (2, 1), (&target, 0)));
            assert!(refused.is_err());
        }
    }
}
