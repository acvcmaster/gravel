//! Copies of the state that a sequence cannot go back to by itself, in pinned RAM.
//!
//! KV cells and compressed keys stay on the card and are cut back by lowering the position. A snapshot holds the
//! rest: the recurrent state and the convolution history of the GDN layers, the n-gram block's history, and the
//! raw indexer keys of an incomplete group, which the ring overwrites later. With those keys any position works, not
//! only multiples of 4.
//!
//! The memory is pinned once, when the engine loads, as slots of one size.

use gravel_kernels::{gdn, ple, qsa};
use gravel_model::geometry::STREAM_WIDTH;
use gravel_sys::cuda::{Context, DeviceBuffer, HostRange};
use gravel_sys::pinned::{PinPool, PinnedRegion};

use super::error::Result;
use super::prefix::Point;
use super::weights::is_qsa;
use super::window::{AttentionMemory, CardWindow};

/// Pinned memory is accounted in steps of this.
const PIN_STEP: usize = 2 << 20;

/// Bytes of one snapshot of the first `layers` layers.
fn snapshot_bytes(layers: usize) -> usize {
    let state: usize = (0..layers)
        .map(|layer| {
            if is_qsa(layer) {
                qsa::TAIL_BYTES
            } else {
                gdn::STATE_BYTES + gdn::HISTORY_BYTES
            }
        })
        .sum();
    state + ple::HISTORY_ROWS * STREAM_WIDTH * 2
}

/// A range of device memory.
struct Part<'a> {
    /// The buffer.
    buffer: &'a DeviceBuffer,
    /// Where in it.
    offset: usize,
    /// How much.
    bytes: usize,
}

impl<'a> Part<'a> {
    /// A whole buffer.
    fn whole(buffer: &'a DeviceBuffer) -> Self {
        Self {
            buffer,
            offset: 0,
            bytes: buffer.len(),
        }
    }
}

/// What a snapshot at a position holds, in order.
fn parts((card, position): (&CardWindow, usize)) -> Vec<Part<'_>> {
    let layers = card.attention.iter().flat_map(|memory| match memory {
        AttentionMemory::Gdn(memory) => vec![
            Part::whole(&memory.state.recurrent),
            Part::whole(&memory.state.history),
        ],
        AttentionMemory::Qsa(state) => {
            let (offset, bytes) = qsa::State::tail(position);
            vec![Part {
                buffer: &state.raw_keys,
                offset,
                bytes,
            }]
        }
    });
    layers
        .chain([Part::whole(card.ple_state.history())])
        .filter(|part| part.bytes > 0)
        .collect()
}

/// The slots.
pub(super) struct Snapshots {
    /// Their memory.
    region: PinnedRegion,
    /// Bytes of one.
    stride: usize,
}

impl Snapshots {
    /// Bytes that some snapshots of the first `layers` layers pin.
    pub fn bytes((slots, layers): (usize, usize)) -> usize {
        (slots * snapshot_bytes(layers)).next_multiple_of(PIN_STEP)
    }

    /// Pins the slots.
    pub fn new(
        (pool, context, (slots, layers)): (&PinPool, &Context, (usize, usize)),
    ) -> Result<Self> {
        Ok(Self {
            region: pool.pin((context, Self::bytes((slots, layers))))?,
            stride: snapshot_bytes(layers),
        })
    }

    /// The ranges of a snapshot, on the card and in its slot.
    fn ranges<'a>(
        &'a self,
        (card, point): (&'a CardWindow, Point),
    ) -> impl Iterator<Item = (Part<'a>, HostRange<'a>)> {
        let mut offset = point.slot * self.stride;
        parts((card, point.position)).into_iter().map(move |part| {
            let range = HostRange {
                view: self.region.view(),
                offset,
                bytes: part.bytes,
            };
            offset += part.bytes;
            (part, range)
        })
    }

    /// Copies the committed state into a slot. The stream must be idle.
    pub fn save(&self, at: (&CardWindow, Point)) -> Result<()> {
        self.ranges(at)
            .try_for_each(|(part, range)| Ok(part.buffer.copy_to_host((part.offset, range))?))
    }

    /// Copies a slot back over the committed state. The stream must be idle.
    pub fn restore(&self, at: (&CardWindow, Point)) -> Result<()> {
        self.ranges(at)
            .try_for_each(|(part, range)| Ok(part.buffer.copy_from_host((part.offset, range))?))
    }
}

/// The bytes of what a snapshot at a position would hold, and of the cells and compressed keys before it that no
/// longer change. For comparing two ways to the same position. The stream must be idle.
pub(super) fn read_state((card, position): (&CardWindow, usize)) -> Result<Vec<u8>> {
    let cells = card.attention.iter().flat_map(|memory| match memory {
        AttentionMemory::Gdn(_) => Vec::new(),
        AttentionMemory::Qsa(state) => state
            .settled(position)
            .map(|(buffer, bytes)| Part {
                buffer,
                offset: 0,
                bytes,
            })
            .into(),
    });
    let mut state = Vec::new();
    for part in parts((card, position)).into_iter().chain(cells) {
        let start = state.len();
        state.resize(start + part.bytes, 0);
        part.buffer
            .read((part.offset, &mut state[start..start + part.bytes]))?;
    }

    Ok(state)
}

#[cfg(test)]
mod tests {
    mod bytes {
        use super::super::{Snapshots, snapshot_bytes};

        #[test]
        fn counts_the_whole_model() {
            // 30 GDN layers of 2,146,304 B, 10 QSA layers of 768 B and 147,456 B of the n-gram block.
            assert_eq!(snapshot_bytes(40), 64_544_256);
            assert_eq!(Snapshots::bytes((4, 40)), 124 * (2 << 20));
            assert_eq!(Snapshots::bytes((0, 40)), 0);
        }
    }
}
