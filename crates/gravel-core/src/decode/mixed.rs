//! What a card needs beside its buffers to run windows with rows of several sequences. See
//! `docs/spec/batching.md`.

use gravel_kernels::gdn::{GdnBatch, GdnSlots, GdnState, GdnWindow};
use gravel_kernels::head::{Sampling, choice};
use gravel_kernels::params::batch::{BATCH_ROWS, BATCH_SEGMENTS, BatchSegment, BatchWindow};
use gravel_kernels::params::head::HeadChoice;
use gravel_kernels::ple::{PleBatch, PleSlots, PleState};
use gravel_kernels::qsa;
use gravel_model::geometry::HIDDEN;
use gravel_sys::cuda::{Context, DeviceBuffer, DevicePtr};

use super::error::{DecodeError, Result};
use super::sequence::{AttentionMemory, SequenceState};

/// The words that change from mixed window to mixed window, as they lie in device memory.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct MixedWords {
    /// The window number, never 0. First, because the expert block takes the buffer's start.
    pub window: u32,
    /// Padding.
    reserved: u32,
    /// The token ids.
    tokens: [u32; BATCH_ROWS],
    /// A random number in `[0, 1)` for each chosen row.
    uniforms: [f32; BATCH_ROWS],
    /// The rotary positions of each segment's rows, after those of the 3 tokens before them.
    places: [[[u32; 3]; qsa::SEGMENT_ROTATIONS]; BATCH_SEGMENTS],
    /// What the rows belong to.
    batch: BatchWindow,
    /// The chosen rows and how they are chosen.
    choices: [HeadChoice; BATCH_ROWS],
}

/// Offset of the token ids.
pub(super) const TOKENS_AT: usize = std::mem::offset_of!(MixedWords, tokens);
/// Offset of the random numbers.
pub(super) const UNIFORMS_AT: usize = std::mem::offset_of!(MixedWords, uniforms);
/// Offset of the rotary positions.
pub(super) const PLACES_AT: usize = std::mem::offset_of!(MixedWords, places);
/// Offset of the segments.
const BATCH_AT: usize = std::mem::offset_of!(MixedWords, batch);
/// Offset of the chosen rows.
pub(super) const CHOICES_AT: usize = std::mem::offset_of!(MixedWords, choices);

/// Converts a count for the device.
fn word(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| DecodeError::Misuse("a count does not fit 32 bits"))
}

/// The table of segments, from the slot, the rows and the committed tokens of each. A commit's table has the
/// first row of each from its window, so it is built by [`committed`].
fn segments_of(placed: &[(usize, usize, usize)]) -> Result<BatchWindow> {
    let mut window = BatchWindow::default();
    let mut first = 0;
    for (index, (slot, rows, position)) in placed.iter().copied().enumerate() {
        let end = first + rows;
        if index >= BATCH_SEGMENTS || end > BATCH_ROWS {
            return Err(DecodeError::Misuse("a mixed window has too many rows"));
        }

        window.segment_of[first..end].fill(word(index)?);
        window.segments[index] = BatchSegment {
            slot: word(slot)?,
            first: word(first)?,
            rows: word(rows)?,
            position: word(position)?,
        };
        first = end;
    }

    window.count = word(placed.len())?;
    Ok(window)
}

/// The table for the commit of a window, with the rows to keep of each of its segments. Those that keep none
/// are left out.
pub(super) fn committed((slots, kept): (&[(usize, usize)], &[usize])) -> Result<BatchWindow> {
    let mut window = BatchWindow::default();
    let mut first = 0;
    for ((slot, rows), kept) in slots.iter().copied().zip(kept.iter().copied()) {
        if kept > 0 {
            window.segments[window.count as usize] = BatchSegment {
                slot: word(slot)?,
                first: word(first)?,
                rows: word(kept)?,
                position: 0,
            };
            window.count += 1;
        }

        first += rows;
    }

    Ok(window)
}

impl MixedWords {
    /// The words of a window: its number, then the slot, the rows and the committed tokens of each segment.
    pub fn new((window, placed): (u32, &[(usize, usize, usize)])) -> Result<Self> {
        Ok(Self {
            window,
            reserved: 0,
            tokens: [0; BATCH_ROWS],
            uniforms: [0.0; BATCH_ROWS],
            places: [[[qsa::NO_PLACE; 3]; qsa::SEGMENT_ROTATIONS]; BATCH_SEGMENTS],
            batch: segments_of(placed)?,
            choices: [HeadChoice::default(); BATCH_ROWS],
        })
    }

    /// Sets the tokens from a row on.
    pub fn set_tokens(&mut self, (first, tokens): (usize, &[u32])) {
        self.tokens[first..first + tokens.len()].copy_from_slice(tokens);
    }

    /// Sets the rotary positions of a segment, from that of the third token before it on.
    pub fn set_places(&mut self, (segment, places): (usize, &[[u32; 3]])) {
        self.places[segment][..places.len()].copy_from_slice(places);
    }

    /// Chooses a token for a window row as the chosen row `index`.
    pub fn choose(
        &mut self,
        (index, row, sampling, uniform): (usize, usize, Sampling, f32),
    ) -> Result<()> {
        self.choices[index] = choice((word(row)?, sampling))?;
        self.uniforms[index] = uniform;
        Ok(())
    }
}

/// The tables that tell the kernels where each slot's state is, and what mixed windows need of their own.
pub(super) struct Mixed {
    /// Slots.
    pub slots: usize,
    /// The GDN layers' states.
    pub gdn: GdnSlots,
    /// Each layer's place among the GDN layers.
    gdn_places: Vec<usize>,
    /// The QSA layers' states, or nothing for a GDN layer.
    qsa: Vec<Option<qsa::Slots>>,
    /// The n-gram block's.
    ple: PleSlots,
    /// The segments of a commit, [`BatchWindow`].
    pub commit: DeviceBuffer,
    /// The rows that get a token, BF16 `[16, 2048]`.
    pub gathered: DeviceBuffer,
}

impl Mixed {
    /// Writes the tables. The states and the windows must outlive every launch.
    pub fn new(
        (context, sequences, windows): (&Context, &[SequenceState], &[Option<GdnWindow>]),
    ) -> Result<Self> {
        let mut gdn: Vec<(&GdnWindow, Vec<&GdnState>)> = Vec::new();
        let mut gdn_places = Vec::with_capacity(windows.len());
        let mut qsa = Vec::with_capacity(windows.len());
        for (layer, window) in windows.iter().enumerate() {
            gdn_places.push(gdn.len());
            let memories = sequences.iter().map(|sequence| &sequence.attention[layer]);
            let Some(window) = window else {
                let states: Vec<&qsa::State> = memories
                    .filter_map(|memory| match memory {
                        AttentionMemory::Qsa(state) => Some(state),
                        AttentionMemory::Gdn(_) => None,
                    })
                    .collect();
                qsa.push(Some(qsa::Slots::new((context, &states))?));
                continue;
            };
            let states = memories
                .filter_map(|memory| match memory {
                    AttentionMemory::Gdn(memory) => Some(&memory.state),
                    AttentionMemory::Qsa(_) => None,
                })
                .collect();
            gdn.push((window, states));
            qsa.push(None);
        }

        let histories: Vec<&PleState> = sequences
            .iter()
            .map(|sequence| &sequence.ple_state)
            .collect();
        Ok(Self {
            slots: sequences.len(),
            gdn: GdnSlots::new((context, &gdn))?,
            gdn_places,
            qsa,
            ple: PleSlots::new((context, &histories))?,
            commit: context.alloc(size_of::<BatchWindow>())?,
            gathered: context.alloc(BATCH_ROWS * HIDDEN * 2)?,
        })
    }

    /// The most segments that a window of this many rows can have. Graphs have the grids for it.
    fn segments(&self, rows: usize) -> usize {
        self.slots.min(rows)
    }

    /// How a GDN layer runs a window. `control` is the address of the [`MixedWords`].
    pub fn gdn_batch(
        &self,
        (control, layer, rows): (DevicePtr, usize, usize),
    ) -> Result<GdnBatch<'_>> {
        Ok(GdnBatch {
            slots: &self.gdn,
            layer: self.gdn_places[layer],
            batch: control.offset(BATCH_AT),
            segments: word(self.segments(rows))?,
        })
    }

    /// How a QSA layer runs a window.
    pub fn qsa_batch(
        &self,
        (control, layer, rows): (DevicePtr, usize, usize),
    ) -> Result<qsa::Batch<'_>> {
        let slots = self.qsa[layer]
            .as_ref()
            .ok_or(DecodeError::Misuse("a layer has the other kind's state"))?;
        Ok(qsa::Batch {
            slots,
            batch: control.offset(BATCH_AT),
            segments: self.segments(rows),
        })
    }

    /// How the n-gram block runs a window, or its commit if `at` is the address of a commit's table.
    pub fn ple_batch(&self, at: DevicePtr) -> PleBatch<'_> {
        PleBatch {
            slots: &self.ple,
            batch: at,
        }
    }

    /// The address of the segments in the control words.
    pub fn table(control: DevicePtr) -> DevicePtr {
        control.offset(BATCH_AT)
    }
}

#[cfg(test)]
mod tests {
    use super::{committed, segments_of};

    mod segments {
        use super::segments_of;

        #[test]
        fn follow_each_other_without_gaps() {
            let window = segments_of(&[(3, 1, 70), (0, 8, 0), (5, 2, 9)]).unwrap();
            assert_eq!(window.count, 3);
            let found: Vec<_> = window.segments[..3]
                .iter()
                .map(|at| (at.slot, at.first, at.rows, at.position))
                .collect();
            assert_eq!(found, [(3, 0, 1, 70), (0, 1, 8, 0), (5, 9, 2, 9)]);
            assert_eq!(window.segment_of[..11], [0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2]);
        }

        #[test]
        fn are_refused_past_the_rows_of_a_window() {
            assert!(segments_of(&[(0, 8, 0), (1, 8, 0)]).is_ok());
            assert!(segments_of(&[(0, 8, 0), (1, 8, 0), (2, 1, 0)]).is_err());
        }
    }

    mod commit {
        use super::committed;

        #[test]
        fn keeps_the_first_row_of_a_segment_behind_one_that_keeps_nothing() {
            let window = committed((&[(2, 3), (0, 8), (1, 4)], &[2, 0, 4])).unwrap();
            assert_eq!(window.count, 2);
            let found: Vec<_> = window.segments[..2]
                .iter()
                .map(|at| (at.slot, at.first, at.rows))
                .collect();
            assert_eq!(found, [(2, 0, 2), (1, 11, 4)]);
        }
    }
}
