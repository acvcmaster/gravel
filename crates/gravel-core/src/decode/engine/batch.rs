//! Windows with rows of several sequences. See `docs/spec/batching.md`.
//!
//! An engine that was loaded for several sequences runs only such windows. [`Engine::window`] then runs one with a
//! single segment, for the current sequence.

use gravel_kernels::head::Sampling;
use gravel_kernels::params::batch::BATCH_ROWS;

use super::{
    Choose, Engine, Health, OpenSegment, Placed, Rows, WindowOutput, WindowRequest, WindowTiming,
    Words,
};
use crate::decode::WINDOW_ROWS;
use crate::decode::error::{DecodeError, Result};
use crate::decode::mixed::{MixedWords, committed};
use crate::ngram::NgramWindow;

/// The rows of one sequence in a window of several.
#[derive(Clone, Copy, Debug)]
pub struct Segment<'a> {
    /// The sequence's slot, from 0. No other segment of the window may have it.
    pub slot: usize,
    /// Its tokens, 1 to [`WINDOW_ROWS`], which follow the committed ones.
    pub tokens: &'a [u32],
    /// Which rows get a token.
    pub choose: Choose,
    /// How to choose.
    pub sampling: Sampling,
    /// A random number in `[0, 1)` for each chosen row. Not read at temperature 0.
    pub uniforms: &'a [f32],
}

impl<'a> Segment<'a> {
    /// The segment of a window of one sequence.
    fn of((slot, request): (usize, &WindowRequest<'a>)) -> Self {
        Self {
            slot,
            tokens: request.tokens,
            choose: request.choose,
            sampling: request.sampling,
            uniforms: request.uniforms,
        }
    }
}

/// What a window of several sequences gave.
#[derive(Debug)]
pub struct BatchOutput {
    /// For each segment, the token of each chosen row, or why this sequence alone is lost.
    pub segments: Vec<Result<Vec<u32>>>,
    /// Where the time went.
    pub timing: WindowTiming,
}

/// The chosen rows of some segments as `(segment, window row)`, in order.
fn chosen_rows(segments: &[Segment<'_>]) -> Vec<(usize, usize)> {
    let mut first = 0;
    let mut chosen = Vec::with_capacity(BATCH_ROWS);
    for (index, segment) in segments.iter().enumerate() {
        let rows = segment.tokens.len();
        if let Some((start, count)) = segment.choose.range(rows) {
            chosen.extend((start..start + count).map(|row| (index, first + row)));
        }

        first += rows;
    }

    chosen
}

impl Engine {
    /// How many sequences can run at once.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.sequences.len()
    }

    /// Makes a sequence the current one: the one that everything without a slot works on.
    ///
    /// # Errors
    ///
    /// Fails if there is no such slot.
    pub fn select(&mut self, slot: usize) -> Result<()> {
        if slot >= self.sequences.len() {
            return Err(DecodeError::Misuse("no such slot"));
        }

        self.slot = slot;
        self.card.select(slot);
        Ok(())
    }

    /// Checks that a slot still runs this sequence and that it has room for more rows.
    ///
    /// # Errors
    ///
    /// Fails if the slot has another sequence by now, or the rows do not fit the context.
    pub(in crate::decode) fn check_sequence(
        &self,
        (slot, number, rows): (usize, u64, usize),
    ) -> Result<()> {
        let sequence = self
            .sequences
            .get(slot)
            .filter(|sequence| sequence.number == number)
            .ok_or(DecodeError::Misuse("the slot is running another sequence"))?;
        let needed = sequence.position + rows;
        if needed > self.plan.context {
            return Err(DecodeError::ContextFull {
                needed,
                context: self.plan.context,
            });
        }

        Ok(())
    }

    /// Committed tokens of every slot's sequence together, also of those that have ended.
    #[must_use]
    pub fn committed(&self) -> usize {
        self.sequences
            .iter()
            .map(|sequence| sequence.position)
            .sum()
    }

    /// The n-gram history of a slot, for tests to break.
    #[cfg(test)]
    fn card_history(&mut self, slot: usize) -> &gravel_sys::cuda::DeviceBuffer {
        self.card.select(slot);
        self.card.ple_state.history()
    }

    /// Checks that these segments may run together now.
    fn check_batch(&self, segments: &[Segment<'_>]) -> Result<()> {
        if !self.card.is_mixed() {
            return Err(DecodeError::Misuse("the engine has a single sequence"));
        }

        let rows = segments.iter().map(|segment| segment.tokens.len()).sum();
        if rows == 0 || rows > BATCH_ROWS {
            return Err(DecodeError::WindowSize {
                rows,
                limit: BATCH_ROWS,
            });
        }

        for (index, segment) in segments.iter().enumerate() {
            let is_twice = segments[..index]
                .iter()
                .any(|other| other.slot == segment.slot);
            if segment.slot >= self.sequences.len() || is_twice {
                return Err(DecodeError::Misuse(
                    "each segment of a window needs a slot of its own",
                ));
            }

            self.check_tokens((segment.slot, segment.tokens, WINDOW_ROWS))?;
            segment.sampling.check()?;
            let chosen = segment.choose.range(segment.tokens.len());
            let sampled = segment.sampling.temperature > 0.0;
            if sampled && chosen.is_some_and(|(_, count)| count != segment.uniforms.len()) {
                return Err(DecodeError::Misuse(
                    "a sampled window needs a random number per chosen row",
                ));
            }
        }

        Ok(())
    }

    /// Runs a window with rows of several sequences after the committed tokens of each. Nothing is committed until
    /// [`Self::commit_batch`], which must follow before the next window.
    ///
    /// A sequence whose logits are not finite is lost alone, and its rows must be committed as 0.
    ///
    /// # Errors
    ///
    /// Fails on segments that cannot run together. If rows or experts did not come, every sequence is as it was
    /// before the call, so its segments can run again. A failure of the driver breaks the engine.
    pub fn window_batch(&mut self, segments: &[Segment<'_>]) -> Result<BatchOutput> {
        self.check_batch(segments)?;
        let chosen = chosen_rows(segments);
        let rows = self.mixed_rows((segments, &chosen))?;
        let result = self.run_rows(&rows);
        if let Err(error) = &result
            && !error.spares_the_engine()
        {
            self.health = Health::Broken;
        }

        let timing = result?;
        let tokens = self.card.chosen(chosen.len())?;
        let mut outputs: Vec<Result<Vec<u32>>> = segments.iter().map(|_| Ok(Vec::new())).collect();
        let mut first = 0;
        for (index, segment) in segments.iter().enumerate() {
            let own: Vec<(u32, usize)> = tokens
                .iter()
                .zip(&chosen)
                .filter(|(_, (of, _))| *of == index)
                .map(|(token, (_, row))| (*token, row - first))
                .collect();
            first += segment.tokens.len();
            let position = self.sequences[segment.slot].position;
            outputs[index] = super::valid_tokens((&own, position));
            self.sequences[segment.slot].is_lost = outputs[index].is_err();
        }

        self.open = Some(
            segments
                .iter()
                .map(|segment| OpenSegment {
                    slot: segment.slot,
                    tokens: segment.tokens.to_vec(),
                })
                .collect(),
        );
        Ok(BatchOutput {
            segments: outputs,
            timing,
        })
    }

    /// Keeps the first rows of each segment of the last window, and forgets the others as if they had never been
    /// run. There must be a number for each segment, and 0 forgets all of its rows.
    ///
    /// # Errors
    ///
    /// Fails if there is no window to commit, a segment had fewer rows, or its sequence is lost and not all of it is
    /// forgotten. Also fails if the driver refuses, which breaks the engine.
    pub fn commit_batch(&mut self, kept: &[usize]) -> Result<()> {
        if self.health == Health::Broken {
            return Err(DecodeError::Broken);
        }

        let fits = self.open.as_ref().is_some_and(|open| {
            open.len() == kept.len()
                && open.iter().zip(kept).all(|(segment, kept)| {
                    let limit = if self.sequences[segment.slot].is_lost {
                        0
                    } else {
                        segment.tokens.len()
                    };
                    *kept <= limit
                })
        });
        if !fits || !self.card.is_mixed() {
            return Err(DecodeError::Misuse(
                "a commit needs a window with at least as many rows of each segment",
            ));
        }

        let open = self.open.take().unwrap_or_default();
        let shapes: Vec<(usize, usize)> = open
            .iter()
            .map(|segment| (segment.slot, segment.tokens.len()))
            .collect();
        let queued = committed((&shapes, kept)).and_then(|table| self.card.commit_mixed(&table));
        if queued.is_err() {
            self.health = Health::Broken;
        }

        queued?;
        for (segment, kept) in open.iter().zip(kept) {
            self.advance((segment.slot, &segment.tokens[..*kept]));
        }

        Ok(())
    }

    /// [`Self::window`] on an engine for several sequences: one segment, for the current one.
    pub(super) fn single(&mut self, request: &WindowRequest<'_>) -> Result<WindowOutput> {
        let slot = self.slot;
        let result = self.window_batch(&[Segment::of((slot, request))]);
        if let Err(error) = &result
            && error.spares_the_engine()
        {
            self.sequences[slot].is_lost = true;
        }

        let mut output = result?;
        let timing = output.timing;
        match output.segments.pop() {
            Some(Ok(tokens)) => Ok(WindowOutput { tokens, timing }),
            Some(Err(error)) => {
                self.open = None;
                Err(error)
            }
            None => Err(DecodeError::Misuse("a window without a segment")),
        }
    }

    /// The rows of some checked segments, ready to run.
    fn mixed_rows<'a>(
        &mut self,
        (segments, chosen): (&[Segment<'a>], &[(usize, usize)]),
    ) -> Result<Rows<'a>> {
        let placed: Vec<(usize, usize, usize)> = segments
            .iter()
            .map(|segment| {
                let position = self.sequences[segment.slot].position;
                (segment.slot, segment.tokens.len(), position)
            })
            .collect();
        let mut words = MixedWords::new((self.next_window(), &placed))?;
        let mut first = 0;
        let mut placed = Vec::with_capacity(segments.len());
        for (index, segment) in segments.iter().enumerate() {
            let position = self.sequences[segment.slot].position;
            let range = position..position + segment.tokens.len();
            words.set_tokens((first, segment.tokens));
            words.set_places((index, &self.images[segment.slot].places(&range)));
            placed.push(Placed {
                slot: segment.slot,
                range,
                first,
            });
            first += segment.tokens.len();
        }

        let mut uniforms = segments
            .iter()
            .flat_map(|segment| {
                let count = segment
                    .choose
                    .range(segment.tokens.len())
                    .map_or(0, |(_, count)| count);
                (0..count).map(|index| segment.uniforms.get(index).copied().unwrap_or(0.0))
            })
            .collect::<Vec<f32>>()
            .into_iter();
        for (index, (segment, row)) in chosen.iter().copied().enumerate() {
            let uniform = uniforms.next().unwrap_or(0.0);
            words.choose((index, row, segments[segment].sampling, uniform))?;
        }

        Ok(Rows {
            grams: segments
                .iter()
                .map(|segment| NgramWindow {
                    context: self.sequences[segment.slot].context,
                    tokens: segment.tokens,
                })
                .collect(),
            placed,
            count: first,
            words: Words::Mixed(Box::new(words), chosen.len()),
        })
    }

    /// As [`Self::traced_window`] without inputs, for several sequences. Returns the streams of all rows, in the
    /// order of the segments. [`Self::commit_batch`] must follow.
    ///
    /// # Errors
    ///
    /// As [`Self::window_batch`], but every failure after the first checks breaks the engine.
    pub fn traced_batch(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Vec<u16>>> {
        self.check_batch(segments)?;
        let healthy = std::mem::replace(&mut self.health, Health::Broken);
        let rows = self.mixed_rows((segments, &[]))?;
        let streams = self.trace((rows, None))?;
        self.health = healthy;
        self.open = Some(
            segments
                .iter()
                .map(|segment| OpenSegment {
                    slot: segment.slot,
                    tokens: segment.tokens.to_vec(),
                })
                .collect(),
        );
        Ok(streams)
    }

    /// The rows of a trace of the current sequence.
    pub(super) fn single_rows<'a>(&mut self, tokens: &'a [u32]) -> Result<Rows<'a>> {
        let segment = Segment {
            slot: self.slot,
            tokens,
            choose: Choose::None,
            sampling: Sampling::GREEDY,
            uniforms: &[],
        };
        self.mixed_rows((&[segment], &[]))
    }
}

#[cfg(test)]
mod tests {
    use super::{Choose, Engine, Sampling, Segment};
    use crate::decode::{DecodeError, EngineConfig, HostRequest, HostWeights, open_card};
    use gravel_model::pack::Pack;
    use std::path::Path;
    use std::sync::Arc;

    /// Layers of the engine in these tests.
    const LAYERS: usize = 4;

    /// An engine for three sequences, with this many expert slots, whose placement does not change.
    fn engine(slots: usize) -> Engine {
        let pack = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/qwen4-35b-a3b.gravel");
        let pack = Pack::open(&pack).unwrap();
        let context = open_card(0).unwrap();
        let host = HostWeights::load(&HostRequest {
            pack: &pack,
            context: &context,
            keep_free: 2 << 30,
            threads: 4,
            layers: LAYERS,
            snapshots: 0,
        })
        .unwrap();
        let config = EngineConfig {
            slots: Some(slots),
            sequences: 3,
            copies_per_window: 0,
            layers: LAYERS,
            ..EngineConfig::new(512)
        };
        Engine::load((&context, &pack, &Arc::new(host), &config)).unwrap()
    }

    /// A segment of one token, which chooses the next.
    fn one((slot, token): (usize, &[u32; 1])) -> Segment<'_> {
        Segment {
            slot,
            tokens: token,
            choose: Choose::Last,
            sampling: Sampling::GREEDY,
            uniforms: &[],
        }
    }

    mod failures {
        use super::{DecodeError, LAYERS, engine, one};

        /// The tokens of slots 0 and 2 over some windows, while slot 1 is broken after the first one or not there.
        /// A broken slot either fails alone or takes the window with it, and then runs alone and fails again.
        fn neighbours((slots, with_broken): (usize, bool)) -> (Vec<u32>, usize) {
            let mut engine = engine(slots);
            for slot in 0..3 {
                engine.select(slot).unwrap();
                engine.begin_sequence().unwrap();
            }

            let mut next = [[4000u32], [5000], [6000]];
            let (mut told, mut shared_failures) = (Vec::new(), 0);
            let mut is_there = with_broken;
            for round in 0..12 {
                if round == 1 && with_broken {
                    let history = engine.card_history(1);
                    let nan = vec![0x7fc0u16; 9 * 8192];
                    history.write((0, nan.as_slice())).unwrap();
                }

                let active: Vec<usize> = (0..3).filter(|slot| *slot != 1 || is_there).collect();
                let segments: Vec<_> = active
                    .iter()
                    .map(|slot| one((*slot, &next[*slot])))
                    .collect();
                let mut results = Vec::new();
                match engine.window_batch(&segments) {
                    Ok(output) => {
                        let kept: Vec<usize> = output
                            .segments
                            .iter()
                            .map(|part| usize::from(part.is_ok()))
                            .collect();
                        engine.commit_batch(&kept).unwrap();
                        results = output.segments;
                    }
                    Err(error) => {
                        assert!(error.spares_the_engine(), "{error:?}");
                        shared_failures += 1;
                        for segment in segments {
                            let output = engine.window_batch(&[segment]);
                            results.push(output.and_then(|mut output| {
                                let part = output.segments.remove(0);
                                engine.commit_batch(&[usize::from(part.is_ok())])?;
                                part
                            }));
                        }
                    }
                }

                for (slot, result) in active.into_iter().zip(results) {
                    match result {
                        Ok(tokens) => {
                            next[slot] = [tokens[0]];
                            if slot != 1 {
                                told.push(tokens[0]);
                            }
                        }
                        Err(error) => {
                            assert_eq!(slot, 1, "a neighbour failed: {error:?}");
                            assert!(error.spares_the_engine(), "{error:?}");
                            is_there = false;
                        }
                    }
                }
            }

            assert!(!is_there, "the broken slot did not fail");
            let refused = engine.window_batch(&[one((1, &next[1]))]);
            if with_broken && shared_failures == 0 {
                assert!(matches!(refused, Err(DecodeError::Misuse(_))));
            }

            (told, shared_failures)
        }

        #[test]
        #[ignore = "needs a GPU and the pack"]
        fn of_a_broken_slot_leave_its_neighbours_their_tokens() {
            // With every expert on the card the slot fails alone. A row of NaN ties in the router and gets experts 0 to
            // 7. With 8 slots only 0 and 1 of each layer are on the card, so the CPU refuses the whole layer.
            for (slots, shared) in [(LAYERS * 256, false), (8, true)] {
                let (want, _) = neighbours((slots, false));
                let (got, failures) = neighbours((slots, true));
                assert_eq!(got, want, "{slots} expert slots");
                assert_eq!(failures > 0, shared, "{slots} expert slots: {failures}");
            }
        }
    }

    mod chosen_rows {
        use super::super::{Choose, Sampling, Segment, chosen_rows};

        #[test]
        fn are_counted_over_the_whole_window() {
            let segment = |slot, tokens, choose| Segment {
                slot,
                tokens,
                choose,
                sampling: Sampling::GREEDY,
                uniforms: &[],
            };
            let chosen = chosen_rows(&[
                segment(0, &[1; 3], Choose::None),
                segment(1, &[1; 4], Choose::Last),
                segment(2, &[1; 2], Choose::All),
                segment(3, &[1], Choose::Last),
            ]);
            assert_eq!(chosen, [(1, 6), (2, 7), (2, 8), (3, 9)]);
        }
    }
}
