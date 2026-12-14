//! The MTP layer as a [`super::Drafter`].

use gravel_kernels::dense::{DenseKernels, Uploader};
use gravel_kernels::head::{HeadKernels, Selection, SupportLayout, scratch_bytes};
use gravel_kernels::mtp::{
    CHAIN_PLACES, EXPERTS, Follow, InputRows, MAX_STEPS, MtpKernels, MtpState, MtpUpload,
    MtpWeights, MtpWorkspace, Place, STREAM_BYTES, Step, places_from,
};
use gravel_kernels::qsa::{NO_PLACE, State};
use gravel_model::drafting::quantize;
use gravel_model::geometry::HIDDEN;
use gravel_model::pack::{Pack, SectionKind};
use gravel_model::vision::ImagePositions;
use gravel_sys::cuda::{DeviceBuffer, DevicePtr, GraphExec, MappedHost};
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::verify::{Distribution, Draft, Random};
use super::{Ask, CommittedRows, DraftBytes, DraftSizes, Target, word};
use crate::decode::{DecodeError, Result};

/// Device memory that uploads are staged in.
const STAGING_BYTES: usize = 64 << 20;
/// The most drafts. Every one is a run of the layer and of the output head, and `SGLang`'s recipe for this model asks for 3.
/// Not tuned.
pub(super) const STEPS: usize = 3;
/// The most rows whose cells are made at once.
const FOLLOW_ROWS: usize = 256;
/// Threads that round the experts at load.
const THREADS: usize = 6;
/// Where the routed experts are.
const EXPERT_PREFIX: &str = "mtp.layers.0.mlp.experts";

/// What the drafter needs.
pub(super) fn bytes(sizes: DraftSizes) -> DraftBytes {
    DraftBytes {
        card: MtpWeights::bytes(sizes.format)
            + MtpState::bytes(sizes.context)
            + MtpWorkspace::bytes((sizes.context, FOLLOW_ROWS))
            + scratch_bytes(1)
            + (2 * STEPS + 1) * 4,
        host: 0,
    }
}

/// Reads part of an MTP tensor from the pack, or all of it.
fn read(
    (pack, name, part): (&Pack, &str, Option<(usize, usize)>),
) -> std::result::Result<Vec<u8>, String> {
    let location = pack
        .tensor((SectionKind::Mtp, name))
        .ok_or_else(|| format!("the pack has no {name}"))?;
    let all = usize::try_from(location.range.length).unwrap_or(usize::MAX);
    let (offset, length) = part.unwrap_or((0, all));
    if offset + length > all {
        return Err(format!("{name} has only {all} bytes"));
    }

    let mut bytes = vec![0; length];
    pack.read((location.range.offset + offset as u64, &mut bytes))
        .map_err(|error| error.to_string())?;
    Ok(bytes)
}

/// Reads an expert and rounds it to NVFP4.
fn read_expert((pack, expert): (&Pack, usize)) -> std::result::Result<Vec<u8>, String> {
    let part = |name: &str, length: usize| {
        let name = format!("{EXPERT_PREFIX}.{name}");
        read((pack, &name, Some((expert * length, length))))
    };
    quantize::expert((
        &part("gate_up_proj", quantize::GATE_UP_BYTES)?,
        &part("down_proj", quantize::DOWN_BYTES)?,
    ))
    .ok_or_else(|| format!("expert {expert} of the MTP layer has the wrong size"))
}

/// A rounded expert, or why there is none.
type Rounded = std::result::Result<Vec<u8>, String>;

/// Rounds all experts on a few threads. They take 450 MB until they are uploaded.
fn round_experts(pack: &Pack) -> Vec<Rounded> {
    let next = AtomicUsize::new(0);
    let done: Vec<Mutex<Rounded>> = (0..EXPERTS)
        .map(|_| Mutex::new(Err("a thread ended early".to_owned())))
        .collect();
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                loop {
                    let expert = next.fetch_add(1, Ordering::Relaxed);
                    let Some(slot) = done.get(expert) else {
                        break;
                    };
                    let rounded = read_expert((pack, expert));
                    if let Ok(mut slot) = slot.lock() {
                        *slot = rounded;
                    }
                }
            });
        }
    });
    done.into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(|_| Err("a thread failed while rounding".to_owned()))
        })
        .collect()
}

/// The drafter's part that sequences share.
pub(crate) struct MtpDrafter {
    /// The layer's kernels.
    kernels: MtpKernels,
    /// The selection.
    head: HeadKernels,
    /// The weights.
    weights: MtpWeights,
    /// The buffers.
    workspace: MtpWorkspace,
    /// `u32 [4]`: the anchor, then the token of each step, which is the next one's input.
    tokens: DeviceBuffer,
    /// FP32 random numbers, one for each step.
    uniforms: DeviceBuffer,
    /// Scratch of the selection.
    scratch: DeviceBuffer,
    /// What each step chose from, `u32 [steps, 196]`, and after them the tokens it chose, `u32 [steps]`.
    report: MappedHost,
}

/// The drafter's part for one sequence.
pub(crate) struct MtpSequence {
    /// The captured steps, without the selections, whose settings change. They hold addresses of `state`.
    steps: Vec<GraphExec>,
    /// The cells.
    state: MtpState,
    /// One past the last position that was followed.
    end: usize,
    /// The position of cell 0. Only differences of positions matter to the layer, so a sequence can start anywhere.
    floor: usize,
    /// One past the last cell that was ever written, chains included. Going back depends on it.
    written: usize,
}

impl MtpDrafter {
    /// Loads the weights and rounds the experts.
    pub fn load((pack, target, sizes): (&Pack, &Target<'_>, DraftSizes)) -> Result<Self> {
        let context = target.context;
        let dense = DenseKernels::load(context)?;
        let head = HeadKernels::load((context, &dense))?;
        let kernels = MtpKernels::load((context, &dense, &head))?;
        let experts = round_experts(pack);
        let weights = {
            let uploader = Uploader::new((context, &dense, STAGING_BYTES))?;
            let upload = MtpUpload {
                context,
                stream: target.stream,
                uploader: &uploader,
                format: sizes.format,
            };
            MtpWeights::upload((
                &upload,
                &kernels,
                &|name: &str| read((pack, name, None)),
                &|expert: usize| experts[expert].clone(),
            ))?
        };
        let report = context.alloc_mapped_host(STEPS * SupportLayout::WORDS * 4)?;
        report
            .view()
            .write((0, vec![0u8; report.view().len()].as_slice()))?;
        Ok(Self {
            kernels,
            head,
            weights,
            workspace: MtpWorkspace::new((context, sizes.context, FOLLOW_ROWS))?,
            tokens: context.alloc((STEPS + 1) * 4)?,
            uniforms: context.alloc(STEPS * 4)?,
            scratch: context.alloc(scratch_bytes(1))?,
            report,
        })
    }

    /// Makes the memory of a sequence and captures its steps.
    pub fn sequence(&self, (target, context): (&Target<'_>, usize)) -> Result<MtpSequence> {
        let state = MtpState::new((target.context, context))?;
        let steps = (0..STEPS)
            .map(|index| {
                let step = Step {
                    weights: &self.weights,
                    state: &state,
                    workspace: &self.workspace,
                    embedding: target.embedding,
                    head: target.head,
                    token: self.tokens.ptr().offset(index * 4),
                    index,
                };
                let capture = target.stream.begin_capture()?;
                self.kernels.step((target.context, target.stream, &step))?;
                Ok(capture.end()?.instantiate()?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(MtpSequence {
            steps,
            state,
            end: 0,
            floor: 0,
            written: 0,
        })
    }

    /// Queues the cells of committed rows. A gap before them starts the state anew, at their position.
    pub fn follow(
        &self,
        (target, sequence, rows): (&Target<'_>, &mut MtpSequence, &CommittedRows<'_>),
    ) -> Result<()> {
        if rows.position != sequence.end {
            sequence.floor = rows.position;
            sequence.written = 0;
        }

        for (index, next) in rows.next.chunks(FOLLOW_ROWS).enumerate() {
            let first = index * FOLLOW_ROWS;
            let cell = rows.position - sequence.floor + first;
            let images = chunk_inputs((rows.inputs, first..first + next.len()));
            let floor = sequence.floor;
            let places = places_from((cell, next.len(), &|cell| {
                place((rows.positions, floor, cell))
            }));
            let follow = Follow {
                weights: &self.weights,
                state: &sequence.state,
                workspace: &self.workspace,
                embedding: target.embedding,
                streams: rows.streams.offset(first * STREAM_BYTES),
                next,
                images: &images,
                places: &places,
                cell: word(cell)?,
            };
            self.kernels.follow((target.stream, &follow))?;
        }

        sequence.end = rows.position + rows.next.len();
        sequence.written = sequence.written.max(sequence.end - sequence.floor + STEPS);
        Ok(())
    }

    /// Runs a chain of steps. The card chooses each token with the target's own settings, and the next step takes it from
    /// there, so the host waits only once.
    pub fn propose(
        &self,
        (target, sequence, (ask, random, positions)): (
            &Target<'_>,
            &MtpSequence,
            (&Ask, &mut Random, &ImagePositions),
        ),
    ) -> Result<Vec<Draft>> {
        if ask.position != sequence.end || ask.position == sequence.floor {
            return Err(DecodeError::Misuse(
                "the drafter has not followed the target",
            ));
        }

        let stream = target.stream;
        let count = STEPS.min(ask.limit);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the kernel takes fp32, and 1.0 is kept out"
        )]
        let uniforms: Vec<f32> = (0..STEPS)
            .map(|_| (random.uniform() as f32).min(1.0 - f32::EPSILON))
            .collect();
        stream.write((&self.uniforms, 0, uniforms.as_slice()))?;
        stream.write((&self.tokens, 0, [ask.anchor].as_slice()))?;
        // The first step runs the last row that was followed again, this time to its end.
        let cell = ask.position - 1 - sequence.floor;
        let places = places_from((cell, MAX_STEPS, &|cell| {
            place((positions, sequence.floor, cell))
        }));
        let places = <[Place; CHAIN_PLACES]>::try_from(places)
            .map_err(|_| DecodeError::Misuse("a chain has the wrong number of positions"))?;
        MtpWorkspace::begin((stream, &self.workspace, (word(cell)?, &places)))?;
        let report = target.context.device_pointer(self.report.view())?;
        for (index, step) in sequence.steps.iter().enumerate().take(count) {
            stream.launch_graph(step)?;
            self.select((stream, report, (ask, index)))?;
        }

        stream.sync()?;
        let mut chosen = [0u32; STEPS + 1];
        self.tokens.read((0, chosen.as_mut_slice()))?;
        let mut drafts = Vec::with_capacity(count);
        for (index, token) in chosen[1..=count].iter().enumerate() {
            let mut words = [0u32; SupportLayout::WORDS];
            let at = index * size_of_val(&words);
            self.report.view().read((at, words.as_mut_slice()))?;
            let Some(from) = Distribution::from_support(&words) else {
                tracing::warn!("the drafter's logits are not finite");
                break;
            };
            let logit = |rank: usize| f32::from_bits(words[SupportLayout::LOGITS + rank]);
            drafts.push(Draft {
                token: *token,
                from,
                margin: logit(0) - logit(1),
            });
        }

        Ok(drafts)
    }

    /// Queues the choice of a step's token, where the next step reads it.
    fn select(
        &self,
        (stream, report, (ask, index)): (&gravel_sys::cuda::Stream, DevicePtr, (&Ask, usize)),
    ) -> Result<()> {
        let selection = Selection {
            logits: self.workspace.logits(),
            sampling: ask.sampling,
            uniforms: self.uniforms.ptr().offset(index * 4),
            tokens: self.tokens.ptr().offset((index + 1) * 4),
            candidates: None,
            scratch: self.scratch.ptr(),
            rows: 1,
        };
        let support = report.offset(index * SupportLayout::WORDS * 4);
        Ok(self.head.select_and_report((stream, &selection, support))?)
    }
}

/// The rotary position of cell `cell` of a sequence whose cell 0 is token `floor`: the target's position of its token, in
/// time, rows and columns.
///
/// Only differences matter, in attention and in the indexer, as long as all three axes move together. So the time of cell 0
/// is taken off each axis, which is never more than any of them from cell 0 on. For text that leaves the cell's number, as
/// before images were drafted.
fn place((positions, floor, cell): (&ImagePositions, usize, usize)) -> Place {
    let start = positions.at(floor)[0];
    positions
        .at(floor + cell)
        .map(|axis| u32::try_from(axis.saturating_sub(start)).unwrap_or(NO_PLACE))
}

impl MtpSequence {
    /// Goes back to a position, or starts anew there if the state does not reach it or cannot go back that far.
    ///
    /// The last cell before the position was made with the token that followed it then. If another follows now, that one
    /// cell stays wrong, because the target's streams it was made from are gone.
    pub fn rewind(&mut self, position: usize) {
        let is_held = (self.floor..=self.end).contains(&position)
            && State::can_truncate((position - self.floor, self.written));
        if !is_held {
            self.floor = position;
            self.written = 0;
        }

        self.end = position;
    }
}

/// The rows of images that fall into rows `range` of those followed, with their `first` counted from the range's start.
fn chunk_inputs<'a>((inputs, range): (&[InputRows<'a>], Range<usize>)) -> Vec<InputRows<'a>> {
    inputs
        .iter()
        .filter_map(|input| {
            let end = input.first + input.rows.len() / HIDDEN;
            let (first, last) = (input.first.max(range.start), end.min(range.end));
            (first < last).then(|| InputRows {
                first: first - range.start,
                rows: &input.rows[(first - input.first) * HIDDEN..(last - input.first) * HIDDEN],
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    mod chunk_inputs {
        use super::super::{HIDDEN, InputRows, chunk_inputs};

        #[test]
        fn cuts_rows_of_images_at_the_ends_of_the_range() {
            let rows: Vec<u16> = (0..6 * HIDDEN)
                .map(|value| u16::try_from(value / HIDDEN).unwrap_or(0))
                .collect();
            let inputs = [
                InputRows {
                    first: 1,
                    rows: &rows[..4 * HIDDEN],
                },
                InputRows {
                    first: 7,
                    rows: &rows[4 * HIDDEN..],
                },
            ];
            let found = chunk_inputs((&inputs, 3..8));
            let firsts: Vec<(usize, u16, usize)> = found
                .iter()
                .map(|input| (input.first, input.rows[0], input.rows.len() / HIDDEN))
                .collect();
            assert_eq!(firsts, [(0, 2, 2), (4, 4, 1)]);
            assert!(chunk_inputs((&inputs, 5..7)).is_empty());
        }
    }

    mod place {
        use super::super::{ImagePositions, place};
        use gravel_model::vision::{Grid, ImageSpan};

        /// The places of cells 0 to 9 of a sequence whose cell 0 is token `floor`.
        fn places((positions, floor): (&ImagePositions, usize)) -> Vec<[u32; 3]> {
            (0..10)
                .map(|cell| place((positions, floor, cell)))
                .collect()
        }

        #[test]
        fn counts_cells_for_text_and_follows_the_target_after_an_image() {
            assert_eq!(
                places((&ImagePositions::default(), 7)),
                (0..10).map(|cell| [cell; 3]).collect::<Vec<_>>()
            );
            // 2 rows of 3 tokens from index 4: they are at 4, and the text after them at 7.
            let image = ImageSpan {
                first: 4,
                grid: Grid::new((2, 3)).unwrap(),
            };
            let positions = ImagePositions::new(&[image]).unwrap();
            let from_start = places((&positions, 0));
            assert_eq!(from_start[3], [3; 3]);
            assert_eq!(from_start[4], [4, 4, 4]);
            assert_eq!(from_start[9], [4, 5, 6]);
            // From index 6, inside the image, whose time is 4.
            let inside = places((&positions, 6));
            assert_eq!(inside[0], [0, 0, 2]);
            assert_eq!(inside[3], [0, 1, 2]);
            assert_eq!(inside[4], [3; 3]);
        }
    }
}
