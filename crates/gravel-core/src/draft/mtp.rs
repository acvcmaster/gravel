//! The MTP layer as a [`super::Drafter`].

use gravel_kernels::dense::{DenseKernels, Uploader};
use gravel_kernels::head::{HeadKernels, Selection, SupportLayout, scratch_bytes};
use gravel_kernels::mtp::{
    EXPERTS, Follow, MtpKernels, MtpState, MtpUpload, MtpWeights, MtpWorkspace, STREAM_BYTES, Step,
};
use gravel_kernels::qsa::State;
use gravel_model::drafting::quantize;
use gravel_model::pack::{Pack, SectionKind};
use gravel_sys::cuda::{DeviceBuffer, DevicePtr, GraphExec, MappedHost};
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
            let follow = Follow {
                weights: &self.weights,
                state: &sequence.state,
                workspace: &self.workspace,
                embedding: target.embedding,
                streams: rows.streams.offset(first * STREAM_BYTES),
                next,
                cell: word(rows.position - sequence.floor + first)?,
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
        (target, sequence, (ask, random)): (&Target<'_>, &MtpSequence, (&Ask, &mut Random)),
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
        let cell = word(ask.position - 1 - sequence.floor)?;
        MtpWorkspace::begin((stream, &self.workspace, cell))?;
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
