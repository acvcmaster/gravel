//! `DFlash` 2 as a [`super::Drafter`].

use gravel_kernels::dense::{DenseKernels, Uploader};
use gravel_kernels::dflash::{
    Append, Block, CANDIDATES, CELLS, CODEBOOK_BYTES, DflashKernels, DflashState, DflashUpload,
    DflashWeights, DflashWorkspace, FEATURE_BYTES, PROPOSAL_BYTES, PROPOSALS, SCORES_AT,
};
use gravel_kernels::head::HeadKernels;
use gravel_model::drafting::TAPPED_LAYERS;
use gravel_model::pack::{Pack, SectionKind};
use gravel_sys::cuda::{Context, DeviceBuffer, DevicePtr, GraphExec, HostView, MappedHost, Stream};
use gravel_sys::pinned::{PinPool, PinnedRegion};

use super::verify::{Distribution, Draft, Random};
use super::{Ask, CommittedRows, DraftBytes, DraftSizes, Target, word};
use crate::decode::{DecodeError, Result, WINDOW_ROWS};

/// Device memory that uploads are staged in.
const STAGING_BYTES: usize = 64 << 20;
/// The most positions whose cells are made at once.
const APPEND_ROWS: usize = 512;
/// Pinned memory is accounted in steps of this.
const PIN_STEP: usize = 2 << 20;
/// Bytes of a codebook that are copied at a time.
const COPY_STEP: usize = 16 << 20;

/// What the drafter needs.
pub(super) fn bytes(sizes: DraftSizes) -> DraftBytes {
    DraftBytes {
        card: DflashWeights::bytes(sizes.format)
            + DflashState::BYTES
            + DflashWorkspace::bytes(APPEND_ROWS)
            + Taps::bytes(sizes.pass),
        host: 2 * CODEBOOK_BYTES.next_multiple_of(PIN_STEP),
    }
}

/// Reads a tensor of the drafter from the pack.
fn read((pack, name): (&Pack, &str)) -> std::result::Result<Vec<u8>, String> {
    let location = pack
        .tensor((SectionKind::Dflash, name))
        .ok_or_else(|| format!("the pack has no {name} of DFlash 2"))?;
    let mut bytes = vec![0; usize::try_from(location.range.length).unwrap_or(usize::MAX)];
    pack.read((location.range.offset, &mut bytes))
        .map_err(|error| error.to_string())?;
    Ok(bytes)
}

/// Copies a codebook into mapped memory.
fn load_codebook((pack, name, out): (&Pack, &str, &HostView)) -> Result<()> {
    let name = format!("candidate_selector.{name}");
    let location = pack
        .tensor((SectionKind::Dflash, &name))
        .filter(|found| found.range.length == CODEBOOK_BYTES as u64)
        .ok_or_else(|| DecodeError::Tensor {
            name: name.clone(),
            reason: "missing, or not a codebook".to_owned(),
        })?;
    let mut buffer = vec![0u8; COPY_STEP];
    for offset in (0..CODEBOOK_BYTES).step_by(COPY_STEP) {
        let part = &mut buffer[..COPY_STEP.min(CODEBOOK_BYTES - offset)];
        pack.read((location.range.offset + offset as u64, part))?;
        out.write((offset, &*part))?;
    }

    Ok(())
}

/// The hidden states that the drafter reads, copied while the target runs.
///
/// The window's copies are part of its captured graph. A pass of the prompt path keeps only its last [`CELLS`] rows, which
/// is all that the drafter can see.
pub(crate) struct Taps {
    /// The kernels.
    kernels: DflashKernels,
    /// Of the window's rows, BF16 `[8, 10240]`.
    window: DeviceBuffer,
    /// Of a pass's last rows, BF16 `[rows, 10240]`.
    pass: Option<DeviceBuffer>,
}

/// Rows of a pass that go through a layer together.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PassRows {
    /// The first.
    pub first: usize,
    /// How many.
    pub rows: usize,
    /// Rows of the whole pass.
    pub all: usize,
}

impl Taps {
    /// Rows of a pass that are kept.
    const fn kept(pass: usize) -> usize {
        if pass < CELLS { pass } else { CELLS }
    }

    /// Device bytes.
    const fn bytes(pass: usize) -> usize {
        (WINDOW_ROWS + Self::kept(pass)) * FEATURE_BYTES
    }

    /// Allocates them.
    pub fn new((context, kernels, pass): (&Context, &DflashKernels, usize)) -> Result<Self> {
        Ok(Self {
            kernels: kernels.clone(),
            window: context.alloc(WINDOW_ROWS * FEATURE_BYTES)?,
            pass: (pass > 0)
                .then(|| context.alloc(Self::kept(pass) * FEATURE_BYTES))
                .transpose()?,
        })
    }

    /// Queues the copy of a window's attention inputs, if the drafter reads this layer.
    pub fn window(
        &self,
        (stream, layer, (input, rows)): (&Stream, usize, (DevicePtr, usize)),
    ) -> Result<()> {
        let Some(tap) = TAPPED_LAYERS.iter().position(|tapped| *tapped == layer) else {
            return Ok(());
        };
        Ok(self
            .kernels
            .tap((stream, input, self.window.ptr(), (tap, rows)))?)
    }

    /// Queues the copy of the attention inputs of a pass's rows, if the drafter reads this layer and can see them.
    pub fn pass(
        &self,
        (stream, layer, (input, part)): (&Stream, usize, (DevicePtr, PassRows)),
    ) -> Result<()> {
        let Some(tap) = TAPPED_LAYERS.iter().position(|tapped| *tapped == layer) else {
            return Ok(());
        };
        let Some(features) = &self.pass else {
            return Err(DecodeError::Misuse("the taps have no room for a pass"));
        };
        let skipped = part.all - Self::kept(part.all);
        let first = part.first.max(skipped);
        let end = part.first + part.rows;
        if first >= end {
            return Ok(());
        }

        let from = input.offset((first - part.first) * FEATURE_BYTES / TAPPED_LAYERS.len());
        let to = features.ptr().offset((first - skipped) * FEATURE_BYTES);
        Ok(self.kernels.tap((stream, from, to, (tap, end - first)))?)
    }

    /// The features of the last window.
    pub fn window_features(&self) -> (DevicePtr, usize) {
        (self.window.ptr(), WINDOW_ROWS)
    }

    /// The features of the last pass, which had this many rows, and how many of them they are for.
    pub fn pass_features(&self, rows: usize) -> (DevicePtr, usize) {
        let pass = self
            .pass
            .as_ref()
            .map_or(DevicePtr::NULL, DeviceBuffer::ptr);
        (pass, Self::kept(rows))
    }
}

/// The drafter's part that sequences share.
pub(crate) struct DflashDrafter {
    /// The kernels.
    kernels: DflashKernels,
    /// The weights.
    weights: DflashWeights,
    /// The buffers.
    workspace: DflashWorkspace,
    /// Where a proposal lands.
    proposal: MappedHost,
    /// The codebooks' device addresses.
    codebooks: [DevicePtr; 2],
    /// Their memory.
    _codebooks: [PinnedRegion; 2],
}

/// The drafter's part for one sequence.
pub(crate) struct DflashSequence {
    /// The captured block. It holds addresses of `state`.
    graph: GraphExec,
    /// The cells.
    state: DflashState,
    /// The positions that have cells.
    known: Known,
}

/// The positions whose cells are in the ring.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Known {
    /// The first.
    floor: usize,
    /// One past the last.
    end: usize,
}

impl Known {
    /// Takes in the positions from `first` to `end`. A gap before them starts anew.
    fn extend(&mut self, (first, end): (usize, usize)) {
        if first != self.end {
            self.floor = first;
        }

        self.end = end;
    }

    /// Keeps the positions before `position`. Those that left the ring stay lost, even if the text goes back to them.
    fn rewind(&mut self, position: usize) {
        let held = self.floor.max(self.end.saturating_sub(CELLS));
        self.floor = if position > self.end {
            position
        } else {
            held.min(position)
        };
        self.end = position;
    }
}

impl DflashDrafter {
    /// Loads the weights and pins the codebooks.
    pub fn load((pack, target, sizes): (&Pack, &Target<'_>, DraftSizes)) -> Result<Self> {
        let context = target.context;
        let dense = DenseKernels::load(context)?;
        let head = HeadKernels::load((context, &dense))?;
        let kernels = DflashKernels::load((context, &dense, &head))?;
        let weights = {
            let uploader = Uploader::new((context, &dense, STAGING_BYTES))?;
            let upload = DflashUpload {
                context,
                stream: target.stream,
                uploader: &uploader,
                format: sizes.format,
            };
            DflashWeights::upload((&upload, &|name: &str| read((pack, name))))?
        };
        let pool = PinPool::new(bytes(sizes).host);
        let codebook = |name: &str| {
            let region = pool.pin((context, CODEBOOK_BYTES))?;
            load_codebook((pack, name, region.view()))?;
            Ok::<_, DecodeError>(region)
        };
        let memory = [
            codebook("predecessor_codebook")?,
            codebook("successor_codebook")?,
        ];
        let proposal = context.alloc_mapped_host(PROPOSAL_BYTES)?;
        proposal
            .view()
            .write((0, vec![0u8; PROPOSAL_BYTES].as_slice()))?;
        Ok(Self {
            kernels,
            weights,
            workspace: DflashWorkspace::new((context, APPEND_ROWS))?,
            proposal,
            codebooks: [
                context.device_pointer(memory[0].view())?,
                context.device_pointer(memory[1].view())?,
            ],
            _codebooks: memory,
        })
    }

    /// The kernels, for the taps.
    pub fn kernels(&self) -> &DflashKernels {
        &self.kernels
    }

    /// Makes the memory of a sequence and captures its block.
    pub fn sequence(&self, target: &Target<'_>) -> Result<DflashSequence> {
        let state = DflashState::new(target.context)?;
        let block = Block {
            weights: &self.weights,
            state: &state,
            workspace: &self.workspace,
            embedding: target.embedding,
            head: target.head,
            codebooks: self.codebooks,
            proposal: target.context.device_pointer(self.proposal.view())?,
        };
        let capture = target.stream.begin_capture()?;
        self.kernels.propose((target.stream, &block))?;
        Ok(DflashSequence {
            graph: capture.end()?.instantiate()?,
            state,
            known: Known::default(),
        })
    }

    /// Queues the cells of committed rows. A gap before them, such as a text that was taken from a cache, starts the state
    /// anew.
    pub fn follow(
        &self,
        (target, sequence, rows): (&Target<'_>, &mut DflashSequence, &CommittedRows<'_>),
    ) -> Result<()> {
        let count = rows.next.len();
        let known = rows.tapped.min(count).min(CELLS);
        let first = rows.position + count - known;
        // The features are those of the last rows of a pass, but of the first rows of a window.
        for start in (0..known).step_by(APPEND_ROWS) {
            let append = Append {
                weights: &self.weights,
                state: &sequence.state,
                workspace: &self.workspace,
                features: rows.features.offset(start * FEATURE_BYTES),
                position: word(first + start)?,
                rows: APPEND_ROWS.min(known - start),
            };
            self.kernels.append((target.stream, &append))?;
        }

        sequence.known.extend((first, rows.position + count));
        Ok(())
    }

    /// Runs a block and walks a path through the candidates.
    pub fn propose(
        &self,
        (target, sequence, (ask, random)): (&Target<'_>, &DflashSequence, (&Ask, &mut Random)),
    ) -> Result<Vec<Draft>> {
        if ask.position != sequence.known.end {
            return Err(DecodeError::Misuse(
                "the drafter has not followed the target",
            ));
        }

        let position = word(ask.position)?;
        let floor = word(sequence.known.floor)?;
        self.workspace
            .begin((target.stream, position, floor, ask.anchor))?;
        target.stream.launch_graph(&sequence.graph)?;
        target.stream.sync()?;
        let mut ids = [0u32; PROPOSALS * CANDIDATES];
        let mut scores = vec![0f32; PROPOSALS * CANDIDATES * CANDIDATES];
        let view = self.proposal.view();
        view.read((0, ids.as_mut_slice()))?;
        view.read((SCORES_AT, scores.as_mut_slice()))?;
        Ok(walk((
            &ids,
            &scores,
            (ask.sampling.temperature, ask.limit, random),
        )))
    }
}

impl DflashSequence {
    /// Goes back to a position, or starts anew there.
    pub fn rewind(&mut self, position: usize) {
        self.known.rewind(position);
    }
}

/// The distribution over candidates with these scores, the place of the best one, and how far it leads. At temperature 0
/// all probability is on the best. `None` if a score is not finite.
fn choices(
    (ids, scores, temperature): (&[u32], &[f32], f32),
) -> Option<(Distribution, usize, f32)> {
    if scores.iter().any(|score| !score.is_finite()) {
        return None;
    }

    // The first of equal scores, which has the best logit.
    let best = (0..scores.len())
        .rev()
        .max_by(|a, b| scores[*a].total_cmp(&scores[*b]))?;
    let second = (0..scores.len())
        .filter(|place| *place != best)
        .map(|place| scores[place])
        .fold(f32::NEG_INFINITY, f32::max);
    let margin = scores[best] - second;
    if temperature <= 0.0 {
        return Some((Distribution::certain(ids[best]), best, margin));
    }

    let weights = ids
        .iter()
        .zip(scores)
        .map(|(id, score)| {
            let distance = f64::from(*score) - f64::from(scores[best]);
            (*id, (distance / f64::from(temperature)).exp())
        })
        .collect();
    Some((Distribution::new(weights)?, best, margin))
}

/// Walks one path through the candidates, up to `limit` long. It ends early if the scores are not finite, which must not
/// turn into text.
fn walk(
    (ids, scores, (temperature, limit, random)): (&[u32], &[f32], (f32, usize, &mut Random)),
) -> Vec<Draft> {
    let mut before = 0;
    let mut drafts = Vec::with_capacity(PROPOSALS);
    for slot in 0..PROPOSALS.min(limit) {
        let ids = &ids[slot * CANDIDATES..][..CANDIDATES];
        let scores = &scores[(slot * CANDIDATES + before) * CANDIDATES..][..CANDIDATES];
        let Some((from, best, margin)) = choices((ids, scores, temperature)) else {
            tracing::warn!("the drafter's scores are not finite");
            break;
        };
        let token = if temperature <= 0.0 {
            ids[best]
        } else {
            from.sample(random)
        };
        before = ids.iter().position(|id| *id == token).unwrap_or(best);
        drafts.push(Draft {
            token,
            from,
            margin,
        });
    }

    drafts
}

#[cfg(test)]
mod tests {
    mod known {
        use super::super::{CELLS, Known};

        #[test]
        fn grows_without_gaps_and_starts_anew_after_one() {
            let mut known = Known::default();
            known.extend((0, 10));
            known.extend((10, 18));
            assert_eq!(known, Known { floor: 0, end: 18 });
            known.extend((20, 25));
            assert_eq!(known, Known { floor: 20, end: 25 });
        }

        #[test]
        fn goes_back_only_to_what_the_ring_still_holds() {
            let long = Known {
                floor: 0,
                end: 3 * CELLS,
            };
            let back = |mut known: Known, position: usize| {
                known.rewind(position);
                (known.floor, known.end)
            };
            assert_eq!(back(long, 3 * CELLS), (2 * CELLS, 3 * CELLS));
            assert_eq!(back(long, 3 * CELLS - 5), (2 * CELLS, 3 * CELLS - 5));
            assert_eq!(back(long, CELLS), (CELLS, CELLS), "nothing is left");
            let short = Known { floor: 7, end: 30 };
            assert_eq!(back(short, 20), (7, 20));
            assert_eq!(back(short, 3), (3, 3));
            assert_eq!(back(short, 40), (40, 40), "a gap");
            assert_eq!(back(short, 0), (0, 0));
        }
    }

    mod walk {
        use super::super::{CANDIDATES, PROPOSALS, walk};
        use crate::draft::verify::Random;

        /// Candidate `c` of slot `s` is token `100 s + c`. After candidate `b`, candidate `b + 1` is best by 3.
        fn lattice() -> (Vec<u32>, Vec<f32>) {
            let ids = (0..PROPOSALS * CANDIDATES)
                .map(|at| u32::try_from(at / CANDIDATES * 100 + at % CANDIDATES).unwrap())
                .collect();
            let scores = (0..PROPOSALS * CANDIDATES * CANDIDATES)
                .map(|at| {
                    let (before, candidate) = (at / CANDIDATES % CANDIDATES, at % CANDIDATES);
                    if candidate == (before + 1) % CANDIDATES {
                        5.0
                    } else {
                        2.0
                    }
                })
                .collect();
            (ids, scores)
        }

        #[test]
        fn follows_the_best_successor_of_what_was_chosen() {
            let (ids, scores) = lattice();
            let drafts = walk((&ids, &scores, (0.0, 5, &mut Random::new(1))));
            let tokens: Vec<u32> = drafts.iter().map(|draft| draft.token).collect();
            assert_eq!(tokens, [1, 102, 203, 304, 405]);
            for draft in &drafts {
                assert!((draft.margin - 3.0).abs() < 1e-6);
                assert!((draft.from.of(draft.token) - 1.0).abs() < 1e-12);
            }
        }

        #[test]
        fn samples_from_the_distribution_it_reports() {
            let (ids, scores) = lattice();
            let mut random = Random::new(2);
            let runs = 40_000;
            let mut best = [0u32; 2];
            for _ in 0..runs {
                let drafts = walk((&ids, &scores, (1.0, 2, &mut random)));
                let chance = 3f64.exp() / (3f64.exp() + 15.0);
                let after = (drafts[0].token + 1) % 16 + 100;
                assert!((drafts[1].from.of(after) - chance).abs() < 1e-9);
                best[0] += u32::from(drafts[0].token == 1);
                best[1] += u32::from(drafts[1].token == after);
            }

            let chance = 3f64.exp() / (3f64.exp() + 15.0);
            for count in best {
                let share = f64::from(count) / f64::from(runs);
                // Four standard deviations.
                assert!((share - chance).abs() < 0.01, "{share} for {chance}");
            }
        }

        #[test]
        fn stops_at_scores_that_are_not_finite() {
            let (ids, mut scores) = lattice();
            scores[2 * CANDIDATES * CANDIDATES..].fill(f32::NAN);
            let drafts = walk((&ids, &scores, (0.0, 7, &mut Random::new(1))));
            assert_eq!(drafts.len(), 2);
        }

        #[test]
        fn takes_the_first_of_equal_scores() {
            let (ids, mut scores) = lattice();
            scores.fill(1.0);
            let drafts = walk((&ids, &scores, (0.0, 1, &mut Random::new(1))));
            assert_eq!((drafts[0].token, drafts[0].margin), (0, 0.0));
        }
    }
}
