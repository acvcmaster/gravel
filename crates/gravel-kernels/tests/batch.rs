//! Mixed windows against windows of one sequence, bit for bit, on the 5070 and with random weights.
//!
//! `cargo test --release -p gravel-kernels --test batch -- --ignored --test-threads 1`
//!
//! The kernels of one sequence are compared with the reference by the `parity_*` tests. A mixed window runs the
//! same code at other addresses, so it has to give the same bits, for its rows and for the state after its commit.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "integration test"
)]

use gravel_kernels::dense::{DenseKernels, Uploader, WeightFormat};
use gravel_kernels::fixture::{Rng, f32_to_bf16_bits};
use gravel_kernels::gdn::{
    GdnBatch, GdnCommitTable, GdnForward, GdnKernels, GdnLayer, GdnScratch, GdnSlots, GdnState,
    GdnTensors, GdnUpload, GdnWindow,
};
use gravel_kernels::head::{
    self, Choices, HeadKernels, Sampling, Selection, VOCAB, logits_bytes, scratch_bytes,
};
use gravel_kernels::params::batch::{BATCH_ROWS, BatchSegment, BatchWindow};
use gravel_kernels::ple::{
    PleBatch, PleBatchCommit, PleCommit, PleForward, PleKernels, PleSlots, PleState, PleTensors,
    PleUpload, PleWeights, PleWindow, RowMailbox,
};
use gravel_kernels::qsa::{self, QsaKernels};
use gravel_sys::cuda::{Context, Device, DeviceBuffer, Pod, Stream, init};
use std::time::Duration;

const HIDDEN: usize = 2048;
const SLOTS: usize = 4;
/// A slot, the rows of its segment and how many of them are kept.
type Segment = (usize, usize, usize);
/// What each segment of the mixed window has: its slot, its rows and how many of them are kept. The slots are
/// out of order, one is missing in the second window, and together they fill a window.
const FULL: &[Segment] = &[(2, 1, 1), (0, 8, 5), (3, 4, 0), (1, 3, 3)];
const PARTIAL: &[Segment] = &[(1, 2, 1), (3, 5, 5)];
/// Committed tokens of each slot before the mixed windows. Attention selects groups from about 2,048 tokens on,
/// and the ring of indexer keys wraps there.
const COMMITTED: [usize; SLOTS] = [1, 3000, 0, 2046];

struct Card {
    context: Context,
    stream: Stream,
    uploader: Uploader,
}

fn card() -> Card {
    init().unwrap();
    let context = Context::new(&Device::get(0).unwrap()).unwrap();
    let dense = DenseKernels::load(&context).unwrap();
    Card {
        stream: context.stream().unwrap(),
        uploader: Uploader::new((&context, &dense, 64 << 20)).unwrap(),
        context,
    }
}

/// Random BF16 values.
fn random((rng, count, scale): (&mut Rng, usize, f32)) -> Vec<u16> {
    (0..count)
        .map(|_| f32_to_bf16_bits(rng.normal() * scale))
        .collect()
}

/// A random tensor, as the checkpoint stores it.
fn tensor((rng, count, scale): (&mut Rng, usize, f32)) -> Vec<u8> {
    random((rng, count, scale))
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect()
}

fn read<T: Pod + Default>((buffer, count): (&DeviceBuffer, usize)) -> Vec<T> {
    let mut values = vec![T::default(); count];
    buffer.read((0, values.as_mut_slice())).unwrap();
    values
}

/// The table of a window, or of its commit if `keep`.
fn table((segments, positions, keep): (&[Segment], [usize; SLOTS], bool)) -> BatchWindow {
    let small = |value: usize| u32::try_from(value).unwrap();
    let mut window = BatchWindow::default();
    let mut first = 0;
    for (index, (slot, rows, kept)) in segments.iter().copied().enumerate() {
        window.segment_of[first..first + rows].fill(small(index));
        let segment = BatchSegment {
            slot: small(slot),
            first: small(first),
            rows: small(if keep { kept } else { rows }),
            position: small(positions[slot]),
        };
        first += rows;
        if !keep || kept > 0 {
            window.segments[window.count as usize] = segment;
            window.count += 1;
        }
    }

    window
}

fn put_table((card, table): (&Card, BatchWindow)) -> DeviceBuffer {
    let buffer = card.context.alloc(size_of::<BatchWindow>()).unwrap();
    buffer.write_structs((0, &[table])).unwrap();
    buffer
}

/// The rows of each segment, as `(slot, rows, kept, first row)`.
fn placed(segments: &[Segment]) -> impl Iterator<Item = (usize, usize, usize, usize)> + '_ {
    segments.iter().scan(0, |first, (slot, rows, kept)| {
        let at = *first;
        *first += rows;
        Some((*slot, *rows, *kept, at))
    })
}

fn row_count(segments: &[Segment]) -> usize {
    segments.iter().map(|(_, rows, _)| rows).sum()
}

#[test]
#[ignore = "needs a GPU"]
fn parameter_sizes_match_the_compiled_kernels() {
    let card = card();
    let dense = DenseKernels::load(&card.context).unwrap();
    let gdn = GdnKernels::load(&card.context).unwrap();
    let ple = PleKernels::load(&card.context).unwrap();
    let qsa = QsaKernels::load(&card.context).unwrap();
    let head = HeadKernels::load((&card.context, &dense)).unwrap();
    let all = [
        gdn.param_sizes(),
        ple.param_sizes(),
        qsa.param_sizes(),
        head.param_sizes(),
    ];
    for (function, size) in all.into_iter().flatten() {
        assert_eq!(function.param_bytes(), size, "{}", function.name());
    }
}

mod gdn {
    use super::*;

    fn layer((card, format): (&Card, WeightFormat)) -> GdnLayer {
        let mut rng = Rng::new(11);
        let mut make = |count, scale| tensor((&mut rng, count, scale));
        let upload = GdnUpload {
            context: &card.context,
            stream: &card.stream,
            uploader: &card.uploader,
            format,
        };
        GdnLayer::upload((
            upload,
            &GdnTensors {
                in_qkv: &make(8192 * HIDDEN, 0.02),
                in_z: &make(4096 * HIDDEN, 0.02),
                in_b: &make(32 * HIDDEN, 0.02),
                in_a: &make(32 * HIDDEN, 0.02),
                conv: &make(8192 * 4, 0.5),
                a_log: &make(32, 1.0),
                dt_bias: &make(32, 1.0),
                norm: &make(128, 1.0),
                out: &make(HIDDEN * 4096, 0.02),
            },
        ))
        .unwrap()
    }

    fn bits(state: &GdnState) -> (Vec<u32>, Vec<u16>) {
        let recurrent = read((&state.recurrent, 32 * 128 * 128));
        (recurrent, read((&state.history, 3 * 8192)))
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn segments_give_the_bits_of_windows_of_their_own() {
        let card = card();
        let (context, stream) = (&card.context, &card.stream);
        let kernels = GdnKernels::load(context).unwrap();
        for format in [WeightFormat::Bf16, WeightFormat::Int8Rows] {
            let layer = layer((&card, format));
            let window = GdnWindow::new((context, BATCH_ROWS)).unwrap();
            let scratch = GdnScratch::new((context, BATCH_ROWS)).unwrap();
            let make = || -> Vec<GdnState> {
                (0..SLOTS)
                    .map(|_| GdnState::new(context).unwrap())
                    .collect()
            };
            let (alone, mixed) = (make(), make());
            let input = context.alloc(BATCH_ROWS * HIDDEN * 2).unwrap();
            let output = context.alloc(BATCH_ROWS * HIDDEN * 2).unwrap();
            let forward = |state, tokens: usize| GdnForward {
                layer: &layer,
                state,
                window: &window,
                scratch: &scratch,
                input: input.ptr(),
                output: output.ptr(),
                tokens: u32::try_from(tokens).unwrap(),
            };
            let single = |state, rows: &[u16], kept: usize| -> Vec<u16> {
                input.write((0, rows)).unwrap();
                kernels
                    .forward((stream, &forward(state, rows.len() / HIDDEN)))
                    .unwrap();
                let commit = GdnCommitTable::new((context, &[(state, &window)])).unwrap();
                let kept = u32::try_from(kept).unwrap();
                kernels.commit((stream, &commit, kept)).unwrap();
                stream.sync().unwrap();
                read((&output, rows.len()))
            };
            // Different histories, the same in both sets of states.
            let mut rng = Rng::new(5);
            for slot in 0..SLOTS {
                let rows = random((&mut rng, (slot + 1) * HIDDEN, 1.0));
                single(&alone[slot], &rows, slot + 1);
                single(&mixed[slot], &rows, slot + 1);
            }

            let slots =
                GdnSlots::new((context, &[(&window, mixed.iter().collect::<Vec<_>>())])).unwrap();
            for segments in [FULL, PARTIAL, FULL] {
                let rows = row_count(segments);
                let inputs = random((&mut rng, rows * HIDDEN, 1.0));
                input.write((0, inputs.as_slice())).unwrap();
                let batch = put_table((&card, table((segments, COMMITTED, false))));
                // Room for more segments than there are.
                let run = GdnBatch {
                    slots: &slots,
                    layer: 0,
                    batch: batch.ptr(),
                    segments: 8,
                };
                kernels
                    .forward_batch((stream, &forward(&mixed[0], rows), &run))
                    .unwrap();
                let commit = table((segments, COMMITTED, true));
                let keep = put_table((&card, commit));
                kernels
                    .commit_batch((stream, &slots, keep.ptr(), commit.count))
                    .unwrap();
                stream.sync().unwrap();
                let together: Vec<u16> = read((&output, rows * HIDDEN));
                for (slot, count, kept, first) in placed(segments) {
                    let range = first * HIDDEN..(first + count) * HIDDEN;
                    let own = single(&alone[slot], &inputs[range.clone()], kept);
                    assert!(own.iter().any(|value| value & 0x7fff != 0), "empty output");
                    assert!(together[range] == own, "slot {slot}: output");
                }

                for slot in 0..SLOTS {
                    let same = bits(&alone[slot]) == bits(&mixed[slot]);
                    assert!(same, "slot {slot}: state");
                }
            }
        }
    }
}

mod ple {
    use super::*;

    const WIDTH: usize = 8192;

    fn weights((card, rng): (&Card, &mut Rng)) -> PleWeights {
        let mut make = |count, scale| tensor((&mut *rng, count, scale));
        let upload = PleUpload {
            context: &card.context,
            stream: &card.stream,
            uploader: &card.uploader,
            format: WeightFormat::Bf16,
        };
        PleWeights::upload((
            upload,
            &PleTensors {
                key_proj: &make(WIDTH * HIDDEN, 0.02),
                value_proj: &make(HIDDEN * HIDDEN, 0.02),
                norm_key: &make(WIDTH, 0.1),
                norm_query: &make(WIDTH, 0.1),
                norm_conv: &make(WIDTH, 0.1),
                conv: &make(WIDTH * 4, 0.5),
                scale: 0.0625,
            },
        ))
        .unwrap()
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn segments_give_the_bits_of_windows_of_their_own() {
        let card = card();
        let (context, stream) = (&card.context, &card.stream);
        let kernels = PleKernels::load(context).unwrap();
        let mut rng = Rng::new(3);
        let weights = weights((&card, &mut rng));
        let window = PleWindow::new((context, BATCH_ROWS)).unwrap();
        let mailbox = RowMailbox::new((context, BATCH_ROWS)).unwrap();
        let make = || -> Vec<PleState> {
            (0..SLOTS)
                .map(|_| PleState::new(context).unwrap())
                .collect()
        };
        let (alone, mixed) = (make(), make());
        let streams = context.alloc(BATCH_ROWS * WIDTH * 2).unwrap();
        let forward = |state, tokens| PleForward {
            weights: &weights,
            state,
            window: &window,
            mailbox: &mailbox,
            limit: Duration::from_secs(5),
            streams: streams.ptr(),
            output: streams.ptr(),
            tokens,
        };
        let deliver = |rows: &[u8], values: &[u16]| {
            mailbox.begin();
            mailbox.write((0, rows)).unwrap();
            mailbox.publish();
            streams.write((0, values)).unwrap();
        };
        let single = |state, rows: &[u8], values: &[u16], kept: usize| -> Vec<u16> {
            deliver(rows, values);
            let tokens = values.len() / WIDTH;
            kernels.forward((stream, &forward(state, tokens))).unwrap();
            let commit = PleCommit {
                state,
                window: &window,
                rows: kept,
            };
            kernels.commit((stream, &commit)).unwrap();
            stream.sync().unwrap();
            read((&streams, values.len()))
        };
        // FP8 without its NaN.
        let bytes = |rng: &mut Rng, count: usize| -> Vec<u8> {
            (0..count).map(|_| rng.byte() & 0xbf).collect()
        };
        for slot in 0..SLOTS {
            let rows = bytes(&mut rng, (slot + 1) * HIDDEN);
            let values = random((&mut rng, (slot + 1) * WIDTH, 1.0));
            single(&alone[slot], &rows, &values, slot + 1);
            single(&mixed[slot], &rows, &values, slot + 1);
        }

        let slots = PleSlots::new((context, &mixed.iter().collect::<Vec<_>>())).unwrap();
        for segments in [FULL, PARTIAL, FULL, FULL] {
            let count = row_count(segments);
            let rows = bytes(&mut rng, count * HIDDEN);
            let values = random((&mut rng, count * WIDTH, 1.0));
            deliver(&rows, &values);
            let batch = put_table((&card, table((segments, COMMITTED, false))));
            let run = PleBatch {
                slots: &slots,
                batch: batch.ptr(),
            };
            kernels
                .forward_batch((stream, &forward(&mixed[0], count), &run))
                .unwrap();
            let commit = table((segments, COMMITTED, true));
            let keep = put_table((&card, commit));
            let request = PleBatchCommit {
                batch: PleBatch {
                    slots: &slots,
                    batch: keep.ptr(),
                },
                window: &window,
                segments: commit.count,
            };
            kernels.commit_batch((stream, &request)).unwrap();
            stream.sync().unwrap();
            assert!(!mailbox.faulted());
            let together: Vec<u16> = read((&streams, count * WIDTH));
            for (slot, tokens, kept, first) in placed(segments) {
                let range = first * WIDTH..(first + tokens) * WIDTH;
                let own_rows = &rows[first * HIDDEN..(first + tokens) * HIDDEN];
                let own = single(&alone[slot], own_rows, &values[range.clone()], kept);
                assert!(own != values[range.clone()], "the block changed nothing");
                assert!(together[range] == own, "slot {slot}: output");
            }

            for slot in 0..SLOTS {
                let history = |state: &PleState| -> Vec<u16> { read((state.history(), 9 * WIDTH)) };
                let same = history(&alone[slot]) == history(&mixed[slot]);
                assert!(same, "slot {slot}: history");
            }
        }
    }
}

mod qsa_windows {
    use super::*;
    use gravel_kernels::qsa::{Batch, Layer, Limits, Slots, State, Tensors, Window, Workspace};

    const CONTEXT: usize = 4096;

    fn layer(card: &Card) -> Layer {
        let mut rng = Rng::new(21);
        let mut make = |count, scale| tensor((&mut rng, count, scale));
        let target = qsa::Target {
            context: &card.context,
            stream: &card.stream,
            uploader: &card.uploader,
            format: WeightFormat::Bf16,
        };
        Layer::upload((
            &target,
            &Tensors {
                q_proj: &make(8192 * HIDDEN, 0.02),
                k_proj: &make(512 * HIDDEN, 0.02),
                v_proj: &make(512 * HIDDEN, 0.02),
                index_qk_proj: &make(640 * HIDDEN, 0.02),
                o_proj: &make(HIDDEN * 4096, 0.02),
                q_norm: &make(256, 0.1),
                k_norm: &make(256, 0.1),
                index_q_norm: &make(128, 0.1),
                index_k_norm: &make(128, 0.1),
            },
        ))
        .unwrap()
    }

    /// The cells and the compressed keys that a count of tokens can read.
    fn bits((state, count): (&State, usize)) -> [Vec<u16>; 3] {
        let groups = count / 4;
        [
            read((&state.keys, groups * 2048)),
            read((&state.values, groups * 2048)),
            // Whole tiles only: later groups share theirs with ones never written.
            read((&state.compressed, groups / 16 * 16 * 128)),
        ]
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn segments_give_the_bits_of_windows_of_their_own() {
        let card = card();
        let (context, stream) = (&card.context, &card.stream);
        let kernels = QsaKernels::load(context).unwrap();
        let layer = layer(&card);
        let limits = |rows| Limits {
            rows,
            context: CONTEXT,
        };
        let own_space = Workspace::alloc((context, limits(1024))).unwrap();
        let batch_space = Workspace::alloc_batch((context, limits(BATCH_ROWS))).unwrap();
        let make = || -> Vec<State> {
            (0..SLOTS)
                .map(|_| State::alloc((context, CONTEXT)).unwrap())
                .collect()
        };
        let (alone, mixed) = (make(), make());
        let input = context.alloc(1024 * HIDDEN * 2).unwrap();
        let output = context.alloc(1024 * HIDDEN * 2).unwrap();
        let word = context.alloc(4).unwrap();
        let single = |state: &State, rows: &[u16], position: usize| -> Vec<u16> {
            input.write((0, rows)).unwrap();
            let at = u32::try_from(position).unwrap();
            word.write((0, &[at])).unwrap();
            let window = Window {
                layer: &layer,
                state,
                workspace: &own_space,
                position: word.ptr(),
                rows: rows.len() / HIDDEN,
                bound: CONTEXT,
                input: input.ptr(),
                output: output.ptr(),
            };
            kernels.rotations((stream, &window)).unwrap();
            kernels.forward((stream, &window)).unwrap();
            stream.sync().unwrap();
            read((&output, rows.len()))
        };
        let mut rng = Rng::new(8);
        for slot in 0..SLOTS {
            let rows = random((&mut rng, COMMITTED[slot] * HIDDEN, 1.0));
            for (index, chunk) in rows.chunks(1024 * HIDDEN).enumerate() {
                single(&alone[slot], chunk, index * 1024);
                single(&mixed[slot], chunk, index * 1024);
            }
        }

        let slots = Slots::new((context, &mixed.iter().collect::<Vec<_>>())).unwrap();
        let mut positions = COMMITTED;
        for segments in [FULL, PARTIAL, FULL, FULL] {
            let rows = row_count(segments);
            let inputs = random((&mut rng, rows * HIDDEN, 1.0));
            input.write((0, inputs.as_slice())).unwrap();
            let batch = put_table((&card, table((segments, positions, false))));
            let window = Window {
                layer: &layer,
                state: &mixed[0],
                workspace: &batch_space,
                position: word.ptr(),
                rows,
                bound: CONTEXT,
                input: input.ptr(),
                output: output.ptr(),
            };
            let run = Batch {
                slots: &slots,
                batch: batch.ptr(),
                segments: 8,
            };
            kernels.rotations_batch((stream, &window, &run)).unwrap();
            kernels.forward_batch((stream, &window, &run)).unwrap();
            stream.sync().unwrap();
            let together: Vec<u16> = read((&output, rows * HIDDEN));
            for (slot, count, kept, first) in placed(segments) {
                let range = first * HIDDEN..(first + count) * HIDDEN;
                let own = single(&alone[slot], &inputs[range.clone()], positions[slot]);
                assert!(own.iter().any(|value| value & 0x7fff != 0), "empty output");
                assert!(together[range] == own, "slot {slot}: output");
                positions[slot] += kept;
            }

            for slot in 0..SLOTS {
                let same =
                    bits((&alone[slot], positions[slot])) == bits((&mixed[slot], positions[slot]));
                assert!(same, "slot {slot}: cells");
            }
        }
    }
}

mod head_rows {
    use super::*;

    #[test]
    #[ignore = "needs a GPU"]
    fn each_row_keeps_its_own_settings() {
        let card = card();
        let (context, stream) = (&card.context, &card.stream);
        let dense = DenseKernels::load(context).unwrap();
        let kernels = HeadKernels::load((context, &dense)).unwrap();
        let sampling = |temperature, top_k, top_p| Sampling {
            temperature,
            top_k,
            top_p,
        };
        let settings = [
            Sampling::GREEDY,
            sampling(1.0, 20, 0.95),
            sampling(3.0, 64, 1.0),
            sampling(0.2, 5, 0.5),
            sampling(1.0, 64, 0.9),
        ];
        let rows = u32::try_from(settings.len()).unwrap();
        let mut rng = Rng::new(77);
        let logits = context.alloc(logits_bytes(rows)).unwrap();
        let scratch = context.alloc(scratch_bytes(rows)).unwrap();
        let (uniforms, tokens) = (context.alloc(64).unwrap(), context.alloc(64).unwrap());
        // The same logits in every row, so that only the settings and the numbers tell the rows apart.
        let row = random((&mut rng, VOCAB as usize, 2.0));
        for index in 0..settings.len() {
            logits
                .write((index * row.len() * 2, row.as_slice()))
                .unwrap();
        }

        let table = context.alloc(256).unwrap();
        let mut different = 0;
        for _ in 0..40 {
            let numbers: Vec<f32> = settings.iter().map(|_| rng.uniform()).collect();
            uniforms.write((0, numbers.as_slice())).unwrap();
            let select = |index: usize, count: u32, sampling| Selection {
                logits: logits.ptr().offset(index * row.len() * 2),
                sampling,
                uniforms: uniforms.ptr().offset(index * 4),
                tokens: tokens.ptr().offset(index * 4),
                candidates: None,
                scratch: scratch.ptr(),
                rows: count,
            };
            for (index, sampling) in settings.into_iter().enumerate() {
                kernels
                    .select((stream, &select(index, 1, sampling)))
                    .unwrap();
            }

            stream.sync().unwrap();
            let alone: Vec<u32> = read((&tokens, settings.len()));
            let choices: Vec<_> = settings
                .iter()
                .map(|sampling| head::choice((0, *sampling)).unwrap())
                .collect();
            table.write_structs((0, &choices)).unwrap();
            tokens.write((0, &[0u32; 5])).unwrap();
            let selection = select(0, rows, Sampling::GREEDY);
            kernels
                .select_batch((stream, &selection, table.ptr()))
                .unwrap();
            stream.sync().unwrap();
            assert_eq!(read::<u32>((&tokens, settings.len())), alone);
            different += usize::from(alone.iter().any(|token| *token != alone[0]));
        }

        assert!(different > 30, "the settings hardly matter: {different}");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn gathers_the_rows_in_the_order_of_the_table() {
        let card = card();
        let dense = DenseKernels::load(&card.context).unwrap();
        let kernels = HeadKernels::load((&card.context, &dense)).unwrap();
        let values = random((&mut Rng::new(1), BATCH_ROWS * HIDDEN, 1.0));
        let hidden = card.context.alloc(values.len() * 2).unwrap();
        hidden.write((0, values.as_slice())).unwrap();
        let gathered = card.context.alloc(3 * HIDDEN * 2).unwrap();
        let wanted = [15u32, 0, 7];
        let choices = wanted.map(|row| head::choice((row, Sampling::GREEDY)).unwrap());
        let table = card.context.alloc(size_of_val(&choices)).unwrap();
        table.write_structs((0, &choices)).unwrap();
        let request = Choices {
            table: table.ptr(),
            hidden: hidden.ptr(),
            gathered: gathered.ptr(),
            rows: 3,
        };
        kernels.gather((&card.stream, &request)).unwrap();
        card.stream.sync().unwrap();
        let expected: Vec<u16> = wanted
            .iter()
            .flat_map(|row| &values[*row as usize * HIDDEN..][..HIDDEN])
            .copied()
            .collect();
        let got: Vec<u16> = read((&gathered, 3 * HIDDEN));
        assert!(got == expected, "other rows");
    }
}
