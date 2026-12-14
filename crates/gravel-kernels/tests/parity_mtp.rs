//! Parity of the MTP drafter with the CPU reference, on the real weights and the 5070.
//!
//! The layer is made of blocks whose kernels have parity tests of their own. What is checked here is the new input, the
//! order of the parts, the cells that follow the target and the rounding of the experts. A row whose router had a tie at
//! the cut may run other experts, so those rows are compared only with themselves.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(clippy::print_stdout, reason = "tests report their measured errors")]

mod dense_support;

use dense_support::{HIDDEN, PREFIX, TOKENS, WIDTH, real};
use gravel_kernels::dense::{DenseKernels, Linear, RowRange, Uploader, WeightFormat};
use gravel_kernels::fixture::{bf16_bits_to_f32, f32_to_bf16_bits};
use gravel_kernels::head::{HEAD_SHAPE, HeadKernels};
use gravel_kernels::mtp::{
    CHAIN_PLACES, Follow, InputRows, MAX_STEPS, MtpKernels, MtpState, MtpUpload, MtpWeights,
    MtpWorkspace, Place, STREAM_BYTES, Step, places_from,
};
use gravel_model::drafting::{ExpertFormat, Mtp, MtpState as ReferenceState, MtpStep, quantize};
use gravel_model::reference::Precision;
use gravel_model::safetensors::SafetensorsIndex;
use gravel_model::vision::{Grid, ImagePositions, ImageSpan};
use gravel_sys::cuda::{Context, Device, DeviceBuffer, DevicePtr, MappedHost, Stream, init};
use std::path::{Path, PathBuf};

/// Tokens of context in these tests.
const CONTEXT: usize = 1024;

/// Where cells are and what stands in for the embeddings of some tokens.
struct Layout<'a> {
    /// Rows of images, counted from the first row followed. Only with one part.
    images: &'a [InputRows<'a>],
    /// The rotary position of a cell.
    place: &'a dyn Fn(usize) -> Place,
}

/// Text: each cell at its number.
fn text_place(cell: usize) -> Place {
    [u32::try_from(cell).unwrap(); 3]
}

/// The layout of text: cells at their numbers, and every token's own embedding.
const TEXT: Layout<'static> = Layout {
    images: &[],
    place: &text_place,
};

/// The checkpoint's directory.
fn checkpoint() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-NVFP4")
}

/// Reads part of a tensor.
fn part((index, name, offset, length): (&SafetensorsIndex, &str, usize, usize)) -> Vec<u8> {
    let mut bytes = vec![0; length];
    index.read_range((name, offset, &mut bytes)).unwrap();
    bytes
}

/// The drafter on the 5070.
struct Drafter {
    /// The card.
    context: Context,
    /// The stream.
    stream: Stream,
    /// The kernels.
    kernels: MtpKernels,
    /// The weights.
    weights: MtpWeights,
    /// The buffers.
    workspace: MtpWorkspace,
    /// The target's embedding.
    embedding: MappedHost,
    /// The target's head.
    head: Linear,
    /// Its memory.
    _head: DeviceBuffer,
}

impl Drafter {
    /// Loads it.
    fn load() -> Self {
        init().unwrap();
        let context = Context::new(&Device::get(0).unwrap()).unwrap();
        let stream = context.stream().unwrap();
        let dense = DenseKernels::load(&context).unwrap();
        let head_kernels = HeadKernels::load((&context, &dense)).unwrap();
        let kernels = MtpKernels::load((&context, &dense, &head_kernels)).unwrap();
        for (function, size) in kernels.param_sizes() {
            assert_eq!(function.param_bytes(), size, "{}", function.name());
        }

        let uploader = Uploader::new((&context, &dense, 64 << 20)).unwrap();
        let upload = MtpUpload {
            context: &context,
            stream: &stream,
            uploader: &uploader,
            format: WeightFormat::Bf16,
        };
        let index = SafetensorsIndex::open(&checkpoint()).unwrap();
        let weights = MtpWeights::upload((
            &upload,
            &kernels,
            &|name: &str| {
                let info = index.tensor(name).ok_or_else(|| format!("no {name}"))?;
                Ok(part((&index, name, 0, info.byte_len)))
            },
            &|expert: usize| {
                let read = |name: &str, length: usize| {
                    let name = format!("mtp.layers.0.mlp.experts.{name}");
                    part((&index, &name, expert * length, length))
                };
                quantize::expert((
                    &read("gate_up_proj", quantize::GATE_UP_BYTES),
                    &read("down_proj", quantize::DOWN_BYTES),
                ))
                .ok_or_else(|| "an expert has the wrong size".to_owned())
            },
        ))
        .unwrap();
        let memory = context
            .alloc(HEAD_SHAPE.device_bytes(WeightFormat::Bf16))
            .unwrap();
        let head = Linear::at((memory.ptr(), HEAD_SHAPE, WeightFormat::Bf16)).unwrap();
        let range = RowRange {
            weight: head,
            first_row: 0,
            bytes: &real().bytes("lm_head.weight"),
        };
        uploader.upload((&stream, &range)).unwrap();
        drop(uploader);
        let bytes = real().bytes(&format!("{PREFIX}embed_tokens.weight"));
        let embedding = context.alloc_mapped_host(bytes.len()).unwrap();
        embedding.view().write((0, bytes.as_slice())).unwrap();
        Self {
            workspace: MtpWorkspace::new((&context, CONTEXT, 64)).unwrap(),
            context,
            stream,
            kernels,
            weights,
            embedding,
            head,
            _head: memory,
        }
    }

    /// The embedding's device address.
    fn embedding(&self) -> DevicePtr {
        self.context.device_pointer(self.embedding.view()).unwrap()
    }

    /// Follows rows in parts of these sizes, from cell 0. `next` has the token after each row.
    fn follow(
        &self,
        (state, streams, next, sizes, layout): (&MtpState, &[f32], &[u32], &[usize], &Layout<'_>),
    ) {
        assert!(sizes.len() == 1 || layout.images.is_empty());
        let bits: Vec<u16> = streams
            .iter()
            .map(|value| f32_to_bf16_bits(*value))
            .collect();
        let buffer = self.context.alloc(bits.len() * 2).unwrap();
        buffer.write((0, bits.as_slice())).unwrap();
        let mut done = 0;
        for rows in sizes {
            let follow = Follow {
                weights: &self.weights,
                state,
                workspace: &self.workspace,
                embedding: self.embedding(),
                streams: buffer.ptr().offset(done * STREAM_BYTES),
                next: &next[done..done + rows],
                images: layout.images,
                places: &places_from((done, *rows, layout.place)),
                cell: u32::try_from(done).unwrap(),
            };
            self.kernels.follow((&self.stream, &follow)).unwrap();
            done += rows;
        }

        assert_eq!(done, next.len());
        self.stream.sync().unwrap();
    }

    /// Runs a chain of these tokens, the first from the last row followed. Returns each step's streams and hidden row.
    fn chain(
        &self,
        (state, cell, tokens, place): (&MtpState, usize, &[u32], &dyn Fn(usize) -> Place),
    ) -> Vec<(Vec<u16>, Vec<u16>)> {
        let ids = self.context.alloc(tokens.len() * 4).unwrap();
        ids.write((0, tokens)).unwrap();
        let first = u32::try_from(cell).unwrap();
        let places: [Place; CHAIN_PLACES] =
            places_from((cell, MAX_STEPS, place)).try_into().unwrap();
        MtpWorkspace::begin((&self.stream, &self.workspace, (first, &places))).unwrap();
        (0..tokens.len())
            .map(|index| {
                let step = Step {
                    weights: &self.weights,
                    state,
                    workspace: &self.workspace,
                    embedding: self.embedding(),
                    head: self.head,
                    token: ids.ptr().offset(index * 4),
                    index,
                };
                self.kernels
                    .step((&self.context, &self.stream, &step))
                    .unwrap();
                self.stream.sync().unwrap();
                self.workspace.read_step().unwrap()
            })
            .collect()
    }
}

/// BF16 bits to values.
fn widen(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|bits| bf16_bits_to_f32(*bits)).collect()
}

/// The error norm relative to the expected values' norm.
fn distance((actual, expected): (&[f32], &[f32])) -> f64 {
    let square = |value: f32| f64::from(value) * f64::from(value);
    let error: f64 = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| square(a - b))
        .sum();
    (error / expected.iter().map(|value| square(*value)).sum::<f64>()).sqrt()
}

/// A token's embedding.
fn embed(id: u32) -> Vec<f32> {
    let name = format!("{PREFIX}embed_tokens.weight");
    let bytes = part((&real().index, &name, id as usize * HIDDEN * 2, HIDDEN * 2));
    let pairs = bytes.as_chunks::<2>().0.iter();
    pairs
        .map(|pair| bf16_bits_to_f32(u16::from_le_bytes(*pair)))
        .collect()
}

#[test]
#[ignore = "needs a GPU and the checkpoint"]
fn steps_after_real_streams_match_the_reference() {
    let drafter = Drafter::load();
    let reference = Mtp::load((&checkpoint(), ExpertFormat::Nvfp4, Precision::Bf16)).unwrap();
    let streams = real().streams(40);
    let ids = &real().ids;
    // Every length of context, so that the indexer's groups end at every place.
    let mut compared = 0;
    for count in [1, 2, 3, 4, 5, 8, 9, TOKENS - 1] {
        let mut reference_state = ReferenceState::default();
        let mut last = None;
        for row in 0..count {
            let before = &streams[row * WIDTH..][..WIDTH];
            let step = reference
                .step((&mut reference_state, before, &embed(ids[row + 1])))
                .unwrap();
            last = Some(step);
        }

        let mut expected: Vec<MtpStep> = last.into_iter().collect();
        // The chain goes on with made-up tokens, from its own streams.
        let chained = [ids[count], 9002, 13];
        for token in &chained[1..] {
            let before = expected[expected.len() - 1].streams.clone();
            let step = reference
                .step((&mut reference_state, &before, &embed(*token)))
                .unwrap();
            expected.push(step);
        }

        let state = MtpState::new((&drafter.context, CONTEXT)).unwrap();
        drafter.follow((
            &state,
            &streams[..count * WIDTH],
            &ids[1..=count],
            &[count],
            &TEXT,
        ));
        let found = drafter.chain((&state, count - 1, &chained, TEXT.place));
        for (index, ((streams, hidden), expected)) in found.iter().zip(&expected).enumerate() {
            let errors = [
                distance((&widen(streams), &expected.streams)),
                distance((&widen(hidden), &expected.hidden)),
            ];
            println!(
                "{count} rows, step {index}: streams {:.2e}, hidden {:.2e}, tied {}",
                errors[0], errors[1], expected.routing.tied
            );
            if expected.routing.tied {
                // Later steps start from what this one left.
                break;
            }

            compared += 1;
            assert!(errors[0] < 0.02 && errors[1] < 0.03, "{errors:?}");
        }
    }

    assert!(compared >= 10, "only {compared} steps without a tie");
}

#[test]
#[ignore = "needs a GPU and the checkpoint"]
fn cells_do_not_depend_on_how_they_were_followed_or_on_dropped_chains() {
    let drafter = Drafter::load();
    let streams = real().streams(40);
    let ids = &real().ids;
    let count = TOKENS - 1;
    let chained = [ids[count], 9002, 13];
    let whole = MtpState::new((&drafter.context, CONTEXT)).unwrap();
    drafter.follow((
        &whole,
        &streams[..count * WIDTH],
        &ids[1..=count],
        &[count],
        &TEXT,
    ));
    let expected = drafter.chain((&whole, count - 1, &chained, TEXT.place));
    let again = drafter.chain((&whole, count - 1, &chained, TEXT.place));
    assert!(again == expected, "a chain left a trace in the state");

    let parts = MtpState::new((&drafter.context, CONTEXT)).unwrap();
    let mut done = 0;
    for rows in [1, 3, 8, 3] {
        let buffer: Vec<u16> = streams[done * WIDTH..(done + rows) * WIDTH]
            .iter()
            .map(|value| f32_to_bf16_bits(*value))
            .collect();
        let memory = drafter.context.alloc(buffer.len() * 2).unwrap();
        memory.write((0, buffer.as_slice())).unwrap();
        let follow = Follow {
            weights: &drafter.weights,
            state: &parts,
            workspace: &drafter.workspace,
            embedding: drafter.embedding(),
            streams: memory.ptr(),
            next: &ids[done + 1..=done + rows],
            images: &[],
            places: &places_from((done, rows, &text_place)),
            cell: u32::try_from(done).unwrap(),
        };
        drafter.kernels.follow((&drafter.stream, &follow)).unwrap();
        done += rows;
        // A chain whose drafts are wrong, and whose cells the next rows replace. Its first token is the one just followed,
        // as always: the first step writes the last committed cell again.
        drafter.chain((&parts, done - 1, &[ids[done], 78, 79, 80, 81], &text_place));
    }

    let found = drafter.chain((&parts, count - 1, &chained, &text_place));
    assert!(found == expected, "the state depends on its history");
}

/// The positions of an image of 2 rows of 3 tokens from index 3: the text after it, from index 9, is at 6.
fn image_positions() -> ImagePositions {
    let image = ImageSpan {
        first: 3,
        grid: Grid::new((2, 3)).unwrap(),
    };
    ImagePositions::new(&[image]).unwrap()
}

/// A made-up row of an image: the embedding of another token, which has the scale of the image's real rows.
fn image_row(index: usize) -> Vec<f32> {
    embed(u32::try_from(5000 + 37 * index).unwrap())
}

#[test]
#[ignore = "needs a GPU and the checkpoint"]
fn cells_take_the_positions_and_rows_of_an_image() {
    let drafter = Drafter::load();
    let reference = Mtp::load((&checkpoint(), ExpertFormat::Nvfp4, Precision::Bf16)).unwrap();
    let streams = real().streams(40);
    let ids = &real().ids;
    let positions = image_positions();
    let place = |cell: usize| positions.at(cell).map(|axis| u32::try_from(axis).unwrap());
    let count = TOKENS - 1;
    // Row `r` takes the input of token `r + 1`, so rows 2 to 7 take the image's rows 0 to 5.
    let rows: Vec<u16> = (0..6).flat_map(image_row).map(f32_to_bf16_bits).collect();
    let images = [InputRows {
        first: 2,
        rows: &rows,
    }];
    let input = |row: usize| {
        if (2..8).contains(&row) {
            return image_row(row - 2);
        }

        embed(ids[row + 1])
    };
    let mut reference_state = ReferenceState::default();
    let mut expected = Vec::new();
    for row in 0..count {
        let before = &streams[row * WIDTH..][..WIDTH];
        let step = reference
            .step_at((
                &mut reference_state,
                (before, &input(row)),
                positions.at(row),
            ))
            .unwrap();
        expected = vec![step];
    }

    let chained = [ids[count], 9002, 13];
    for (index, token) in chained.iter().enumerate().skip(1) {
        let before = expected[expected.len() - 1].streams.clone();
        let at = positions.at(count - 1 + index);
        let step = reference
            .step_at((&mut reference_state, (&before, &embed(*token)), at))
            .unwrap();
        expected.push(step);
    }

    let state = MtpState::new((&drafter.context, CONTEXT)).unwrap();
    let layout = Layout {
        images: &images,
        place: &place,
    };
    drafter.follow((
        &state,
        &streams[..count * WIDTH],
        &ids[1..=count],
        &[count],
        &layout,
    ));
    let found = drafter.chain((&state, count - 1, &chained, &place));
    let mut compared = 0;
    for (index, ((streams, hidden), expected)) in found.iter().zip(&expected).enumerate() {
        let errors = [
            distance((&widen(streams), &expected.streams)),
            distance((&widen(hidden), &expected.hidden)),
        ];
        println!(
            "step {index}: streams {:.2e}, hidden {:.2e}, tied {}",
            errors[0], errors[1], expected.routing.tied
        );
        if expected.routing.tied {
            break;
        }

        compared += 1;
        assert!(errors[0] < 0.02 && errors[1] < 0.03, "{errors:?}");
    }

    assert!(compared > 0, "every step had a tie");
    // The same cells at the positions of text give other steps, so the positions and the rows count.
    let text = MtpState::new((&drafter.context, CONTEXT)).unwrap();
    drafter.follow((
        &text,
        &streams[..count * WIDTH],
        &ids[1..=count],
        &[count],
        &TEXT,
    ));
    assert_ne!(
        drafter.chain((&text, count - 1, &chained, TEXT.place)),
        found
    );
}
