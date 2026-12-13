//! Parity of the `DFlash` 2 kernels with the CPU reference, on the real weights.
//!
//! # Tolerances
//!
//! The kernels round where the reference does, but their FP32 sums have another order, so a value next to a midpoint can
//! go to the other side, and five layers spread that. So whole blocks are judged like the reference itself: by how far they
//! are from the published implementation in fp32, which BF16 alone moves by about 3%. Cells are one step from the
//! features, and are compared with the reference directly.

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(clippy::print_stdout, reason = "tests report their measured errors")]

mod dense_support;

use dense_support::{HIDDEN, PREFIX, TOKENS, real, vectors};
use gravel_kernels::dense::{DenseKernels, Linear, RowRange, Uploader, WeightFormat};
use gravel_kernels::dflash::{
    Append, BLOCK_ROWS, Block, CANDIDATES, CODEBOOK_BYTES, DflashKernels, DflashState,
    DflashUpload, DflashWeights, DflashWorkspace, FEATURE_BYTES, PROPOSAL_BYTES, PROPOSALS,
    SCORES_AT,
};
use gravel_kernels::fixture::{bf16_bits_to_f32, f32_to_bf16_bits};
use gravel_kernels::head::{HEAD_SHAPE, HeadKernels};
use gravel_model::drafting::{
    self, Candidates, ContextState, Dflash, FEATURE_WIDTH, TAPPED_LAYERS,
};
use gravel_model::geometry::VOCAB;
use gravel_model::reference::{GatedResidual, Precision};
use gravel_model::safetensors::SafetensorsIndex;
use gravel_sys::cuda::{Context, Device, DeviceBuffer, DevicePtr, MappedHost, Stream, init};
use std::path::{Path, PathBuf};

/// The checkpoint's directory.
fn checkpoint() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-Dflash2")
}

/// Reads a tensor's bytes.
fn tensor((index, name): (&SafetensorsIndex, &str)) -> Vec<u8> {
    let info = index.tensor(name).unwrap_or_else(|| panic!("no {name}"));
    let mut bytes = vec![0; info.byte_len];
    index.read((name, &mut bytes)).unwrap();
    bytes
}

/// BF16 bits to values.
fn widen(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|bits| bf16_bits_to_f32(*bits)).collect()
}

/// The drafter on the 5070.
struct Drafter {
    /// The card.
    context: Context,
    /// The stream.
    stream: Stream,
    /// The kernels.
    kernels: DflashKernels,
    /// The linear layers.
    dense: DenseKernels,
    /// The weights.
    weights: DflashWeights,
    /// The buffers.
    workspace: DflashWorkspace,
}

impl Drafter {
    /// Loads it.
    fn load((format, append_rows): (WeightFormat, usize)) -> Self {
        init().unwrap();
        let context = Context::new(&Device::get(0).unwrap()).unwrap();
        let dense = DenseKernels::load(&context).unwrap();
        let head = HeadKernels::load((&context, &dense)).unwrap();
        let kernels = DflashKernels::load((&context, &dense, &head)).unwrap();
        let stream = context.stream().unwrap();
        let index = SafetensorsIndex::open(&checkpoint()).unwrap();
        let uploader = Uploader::new((&context, &dense, 64 << 20)).unwrap();
        let upload = DflashUpload {
            context: &context,
            stream: &stream,
            uploader: &uploader,
            format,
        };
        let weights = DflashWeights::upload((&upload, &|name: &str| {
            index
                .tensor(name)
                .map(|_| tensor((&index, name)))
                .ok_or_else(|| format!("no {name}"))
        }))
        .unwrap();
        let workspace = DflashWorkspace::new((&context, append_rows)).unwrap();
        drop(uploader);
        Self {
            context,
            stream,
            kernels,
            dense,
            weights,
            workspace,
        }
    }

    /// Appends features in parts of these sizes.
    fn append(&self, (state, features, position, sizes): (&DflashState, &[f32], usize, &[usize])) {
        let bits: Vec<u16> = features
            .iter()
            .map(|value| f32_to_bf16_bits(*value))
            .collect();
        let buffer = self.context.alloc(bits.len() * 2).unwrap();
        buffer.write((0, bits.as_slice())).unwrap();
        let mut done = 0;
        for rows in sizes {
            let append = Append {
                weights: &self.weights,
                state,
                workspace: &self.workspace,
                features: buffer.ptr().offset(done * FEATURE_BYTES),
                position: u32::try_from(position + done).unwrap(),
                rows: *rows,
            };
            self.kernels.append((&self.stream, &append)).unwrap();
            done += rows;
        }

        assert_eq!(done * FEATURE_WIDTH, features.len());
        self.stream.sync().unwrap();
    }

    /// Runs the layers of a block on given embeddings, and returns the rows for the head.
    fn backbone(
        &self,
        (state, embeddings, position, floor): (&DflashState, &[f32], usize, usize),
    ) -> Vec<f32> {
        let bits: Vec<u16> = embeddings
            .iter()
            .map(|value| f32_to_bf16_bits(*value))
            .collect();
        DflashKernels::set_rows((&self.workspace, &bits)).unwrap();
        let [position, floor] = [position, floor].map(|value| u32::try_from(value).unwrap());
        self.workspace
            .begin((&self.stream, position, floor, 0))
            .unwrap();
        let block = Block {
            weights: &self.weights,
            state,
            workspace: &self.workspace,
            embedding: DevicePtr::NULL,
            head: Linear::at((DevicePtr(4096), HEAD_SHAPE, WeightFormat::Bf16)).unwrap(),
            codebooks: [DevicePtr::NULL; 2],
            proposal: DevicePtr::NULL,
        };
        self.kernels.backbone((&self.stream, &block)).unwrap();
        self.stream.sync().unwrap();
        widen(&self.workspace.read_hidden().unwrap())
    }
}

/// The error norm relative to the expected values' norm.
fn distance((actual, expected): (&[f32], &[f32])) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let square = |value: f32| f64::from(value) * f64::from(value);
    let error: f64 = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| square(a - b))
        .sum();
    (error / expected.iter().map(|value| square(*value)).sum::<f64>()).sqrt()
}

/// The features of the reference run's tokens, `[TOKENS, 10240]`: what each tapped layer's attention reads.
fn real_features() -> Vec<f32> {
    let real = real();
    let taps: Vec<Vec<f32>> = TAPPED_LAYERS
        .iter()
        .map(|layer| {
            let name = format!("{PREFIX}layers.{layer}.attn_hyper_connection");
            let mix = GatedResidual::load((&real.weights, &name, &real.shape, true)).unwrap();
            vectors((&real.streams(*layer), 4 * HIDDEN))
                .flat_map(|streams| mix.forward(streams).mixed)
                .collect()
        })
        .collect();
    (0..TOKENS)
        .flat_map(|token| {
            taps.iter()
                .flat_map(move |tap| tap[token * HIDDEN..][..HIDDEN].to_vec())
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU and both checkpoints"]
fn parameter_sizes_match_the_compiled_image() {
    init().unwrap();
    let context = Context::new(&Device::get(0).unwrap()).unwrap();
    let dense = DenseKernels::load(&context).unwrap();
    let head = HeadKernels::load((&context, &dense)).unwrap();
    let kernels = DflashKernels::load((&context, &dense, &head)).unwrap();
    for (function, size) in kernels.param_sizes() {
        assert_eq!(function.param_bytes(), size, "{}", function.name());
    }
}

#[test]
#[ignore = "needs a GPU and both checkpoints"]
fn cells_match_the_reference_however_they_are_appended() {
    let features = real_features();
    let reference = Dflash::load((&checkpoint(), Precision::Bf16)).unwrap();
    let drafter = Drafter::load((WeightFormat::Bf16, TOKENS));
    // The second start wraps around the ring.
    for start in [0, 4090] {
        let whole = DflashState::new(&drafter.context).unwrap();
        drafter.append((&whole, &features, start, &[TOKENS]));
        let parts = DflashState::new(&drafter.context).unwrap();
        drafter.append((&parts, &features, start, &[1, 8, 3, 4]));
        let mut state = ContextState::after(start);
        let mut worst = 0f64;
        for (token, row) in vectors((&features, FEATURE_WIDTH)).enumerate() {
            reference.follow((&mut state, row));
            let (keys, values) = whole.read(start + token).unwrap();
            assert_eq!(
                (&keys, &values),
                (
                    &parts.read(start + token).unwrap().0,
                    &parts.read(start + token).unwrap().1
                ),
                "position {} depends on how it was appended",
                start + token
            );
            let expected: Vec<_> = (0..5).map(|layer| state.last(layer).unwrap()).collect();
            let expected_keys: Vec<f32> =
                expected.iter().flat_map(|cell| cell.0.to_vec()).collect();
            let expected_values: Vec<f32> =
                expected.iter().flat_map(|cell| cell.1.to_vec()).collect();
            worst = worst
                .max(distance((&widen(&keys), &expected_keys)))
                .max(distance((&widen(&values), &expected_values)));
        }

        println!("from {start}: cells differ by at most {worst:.2e}");
        // BF16 has 8 bits, so one step is 2e-3 to 4e-3 of a value. A few values next to a midpoint differ by one.
        assert!(worst < 1e-3, "{worst}");
    }
}

/// Reads a golden tensor.
struct Golden(SafetensorsIndex);

impl Golden {
    /// Opens the golden file.
    fn open() -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/dflash");
        Self(SafetensorsIndex::open(&path).unwrap())
    }

    /// A BF16 tensor.
    fn bf16(&self, name: &str) -> Vec<f32> {
        let bytes = tensor((&self.0, name));
        let pairs = bytes.as_chunks::<2>().0.iter();
        pairs
            .map(|pair| bf16_bits_to_f32(u16::from_le_bytes(*pair)))
            .collect()
    }

    /// An FP32 tensor.
    fn f32(&self, name: &str) -> Vec<f32> {
        let bytes = tensor((&self.0, name));
        let words = bytes.as_chunks::<4>().0.iter();
        words.map(|word| f32::from_le_bytes(*word)).collect()
    }

    /// The features of a case, the number of its positions and the first one.
    fn case(&self, name: &str) -> (Vec<f32>, usize, usize) {
        let number = |part: &str| {
            let bytes = tensor((&self.0, &format!("{name}.{part}")));
            u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize
        };
        let (count, start) = (number("context"), number("start"));
        let rows = self.bf16(&format!("{name}.rows"));
        let features = (0..count)
            .flat_map(|position| {
                let sign = if (position / 12).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                rows[position % 12 * FEATURE_WIDTH..][..FEATURE_WIDTH]
                    .iter()
                    .map(move |value| value * sign)
                    .collect::<Vec<f32>>()
            })
            .collect();
        (features, count, start)
    }
}

/// Splits a count into parts of at most `size`.
fn parts((count, size): (usize, usize)) -> Vec<usize> {
    (0..count)
        .step_by(size)
        .map(|first| size.min(count - first))
        .collect()
}

#[test]
#[ignore = "needs a GPU and both checkpoints"]
fn blocks_are_as_near_to_the_published_fp32_as_bf16_allows() {
    let golden = Golden::open();
    for format in [WeightFormat::Bf16, WeightFormat::Int8Rows] {
        let drafter = Drafter::load((format, 512));
        for case in ["short", "long"] {
            let (features, count, start) = golden.case(case);
            let state = DflashState::new(&drafter.context).unwrap();
            drafter.append((&state, &features, start, &parts((count, 512))));
            let embeddings = golden.bf16(&format!("{case}.embeddings"));
            let hidden = drafter.backbone((&state, &embeddings, start + count, start));
            let exact = golden.f32(&format!("{case}.f32.hidden"));
            let error = distance((&hidden, &exact));
            let rounding = distance((&golden.f32(&format!("{case}.bf16.hidden")), &exact));
            println!("{format:?} {case}: {error:.2e} from fp32, the published BF16 {rounding:.2e}");
            // Int8 rounds the weights once more, which is a decision about quality and not parity.
            let limit = match format {
                WeightFormat::Bf16 => rounding,
                WeightFormat::Int8Rows => 0.15,
            };
            assert!(error < limit, "{error} is above {limit}");
        }
    }
}

#[test]
#[ignore = "needs a GPU and both checkpoints"]
fn cells_before_the_floor_are_never_read() {
    let golden = Golden::open();
    let drafter = Drafter::load((WeightFormat::Bf16, 512));
    let (features, count, start) = golden.case("short");
    let embeddings = golden.bf16("short.embeddings");
    let end = start + count;
    let kept = 5 * FEATURE_WIDTH;
    let clean = DflashState::new(&drafter.context).unwrap();
    drafter.append((&clean, &features[features.len() - kept..], end - 5, &[5]));
    let expected = drafter.backbone((&clean, &embeddings, end, end - 5));
    // The same cells behind others that are not a number.
    let dirty = DflashState::new(&drafter.context).unwrap();
    drafter.append((
        &dirty,
        &vec![f32::NAN; features.len() - kept],
        start,
        &[count - 5],
    ));
    drafter.append((&dirty, &features[features.len() - kept..], end - 5, &[5]));
    let actual = drafter.backbone((&dirty, &embeddings, end, end - 5));
    assert!(actual.iter().all(|value| value.is_finite()));
    assert_eq!(actual, expected);
    let seen = drafter.backbone((&dirty, &embeddings, end, end - 6));
    assert!(
        seen.iter().any(|value| value.is_nan()),
        "a lower floor must see them, or this test shows nothing"
    );
}

/// The target's embedding, head and the codebooks, where the engine would have them.
struct Target {
    /// The embedding.
    embedding: MappedHost,
    /// Both codebooks.
    codebooks: [MappedHost; 2],
    /// The head's memory.
    _memory: DeviceBuffer,
    /// The head.
    head: Linear,
}

impl Target {
    /// Loads it.
    fn load(drafter: &Drafter) -> Self {
        let context = &drafter.context;
        let host = |bytes: &[u8]| {
            let memory = context.alloc_mapped_host(bytes.len()).unwrap();
            memory.view().write((0, bytes)).unwrap();
            memory
        };
        let index = SafetensorsIndex::open(&checkpoint()).unwrap();
        let codebook = |name: &str| {
            let bytes = tensor((&index, &format!("candidate_selector.{name}")));
            assert_eq!(bytes.len(), CODEBOOK_BYTES);
            host(&bytes)
        };
        let memory = context
            .alloc(HEAD_SHAPE.device_bytes(WeightFormat::Bf16))
            .unwrap();
        let head = Linear::at((memory.ptr(), HEAD_SHAPE, WeightFormat::Bf16)).unwrap();
        let uploader = Uploader::new((context, &drafter.dense, 64 << 20)).unwrap();
        let range = RowRange {
            weight: head,
            first_row: 0,
            bytes: &real().bytes("lm_head.weight"),
        };
        uploader.upload((&drafter.stream, &range)).unwrap();
        Self {
            embedding: host(&real().bytes(&format!("{PREFIX}embed_tokens.weight"))),
            codebooks: [
                codebook("predecessor_codebook"),
                codebook("successor_codebook"),
            ],
            _memory: memory,
            head,
        }
    }
}

#[test]
#[ignore = "needs a GPU and both checkpoints"]
fn proposals_on_real_features_match_the_reference() {
    let features = real_features();
    let reference = Dflash::load((&checkpoint(), Precision::Bf16)).unwrap();
    let drafter = Drafter::load((WeightFormat::Bf16, TOKENS));
    let target = Target::load(&drafter);
    let state = DflashState::new(&drafter.context).unwrap();
    let count = TOKENS - 1;
    let anchor = real().ids[count];
    let features = &features[..count * FEATURE_WIDTH];
    drafter.append((&state, features, 0, &[count]));
    let out = drafter.context.alloc_mapped_host(PROPOSAL_BYTES).unwrap();
    let address = |memory: &MappedHost| drafter.context.device_pointer(memory.view()).unwrap();
    let block = Block {
        weights: &drafter.weights,
        state: &state,
        workspace: &drafter.workspace,
        embedding: address(&target.embedding),
        head: target.head,
        codebooks: [address(&target.codebooks[0]), address(&target.codebooks[1])],
        proposal: address(&out),
    };
    let position = u32::try_from(count).unwrap();
    drafter
        .workspace
        .begin((&drafter.stream, position, 0, anchor))
        .unwrap();
    drafter.kernels.propose((&drafter.stream, &block)).unwrap();
    drafter.stream.sync().unwrap();
    let hidden = widen(&drafter.workspace.read_hidden().unwrap());
    let logits = widen(&drafter.workspace.read_logits().unwrap());
    let mut ids = vec![0u32; PROPOSALS * CANDIDATES];
    let mut scores = vec![0f32; PROPOSALS * CANDIDATES * CANDIDATES];
    out.view().read((0, ids.as_mut_slice())).unwrap();
    out.view().read((SCORES_AT, scores.as_mut_slice())).unwrap();

    // The whole block against the reference's, from the same features and the same embeddings.
    let mut context = ContextState::after(0);
    for row in vectors((features, FEATURE_WIDTH)) {
        reference.follow((&mut context, row));
    }

    let embed = |id: u32| {
        let mut bytes = vec![0u8; HIDDEN * 2];
        let name = format!("{PREFIX}embed_tokens.weight");
        let index = &real().index;
        index
            .read_range((&name, id as usize * bytes.len(), &mut bytes))
            .unwrap();
        let pairs = bytes.as_chunks::<2>().0.iter();
        pairs
            .map(|pair| bf16_bits_to_f32(u16::from_le_bytes(*pair)))
            .collect::<Vec<f32>>()
    };
    let embeddings: Vec<Vec<f32>> = (0..BLOCK_ROWS)
        .map(|row| {
            embed(if row == 0 {
                anchor
            } else {
                drafting::MASK_TOKEN
            })
        })
        .collect();
    let expected = reference.block((&context, &embeddings)).pop().unwrap();
    let error = distance((&hidden, &expected.concat()));
    println!("hidden rows differ from the reference by {error:.2e}");
    // Both round about equally far from fp32, so they are at most about sqrt(2) as far from each other.
    assert!(error < 0.05, "{error}");

    // The candidates and the scores, from the kernel's own logits and hidden rows.
    let mut before = vec![anchor; CANDIDATES];
    let mut previous = 0;
    for slot in 0..PROPOSALS {
        let candidates = Candidates::best(&logits[slot * VOCAB..][..VOCAB]);
        let found = &ids[slot * CANDIDATES..][..CANDIDATES];
        assert_eq!(found, candidates.ids, "slot {slot}");
        let row = &hidden[(slot + 1) * HIDDEN..][..HIDDEN];
        let exact: Vec<f64> = reference.scores((row, &before, &candidates)).concat();
        let found_scores = &scores[slot * CANDIDATES * CANDIDATES..][..CANDIDATES * CANDIDATES];
        let worst = exact
            .iter()
            .zip(found_scores)
            .map(|(exact, found)| (exact - f64::from(*found)).abs())
            .fold(0.0, f64::max);
        let walk = &found_scores[previous * CANDIDATES..][..CANDIDATES];
        previous = (0..CANDIDATES)
            .max_by(|a, b| walk[*a].total_cmp(&walk[*b]).then(b.cmp(a)))
            .unwrap();
        println!(
            "slot {slot}: scores differ by at most {worst:.2e}, best {}",
            found[previous]
        );
        // Seen: 5e-6. The projection is rounded to BF16, and a value next to a midpoint can differ by a step, which would
        // be one of 256 terms.
        assert!(worst < 5e-3, "slot {slot}: {worst}");
        before = found.to_vec();
    }
}
