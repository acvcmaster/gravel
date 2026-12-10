//! Real QSA layers with inputs for them, and sequences on a card, for the tests and the benchmark.
//!
//! Inputs are the hyper-connection output of the layer under test for the embeddings of real text, so
//! they have the scale and the repetition of real ones. They are not what the layer would see in the
//! whole model, which would need every layer before it.

#![allow(dead_code, reason = "each binary uses a part of this")]

use std::collections::BTreeSet;
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::thread;

use gravel_kernels::dense::{DenseKernels, Uploader, WeightFormat};
use gravel_kernels::fixture::{bf16_bits_to_f32, f32_to_bf16_bits};
use gravel_kernels::qsa::{
    BUDGET, Layer, Limits, QsaKernels, RAW_RING, State, Target, Tensors, Window, Workspace,
};
use gravel_model::reference::{
    Error, ExpertWeights, GatedResidual, Matrix, Nvfp4Weights, Precision, Qsa, QsaState, RmsNorm,
    Rope, Rotation, Shape, Tensor, Weights,
};
use gravel_model::safetensors::SafetensorsIndex;
use gravel_sys::cuda::{Context, Device, DeviceBuffer, Pod, Stream};
use gravel_tokenizer::{Tokenizer, TokenizerAssets};

/// Hidden width.
pub const HIDDEN: usize = 2048;
/// KV heads times dimensions per head.
pub const CELL: usize = 512;
/// Dimensions of an indexer key.
pub const INDEX_DIM: usize = 128;

/// A card with the kernels loaded.
pub struct Card {
    /// The context.
    pub context: Context,
    /// The kernels.
    pub kernels: QsaKernels,
    /// The linear layers.
    pub dense: DenseKernels,
    /// A stream.
    pub stream: Stream,
    /// The card's name.
    pub name: String,
}

/// Opens both cards.
pub fn cards() -> Vec<Card> {
    (0..2)
        .map(|ordinal| {
            let device = Device::get(ordinal).unwrap();
            let context = Context::new(&device).unwrap();
            Card {
                dense: DenseKernels::load(&context).unwrap(),
                kernels: QsaKernels::load(&context).unwrap(),
                stream: context.stream().unwrap(),
                name: device.name().unwrap(),
                context,
            }
        })
        .collect()
}

/// Reads part of a buffer.
pub fn read<T: Pod + Default>((buffer, offset, count): (&DeviceBuffer, usize, usize)) -> Vec<T> {
    let mut out = vec![T::default(); count];
    buffer
        .read((offset * size_of::<T>(), out.as_mut_slice()))
        .unwrap();
    out
}

/// Rounds values that are already BF16 to their bits.
pub fn bits(values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .map(|value| f32_to_bf16_bits(*value))
        .collect()
}

/// The distance between two BF16 values in units in the last place, through zero.
pub fn ulps((left, right): (u16, u16)) -> u32 {
    let order = |bits: u16| {
        let magnitude = i32::from(bits & 0x7fff);
        if bits & 0x8000 == 0 {
            magnitude
        } else {
            -magnitude
        }
    };
    order(left).abs_diff(order(right))
}

/// The values of BF16 bits.
pub fn values(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|bits| bf16_bits_to_f32(*bits)).collect()
}

/// What the reference computes takes minutes, so it is kept in cargo's temporary directory. An entry is
/// named after its contents and the reference's source, so a change to either makes a new one.
pub fn cached((name, salt, compute): (&str, u64, impl FnOnce() -> Vec<u16>)) -> Vec<u16> {
    const SOURCES: [&str; 3] = [
        include_str!("../../../gravel-model/src/reference/attention.rs"),
        include_str!("../../../gravel-model/src/reference/math.rs"),
        include_str!("../../../gravel-model/src/reference/hyper.rs"),
    ];
    let mut hasher = DefaultHasher::new();
    (SOURCES, TEXTS, salt).hash(&mut hasher);
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp");
    let path = directory.join(format!("qsa-{name}-{:016x}.bin", hasher.finish()));
    if let Ok(bytes) = fs::read(&path) {
        return bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect();
    }

    let computed = compute();
    let bytes: Vec<u8> = computed
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    fs::create_dir_all(&directory).unwrap();
    // Written aside first, so that a killed run leaves no partial entry.
    let partial = path.with_extension(format!("{}.partial", std::process::id()));
    fs::write(&partial, bytes).unwrap();
    fs::rename(&partial, &path).unwrap();
    computed
}

/// The checkpoint's directory.
pub fn checkpoint() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-NVFP4")
}

/// The values of little-endian BF16 bytes.
pub fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| bf16_bits_to_f32(u16::from_le_bytes(*pair)))
        .collect()
}

/// Rounds one weight row to int8 codes times its scale, as `WeightFormat::Int8Rows` does.
fn round_to_int8(row: &mut [f32]) {
    let scale = row.iter().fold(0.0f32, |most, value| most.max(value.abs())) / 127.0;
    if scale > 0.0 {
        for value in row {
            *value = (*value / scale).round_ties_even().clamp(-127.0, 127.0) * scale;
        }
    }
}

/// A checkpoint whose attention projections are rounded to int8 rows.
struct RoundedWeights<'a>(&'a Nvfp4Weights);

impl Weights for RoundedWeights<'_> {
    fn tensor(&self, name: &str) -> Result<Tensor, Error> {
        let mut tensor = self.0.tensor(name)?;
        if name.contains(".self_attn.") && name.ends_with("_proj.weight") {
            let cols = tensor.shape[1];
            tensor.data.chunks_exact_mut(cols).for_each(round_to_int8);
        }

        Ok(tensor)
    }

    fn integers(&self, name: &str) -> Result<Vec<i64>, Error> {
        self.0.integers(name)
    }

    fn row(&self, target: (&str, usize, &mut [f32])) -> Result<(), Error> {
        self.0.row(target)
    }

    fn ngram_row(&self, target: (usize, &mut [f32])) -> Result<(), Error> {
        self.0.ngram_row(target)
    }

    fn expert(&self, id: (usize, usize)) -> Result<ExpertWeights, Error> {
        self.0.expert(id)
    }
}

/// One QSA layer of the checkpoint, with inputs for it.
pub struct Fixture {
    /// The layer's index.
    pub index: usize,
    /// The format of both projections, on the card and in the reference.
    pub format: WeightFormat,
    /// The reference block.
    pub reference: Qsa,
    /// The rotary embedding.
    pub rope: Rope,
    /// The checkpoint's bytes, in the order of [`TENSORS`].
    pub raw: Vec<Vec<u8>>,
    /// Inputs, one row per token.
    pub inputs: Vec<Vec<f32>>,
}

/// The tensors of a QSA layer, in the order of `Fixture::raw`.
pub const TENSORS: [&str; 9] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "indexer.index_qk_proj",
    "o_proj",
    "q_norm",
    "k_norm",
    "indexer.q_layernorm",
    "indexer.k_layernorm",
];

/// Text that comes with the checkpoint, so it never changes: code, then prose.
pub const TEXTS: [&str; 3] = ["encoding_qwen4.py", "LICENSE", "tokenizer_config.json"];

/// The first `count` tokens of [`TEXTS`].
pub fn text_tokens(count: usize) -> Vec<u32> {
    let root = checkpoint();
    let vocabulary = fs::read(root.join("tiktoken.model")).unwrap();
    let config = fs::read(root.join("tokenizer_config.json")).unwrap();
    let tokenizer = Tokenizer::load(TokenizerAssets {
        tiktoken_model: &vocabulary,
        tokenizer_config: &config,
    })
    .unwrap();
    let mut ids: Vec<u32> = TEXTS
        .iter()
        .flat_map(|name| tokenizer.encode_text(&fs::read_to_string(root.join(name)).unwrap()))
        .collect();
    assert!(ids.len() >= count, "only {} tokens", ids.len());
    ids.truncate(count);
    ids
}

/// Applies `work` to every item on 8 threads, keeping order.
pub fn parallel<T: Sync, R: Send>((items, work): (&[T], impl Fn(&T) -> R + Sync)) -> Vec<R> {
    let chunk = items.len().div_ceil(8);
    thread::scope(|scope| {
        let jobs: Vec<_> = items
            .chunks(chunk)
            .map(|part| scope.spawn(|| part.iter().map(&work).collect::<Vec<R>>()))
            .collect();
        jobs.into_iter()
            .flat_map(|job| job.join().unwrap())
            .collect()
    })
}

impl Fixture {
    /// Loads layer `index` in BF16 and computes inputs for `count` tokens.
    pub fn load((index, count): (usize, usize)) -> Self {
        Self::load_as((index, count, WeightFormat::Bf16))
    }

    /// Loads layer `index` with its projections in a format. For int8 the reference gets the rounded
    /// weights, so it shows what the kernels should compute from them.
    pub fn load_as((index, count, format): (usize, usize, WeightFormat)) -> Self {
        let root = checkpoint();
        let shape = Shape::from_dir(&root).unwrap();
        let weights = Nvfp4Weights::open((&root, &shape)).unwrap();
        let module = format!("model.language_model.layers.{index}");
        let source: &dyn Weights = &weights;
        let rounded = RoundedWeights(&weights);
        let projections: &dyn Weights = match format {
            WeightFormat::Bf16 => source,
            WeightFormat::Int8Rows => &rounded,
        };
        let reference = Qsa::load((projections, &format!("{module}.self_attn"), &shape)).unwrap();
        let mix = format!("{module}.attn_hyper_connection");
        let mix = GatedResidual::load((source, &mix, &shape, true)).unwrap();
        let rows: Vec<Vec<f32>> = text_tokens(count)
            .into_iter()
            .map(|token| {
                let mut row = vec![0.0; HIDDEN];
                let name = "model.language_model.embed_tokens.weight";
                let token = usize::try_from(token).unwrap();
                weights.row((name, token, &mut row)).unwrap();
                row
            })
            .collect();
        let inputs = cached((&format!("inputs-{index}-{count}"), 0, || {
            parallel((&rows, |row: &Vec<f32>| mix.forward(&row.repeat(4)).mixed))
                .iter()
                .flat_map(|row| bits(row))
                .collect()
        }));
        let inputs = inputs
            .as_chunks::<HIDDEN>()
            .0
            .iter()
            .map(|row| values(row))
            .collect();
        let files = SafetensorsIndex::open(&root).unwrap();
        let raw = TENSORS
            .iter()
            .map(|name| {
                let name_in_file = format!("{module}.self_attn.{name}.weight");
                let mut bytes = vec![0; files.tensor(&name_in_file).unwrap().byte_len];
                files.read((&name_in_file, &mut bytes)).unwrap();
                bytes
            })
            .collect();
        Self {
            index,
            format,
            reference,
            rope: Rope::new((shape.rope_theta, shape.rope_dim, Precision::Bf16)),
            raw,
            inputs,
        }
    }

    /// Uploads the weights.
    pub fn upload(&self, card: &Card) -> Layer {
        upload((card, self.format, &self.raw))
    }

    /// One row of a projection, by its index in [`TENSORS`], as the reference has it.
    pub fn weights(&self, (tensor, row): (usize, usize)) -> Vec<f32> {
        let bytes = &self.raw[tensor][row * HIDDEN * 2..][..HIDDEN * 2];
        let mut values = floats(bytes);
        if self.format == WeightFormat::Int8Rows {
            round_to_int8(&mut values);
        }

        values
    }
}

/// Weights that are all zero, for tests that only need a valid layer.
pub fn zero_weights() -> Vec<Vec<u8>> {
    [8192, 512, 512, 640, 4096]
        .iter()
        .map(|rows| vec![0; rows * HIDDEN * 2])
        .chain(
            [256, 256, 128, 128]
                .iter()
                .map(|length| vec![0; length * 2]),
        )
        .collect()
}

/// Uploads the weights of one layer, in the order of [`TENSORS`].
pub fn upload((card, format, weights): (&Card, WeightFormat, &[Vec<u8>])) -> Layer {
    let uploader = Uploader::new((&card.context, &card.dense, 8 << 20)).unwrap();
    let target = Target {
        context: &card.context,
        stream: &card.stream,
        uploader: &uploader,
        format,
    };
    let raw: [&[u8]; 9] = std::array::from_fn(|index| weights[index].as_slice());
    let tensors = Tensors {
        q_proj: raw[0],
        k_proj: raw[1],
        v_proj: raw[2],
        index_qk_proj: raw[3],
        o_proj: raw[4],
        q_norm: raw[5],
        k_norm: raw[6],
        index_q_norm: raw[7],
        index_k_norm: raw[8],
    };
    Layer::upload((&target, &tensors)).unwrap()
}

/// What the BF16 reference produced for a run of rows.
pub struct Expected {
    /// The first position.
    pub start: usize,
    /// Output rows.
    pub outputs: Vec<Vec<f32>>,
    /// Indexer queries of each row, `[4, 128]`.
    pub queries: Vec<Vec<f32>>,
    /// Attended cells of each row.
    pub cells: Vec<BTreeSet<usize>>,
    /// The state after the last row.
    pub state: QsaState,
}

impl Fixture {
    /// The input of a position. Positions past the last input start over.
    pub fn input(&self, position: usize) -> &Vec<f32> {
        &self.inputs[position % self.inputs.len()]
    }

    /// Runs the reference over `count` rows from `start`, whose count is the first position, or reads
    /// the result of an earlier run.
    pub fn run(&self, (start, count): (QsaState, usize)) -> Expected {
        let first = start.count;
        let mut hasher = DefaultHasher::new();
        bits(&start.compressed).hash(&mut hasher);
        self.inputs.len().hash(&mut hasher);
        let name = format!("run-{}-{:?}-{first}-{count}", self.index, self.format);
        let stored = cached((&name, hasher.finish(), || self.compute((&start, count))));
        let mut parts = Reader(&stored);
        let outputs = (0..count).map(|_| values(parts.take(HIDDEN))).collect();
        let queries = (0..count)
            .map(|_| values(parts.take(4 * INDEX_DIM)))
            .collect();
        let cells = (0..count)
            .map(|_| {
                let attended = usize::from(parts.take(1)[0]);
                parts
                    .take(attended * 2)
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|halves| usize::from(halves[0]) | usize::from(halves[1]) << 16)
                    .collect()
            })
            .collect();
        let mut state = start;
        state.count = first + count;
        state.keys.extend(values(parts.take(count * CELL)));
        state.values.extend(values(parts.take(count * CELL)));
        let groups = state.count / 4 - first / 4;
        state
            .compressed
            .extend(values(parts.take(groups * INDEX_DIM)));
        state.pending = values(parts.take(state.count % 4 * INDEX_DIM));
        Expected {
            start: first,
            outputs,
            queries,
            cells,
            state,
        }
    }

    /// Computes what [`Self::run`] stores.
    fn compute(&self, (start, count): (&QsaState, usize)) -> Vec<u16> {
        let first = start.count;
        let mut state = start.clone();
        let mut outputs = Vec::new();
        let mut queries = Vec::new();
        let mut cells = Vec::new();
        let queries_of = IndexQueries::new(self);
        for position in first..first + count {
            let input = self.input(position);
            let rotation = self.rope.at(position);
            let (output, attended) = self.reference.forward((&mut state, input, &rotation));
            outputs.extend(bits(&output));
            queries.extend(bits(&queries_of.compute((input, &rotation))));
            cells.push(u16::try_from(attended.len()).unwrap());
            cells.extend(attended.iter().flat_map(|cell| {
                let cell = u32::try_from(*cell).unwrap().to_le_bytes();
                [
                    u16::from_le_bytes([cell[0], cell[1]]),
                    u16::from_le_bytes([cell[2], cell[3]]),
                ]
            }));
        }

        [
            outputs,
            queries,
            cells,
            bits(&state.keys[first * CELL..]),
            bits(&state.values[first * CELL..]),
            bits(&state.compressed[first / 4 * INDEX_DIM..]),
            bits(&state.pending),
        ]
        .concat()
    }
}

/// Reads consecutive parts of a stored run.
struct Reader<'a>(&'a [u16]);

impl<'a> Reader<'a> {
    /// The next `count` values.
    fn take(&mut self, count: usize) -> &'a [u16] {
        let (part, rest) = self.0.split_at(count);
        self.0 = rest;
        part
    }
}

/// The part of the reference's indexer that makes queries, which the block does not return.
struct IndexQueries {
    /// The rows of `index_qk_proj` that give queries.
    weights: Matrix,
    /// `q_layernorm`.
    norm: RmsNorm,
}

impl IndexQueries {
    /// Takes the weights of a layer.
    fn new(fixture: &Fixture) -> Self {
        Self {
            weights: Matrix {
                rows: 4 * INDEX_DIM,
                cols: HIDDEN,
                data: (0..4 * INDEX_DIM)
                    .flat_map(|row| fixture.weights((3, row)))
                    .collect(),
            },
            norm: RmsNorm {
                weight: floats(&fixture.raw[7]),
                group: INDEX_DIM,
                epsilon: 1e-6,
                precision: Precision::Bf16,
            },
        }
    }

    /// The queries of one row.
    fn compute(&self, (input, rotation): (&[f32], &Rotation)) -> Vec<f32> {
        Precision::Bf16
            .linear((&self.weights, input))
            .as_chunks::<INDEX_DIM>()
            .0
            .iter()
            .flat_map(|head| {
                let mut head = self.norm.apply(head);
                rotation.rotate(&mut head);
                head
            })
            .collect()
    }
}

/// A sequence on a card.
pub struct Sequence<'a> {
    /// The card.
    pub card: &'a Card,
    /// The weights.
    pub layer: &'a Layer,
    /// The cells and indexer state.
    pub state: State,
    /// Scratch.
    pub workspace: Workspace,
    /// The committed count.
    pub position: DeviceBuffer,
    /// Input rows.
    pub input: DeviceBuffer,
    /// Output rows.
    pub output: DeviceBuffer,
    /// The committed count, as the host knows it.
    pub count: usize,
}

impl<'a> Sequence<'a> {
    /// Allocates an empty sequence. Its memory starts as NaN, because stale memory must not matter.
    pub fn new((card, layer, limits): (&'a Card, &'a Layer, Limits)) -> Self {
        let sequence = Self::unfilled((card, layer, limits));
        let state = &sequence.state;
        for buffer in [
            &state.keys,
            &state.values,
            &state.compressed,
            &state.raw_keys,
        ] {
            buffer
                .write((0, &vec![0x7fc0u16; buffer.len() / 2]))
                .unwrap();
        }

        sequence
    }

    /// Allocates a sequence without touching its memory.
    pub fn unfilled((card, layer, limits): (&'a Card, &'a Layer, Limits)) -> Self {
        let context = &card.context;
        Self {
            card,
            layer,
            state: State::alloc((context, limits.context)).unwrap(),
            workspace: Workspace::alloc((context, limits)).unwrap(),
            position: context.alloc(4).unwrap(),
            input: context.alloc(limits.rows * HIDDEN * 2).unwrap(),
            output: context.alloc(limits.rows * HIDDEN * 2).unwrap(),
            count: 0,
        }
    }

    /// The window of `rows` rows at the committed count.
    pub fn window(&self, rows: usize) -> Window<'_> {
        Window {
            layer: self.layer,
            state: &self.state,
            workspace: &self.workspace,
            position: self.position.ptr(),
            rows,
            bound: self.count + rows,
            input: self.input.ptr(),
            output: self.output.ptr(),
        }
    }

    /// Queues a window of BF16 rows without committing it.
    pub fn submit(&self, (rows, count): (&[u16], usize)) {
        self.input.write((0, rows)).unwrap();
        let position = u32::try_from(self.count).unwrap();
        self.position.write((0, &[position])).unwrap();
        let window = self.window(count);
        let (kernels, stream) = (&self.card.kernels, &self.card.stream);
        kernels.rotations((stream, &window)).unwrap();
        kernels.forward((stream, &window)).unwrap();
    }

    /// Writes the input rows and the position of the next window.
    pub fn load(&self, rows: &[Vec<f32>]) {
        let flat: Vec<u16> = rows.iter().flat_map(|row| bits(row)).collect();
        self.input.write((0, &flat)).unwrap();
        let position = u32::try_from(self.count).unwrap();
        self.position.write((0, &[position])).unwrap();
    }

    /// Waits for the last window and reads its output rows.
    pub fn outputs(&self, count: usize) -> Vec<Vec<u16>> {
        self.card.stream.sync().unwrap();
        read::<u16>((&self.output, 0, count * HIDDEN))
            .as_chunks::<HIDDEN>()
            .0
            .iter()
            .map(|row| row.to_vec())
            .collect()
    }

    /// Runs a window without committing it. Returns the output rows.
    pub fn run(&self, rows: &[Vec<f32>]) -> Vec<Vec<u16>> {
        let flat: Vec<u16> = rows.iter().flat_map(|row| bits(row)).collect();
        self.submit((&flat, rows.len()));
        self.outputs(rows.len())
    }

    /// The cells each row of the last window attended to.
    pub fn attended(&self, rows: usize) -> Vec<BTreeSet<usize>> {
        let counts = read::<u32>((&self.workspace.selected_count, 0, rows));
        let groups = read::<u32>((&self.workspace.selected, 0, rows * BUDGET));
        (0..rows)
            .map(|row| {
                let seen = self.count + row + 1;
                let picked = &groups[row * BUDGET..][..counts[row] as usize];
                assert!(
                    picked.is_sorted_by(|left, right| left < right),
                    "the list must be strictly ascending"
                );
                picked
                    .iter()
                    .flat_map(|group| (0..4).map(move |slot| *group as usize * 4 + slot))
                    .chain(seen / 4 * 4..seen)
                    .collect()
            })
            .collect()
    }

    /// One row's indexer queries in the last window.
    pub fn index_queries(&self, row: usize) -> Vec<f32> {
        let count = 4 * INDEX_DIM;
        read::<u16>((&self.workspace.index_queries, row * count, count))
            .into_iter()
            .map(bf16_bits_to_f32)
            .collect()
    }

    /// A recent position's raw indexer key.
    pub fn raw_key(&self, position: usize) -> Vec<u16> {
        let slot = (position % RAW_RING) * INDEX_DIM;
        read::<u16>((&self.state.raw_keys, slot, INDEX_DIM))
    }

    /// The first compressed keys, `[groups, 128]`.
    pub fn compressed(&self, groups: usize) -> Vec<f32> {
        let stored = read::<u16>((&self.state.compressed, 0, groups.div_ceil(16) * 2048));
        (0..groups * INDEX_DIM)
            .map(|at| bf16_bits_to_f32(stored[compressed_offset(at)]))
            .collect()
    }

    /// The state's cells as the reference orders them: keys, values and compressed keys.
    pub fn cells(&self, count: usize) -> [Vec<u16>; 3] {
        let groups = count.div_ceil(4);
        let keys = read::<u16>((&self.state.keys, 0, groups * 2048));
        let values = read::<u16>((&self.state.values, 0, groups * 2048));
        let tiles = (count / 4).div_ceil(16);
        let compressed = read::<u16>((&self.state.compressed, 0, tiles * 2048));
        [
            (0..count * CELL).map(|at| keys[key_offset(at)]).collect(),
            (0..count * CELL)
                .map(|at| values[value_offset(at)])
                .collect(),
            (0..count / 4 * INDEX_DIM)
                .map(|at| compressed[compressed_offset(at)])
                .collect(),
        ]
    }

    /// Replaces the state by a reference state.
    pub fn restore(&mut self, from: &QsaState) {
        let groups = from.count.div_ceil(4);
        let mut keys = vec![0u16; groups * 2048];
        let mut values = vec![0u16; groups * 2048];
        for at in 0..from.count * CELL {
            keys[key_offset(at)] = f32_to_bf16_bits(from.keys[at]);
            values[value_offset(at)] = f32_to_bf16_bits(from.values[at]);
        }

        let mut compressed = vec![0u16; (from.count / 4).div_ceil(16) * 2048];
        for (at, value) in from.compressed.iter().enumerate() {
            compressed[compressed_offset(at)] = f32_to_bf16_bits(*value);
        }

        self.state.keys.write((0, &keys)).unwrap();
        self.state.values.write((0, &values)).unwrap();
        self.state.compressed.write((0, &compressed)).unwrap();
        for (index, key) in from.pending.as_chunks::<INDEX_DIM>().0.iter().enumerate() {
            let position = from.count / 4 * 4 + index;
            let offset = (position % RAW_RING) * INDEX_DIM * 2;
            self.state.raw_keys.write((offset, &bits(key))).unwrap();
        }

        self.count = from.count;
    }
}

/// Where the kernels keep value `at` of keys in reference order, `[position, kv head, dim]`.
pub fn key_offset(at: usize) -> usize {
    let (position, kv, dim) = (at / CELL, at / 256 % 2, at % 256);
    ((position / 4) * 2 + kv) * 1024 + dim / 4 * 16 + position % 4 * 4 + dim % 4
}

/// The same for values.
pub fn value_offset(at: usize) -> usize {
    let (position, kv, dim) = (at / CELL, at / 256 % 2, at % 256);
    ((position / 4) * 2 + kv) * 1024 + dim * 4 + position % 4
}

/// The same for compressed keys, `[group, dim]`.
pub fn compressed_offset(at: usize) -> usize {
    let (group, dim) = (at / INDEX_DIM, at % INDEX_DIM);
    let thread = group % 16 / 2 * 4 + dim % 16 / 4;
    group / 16 * 2048 + dim / 16 * 256 + thread * 8 + group % 2 * 4 + dim % 4
}
