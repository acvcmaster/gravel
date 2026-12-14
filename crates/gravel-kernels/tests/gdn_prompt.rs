//! The GDN recurrence of prompt chunks, which writes the state at a chunk's end, against the window and its commit,
//! which replays the rows, with the real weights of every GDN layer, on every card.
//!
//! `GRAVEL_TEST_PACK=qwen4-35b-a3b.v2.gravel cargo test --release -p gravel-kernels --test gdn_prompt -- --ignored
//! --nocapture`

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]
#![allow(clippy::print_stdout, reason = "tests report what they compared")]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "counts and values are small"
)]

use std::path::{Path, PathBuf};

use gravel_kernels::dense::{DenseKernels, Uploader, WeightFormat};
use gravel_kernels::fixture::{bf16_bits_to_f32, f32_to_bf16_bits};
use gravel_kernels::gdn::{
    GdnCommitTable, GdnForward, GdnKernels, GdnLayer, GdnScratch, GdnState, GdnTensors, GdnUpload,
    GdnWindow, HIDDEN,
};
use gravel_model::geometry::{LAYERS, QSA_INTERVAL};
use gravel_model::pack::{Pack, SectionKind};
use gravel_sys::cuda::{Context, Device, DeviceBuffer, Pod, Stream, device_count};

/// The rows of each chunk, in order: a full chunk, chunks shorter than the convolution's history, and partial ones.
const CHUNKS: [usize; 5] = [512, 2, 1, 300, 285];
/// The most rows of a chunk.
const CAPACITY: usize = 512;

/// The pack: `GRAVEL_TEST_PACK`, a file in `models/`.
fn pack_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models")
        .join(
            std::env::var("GRAVEL_TEST_PACK").unwrap_or_else(|_| "qwen4-35b-a3b.gravel".to_owned()),
        )
}

/// Reads a BF16 tensor of the pack's dense section.
fn read_tensor((pack, name): (&Pack, &str)) -> Vec<u8> {
    let location = pack.tensor((SectionKind::Dense, name)).unwrap();
    let mut bytes = vec![0; usize::try_from(location.range.length).unwrap()];
    pack.read((location.range.offset, &mut bytes)).unwrap();
    bytes
}

/// The rows of the embedding of the code text of the KLD baseline, each scaled to a root mean square of 1 and rounded
/// to BF16, as a block's input after its hyper-connection's norm roughly is.
fn inputs((pack, count): (&Pack, usize)) -> Vec<u16> {
    let file =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/kld-baseline/tokens.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let start = pack
        .tensor((
            SectionKind::Dense,
            "model.language_model.embed_tokens.weight",
        ))
        .unwrap()
        .range
        .offset;
    json["code"]
        .as_array()
        .unwrap()
        .iter()
        .take(count)
        .flat_map(|id| {
            let mut bytes = vec![0; HIDDEN * 2];
            let offset = id.as_u64().unwrap() * bytes.len() as u64;
            pack.read((start + offset, &mut bytes)).unwrap();
            let row: Vec<f32> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| bf16_bits_to_f32(u16::from_le_bytes(*pair)))
                .collect();
            let mean_square = row.iter().map(|value| value * value).sum::<f32>() / HIDDEN as f32;
            let scale = 1.0 / mean_square.sqrt().max(1e-6);
            row.into_iter()
                .map(move |value| f32_to_bf16_bits(value * scale))
                .collect::<Vec<u16>>()
        })
        .collect()
}

/// Uploads one GDN layer from the pack.
fn upload((to, pack, layer): (GdnUpload<'_>, &Pack, usize)) -> GdnLayer {
    let read = |suffix: &str| {
        read_tensor((
            pack,
            &format!("model.language_model.layers.{layer}.linear_attn.{suffix}"),
        ))
    };
    let tensors = GdnTensors {
        in_qkv: &read("in_proj_qkv.weight"),
        in_z: &read("in_proj_z.weight"),
        in_b: &read("in_proj_b.weight"),
        in_a: &read("in_proj_a.weight"),
        conv: &read("conv1d.weight"),
        a_log: &read("A_log"),
        dt_bias: &read("dt_bias"),
        norm: &read("norm.weight"),
        out: &read("out_proj.weight"),
    };
    GdnLayer::upload((to, &tensors)).unwrap()
}

/// Reads a whole buffer.
fn read_all<T: Pod + Default>(buffer: &DeviceBuffer) -> Vec<T> {
    let mut values = vec![T::default(); buffer.len() / size_of::<T>()];
    buffer.read((0, values.as_mut_slice())).unwrap();
    values
}

/// One way to run the chunks: its state, window buffers, scratch and output.
struct Run {
    /// The state.
    state: GdnState,
    /// The window buffers.
    window: GdnWindow,
    /// Scratch.
    scratch: GdnScratch,
    /// `y`.
    output: DeviceBuffer,
}

impl Run {
    /// Allocates a fresh state and buffers.
    fn new(context: &Context) -> Self {
        Self {
            state: GdnState::new(context).unwrap(),
            window: GdnWindow::new((context, CAPACITY)).unwrap(),
            scratch: GdnScratch::new((context, CAPACITY)).unwrap(),
            output: context.alloc(CAPACITY * HIDDEN * 2).unwrap(),
        }
    }

    /// The forward of a chunk of `tokens` rows of `input`.
    fn forward<'a>(
        &'a self,
        (layer, input, tokens): (&'a GdnLayer, &DeviceBuffer, usize),
    ) -> GdnForward<'a> {
        GdnForward {
            layer,
            state: &self.state,
            window: &self.window,
            scratch: &self.scratch,
            input: input.ptr(),
            output: self.output.ptr(),
            tokens: u32::try_from(tokens).unwrap(),
        }
    }

    /// `y` of the last chunk, the gated values before `out_proj`, `S` and the history, as bits.
    fn bits(&self, rows: usize) -> (Vec<u16>, Vec<u16>, Vec<u32>, Vec<u16>) {
        let mut output = read_all::<u16>(&self.output);
        output.truncate(rows * HIDDEN);
        let mut gated = read_all::<u16>(&self.scratch.gated);
        gated.truncate(rows * HIDDEN * 2);
        (
            output,
            gated,
            read_all(&self.state.recurrent),
            read_all(&self.state.history),
        )
    }
}

/// What one card compared.
#[derive(Debug, Default)]
struct Compared {
    /// Layers.
    layers: usize,
    /// Values of `y`, the gated output, `S` and the history, over all chunks.
    values: usize,
    /// Cells of `S` that are not zero after the last chunk, over all layers.
    nonzero: usize,
}

/// Runs every chunk of one layer both ways on one card and checks that every bit agrees after every chunk.
fn compare_layer((card, layer_index): (&Card<'_>, usize), compared: &mut Compared) {
    let to = GdnUpload {
        context: &card.context,
        stream: &card.stream,
        uploader: &card.uploader,
        format: WeightFormat::Int8Rows,
    };
    let layer = upload((to, card.pack, layer_index));
    let (replayed, prompt) = (Run::new(&card.context), Run::new(&card.context));
    let table =
        GdnCommitTable::new((&card.context, &[(&replayed.state, &replayed.window)])).unwrap();
    let input = card.context.alloc(CAPACITY * HIDDEN * 2).unwrap();
    let mut first = 0;
    for (index, rows) in CHUNKS.into_iter().enumerate() {
        input
            .write((0, &card.inputs[first * HIDDEN..(first + rows) * HIDDEN]))
            .unwrap();
        first += rows;
        let stream = &card.stream;
        card.kernels
            .forward((stream, &replayed.forward((&layer, &input, rows))))
            .unwrap();
        card.kernels
            .commit((stream, &table, u32::try_from(rows).unwrap()))
            .unwrap();
        stream.sync().unwrap();
        let want = replayed.bits(rows);
        card.kernels
            .forward_prompt((stream, &prompt.forward((&layer, &input, rows))))
            .unwrap();
        stream.sync().unwrap();
        let got = prompt.bits(rows);
        let place = format!(
            "{}, layer {layer_index}, chunk {index} of {rows} rows",
            card.name
        );
        assert!(got.0 == want.0, "{place}: y differs");
        assert!(got.1 == want.1, "{place}: the gated output differs");
        assert!(got.2 == want.2, "{place}: S differs");
        assert!(got.3 == want.3, "{place}: the history differs");
        compared.values += want.0.len() + want.1.len() + want.2.len() + want.3.len();
    }

    let state = prompt.bits(1).2;
    compared.nonzero += state
        .iter()
        .filter(|bits| **bits & 0x7fff_ffff != 0)
        .count();
    compared.layers += 1;
}

/// One card with the pack and the inputs.
struct Card<'a> {
    /// The card's name.
    name: String,
    /// Its context.
    context: Context,
    /// A stream.
    stream: Stream,
    /// The products' kernels, for uploads.
    uploader: Uploader,
    /// The GDN kernels.
    kernels: GdnKernels,
    /// The pack.
    pack: &'a Pack,
    /// The inputs of every chunk, `[rows, 2048]`.
    inputs: &'a [u16],
}

#[test]
#[ignore = "needs a GPU and the pack; run in release mode"]
fn prompt_chunks_give_the_bits_of_windows_and_their_commit_on_real_weights() {
    let pack = Pack::open(&pack_path()).unwrap();
    let total: usize = CHUNKS.iter().sum();
    let inputs = inputs((&pack, total));
    for ordinal in 0..device_count().unwrap() {
        let device = Device::get(ordinal).unwrap();
        let context = Context::new(&device).unwrap();
        let dense = DenseKernels::load(&context).unwrap();
        let card = Card {
            name: device.name().unwrap(),
            stream: context.stream().unwrap(),
            uploader: Uploader::new((&context, &dense, 16 << 20)).unwrap(),
            kernels: GdnKernels::load(&context).unwrap(),
            pack: &pack,
            inputs: &inputs,
            context,
        };
        let mut compared = Compared::default();
        (0..LAYERS)
            .filter(|layer| (layer + 1) % QSA_INTERVAL != 0)
            .for_each(|layer| compare_layer((&card, layer), &mut compared));
        println!(
            "{}: {} layers, chunks of {CHUNKS:?}, {} values equal bit for bit, {} cells of S not zero at the end",
            card.name, compared.layers, compared.values, compared.nonzero
        );
        assert_eq!(compared.layers, 30);
        assert!(
            compared.nonzero > compared.layers * 128 * 128 * 32 / 2,
            "S stayed near zero"
        );
    }
}
