//! Counts how often a card gives wrong values: kernels with fixed inputs again and again, beside memory that is read back.
//!
//! ```text
//! cargo run --release -p gravel-kernels --example soak -- SECONDS [--card N] [--pack PATH] [--leave MIB] [--flip WHAT]
//! ```
//!
//! # What runs
//!
//! - **`head`**: the product of the real output head with 8 rows, in BF16 and int8.
//! - **`expert`**: the tiled NVFP4 kernels over expert slots that fill 45% of the free memory. The slots hold 32 made-up experts
//!   again and again, so every slot of an expert has to give the same bits. They are the kernels that the engine's were made
//!   from, with the same products.
//! - **`data`**: a pattern that depends on the address, in the rest of the memory. It is read back on the card, on a stream of its
//!   own, while the kernels above run, and written anew with another pattern every minute.
//!
//! # What an error means
//!
//! Every output is compared with the first one, bit for bit, and the first one with the exact sums, within the bounds of the
//! parity tests. After an error the program says what it would take for each explanation to hold:
//!
//! - **The same memory copied again:** if that gives the right values, the copy to the host was wrong.
//! - **The same launch again, 3 times:** right values mean that the error was in that one run. Wrong ones mean that a weight on the
//!   card is damaged, and it is written anew.
//! - **The pattern read again:** a word that is still wrong is damaged memory, one that is not was read wrongly.
//! - **The inputs in RAM are hashed** at the start and after each error.
//!
//! `--flip` breaks one bit on purpose, to see that it is found: `data`, `expert` or `head` on the card after the first
//! iterations, `first` in the head before its first run, or `ram` in the host's copy (and one in the pattern, because only an error
//! makes it look). A low bit of a weight of the head may not be noticed, because the output is rounded to BF16.

#![allow(clippy::unwrap_used, reason = "a measurement tool fails by panicking")]
#![allow(clippy::expect_used, reason = "a measurement tool fails by panicking")]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "figures for display, and values that the kernels round too"
)]

use gravel_kernels::Kernels;
use gravel_kernels::dense::{DenseKernels, Linear, RowRange, Uploader, WeightFormat};
use gravel_kernels::expert::{WeightShape, tile_weights};
use gravel_kernels::fixture::{
    self, Expert, Projection, Rng, ScaleRange, bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits,
    f32_to_f16_bits,
};
use gravel_kernels::head::{HEAD_SHAPE, HeadKernels, Logits, VOCAB, logits_bytes};
use gravel_kernels::moe::{MATRIX_BYTES, SLOT_STRIDE};
use gravel_kernels::params::{TiledEntry, TiledGroupParams};
use gravel_kernels::soak::{Region, SoakKernels};
use gravel_model::geometry::{EXPERT_INTERMEDIATE, HIDDEN};
use gravel_model::nvfp4::{decode_e2m1, decode_e4m3, split_codes};
use gravel_model::pack::{Pack, SectionKind};
use gravel_sys::cuda::{Context, Device, DeviceBuffer, Stream};
use gravel_sys::nvml::{Gpu, Nvml};
use std::io::Write;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Writes one line to stdout.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*).unwrap()
    };
}

/// Values of an expert's hidden layer.
const WIDTH: usize = EXPERT_INTERMEDIATE;
/// Rows of every product.
const ROWS: usize = 8;
/// Ids of the vocabulary.
const WORDS: usize = VOCAB as usize;
/// Different experts.
const EXPERTS: usize = 32;
/// Slots of one launch.
const GROUP: usize = 64;
/// Launches of experts in an iteration.
const GROUPS_PER_ITERATION: usize = 8;
/// The unit roundoff of FP32.
const ROUNDOFF: f64 = 1.0 / 16_777_216.0;
/// How often a pattern is written.
const REFILL: Duration = Duration::from_mins(1);
/// How often the card's state is printed.
const STATUS: Duration = Duration::from_mins(1);
/// Errors that are printed in full. The others are only counted.
const PRINTED: usize = 200;
/// The iteration in which `--flip` breaks something on the card.
const FLIP_AT: u64 = 3;

/// A hash of memory, 8 bytes at a time.
fn hash(bytes: &[u8]) -> u64 {
    let (words, rest) = bytes.as_chunks::<8>();
    words
        .iter()
        .map(|word| u64::from_le_bytes(*word))
        .chain(rest.iter().map(|byte| u64::from(*byte)))
        .fold(0xcbf2_9ce4_8422_2325, |hash, word| {
            (hash ^ word).wrapping_mul(0x0100_0000_01b3)
        })
}

/// The time of day in UTC.
fn clock() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let day = seconds % 86_400;
    format!("{:02}:{:02}:{:02} UTC", day / 3600, day / 60 % 60, day % 60)
}

/// The card's clocks and temperature now.
fn state(gpu: &Gpu<'_>) -> String {
    let now = gpu.sample().unwrap();
    format!(
        "core {} MHz, memory {} MHz, {} C",
        now.graphics_clock_mhz, now.memory_clock_mhz, now.temperature_c
    )
}

/// Errors by test.
#[derive(Default)]
struct Errors {
    /// Values of the head's products.
    head: u64,
    /// Values of experts.
    expert: u64,
    /// Words of the pattern.
    data: u64,
    /// Events, each of which can have many wrong values.
    events: u64,
    /// Lines printed so far.
    printed: usize,
}

impl Errors {
    /// Prints a line about a wrong value, unless there were too many.
    fn print(&mut self, line: &str) {
        self.printed += 1;
        if self.printed <= PRINTED {
            say!("{line}");
        }
    }
}

/// The card and what every test needs.
struct Bench<'a> {
    /// The card.
    context: Context,
    /// For the kernels.
    stream: Stream,
    /// For its sensors.
    gpu: Gpu<'a>,
    /// Loads linear layers.
    dense: DenseKernels,
}

/// What differs between a run and the first one.
struct Wrong {
    /// The value's place in the output.
    place: usize,
    /// The bits found.
    found: u32,
    /// The bits of the first run.
    first: u32,
}

/// Where two outputs differ.
fn compare<T: Copy + PartialEq + Into<u32>>((now, first): (&[T], &[T])) -> Vec<Wrong> {
    if now == first {
        return Vec::new();
    }

    now.iter()
        .zip(first)
        .enumerate()
        .filter(|(_, (now, first))| now != first)
        .map(|(place, (now, first))| Wrong {
            place,
            found: (*now).into(),
            first: (*first).into(),
        })
        .collect()
}

/// The output head in one format.
struct Head {
    /// The format.
    format: WeightFormat,
    /// The weights' memory.
    buffer: DeviceBuffer,
    /// The weights.
    weight: Linear,
    /// The smallest and largest right value of each logit.
    bounds: Vec<(f32, f32)>,
    /// The bits of the first run.
    first: Vec<u16>,
}

/// The bounds of the logits of one row of the head for every input, as `tests/parity_head.rs` has them.
fn row_bounds((row, inputs, format): (&[u8], &[Vec<f64>], WeightFormat)) -> Vec<(f32, f32)> {
    let values: Vec<f32> = row
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| bf16_bits_to_f32(u16::from_le_bytes(*pair)))
        .collect();
    let scale = values
        .iter()
        .fold(0f32, |most, value| most.max(value.abs()))
        / 127.0;
    let weights: Vec<f64> = values
        .iter()
        .map(|value| match format {
            WeightFormat::Bf16 => f64::from(*value),
            WeightFormat::Int8Rows => {
                f64::from((value / scale).round_ties_even().clamp(-127.0, 127.0)) * f64::from(scale)
            }
        })
        .collect();
    inputs
        .iter()
        .map(|input| {
            let (sum, mass) = weights
                .iter()
                .zip(input)
                .fold((0.0, 0.0), |(sum, mass), (w, x)| {
                    (sum + w * x, mass + (w * x).abs())
                });
            let allowed = 146.0 * ROUNDOFF * mass;
            let round = |value: f64| bf16_bits_to_f32(f32_to_bf16_bits(value as f32));
            (round(sum - allowed), round(sum + allowed))
        })
        .collect()
}

/// The bounds of every logit, `[ROWS, WORDS]`.
fn head_bounds((bytes, hidden, format): (&[u8], &[u16], WeightFormat)) -> Vec<(f32, f32)> {
    let inputs: Vec<Vec<f64>> = hidden
        .chunks(HIDDEN)
        .map(|row| {
            row.iter()
                .map(|bits| f64::from(bf16_bits_to_f32(*bits)))
                .collect()
        })
        .collect();
    let threads = std::thread::available_parallelism().map_or(4, usize::from);
    let rows: Vec<&[u8]> = bytes.chunks(HIDDEN * 2).collect();
    let by_id: Vec<Vec<(f32, f32)>> = std::thread::scope(|scope| {
        let jobs: Vec<_> = rows
            .chunks(rows.len().div_ceil(threads))
            .map(|part| {
                let inputs = &inputs;
                scope.spawn(move || {
                    part.iter()
                        .map(|row| row_bounds((row, inputs, format)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        jobs.into_iter()
            .flat_map(|job| job.join().unwrap())
            .collect()
    });
    (0..ROWS)
        .flat_map(|token| by_id.iter().map(move |bounds| bounds[token]))
        .collect()
}

/// The test of the output head.
struct HeadTest {
    /// The kernels.
    kernels: HeadKernels,
    /// The weights in the host's memory, BF16.
    bytes: Vec<u8>,
    /// The inputs in the host's memory, BF16 `[ROWS, HIDDEN]`.
    hidden: Vec<u16>,
    /// The inputs on the card.
    input: DeviceBuffer,
    /// The output.
    logits: DeviceBuffer,
    /// Both formats.
    heads: Vec<Head>,
}

impl HeadTest {
    /// Loads the head in both formats and works out what is right.
    fn new((bench, pack): (&Bench<'_>, &Pack)) -> Self {
        let location = pack.tensor((SectionKind::Dense, "lm_head.weight")).unwrap();
        let mut bytes = vec![0; usize::try_from(location.range.length).unwrap()];
        pack.read((location.range.offset, &mut bytes)).unwrap();
        assert_eq!(bytes.len(), WORDS * HIDDEN * 2);
        let mut rng = Rng::new(17);
        let hidden: Vec<u16> = (0..ROWS * HIDDEN)
            .map(|_| f32_to_bf16_bits(rng.normal()))
            .collect();
        let input = bench.context.alloc(hidden.len() * 2).unwrap();
        input.write((0, hidden.as_slice())).unwrap();
        let heads = [WeightFormat::Bf16, WeightFormat::Int8Rows]
            .map(|format| {
                let buffer = bench
                    .context
                    .alloc(HEAD_SHAPE.device_bytes(format))
                    .unwrap();
                let weight = Linear::at((buffer.ptr(), HEAD_SHAPE, format)).unwrap();
                Head {
                    format,
                    buffer,
                    weight,
                    bounds: head_bounds((&bytes, &hidden, format)),
                    first: Vec::new(),
                }
            })
            .into();
        let test = Self {
            kernels: HeadKernels::load((&bench.context, &bench.dense)).unwrap(),
            bytes,
            hidden,
            input,
            logits: bench
                .context
                .alloc(logits_bytes(u32::try_from(ROWS).unwrap()))
                .unwrap(),
            heads,
        };
        (0..test.heads.len()).for_each(|index| test.upload((bench, index)));
        test
    }

    /// Writes the weights of a format.
    fn upload(&self, (bench, index): (&Bench<'_>, usize)) {
        let uploader = Uploader::new((&bench.context, &bench.dense, 64 << 20)).unwrap();
        let range = RowRange {
            weight: self.heads[index].weight,
            first_row: 0,
            bytes: &self.bytes,
        };
        uploader.upload((&bench.stream, &range)).unwrap();
        bench.stream.sync().unwrap();
    }

    /// Queues the product.
    fn launch(&self, (bench, index): (&Bench<'_>, usize)) {
        let request = Logits {
            head: self.heads[index].weight,
            hidden: self.input.ptr(),
            logits: self.logits.ptr(),
            rows: u32::try_from(ROWS).unwrap(),
        };
        self.kernels.logits((&bench.stream, &request)).unwrap();
    }

    /// Copies the output.
    fn read(&self, bench: &Bench<'_>) -> Vec<u16> {
        bench.stream.sync().unwrap();
        let mut values = vec![0u16; ROWS * WORDS];
        self.logits.read((0, values.as_mut_slice())).unwrap();
        values
    }

    /// Logits outside their bounds.
    fn outside(&self, (index, values): (usize, &[u16])) -> Vec<usize> {
        values
            .iter()
            .zip(&self.heads[index].bounds)
            .enumerate()
            .filter(|(_, (bits, (low, high)))| !(*low..=*high).contains(&bf16_bits_to_f32(**bits)))
            .map(|(place, _)| place)
            .collect()
    }

    /// Runs a format and compares it.
    fn run(&mut self, (bench, errors, index): (&Bench<'_>, &mut Errors, usize)) {
        self.launch((bench, index));
        let values = self.read(bench);
        let name = format!("head {:?}", self.heads[index].format);
        if self.heads[index].first.is_empty() {
            let outside = self.outside((index, &values));
            if outside.is_empty() {
                self.heads[index].first = values;
                return;
            }

            errors.events += 1;
            errors.head += outside.len() as u64;
            say!(
                "ERROR {} {name}: the first run has {} logits outside the exact bounds, {}",
                clock(),
                outside.len(),
                state(&bench.gpu)
            );
            for place in outside {
                let (low, high) = self.heads[index].bounds[place];
                let value = bf16_bits_to_f32(values[place]);
                errors.print(&format!(
                    "  row {} id {}: found {value} ({:#06x}), right is {low} to {high}",
                    place / WORDS,
                    place % WORDS,
                    values[place]
                ));
            }

            // The next run is the first again, with weights that were just written.
            self.upload((bench, index));
            return;
        }

        let wrong = compare((&values, &self.heads[index].first));
        if wrong.is_empty() {
            return;
        }

        errors.events += 1;
        errors.head += wrong.len() as u64;
        say!(
            "ERROR {} {name}: {} logits differ from the first run, {}",
            clock(),
            wrong.len(),
            state(&bench.gpu)
        );
        for one in &wrong {
            let (low, high) = self.heads[index].bounds[one.place];
            let [found, first] =
                [one.found, one.first].map(|bits| bf16_bits_to_f32(u16::try_from(bits).unwrap()));
            let verdict = if (low..=high).contains(&found) {
                "within the exact bounds"
            } else {
                "outside the exact bounds"
            };
            errors.print(&format!(
                "  row {} id {}: found {found} ({:#06x}), first {first} ({:#06x}), {verdict}",
                one.place / WORDS,
                one.place % WORDS,
                one.found,
                one.first
            ));
        }

        let copied = compare((&self.read(bench), &self.heads[index].first)).len();
        let again: Vec<usize> = (0..3)
            .map(|_| {
                self.launch((bench, index));
                compare((&self.read(bench), &self.heads[index].first)).len()
            })
            .collect();
        say!(
            "  the same memory copied again: {copied} differ. The same launch again: {again:?} differ"
        );
        if again.iter().all(|count| *count > 0) {
            say!("  the weights on the card are damaged, so they are written anew");
            self.upload((bench, index));
        }
    }
}

/// A weight matrix decoded to `f64`, `[rows, columns]`.
fn decode((projection, shape): (&Projection, WeightShape)) -> Vec<Vec<f64>> {
    let rows = projection.codes.chunks(shape.row_bytes);
    rows.zip(projection.scales.chunks(shape.scale_bytes))
        .map(|(codes, scales)| {
            codes
                .iter()
                .enumerate()
                .flat_map(|(at, byte)| {
                    let scale =
                        f64::from(decode_e4m3(scales[at / 8])) * f64::from(projection.global);
                    let (low, high) = split_codes(*byte);
                    [low, high].map(|code| f64::from(decode_e2m1(code)) * scale)
                })
                .collect()
        })
        .collect()
}

/// Sum and magnitude of a product.
fn dot((row, input): (&[f64], &[f64])) -> (f64, f64) {
    row.iter()
        .zip(input)
        .fold((0.0, 0.0), |(sum, mass), (w, x)| {
            (sum + w * x, mass + (w * x).abs())
        })
}

/// How far an FP32 sum over tiles may be from the exact one, as `tests/parity.rs` has it.
fn tolerance((mass, steps): (f64, f64)) -> f64 {
    (steps + 18.0) * ROUNDOFF * mass
}

/// The distance between FP16 values around a value.
fn f16_step(value: f64) -> f64 {
    let bits = f32_to_f16_bits(value as f32) & 0x7fff;
    let next = f16_bits_to_f32((bits + 1).min(0x7bff));
    f64::from((next - f16_bits_to_f32(bits.min(0x7bfe))).abs()).max(2f64.powi(-24))
}

/// Hidden values, FP16, and outputs as the bits of FP32.
type Outputs = (Vec<u16>, Vec<u32>);

/// One expert in the host's memory.
struct HostExpert {
    /// As the card has it: gate, up and down.
    tiled: Vec<u8>,
    /// The values that the tiles hold.
    expert: Expert,
    /// The bits of its first right hidden values and output.
    first: Option<Outputs>,
}

impl HostExpert {
    /// Makes an expert.
    fn new(seed: u64) -> Self {
        let expert = fixture::expert((seed, ScaleRange::CHECKPOINT));
        let tiled = [
            (&expert.gate, WeightShape::GATE_UP),
            (&expert.up, WeightShape::GATE_UP),
            (&expert.down, WeightShape::DOWN),
        ]
        .into_iter()
        .flat_map(|(part, shape)| tile_weights((&part.codes, &part.scales, shape)))
        .collect();
        Self {
            tiled,
            expert,
            first: None,
        }
    }

    /// How many hidden values and outputs of a run are outside the bounds of the parity test. The output is judged by the
    /// hidden values of the run, so that a wrong one counts once.
    fn outside(&self, (inputs, hidden, output): (&[Vec<f64>], &[u16], &[u32])) -> (usize, usize) {
        let gate = decode((&self.expert.gate, WeightShape::GATE_UP));
        let up = decode((&self.expert.up, WeightShape::GATE_UP));
        let down = decode((&self.expert.down, WeightShape::DOWN));
        let (mut wrong_hidden, mut wrong_output) = (0, 0);
        for (token, input) in inputs.iter().enumerate() {
            let hidden: Vec<f64> = hidden[token * WIDTH..][..WIDTH]
                .iter()
                .map(|bits| f64::from(f16_bits_to_f32(*bits)))
                .collect();
            for ((gate, up), found) in gate.iter().zip(&up).zip(&hidden) {
                let ((g, g_mass), (u, u_mass)) = (dot((gate, input)), dot((up, input)));
                let expected = g / (1.0 + (-g).exp()) * u;
                let allowed = f16_step(expected)
                    + tolerance((u_mass, 128.0)) * g.abs()
                    + tolerance((g_mass, 128.0)) * (u.abs() + 1.0);
                let error = (found - expected).abs();
                wrong_hidden += usize::from(error.is_nan() || error > allowed);
            }

            for (row, bits) in down.iter().zip(&output[token * HIDDEN..]) {
                let (sum, mass) = dot((row, &hidden));
                let error = (f64::from(f32::from_bits(*bits)) - sum).abs();
                wrong_output += usize::from(error.is_nan() || error > tolerance((mass, 32.0)));
            }
        }

        (wrong_hidden, wrong_output)
    }
}

/// The test of the experts.
struct ExpertTest {
    /// The kernels.
    kernels: Kernels,
    /// The different experts.
    experts: Vec<HostExpert>,
    /// The inputs, FP16 `[ROWS, HIDDEN]`.
    activations: Vec<u16>,
    /// The inputs as numbers.
    inputs: Vec<Vec<f64>>,
    /// The inputs on the card.
    input: DeviceBuffer,
    /// The slots.
    slots: DeviceBuffer,
    /// How many there are, a multiple of [`GROUP`].
    count: usize,
    /// The table of a launch.
    table: DeviceBuffer,
    /// FP16 `[GROUP, 8, 512]`.
    hidden: DeviceBuffer,
    /// FP32 `[GROUP, 8, 2048]`.
    output: DeviceBuffer,
    /// The next group.
    next: usize,
}

impl ExpertTest {
    /// Fills this many bytes with experts.
    fn new((bench, bytes): (&Bench<'_>, usize)) -> Self {
        let count = bytes / SLOT_STRIDE / GROUP * GROUP;
        assert!(count > 0, "no room for expert slots");
        let experts: Vec<HostExpert> = (0..EXPERTS as u64)
            .map(|index| HostExpert::new(400 + index))
            .collect();
        let activations = fixture::activations((23, ROWS));
        let input = bench.context.alloc(activations.len() * 2).unwrap();
        input.write((0, activations.as_slice())).unwrap();
        let test = Self {
            kernels: Kernels::load(&bench.context).unwrap(),
            experts,
            inputs: activations
                .chunks(HIDDEN)
                .map(|row| {
                    row.iter()
                        .map(|bits| f64::from(f16_bits_to_f32(*bits)))
                        .collect()
                })
                .collect(),
            activations,
            input,
            slots: bench.context.alloc(count * SLOT_STRIDE).unwrap(),
            count,
            table: bench
                .context
                .alloc(GROUP * size_of::<TiledEntry>())
                .unwrap(),
            hidden: bench.context.alloc(GROUP * ROWS * WIDTH * 2).unwrap(),
            output: bench.context.alloc(GROUP * ROWS * HIDDEN * 4).unwrap(),
            next: 0,
        };
        (0..count).for_each(|slot| test.upload(slot));
        test
    }

    /// Writes a slot.
    fn upload(&self, slot: usize) {
        let tiled = &self.experts[slot % EXPERTS].tiled;
        self.slots
            .write((slot * SLOT_STRIDE, tiled.as_slice()))
            .unwrap();
    }

    /// Runs a group of slots and copies what it gave.
    fn outputs(&self, (bench, group): (&Bench<'_>, usize)) -> Outputs {
        let entries: Vec<TiledEntry> = (0..GROUP)
            .map(|index| {
                let slot = group * GROUP + index;
                let base = self.slots.ptr().0 + (slot * SLOT_STRIDE) as u64;
                let expert = &self.experts[slot % EXPERTS].expert;
                TiledEntry {
                    gate: base,
                    up: base + MATRIX_BYTES as u64,
                    down: base + 2 * MATRIX_BYTES as u64,
                    hidden: self.hidden.ptr().0 + (index * ROWS * WIDTH * 2) as u64,
                    output: self.output.ptr().0 + (index * ROWS * HIDDEN * 4) as u64,
                    gate_global: expert.gate.global,
                    up_global: expert.up.global,
                    down_global: expert.down.global,
                    tokens: u32::try_from(ROWS).unwrap(),
                    rows: [0, 1, 2, 3, 4, 5, 6, 7],
                }
            })
            .collect();
        self.table.write_structs((0, entries.as_slice())).unwrap();
        let params = TiledGroupParams {
            table: self.table.ptr().0,
            activations: self.input.ptr().0,
        };
        let count = u32::try_from(GROUP).unwrap();
        self.kernels
            .tiled_gate_up((&bench.stream, &params, count))
            .unwrap();
        self.kernels
            .tiled_down((&bench.stream, &params, count))
            .unwrap();
        bench.stream.sync().unwrap();
        self.copy()
    }

    /// Copies the last outputs.
    fn copy(&self) -> Outputs {
        let mut hidden = vec![0u16; GROUP * ROWS * WIDTH];
        let mut output = vec![0u32; GROUP * ROWS * HIDDEN];
        self.hidden.read((0, hidden.as_mut_slice())).unwrap();
        self.output.read((0, output.as_mut_slice())).unwrap();
        (hidden, output)
    }

    /// What one slot of a group gave.
    fn part((index, hidden, output): (usize, &[u16], &[u32])) -> Outputs {
        (
            hidden[index * ROWS * WIDTH..][..ROWS * WIDTH].to_vec(),
            output[index * ROWS * HIDDEN..][..ROWS * HIDDEN].to_vec(),
        )
    }

    /// How many values of a slot of a group differ from the first run of its expert.
    fn differing(&self, (slot, hidden, output): (usize, &[u16], &[u32])) -> usize {
        let part = Self::part((slot % GROUP, hidden, output));
        let first = self.experts[slot % EXPERTS].first.as_ref().unwrap();
        compare((&part.0, &first.0)).len() + compare((&part.1, &first.1)).len()
    }

    /// Runs the next group and compares it.
    fn run(&mut self, (bench, errors): (&Bench<'_>, &mut Errors)) {
        let group = self.next;
        self.next = (group + 1) % (self.count / GROUP);
        let (hidden, output) = self.outputs((bench, group));
        for index in 0..GROUP {
            let slot = group * GROUP + index;
            let part = Self::part((index, &hidden, &output));
            if self.experts[slot % EXPERTS].first.is_none() {
                let outside =
                    self.experts[slot % EXPERTS].outside((&self.inputs, &part.0, &part.1));
                if outside == (0, 0) {
                    self.experts[slot % EXPERTS].first = Some(part);
                    continue;
                }

                errors.events += 1;
                errors.expert += (outside.0 + outside.1) as u64;
                say!(
                    "ERROR {} expert: the first run of slot {slot} has {outside:?} hidden values and outputs outside the exact bounds, {}",
                    clock(),
                    state(&bench.gpu)
                );
                self.upload(slot);
                continue;
            }

            if self.differing((slot, &hidden, &output)) > 0 {
                self.explain((bench, errors, (slot, &part)));
            }
        }
    }

    /// Says what is known about a slot that gave other values than before.
    fn explain(&self, (bench, errors, (slot, part)): (&Bench<'_>, &mut Errors, (usize, &Outputs))) {
        let host = &self.experts[slot % EXPERTS];
        let first = host.first.as_ref().unwrap();
        let wrong = [
            ("hidden", compare((&part.0, &first.0)), WIDTH),
            ("output", compare((&part.1, &first.1)), HIDDEN),
        ];
        let count: usize = wrong.iter().map(|(_, wrong, _)| wrong.len()).sum();
        errors.events += 1;
        errors.expert += count as u64;
        say!(
            "ERROR {} expert: {count} values of slot {slot}, at {:#x}, differ from the first run, {:?} hidden values and outputs are outside the exact bounds, {}",
            clock(),
            self.slots.ptr().0 + (slot * SLOT_STRIDE) as u64,
            host.outside((&self.inputs, &part.0, &part.1)),
            state(&bench.gpu)
        );
        for (name, wrong, width) in &wrong {
            for one in wrong {
                let value = |bits: u32| match *name {
                    "hidden" => f16_bits_to_f32(u16::try_from(bits).unwrap()),
                    _ => f32::from_bits(bits),
                };
                errors.print(&format!(
                    "  {name} row {} at {}: found {} ({:#x}), first {} ({:#x})",
                    one.place / width,
                    one.place % width,
                    value(one.found),
                    one.found,
                    value(one.first),
                    one.first
                ));
            }
        }

        let (hidden, output) = self.copy();
        let copied = self.differing((slot, &hidden, &output));
        let again: Vec<usize> = (0..3)
            .map(|_| {
                let (hidden, output) = self.outputs((bench, slot / GROUP));
                self.differing((slot, &hidden, &output))
            })
            .collect();
        let mut held = vec![0u8; host.tiled.len()];
        self.slots
            .read((slot * SLOT_STRIDE, held.as_mut_slice()))
            .unwrap();
        let damaged: Vec<String> = held
            .iter()
            .zip(&host.tiled)
            .enumerate()
            .filter(|(_, (found, right))| found != right)
            .take(8)
            .map(|(at, (found, right))| format!("byte {at}: {found:#04x}, not {right:#04x}"))
            .collect();
        say!(
            "  the same memory copied again: {copied} differ. The same launch again: {again:?} differ. Weights in the slot that are wrong: {damaged:?}"
        );
        if !damaged.is_empty() || again.iter().all(|count| *count > 0) {
            say!("  the slot is written anew");
            self.upload(slot);
        }
    }
}

/// The test of plain data.
struct DataTest {
    /// The kernels.
    kernels: SoakKernels,
    /// A stream of its own, so that it runs beside the others.
    stream: Stream,
    /// The region.
    region: Region,
    /// Patterns written so far.
    seed: u32,
    /// When the last one was written.
    filled: Instant,
}

impl DataTest {
    /// Writes a new pattern.
    fn fill(&mut self) {
        self.seed = self
            .seed
            .wrapping_mul(0x0019_660d)
            .wrapping_add(0x3c6e_f35f);
        self.kernels
            .fill((&self.stream, &mut self.region, self.seed))
            .unwrap();
        self.stream.sync().unwrap();
        self.filled = Instant::now();
    }

    /// Queues reading the pattern.
    fn launch(&self) {
        self.kernels.check((&self.stream, &self.region)).unwrap();
    }

    /// Takes in what it found.
    fn finish(&mut self, (bench, errors): (&Bench<'_>, &mut Errors)) {
        self.stream.sync().unwrap();
        let report = self.region.report().unwrap();
        if report.count == 0 {
            if self.filled.elapsed() >= REFILL {
                self.fill();
            }

            return;
        }

        errors.events += 1;
        errors.data += u64::from(report.count);
        say!(
            "ERROR {} data: {} words differ, {:.0} s after they were written, {}",
            clock(),
            report.count,
            self.filled.elapsed().as_secs_f64(),
            state(&bench.gpu)
        );
        for one in &report.first {
            errors.print(&format!(
                "  word {} at {:#x}: found {:#010x}, expected {:#010x}, flipped {:#010x}",
                one.index,
                self.region.data().ptr().0 + one.index * 4,
                one.found,
                one.expected,
                one.found ^ one.expected
            ));
        }

        self.launch();
        self.stream.sync().unwrap();
        let again = self.region.report().unwrap();
        say!(
            "  read again: {} words differ. A new pattern is written",
            again.count
        );
        self.fill();
    }
}

/// What `--flip` breaks on purpose.
fn flip((what, head, experts, data): (&str, &mut HeadTest, &ExpertTest, &DataTest)) {
    let flip_byte = |(buffer, at, bit): (&DeviceBuffer, usize, u8)| {
        let mut byte = [0u8];
        buffer.read((at, byte.as_mut_slice())).unwrap();
        byte[0] ^= bit;
        buffer.write((at, byte.as_slice())).unwrap();
    };
    say!("flipping one bit on purpose: {what}");
    match what {
        "data" => {
            let data = data.region.data();
            flip_byte((data, data.len() / 3, 1));
        }
        "expert" => flip_byte((&experts.slots, 70 * SLOT_STRIDE + 12_345, 1)),
        // The high byte of a BF16 value, where a change is large.
        "head" | "first" => flip_byte((&head.heads[0].buffer, 100_001, 0x10)),
        "ram" => {
            let middle = head.bytes.len() / 2;
            head.bytes[middle] ^= 1;
            let data = data.region.data();
            flip_byte((data, data.len() / 3, 1));
        }
        other => panic!("{other} is not data, expert, head, first or ram"),
    }
}

/// Hashes of everything in the host's memory that the card was given.
fn inputs((head, experts): (&HeadTest, &ExpertTest)) -> Vec<(String, u64)> {
    let bytes =
        |values: &[u16]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let mut all = vec![
        ("head weights".to_owned(), hash(&head.bytes)),
        ("head inputs".to_owned(), hash(&bytes(&head.hidden))),
        (
            "expert inputs".to_owned(),
            hash(&bytes(&experts.activations)),
        ),
    ];
    all.extend(
        experts
            .experts
            .iter()
            .enumerate()
            .map(|(index, expert)| (format!("expert {index}"), hash(&expert.tiled))),
    );
    all
}

/// Prints what the run did and found.
fn summary(
    (bench, errors, (iterations, elapsed, pattern)): (&Bench<'_>, &Errors, (u64, Duration, usize)),
) {
    let heads: usize = [WeightFormat::Bf16, WeightFormat::Int8Rows]
        .map(|format| HEAD_SHAPE.device_bytes(format))
        .iter()
        .sum();
    let slots = GROUPS_PER_ITERATION * GROUP * 3 * MATRIX_BYTES;
    let read = |bytes: usize| iterations as f64 * bytes as f64 / 1e12;
    say!(
        "{} SUMMARY {}: {iterations} iterations in {:.0} s. Read: head {:.2} TB, experts {:.2} TB, pattern {:.2} TB. Errors: {} events, with {} wrong values of the head, {} of experts and {} words of the pattern. {}",
        clock(),
        bench.context.device().name().unwrap(),
        elapsed.as_secs_f64(),
        read(heads),
        read(slots),
        read(pattern),
        errors.events,
        errors.head,
        errors.expert,
        errors.data,
        state(&bench.gpu)
    );
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str| {
        let at = arguments.iter().position(|argument| argument == name)?;
        arguments.get(at + 1).map(String::as_str)
    };
    let seconds = arguments
        .first()
        .and_then(|text| text.parse().ok())
        .expect("the first argument is the number of seconds");
    let pack = Pack::open(
        get("--pack")
            .unwrap_or("models/qwen4-35b-a3b.gravel")
            .as_ref(),
    )
    .unwrap();
    gravel_sys::cuda::init().unwrap();
    let device = Device::get(get("--card").map_or(0, |card| card.parse().unwrap())).unwrap();
    let context = Context::new(&device).unwrap();
    let nvml = Nvml::init().unwrap();
    let bench = Bench {
        stream: context.stream().unwrap(),
        gpu: nvml.gpu(&device.pci_bus_id().unwrap()).unwrap(),
        dense: DenseKernels::load(&context).unwrap(),
        context,
    };
    let mut head = HeadTest::new((&bench, &pack));
    let memory = bench.gpu.sample().unwrap();
    let leave: u64 = get("--leave").map_or(700, |text| text.parse().unwrap());
    let free = (memory.memory_total - memory.memory_used).saturating_sub(leave << 20);
    let free = usize::try_from(free).unwrap();
    let mut experts = ExpertTest::new((&bench, free / 100 * 45));
    let used = experts.count * SLOT_STRIDE;
    let mut data = DataTest {
        kernels: SoakKernels::load(&bench.context).unwrap(),
        stream: bench.context.stream().unwrap(),
        region: Region::new(&bench.context, free - used).unwrap(),
        seed: 1,
        filled: Instant::now(),
    };
    data.fill();
    let hashes = inputs((&head, &experts));
    say!(
        "{} {}, {} expert slots ({:.2} GB), {:.2} GB of pattern, {}",
        clock(),
        device.name().unwrap(),
        experts.count,
        used as f64 / 1e9,
        data.region.data().len() as f64 / 1e9,
        state(&bench.gpu)
    );

    let broken = get("--flip");
    if let Some("first") = broken {
        flip(("first", &mut head, &experts, &data));
    }

    let mut errors = Errors::default();
    let (start, mut printed) = (Instant::now(), Instant::now());
    let mut iterations = 0u64;
    while start.elapsed() < Duration::from_secs(seconds) {
        if let Some(what) = broken.filter(|what| iterations == FLIP_AT && *what != "first") {
            flip((what, &mut head, &experts, &data));
        }

        let before = errors.events;
        data.launch();
        (0..2).for_each(|index| head.run((&bench, &mut errors, index)));
        (0..GROUPS_PER_ITERATION).for_each(|_| experts.run((&bench, &mut errors)));
        data.finish((&bench, &mut errors));
        iterations += 1;
        if errors.events > before {
            let changed: Vec<String> = inputs((&head, &experts))
                .into_iter()
                .zip(&hashes)
                .filter(|(now, then)| now != *then)
                .map(|((name, _), _)| name)
                .collect();
            say!("  inputs in RAM that changed since the start: {changed:?}");
        }

        if printed.elapsed() >= STATUS {
            printed = Instant::now();
            say!(
                "{} {iterations} iterations, {} events, {}",
                clock(),
                errors.events,
                state(&bench.gpu)
            );
        }
    }

    summary((
        &bench,
        &errors,
        (iterations, start.elapsed(), data.region.data().len()),
    ));
}
