//! The vision tower on a card. It has no memory of its own there: it runs in a region that it borrows, which is the prompt
//! path's ring of expert slots, one block's weights at a time. The weights come from the pack whenever images arrive.

use std::fs::File;
use std::os::unix::fs::FileExt as _;
use std::time::Duration;

use gravel_kernels::dense::StagedRows;
use gravel_kernels::vision::{
    BlockWeights, EmbedWeights, ImageRows, Load, MergerWeights, PATCHES_PER_TOKEN, Place, Rows,
    Space, VisionKernels, frequencies,
};
use gravel_metrics::units;
use gravel_model::geometry::HIDDEN;
use gravel_model::pack::{Pack, SectionKind};
use gravel_model::safetensors::Dtype;
use gravel_model::vision::{BLOCKS, PREFIX};
use gravel_sys::cuda::{Context, CudaError, DeviceBuffer, DevicePtr, Stream};

use super::PreparedImage;

/// Tiles have this many rows.
const TILE_ROWS: usize = 16;

/// A failure of the tower.
#[derive(Debug, thiserror::Error)]
pub enum TowerError {
    /// The driver refused.
    #[error(transparent)]
    Cuda(#[from] CudaError),
    /// A kernel refused.
    #[error(transparent)]
    Kernel(#[from] gravel_kernels::KernelError),
    /// The weights could not be read.
    #[error("cannot read the vision tower from the pack")]
    Read(#[from] std::io::Error),
    /// The pack has no such tensor.
    #[error("the pack has no {0} with {1} BF16 values")]
    Tensor(String, usize),
    /// An image is larger than the region takes.
    #[error(
        "an image of {} patches does not fit the {} that the vision tower borrows",
        units::count(*.0 as u64),
        units::bytes(*.1 as u64)
    )]
    Room(usize, usize),
}

/// The result of a tower operation.
type Result<T> = std::result::Result<T, TowerError>;

/// Memory lent to the tower. Nothing else may use it until the stream is idle.
#[derive(Clone, Copy)]
pub struct Region<'a> {
    /// The buffer it is in.
    pub buffer: &'a DeviceBuffer,
    /// Its first byte, a multiple of 16.
    pub offset: usize,
    /// Its bytes.
    pub bytes: usize,
}

/// The weights in the pack.
#[derive(Debug)]
struct Source {
    /// The pack's file.
    file: File,
    /// Offset of each tensor's bytes, by name without the prefix, with its values.
    tensors: Vec<(String, (u64, usize))>,
}

impl Source {
    /// Finds the tensors.
    fn new(pack: &Pack) -> Result<Self> {
        let tensors = pack
            .tensors(SectionKind::Vision)
            .filter(|(_, location)| location.dtype == Dtype::Bf16)
            .filter_map(|(name, location)| {
                let values = usize::try_from(location.range.length / 2).ok()?;
                let name = name.strip_prefix(PREFIX)?.to_owned();
                Some((name, (location.range.offset, values)))
            })
            .collect();
        Ok(Self {
            file: File::open(pack.path())?,
            tensors,
        })
    }

    /// Reads a tensor that must have this many values.
    fn read(&self, (name, values): (&str, usize)) -> Result<Vec<u8>> {
        let offset = self
            .tensors
            .iter()
            .find(|(found, (_, count))| found == name && *count == values)
            .map(|(_, (offset, _))| *offset)
            .ok_or_else(|| TowerError::Tensor(format!("{PREFIX}{name}"), values))?;
        let mut bytes = vec![0; values * 2];
        self.file.read_exact_at(&mut bytes, offset)?;
        Ok(bytes)
    }
}

/// Widens row-major BF16 rows with zeros, and adds rows of zeros.
fn pad((bytes, from, to): (Vec<u8>, (usize, usize), (usize, usize))) -> Vec<u8> {
    let mut rows = if from.1 == to.1 {
        bytes
    } else {
        let gap = vec![0; (to.1 - from.1) * 2];
        bytes
            .chunks_exact(from.1 * 2)
            .flat_map(|row| row.iter().chain(&gap))
            .copied()
            .collect()
    };
    rows.resize(to.0 * to.1 * 2, 0);
    rows
}

/// The tower: its kernels, and where its weights are.
#[derive(Debug)]
pub struct CardVision {
    /// The kernels.
    kernels: VisionKernels,
    /// The weights.
    source: Source,
}

/// A run of the tower over some images.
pub struct TowerRun<'a> {
    /// The tower.
    tower: &'a CardVision,
    /// Where it runs.
    region: Region<'a>,
    /// The order of everything.
    stream: &'a Stream,
    /// The layout of the region.
    space: Space,
    /// The images.
    images: &'a [&'a PreparedImage],
}

impl CardVision {
    /// Loads the kernels and finds the weights, which stay in the pack.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses or the pack cannot be opened again.
    pub fn new((context, pack): (&Context, &Pack)) -> Result<Self> {
        Ok(Self {
            kernels: VisionKernels::load(context)?,
            source: Source::new(pack)?,
        })
    }

    /// How many of the first images run together in `bytes`: as many as fit with their rows in FP32, and at least one, whose
    /// rows may then have to be BF16.
    ///
    /// # Errors
    ///
    /// Fails if the first one does not fit.
    pub fn batch((images, bytes): (&[&PreparedImage], usize)) -> Result<usize> {
        let capacity = Space::capacity((bytes, Rows::Wide));
        let mut patches = 0;
        let count = images
            .iter()
            .take_while(|image| {
                patches += image.grid().patches();
                patches <= capacity
            })
            .count();
        let Some(first) = images.first().map(|image| image.grid().patches()) else {
            return Ok(0);
        };
        Space::format((first, bytes)).ok_or(TowerError::Room(first, bytes))?;
        Ok(count.max(1))
    }

    /// Starts a run over images that fit together. [`TowerRun::finish`] gives their rows.
    ///
    /// # Errors
    ///
    /// Fails if they do not fit or the driver refuses.
    pub fn start<'a>(
        &'a self,
        (region, stream, images): (Region<'a>, &'a Stream, &'a [&'a PreparedImage]),
    ) -> Result<TowerRun<'a>> {
        let base = region.buffer.ptr().offset(region.offset);
        let patches: usize = images.iter().map(|image| image.grid().patches()).sum();
        let format = Space::format((patches, region.bytes))
            .ok_or(TowerError::Room(patches, region.bytes))?;
        let space = Space::at((base, region.bytes, format))?;
        Ok(TowerRun {
            tower: self,
            region,
            stream,
            space,
            images,
        })
    }

    /// Runs images through the tower. Returns the rows of each, BF16 `[tokens, 2048]`, or `None` if the card took longer than
    /// `limit` after everything was queued.
    ///
    /// # Errors
    ///
    /// Fails if an image does not fit, the pack cannot be read or the driver refuses.
    pub fn encode(
        &self,
        (region, stream, (images, limit)): (Region<'_>, &Stream, (&[&PreparedImage], Duration)),
    ) -> Result<Option<Vec<Vec<u16>>>> {
        let run = self.start((region, stream, images))?;
        run.embed()?;
        for block in 0..BLOCKS {
            run.block(block)?;
        }

        run.merge()?;
        run.finish(limit)
    }
}

impl TowerRun<'_> {
    /// The offset of an address in the buffer.
    fn offset(&self, at: DevicePtr) -> usize {
        usize::try_from(at.0 - self.region.buffer.ptr().0).unwrap_or(usize::MAX)
    }

    /// Queues the upload of some weights. They pass through the scratch, so nothing that uses it may follow without order,
    /// which the stream keeps.
    fn load(&self, loads: &[Load]) -> Result<()> {
        let buffer = self.region.buffer;
        let (scratch, room) = self.space.scratch();
        for (name, place) in loads {
            let (weight, rows, cols) = match *place {
                Place::Values(at, values) => {
                    let bytes = self.tower.source.read((name, values))?;
                    self.stream
                        .write((buffer, self.offset(at), bytes.as_slice()))?;
                    continue;
                }
                Place::Matrix { weight, rows, cols } => (weight, rows, cols),
            };
            let shape = weight.shape();
            let padded = (shape.rows as usize, shape.cols as usize);
            let bytes = self.tower.source.read((name, rows * cols))?;
            let bytes = pad((bytes, (rows, cols), padded));
            let row_bytes = padded.1 * 2;
            let step = room / row_bytes / TILE_ROWS * TILE_ROWS;
            for (index, part) in bytes.chunks(step * row_bytes).enumerate() {
                self.stream.write((buffer, self.offset(scratch), part))?;
                let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
                let staged = StagedRows {
                    weight,
                    first_row: count(index * step),
                    rows: count(part.len() / row_bytes),
                    source: scratch,
                };
                self.tower
                    .kernels
                    .dense()
                    .pack_bf16((self.stream, &staged))?;
            }
        }

        Ok(())
    }

    /// The images with their rows in the space.
    fn rows(&self) -> impl Iterator<Item = (&PreparedImage, ImageRows)> {
        self.images.iter().scan(0, |first, image| {
            let grid = image.grid();
            let rows = ImageRows {
                first: *first,
                patches: grid.patches(),
                token_columns: grid.token_sides().1,
            };
            *first += rows.patches;
            Some((*image, rows))
        })
    }

    /// Queues the patch embedding of every image.
    ///
    /// # Errors
    ///
    /// Fails if the pack cannot be read or the driver refuses.
    pub fn embed(&self) -> Result<()> {
        let weights = EmbedWeights::at(self.space.weights())?;
        self.load(&weights.loads())?;
        let buffer = self.region.buffer;
        let scratch = self.offset(self.space.scratch().0);
        for (image, rows) in self.rows() {
            for first in (0..rows.patches).step_by(VisionKernels::EMBED_ROWS) {
                let end = rows.patches.min(first + VisionKernels::EMBED_ROWS);
                let patches = image.patches(first..end);
                let taps = image.taps(first..end);
                self.stream.write((buffer, scratch, patches.as_slice()))?;
                let taps_at = scratch + VisionKernels::taps_at();
                self.stream.write((buffer, taps_at, taps.as_slice()))?;
                let part = (rows.first + first, end - first);
                self.tower
                    .kernels
                    .embed((self.stream, &self.space, &weights, part))?;
            }
        }

        Ok(())
    }

    /// Queues a block over every image.
    ///
    /// # Errors
    ///
    /// Fails if the pack cannot be read or the driver refuses.
    pub fn block(&self, index: usize) -> Result<()> {
        let weights = BlockWeights::at(self.space.weights())?;
        self.load(&weights.loads(index))?;
        // The uploads and the embedding overwrite the scratch, so this is written for every block.
        let at = self.offset(self.space.scratch().0) + VisionKernels::frequencies_at();
        let values = frequencies();
        self.stream
            .write((self.region.buffer, at, values.as_slice()))?;
        for (_, rows) in self.rows() {
            self.tower
                .kernels
                .block((self.stream, &self.space, &weights, rows))?;
        }

        Ok(())
    }

    /// Queues the merger over every image.
    ///
    /// # Errors
    ///
    /// Fails if the pack cannot be read or the driver refuses.
    pub fn merge(&self) -> Result<()> {
        let weights = MergerWeights::at(self.space.merger())?;
        self.load(&weights.loads())?;
        let tokens = self.images.iter().map(|image| image.grid().tokens()).sum();
        Ok(self
            .tower
            .kernels
            .merge((self.stream, &self.space, &weights, tokens))?)
    }

    /// Waits for the card and reads the rows of each image, or returns `None` after `limit`.
    ///
    /// # Errors
    ///
    /// Fails if the driver does.
    pub fn finish(&self, limit: Duration) -> Result<Option<Vec<Vec<u16>>>> {
        let start = std::time::Instant::now();
        while !self.stream.is_idle()? {
            if start.elapsed() > limit {
                return Ok(None);
            }

            std::thread::sleep(Duration::from_micros(200));
        }

        let output = self.offset(self.space.output());
        self.rows()
            .map(|(_, rows)| {
                let first = rows.first / PATCHES_PER_TOKEN;
                let mut values = vec![0u16; rows.patches / PATCHES_PER_TOKEN * HIDDEN];
                let at = output + first * HIDDEN * 2;
                self.region.buffer.read((at, values.as_mut_slice()))?;
                Ok(values)
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    /// Replaces the rows between two blocks, `[patches, 1152]`, for comparing a part with the reference.
    ///
    /// # Errors
    ///
    /// Fails if they do not fit or the driver refuses.
    pub fn set_rows(&self, rows: &[f32]) -> Result<()> {
        self.stream.sync()?;
        let at = self.offset(self.space.rows());
        match self.space.format_of_rows() {
            Rows::Wide => Ok(self.region.buffer.write((at, rows))?),
            Rows::Narrow => {
                let rows: Vec<u16> = rows
                    .iter()
                    .map(|value| gravel_kernels::fixture::f32_to_bf16_bits(*value))
                    .collect();
                Ok(self.region.buffer.write((at, rows.as_slice()))?)
            }
        }
    }

    /// Reads the rows between two blocks.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses.
    pub fn read_rows(&self, values: usize) -> Result<Vec<f32>> {
        self.stream.sync()?;
        let at = self.offset(self.space.rows());
        match self.space.format_of_rows() {
            Rows::Wide => {
                let mut rows = vec![0.0; values];
                self.region.buffer.read((at, rows.as_mut_slice()))?;
                Ok(rows)
            }
            Rows::Narrow => {
                let mut rows = vec![0u16; values];
                self.region.buffer.read((at, rows.as_mut_slice()))?;
                Ok(rows
                    .into_iter()
                    .map(gravel_kernels::fixture::bf16_bits_to_f32)
                    .collect())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::golden::{file, floats};
    use super::super::{ImageFile, PreparedImage};
    use super::*;
    use gravel_kernels::fixture::{bf16_bits_to_f32, f32_to_bf16_bits};
    use gravel_kernels::moe::SLOT_STRIDE;
    use gravel_model::vision::{Tower, WIDTH, normalized, relative_error};
    use gravel_sys::cuda::{Device, init};
    use std::path::Path;

    /// The card, and memory as large as the ring.
    struct Bench {
        /// The order of everything.
        stream: Stream,
        /// The memory.
        buffer: DeviceBuffer,
        /// The tower.
        vision: CardVision,
        /// The pack.
        pack: Pack,
    }

    /// The bytes of the ring.
    const RING: usize = 288 * SLOT_STRIDE;
    /// Bytes before the region, so that an offset that is forgotten shows.
    const BEFORE: usize = 4096;
    /// How long a run may take.
    const LIMIT: Duration = Duration::from_secs(100);

    impl Bench {
        /// Opens the 5070.
        fn open() -> Self {
            init().unwrap();
            let context = Context::new(&Device::get(0).unwrap()).unwrap();
            let path =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/qwen4-35b-a3b.gravel");
            let pack = Pack::open(&path).unwrap();
            let buffer = context.alloc(BEFORE + RING).unwrap();
            // What the ring holds is never zero, so nothing may rely on that.
            buffer
                .write((0, vec![0xffu8; BEFORE + RING].as_slice()))
                .unwrap();
            Self {
                vision: CardVision::new((&context, &pack)).unwrap(),
                stream: context.stream().unwrap(),
                buffer,
                pack,
            }
        }

        /// The region.
        fn region(&self) -> Region<'_> {
            Region {
                buffer: &self.buffer,
                offset: BEFORE,
                bytes: RING,
            }
        }

        /// Runs images together.
        fn encode(&self, images: &[&PreparedImage]) -> Vec<Vec<f32>> {
            self.vision
                .encode((self.region(), &self.stream, (images, LIMIT)))
                .unwrap()
                .unwrap()
                .iter()
                .map(|rows| widen(rows))
                .collect()
        }
    }

    /// Widens BF16.
    fn widen(values: &[u16]) -> Vec<f32> {
        values.iter().map(|bits| bf16_bits_to_f32(*bits)).collect()
    }

    /// A test image.
    fn prepared(name: &str) -> PreparedImage {
        PreparedImage::new(&ImageFile::new(file(name)).unwrap()).unwrap()
    }

    /// Every 4th row, which is what the goldens have.
    fn kept(rows: &[f32]) -> Vec<f32> {
        rows.as_chunks::<HIDDEN>()
            .0
            .iter()
            .step_by(4)
            .flatten()
            .copied()
            .collect()
    }

    mod pad {
        #[test]
        fn fills_columns_and_rows_with_zeros() {
            let padded = super::super::pad((vec![1, 2, 3, 4], (2, 1), (3, 2)));
            assert_eq!(padded, [1, 2, 0, 0, 3, 4, 0, 0, 0, 0, 0, 0]);
            assert_eq!(super::super::pad((vec![1, 2], (1, 1), (1, 1))), [1, 2]);
        }
    }

    /// Each part on the reference's own inputs, so that a part's error is its own, with the rows in either format.
    #[test]
    #[ignore = "needs a GPU and the pack"]
    fn every_part_matches_the_reference_on_the_same_inputs() {
        let bench = Bench::open();
        let image = prepared("small.png");
        let grid = image.grid();
        let tower = Tower::load(&bench.pack).unwrap();
        let images = [&image];
        for format in [Rows::Wide, Rows::Narrow] {
            let mut run = bench
                .vision
                .start((bench.region(), &bench.stream, &images))
                .unwrap();
            assert_eq!(run.space.format_of_rows(), Rows::Wide);
            let base = bench.buffer.ptr().offset(BEFORE);
            run.space = Space::at((base, RING, format)).unwrap();
            // What a narrow row can hold is what both get.
            let given = |rows: Vec<f32>| -> Vec<f32> {
                match format {
                    Rows::Wide => rows,
                    Rows::Narrow => rows
                        .into_iter()
                        .map(|value| bf16_bits_to_f32(f32_to_bf16_bits(value)))
                        .collect(),
                }
            };
            run.embed().unwrap();
            let patches = widen(&image.patches(0..grid.patches()));
            let mut rows = given(tower.embed((&patches, grid)));
            let got = run.read_rows(rows.len()).unwrap();
            let (worst, _) = relative_error((&got, &rows, WIDTH));
            println!("{format:?}: embedding: worst {worst:.1e}");
            assert!(worst < 5e-3);

            // A narrow row is also rounded twice, by up to 2^-9 of each value.
            let rounding = match format {
                Rows::Wide => 0.0,
                Rows::Narrow => 2.0 / 512.0,
            };
            for (index, block) in tower.blocks.iter().enumerate() {
                run.set_rows(&rows).unwrap();
                run.block(index).unwrap();
                let want = block.forward((&rows, grid));
                let got = run.read_rows(rows.len()).unwrap();
                let change = |after: &[f32]| -> Vec<f32> {
                    after.iter().zip(&rows).map(|(a, b)| a - b).collect()
                };
                let (worst, typical) = relative_error((&change(&got), &change(&want), WIDTH));
                let (whole, _) = relative_error((&got, &want, WIDTH));
                // What BF16 operands cost whoever rounds them. The kernels may be off by half as much again.
                let operands = block.forward_with_bf16_operands((&rows, grid));
                let (inherent, _) = relative_error((&operands, &want, WIDTH));
                let limit = 1.5 * inherent + rounding;
                println!(
                    "{format:?}: block {index}: worst {worst:.1e} and typical {typical:.1e} of the change, worst \
                     {whole:.1e} of the row, of which BF16 operands are {inherent:.1e}"
                );
                assert!(whole < limit, "block {index}: {whole:.1e} over {limit:.1e}");
                rows = given(want);
            }

            run.set_rows(&rows).unwrap();
            run.merge().unwrap();
            let got = widen(&run.finish(LIMIT).unwrap().unwrap()[0]);
            let (worst, typical) = relative_error((&got, &tower.merge(&rows), HIDDEN));
            println!("{format:?}: merger: worst {worst:.1e}, typical {typical:.1e}");
            // Its two products have BF16 operands, with 2^-9 of rounding each, and what it adds up may cancel.
            assert!(worst < 8e-3);
        }
    }

    /// The gate: the engine is as close to the official FP32 run as the official BF16 run is. Over all tokens of an image, the typical
    /// error may not be larger than that of the official default, and the worst not larger than the worst of the two official
    /// BF16 runs in the goldens. The limit is only that good because those two disagree: see `tools/golden/README.md`.
    ///
    /// The exact rows of every token come from the reference on the engine's pixels, which is compared with the stored official rows
    /// here too. For the JPEG, that is a comparison of the decoders. They may differ by as much as one level of noise on 40% of the
    /// values makes in the worst of 8 draws: the official tower is that sensitive, and correct decoders may differ by a level.
    #[test]
    #[ignore = "needs a GPU and the pack"]
    fn embeddings_are_as_close_to_the_official_fp32_run_as_the_official_bf16_run() {
        let bench = Bench::open();
        let tower = Tower::load(&bench.pack).unwrap();
        let mut failures = Vec::new();
        for name in ["small.png", "tall.png", "alpha.png", "photo.jpg"] {
            let image = prepared(name);
            let grid = image.grid();
            let patches: Vec<f32> = image
                .levels(0..grid.patches())
                .chunks(256)
                .flat_map(|channel| [channel, channel].concat())
                .map(normalized)
                .collect();
            let exact = tower.forward((&patches, grid));
            let official = floats(&format!("{name}.bf16_error"));
            let limits = (official[0].max(official[2]), official[1]);
            let stored = floats(&format!("{name}.embeddings"));
            let source = relative_error((&kept(&exact), &stored, HIDDEN));
            let own = relative_error((&bench.encode(&[&image])[0], &exact, HIDDEN));
            println!(
                "{name}: worst {:.3}, typical {:.4}; limits {:.3}, {:.4}; the reference is off by {:.1e}, {:.1e}",
                own.0, own.1, limits.0, limits.1, source.0, source.1
            );
            // Only the JPEG's pixels differ from the official ones.
            let source_limits = if name == "photo.jpg" {
                let noise = floats("photo.jpg.noise_error");
                (noise[0], noise[1])
            } else {
                (2e-4, 2e-4)
            };
            for (what, found, limits) in [("card", own, limits), ("source", source, source_limits)]
            {
                if found.0 > limits.0 || found.1 > limits.1 {
                    failures.push(format!("{name}: {what} {found:?} over {limits:?}"));
                }
            }
        }

        assert!(failures.is_empty(), "{failures:?}");
    }

    #[test]
    #[ignore = "needs a GPU and the pack"]
    fn images_that_run_together_do_not_see_each_other() {
        let bench = Bench::open();
        let images = ["small.png", "tall.png", "photo.jpg"].map(prepared);
        let together = bench.encode(&images.each_ref());
        for (image, rows) in images.iter().zip(&together) {
            assert_eq!(&bench.encode(&[image])[0], rows);
        }
    }

    /// The largest image fits the ring, gives finite rows and does not touch what is before the region.
    #[test]
    #[ignore = "needs a GPU and the pack"]
    fn the_largest_image_runs() {
        let bench = Bench::open();
        let pixels: Vec<u8> = (0..4096usize * 4096 * 3)
            .map(|at| u8::try_from(at / 7 % 251).unwrap())
            .collect();
        let mut file = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_raw(4096, 4096, pixels)
            .unwrap()
            .write_to(&mut file, image::ImageFormat::Png)
            .unwrap();
        let image = PreparedImage::new(&ImageFile::new(file.into_inner()).unwrap()).unwrap();
        assert_eq!(image.grid().tokens(), 16_384);
        let start = std::time::Instant::now();
        let rows = bench.encode(&[&image]);
        println!("16,384 tokens took {:.1} s", start.elapsed().as_secs_f64());
        assert!(rows[0].iter().all(|value| value.is_finite()));
        let mut before = vec![0u8; BEFORE];
        bench.buffer.read((0, before.as_mut_slice())).unwrap();
        assert!(before.iter().all(|byte| *byte == 0xff));
    }
}
