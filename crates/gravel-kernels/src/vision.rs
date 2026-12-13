//! The vision tower: 27 blocks over the patches of some images, then the merger. See `docs/spec/vision.md`.
//!
//! Everything works on addresses that the caller owns, because the tower does not stay on the card: it borrows memory for
//! as long as it runs, one block's weights at a time. [`Space::bytes`] says how much.
//!
//! # Rounding
//!
//! The operands of every product are BF16. A linear layer's bias, its activation and the residual are added in FP32, and the
//! sums of attention are rounded only once divided by the softmax's total.
//!
//! The rows between blocks are FP32 if the memory is enough for that ([`Rows::Wide`]). Rounding them to BF16 54 times, as the
//! official BF16 run does, causes most of that run's error, which is 2% for a typical token and over 10% for the worst. Only the
//! largest images have to do that too.

use crate::dense::{
    Activations, DenseKernels, Linear, LinearShape, MAX_TOKENS, Output, Product, WeightFormat,
};
use crate::params::vision::{
    VisionAttendParams, VisionEmbedParams, VisionFinishParams, VisionNormParams,
    VisionPrepareParams, VisionTap,
};
use crate::{KernelError, Result, TILE_ROWS, WARP};
use gravel_sys::cuda::{Context, DevicePtr, Dims, Function, Module, Stream};

/// The kernels.
const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vision.cubin"));
/// Width of the tower.
pub const WIDTH: usize = 1152;
/// Values of a patch.
pub const PATCH_VALUES: usize = 1536;
/// Width of the hidden layer.
pub const MLP: usize = 4304;
/// The same as a multiple of 32, which a linear layer's inputs have to be. The rest is zeros.
pub const PADDED_MLP: usize = 4320;
/// Width of the merger's hidden layer.
pub const MERGED: usize = 4608;
/// Width of a row of the text model.
const HIDDEN: usize = 2048;
/// Learned positions.
pub const LEARNED: usize = 2304;
/// Patches of a token.
pub const PATCHES_PER_TOKEN: usize = 4;
/// Keys of a group.
const GROUP: usize = 16;
/// Attention heads.
const HEADS: usize = 16;
/// Queries of one block of `vision_attend`.
const QUERIES: usize = 32;
/// Patches that the tower embeds or attends for at once.
const ATTEND_ROWS: usize = MAX_TOKENS as usize;
/// Patches whose hidden layer runs at once.
const MLP_ROWS: usize = 512;
/// Tokens that are merged at once.
const MERGE_ROWS: usize = 512;
/// Bytes of the inverse frequencies, rounded up to the alignment of everything here.
const FREQUENCY_BYTES: usize = 128;
/// Bytes of the taps of the patches that are embedded at once.
const TAP_BYTES: usize = ATTEND_ROWS * 4 * size_of::<VisionTap>();

/// A linear layer with a bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Affine {
    /// The weight.
    pub weight: Linear,
    /// The BF16 bias.
    pub bias: DevicePtr,
    /// Values of the bias. Rows of the weight after them are padding.
    pub biased: usize,
}

/// A layer norm's BF16 weight and bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Norm {
    /// The weight.
    pub weight: DevicePtr,
    /// The bias.
    pub bias: DevicePtr,
}

/// Hands out parts of a region.
struct Parts(DevicePtr);

impl Parts {
    /// The next `bytes`, which are a multiple of 16.
    fn take(&mut self, bytes: usize) -> DevicePtr {
        let at = self.0;
        self.0 = at.offset(bytes.next_multiple_of(16));
        at
    }

    /// The next linear layer, its bias after its weight.
    fn affine(&mut self, (rows, cols, biased): (usize, usize, usize)) -> Result<Affine> {
        let shape = shape((rows, cols))?;
        Ok(Affine {
            weight: Linear::at((
                self.take(shape.device_bytes(WeightFormat::Bf16)),
                shape,
                WeightFormat::Bf16,
            ))?,
            bias: self.take(biased * 2),
            biased,
        })
    }

    /// The next layer norm.
    fn norm(&mut self) -> Norm {
        Norm {
            weight: self.take(WIDTH * 2),
            bias: self.take(WIDTH * 2),
        }
    }
}

/// Where a tensor of the checkpoint goes.
#[derive(Clone, Copy, Debug)]
pub enum Place {
    /// Rows of a weight, from `first_row`. The tensor has `rows` rows of `cols` values, and whatever the weight has beyond
    /// them is zero.
    Matrix {
        /// The weight.
        weight: Linear,
        /// The tensor's rows.
        rows: usize,
        /// The tensor's columns.
        cols: usize,
    },
    /// A plain array of BF16 values.
    Values(DevicePtr, usize),
}

/// A tensor and where it goes. The name is the checkpoint's, without the prefix.
pub type Load = (String, Place);

/// The loads of a linear layer.
fn affine_loads((name, affine, cols): (&str, Affine, usize)) -> [Load; 2] {
    let matrix = Place::Matrix {
        weight: affine.weight,
        rows: affine.biased,
        cols,
    };
    [
        (format!("{name}.weight"), matrix),
        (
            format!("{name}.bias"),
            Place::Values(affine.bias, affine.biased),
        ),
    ]
}

/// The loads of a norm.
fn norm_loads((name, norm): (&str, Norm)) -> [Load; 2] {
    [
        (format!("{name}.weight"), Place::Values(norm.weight, WIDTH)),
        (format!("{name}.bias"), Place::Values(norm.bias, WIDTH)),
    ]
}

/// The weights of one block.
#[derive(Clone, Copy, Debug)]
pub struct BlockWeights {
    /// Before attention.
    norm1: Norm,
    /// Queries, keys and values, `[3456, 1152]`.
    qkv: Affine,
    /// The output projection.
    proj: Affine,
    /// Before the hidden layer.
    norm2: Norm,
    /// Into the hidden layer, `[4320, 1152]`.
    fc1: Affine,
    /// Out of it, `[1152, 4320]`.
    fc2: Affine,
}

impl BlockWeights {
    /// Lays a block out at `base`, which is aligned to 16 bytes.
    ///
    /// # Errors
    ///
    /// Fails on an unaligned address.
    pub fn at(base: DevicePtr) -> Result<Self> {
        let mut parts = Parts(base);
        Ok(Self {
            norm1: parts.norm(),
            qkv: parts.affine((3 * WIDTH, WIDTH, 3 * WIDTH))?,
            proj: parts.affine((WIDTH, WIDTH, WIDTH))?,
            norm2: parts.norm(),
            fc1: parts.affine((PADDED_MLP, WIDTH, MLP))?,
            fc2: parts.affine((WIDTH, PADDED_MLP, WIDTH))?,
        })
    }

    /// Bytes of a block.
    #[must_use]
    pub const fn bytes() -> usize {
        let matrices = 3 * WIDTH * WIDTH + WIDTH * WIDTH + PADDED_MLP * WIDTH + WIDTH * PADDED_MLP;
        // Every bias and norm is a multiple of 16 bytes.
        let values = 4 * WIDTH + 3 * WIDTH + WIDTH + MLP + WIDTH;
        (matrices + values) * 2
    }

    /// Its tensors and where they go.
    #[must_use]
    pub fn loads(&self, index: usize) -> Vec<Load> {
        let name = |suffix: &str| format!("blocks.{index}.{suffix}");
        [
            norm_loads((&name("norm1"), self.norm1)),
            affine_loads((&name("attn.qkv"), self.qkv, WIDTH)),
            affine_loads((&name("attn.proj"), self.proj, WIDTH)),
            norm_loads((&name("norm2"), self.norm2)),
            affine_loads((&name("mlp.linear_fc1"), self.fc1, WIDTH)),
            affine_loads((&name("mlp.linear_fc2"), self.fc2, MLP)),
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}

/// The weights before the first block. They fit where a block's do.
#[derive(Clone, Copy, Debug)]
pub struct EmbedWeights {
    /// The patch embedding.
    patch: Affine,
    /// The learned positions.
    learned: DevicePtr,
}

impl EmbedWeights {
    /// Lays them out at `base`.
    ///
    /// # Errors
    ///
    /// Fails on an unaligned address.
    pub fn at(base: DevicePtr) -> Result<Self> {
        let mut parts = Parts(base);
        Ok(Self {
            patch: parts.affine((WIDTH, PATCH_VALUES, WIDTH))?,
            learned: parts.take(LEARNED * WIDTH * 2),
        })
    }

    /// Their tensors and where they go.
    #[must_use]
    pub fn loads(&self) -> Vec<Load> {
        let mut loads = affine_loads(("patch_embed.proj", self.patch, PATCH_VALUES)).to_vec();
        loads.push((
            "pos_embed.weight".to_owned(),
            Place::Values(self.learned, LEARNED * WIDTH),
        ));
        loads
    }
}

/// The weights after the last block.
#[derive(Clone, Copy, Debug)]
pub struct MergerWeights {
    /// Over the patches.
    norm: Norm,
    /// Into the hidden layer.
    fc1: Affine,
    /// Out of it.
    fc2: Affine,
}

impl MergerWeights {
    /// Lays them out at `base`.
    ///
    /// # Errors
    ///
    /// Fails on an unaligned address.
    pub fn at(base: DevicePtr) -> Result<Self> {
        let mut parts = Parts(base);
        Ok(Self {
            norm: parts.norm(),
            fc1: parts.affine((MERGED, MERGED, MERGED))?,
            fc2: parts.affine((HIDDEN, MERGED, HIDDEN))?,
        })
    }

    /// Bytes of the merger.
    #[must_use]
    pub const fn bytes() -> usize {
        (2 * WIDTH + MERGED * MERGED + MERGED + HIDDEN * MERGED + HIDDEN) * 2
    }

    /// Their tensors and where they go.
    #[must_use]
    pub fn loads(&self) -> Vec<Load> {
        [
            norm_loads(("merger.norm", self.norm)),
            affine_loads(("merger.linear_fc1", self.fc1, MERGED)),
            affine_loads(("merger.linear_fc2", self.fc2, MERGED)),
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}

/// The patches of one image, a part of the rows that are in flight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageRows {
    /// Its first row.
    pub first: usize,
    /// Its patches.
    pub patches: usize,
    /// Tokens in a row of the image.
    pub token_columns: usize,
}

/// How the rows between blocks are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    /// FP32.
    Wide,
    /// BF16, for images that do not fit otherwise.
    Narrow,
}

impl Rows {
    /// Bytes of one patch's row.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            Self::Wide => WIDTH * 4,
            Self::Narrow => WIDTH * 2,
        }
    }

    /// Bytes for each patch: its row, its keys and its values.
    const fn per_patch(self) -> usize {
        self.bytes() + 2 * WIDTH * 2
    }

    /// As the kernels have it.
    const fn flag(self) -> u32 {
        matches!(self, Self::Wide) as u32
    }
}

/// The memory that the tower works in, in order: the weights of a block, scratch, the rows of every patch, then keys and
/// values of one image. The merger's weights and its output take the place of what is no longer needed.
#[derive(Clone, Copy, Debug)]
pub struct Space {
    /// The start.
    base: DevicePtr,
    /// Patches it has room for.
    patches: usize,
    /// How their rows are stored.
    format: Rows,
}

impl Space {
    /// Bytes of the scratch: what the widest step needs, which is the merger's.
    const SCRATCH: usize = MERGE_ROWS * (PATCHES_PER_TOKEN * WIDTH * 2 + MERGED * 4 + MERGED * 2)
        + FREQUENCY_BYTES
        + TAP_BYTES;
    /// Bytes before the rows.
    const FIXED: usize = BlockWeights::bytes() + Self::SCRATCH;
    /// The fewest patches that leave room for the merger and its output after the last block.
    const FEWEST: usize =
        MergerWeights::bytes().div_ceil(2 * WIDTH * 2 - HIDDEN * 2 / PATCHES_PER_TOKEN);

    /// Bytes for a number of patches, at least some 17,000 of them.
    #[must_use]
    pub const fn bytes((patches, format): (usize, Rows)) -> usize {
        let patches = if patches < Self::FEWEST {
            Self::FEWEST
        } else {
            patches
        };
        Self::FIXED + patches.next_multiple_of(GROUP) * format.per_patch()
    }

    /// The patches that fit in `bytes`, in all images that run together.
    #[must_use]
    pub const fn capacity((bytes, format): (usize, Rows)) -> usize {
        let patches = bytes.saturating_sub(Self::FIXED) / format.per_patch() / GROUP * GROUP;
        if patches < Self::FEWEST { 0 } else { patches }
    }

    /// The best format in which this many patches fit in `bytes`, if there is one.
    #[must_use]
    pub fn format((patches, bytes): (usize, usize)) -> Option<Rows> {
        [Rows::Wide, Rows::Narrow]
            .into_iter()
            .find(|format| Self::capacity((bytes, *format)) >= patches.max(1))
    }

    /// Lays the memory out at `base`, with room for `bytes`.
    ///
    /// # Errors
    ///
    /// Fails if that is not enough to run anything.
    pub fn at((base, bytes, format): (DevicePtr, usize, Rows)) -> Result<Self> {
        match Self::capacity((bytes, format)) {
            0 => Err(invalid(format!(
                "the tower needs {} B and has {bytes}",
                Self::bytes((0, format))
            ))),
            patches => Ok(Self {
                base,
                patches,
                format,
            }),
        }
    }

    /// Where the row of a patch is.
    fn row(&self, patch: usize) -> DevicePtr {
        self.rows().offset(patch * self.format.bytes())
    }

    /// Patches it has room for.
    #[must_use]
    pub const fn patches(&self) -> usize {
        self.patches
    }

    /// How the rows are stored.
    #[must_use]
    pub const fn format_of_rows(&self) -> Rows {
        self.format
    }

    /// Where a block's weights go, or those before the first.
    #[must_use]
    pub const fn weights(&self) -> DevicePtr {
        self.base
    }

    /// Scratch, free between steps, and how many bytes of it there are.
    #[must_use]
    pub fn scratch(&self) -> (DevicePtr, usize) {
        (self.base.offset(BlockWeights::bytes()), Self::SCRATCH)
    }

    /// The rows of every patch, `[patches, 1152]` in the space's format.
    #[must_use]
    pub fn rows(&self) -> DevicePtr {
        self.base.offset(Self::FIXED)
    }

    /// The keys of one image.
    fn keys(&self) -> DevicePtr {
        self.row(self.patches)
    }

    /// The values of one image.
    fn values(&self) -> DevicePtr {
        self.keys().offset(self.patches * WIDTH * 2)
    }

    /// Where the merger's weights go, in the place of keys and values.
    #[must_use]
    pub fn merger(&self) -> DevicePtr {
        self.keys()
    }

    /// The merger's output, BF16 `[tokens, 2048]`.
    #[must_use]
    pub fn output(&self) -> DevicePtr {
        self.keys()
            .offset(MergerWeights::bytes().next_multiple_of(16))
    }
}

/// What follows a linear layer. The numbers are `vision.cu`'s.
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
enum Finish {
    /// Only the bias.
    Plain = 0,
    /// The tanh approximation of GELU.
    GeluTanh = 1,
    /// GELU.
    GeluExact = 2,
    /// The residual, from the output.
    Residual = 3,
}

/// A linear layer and what follows it.
#[derive(Clone, Copy, Debug)]
struct Step {
    /// The layer.
    affine: Affine,
    /// BF16 input.
    inputs: DevicePtr,
    /// FP32 scratch, `[rows, outputs]`.
    sums: DevicePtr,
    /// BF16 output.
    outputs: DevicePtr,
    /// What follows.
    finish: Finish,
    /// How a residual is stored.
    residual: Rows,
    /// Rows.
    rows: usize,
}

/// The kernels of the family, loaded on one context.
#[derive(Clone, Debug)]
pub struct VisionKernels {
    /// The linear layers.
    dense: DenseKernels,
    /// `vision_embed`.
    embed: Function,
    /// `vision_norm`.
    norm: Function,
    /// `vision_finish`.
    finish: Function,
    /// `vision_prepare`.
    prepare: Function,
    /// `vision_attend`.
    attend: Function,
}

/// Builds an error of this family.
fn invalid(reason: String) -> KernelError {
    KernelError::Invalid {
        kernel: "vision",
        reason,
    }
}

/// Converts a count.
fn small(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| invalid(format!("{value} does not fit 32 bits")))
}

/// The shape of a weight.
fn shape((rows, cols): (usize, usize)) -> Result<LinearShape> {
    Ok(LinearShape {
        rows: small(rows)?,
        cols: small(cols)?,
    })
}

/// One warp per block.
fn warps(blocks: usize) -> Result<Dims> {
    Ok(Dims {
        blocks: small(blocks)?,
        threads: WARP,
        shared_bytes: 0,
    })
}

/// Splits rows into parts: the first row and the count of each.
fn parts((rows, size): (usize, usize)) -> impl Iterator<Item = (usize, usize)> {
    (0..rows)
        .step_by(size)
        .map(move |first| (first, size.min(rows - first)))
}

/// The inverse frequencies of one axis, `10000^(-2i / 36)`.
#[expect(clippy::cast_precision_loss, reason = "indices are below 36")]
#[must_use]
pub fn frequencies() -> [f32; 18] {
    std::array::from_fn(|index| 1.0 / 1e4f32.powf((2 * index) as f32 / 36.0))
}

impl VisionKernels {
    /// Loads the kernels on `context`.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects an image or a kernel is missing.
    pub fn load(context: &Context) -> Result<Self> {
        let module = Module::load(context, IMAGE)?;
        Ok(Self {
            dense: DenseKernels::load(context)?,
            embed: module.function("vision_embed")?,
            norm: module.function("vision_norm")?,
            finish: module.function("vision_finish")?,
            prepare: module.function("vision_prepare")?,
            attend: module.function("vision_attend")?,
        })
    }

    /// Every kernel with the size of its Rust parameter struct, to check against the compiled images.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        vec![
            (&self.embed, size_of::<VisionEmbedParams>()),
            (&self.norm, size_of::<VisionNormParams>()),
            (&self.finish, size_of::<VisionFinishParams>()),
            (&self.prepare, size_of::<VisionPrepareParams>()),
            (&self.attend, size_of::<VisionAttendParams>()),
        ]
    }

    /// The linear layers, which also build weights.
    #[must_use]
    pub fn dense(&self) -> &DenseKernels {
        &self.dense
    }

    /// Queues a linear layer's product into FP32 sums.
    fn product(
        &self,
        (stream, weight, inputs, sums, rows): (&Stream, Linear, DevicePtr, DevicePtr, usize),
    ) -> Result<()> {
        self.dense.product((
            stream,
            &Product {
                weight,
                inputs: Activations::Bf16(inputs),
                output: Output::F32(sums),
                tokens: small(rows)?,
            },
        ))
    }

    /// Queues a linear layer and what follows it.
    fn step(&self, (stream, step): (&Stream, &Step)) -> Result<()> {
        let Step { affine, rows, .. } = *step;
        self.product((stream, affine.weight, step.inputs, step.sums, rows))?;
        let params = VisionFinishParams {
            sums: step.sums.0,
            bias: affine.bias.0,
            outputs: step.outputs.0,
            width: affine.weight.shape().rows,
            biased: small(affine.biased)?,
            kind: step.finish as u32,
            wide: step.residual.flag(),
        };
        Ok(stream.launch((&self.finish, warps(rows)?, &params))?)
    }

    /// Queues a layer norm.
    fn normalize(
        &self,
        (stream, norm, (inputs, format), (outputs, rows)): (
            &Stream,
            Norm,
            (DevicePtr, Rows),
            (DevicePtr, usize),
        ),
    ) -> Result<()> {
        let params = VisionNormParams {
            inputs: inputs.0,
            weight: norm.weight.0,
            bias: norm.bias.0,
            outputs: outputs.0,
            wide: format.flag(),
            reserved: 0,
        };
        Ok(stream.launch((&self.norm, warps(rows)?, &params))?)
    }

    /// Queues the embedding of up to [`Self::EMBED_ROWS`] patches. Their values must already be at the start of the
    /// scratch, BF16 `[rows, 1536]`, and their taps at [`Self::taps_at`].
    ///
    /// # Errors
    ///
    /// Fails if the rows do not fit the space or the driver refuses.
    pub fn embed(
        &self,
        (stream, space, weights, (first, rows)): (&Stream, &Space, &EmbedWeights, (usize, usize)),
    ) -> Result<()> {
        if rows == 0 || rows > ATTEND_ROWS || first + rows > space.patches {
            return Err(invalid(format!(
                "{rows} patches after {first} do not fit a space for {}",
                space.patches
            )));
        }

        let (scratch, _) = space.scratch();
        let sums = scratch.offset(ATTEND_ROWS * PATCH_VALUES * 2);
        self.product((stream, weights.patch.weight, scratch, sums, rows))?;
        let params = VisionEmbedParams {
            sums: sums.0,
            bias: weights.patch.bias.0,
            learned: weights.learned.0,
            taps: scratch.offset(Self::taps_at()).0,
            rows_out: space.row(first).0,
            wide: space.format.flag(),
            reserved: 0,
        };
        Ok(stream.launch((&self.embed, warps(rows)?, &params))?)
    }

    /// The most patches of one [`Self::embed`].
    pub const EMBED_ROWS: usize = ATTEND_ROWS;

    /// Where in the scratch the taps go.
    #[must_use]
    pub const fn taps_at() -> usize {
        Space::SCRATCH - TAP_BYTES
    }

    /// Where in the scratch [`frequencies`] go. They have to be there while blocks run.
    #[must_use]
    pub const fn frequencies_at() -> usize {
        Space::SCRATCH - TAP_BYTES - FREQUENCY_BYTES
    }

    /// Queues a block over one image, in place.
    ///
    /// # Errors
    ///
    /// Fails if the image does not fit the space or the driver refuses.
    pub fn block(
        &self,
        (stream, space, weights, image): (&Stream, &Space, &BlockWeights, ImageRows),
    ) -> Result<()> {
        let end = image.first + image.patches;
        if image.patches == 0 || image.token_columns == 0 || end > space.patches {
            return Err(invalid(format!(
                "{} patches after {} do not fit a space for {}",
                image.patches, image.first, space.patches
            )));
        }

        for part in parts((image.patches, ATTEND_ROWS)) {
            self.store_keys((stream, space, weights, (image, part)))?;
        }

        // The keys and values are complete, so that each part's rows can now change.
        for part in parts((image.patches, ATTEND_ROWS)) {
            self.attend_part((stream, space, weights, (image, part)))?;
        }

        for (first, rows) in parts((image.patches, MLP_ROWS)) {
            let at = space.row(image.first + first);
            let (normed, _) = space.scratch();
            let hidden = normed.offset(MLP_ROWS * WIDTH * 2);
            let sums = hidden.offset(MLP_ROWS * PADDED_MLP * 2);
            self.normalize((stream, weights.norm2, (at, space.format), (normed, rows)))?;
            self.step((
                stream,
                &Step {
                    affine: weights.fc1,
                    inputs: normed,
                    sums,
                    outputs: hidden,
                    finish: Finish::GeluTanh,
                    residual: space.format,
                    rows,
                },
            ))?;
            self.step((
                stream,
                &Step {
                    affine: weights.fc2,
                    inputs: hidden,
                    sums,
                    outputs: at,
                    finish: Finish::Residual,
                    residual: space.format,
                    rows,
                },
            ))?;
        }

        Ok(())
    }

    /// The rows of the stacked projection from `first`, as a layer of their own.
    fn slice((qkv, first, rows): (Affine, usize, usize)) -> Result<Affine> {
        let shape = shape((rows, WIDTH))?;
        debug_assert!(first.is_multiple_of(TILE_ROWS as usize));
        Ok(Affine {
            weight: Linear::at((
                qkv.weight.tiles().offset(first * WIDTH * 2),
                shape,
                WeightFormat::Bf16,
            ))?,
            bias: qkv.bias.offset(first * 2),
            biased: rows,
        })
    }

    /// What every launch of `vision_prepare` shares.
    fn prepared(
        (space, affine, (image, first)): (&Space, Affine, (ImageRows, usize)),
    ) -> Result<VisionPrepareParams> {
        let (scratch, _) = space.scratch();
        Ok(VisionPrepareParams {
            sums: 0,
            bias: affine.bias.0,
            frequencies: scratch.offset(Self::frequencies_at()).0,
            rotated: 0,
            values: 0,
            first: small(first)?,
            patches: small(image.patches)?,
            stride: small(image.patches.next_multiple_of(GROUP))?,
            token_columns: small(image.token_columns)?,
            width: affine.weight.shape().rows,
            reserved: 0,
        })
    }

    /// Queues the keys and values of a part of an image.
    fn store_keys(
        &self,
        (stream, space, weights, (image, (first, rows))): (
            &Stream,
            &Space,
            &BlockWeights,
            (ImageRows, (usize, usize)),
        ),
    ) -> Result<()> {
        let at = space.row(image.first + first);
        let (normed, _) = space.scratch();
        let sums = normed.offset(ATTEND_ROWS * WIDTH * 2);
        let affine = Self::slice((weights.qkv, WIDTH, 2 * WIDTH))?;
        self.normalize((stream, weights.norm1, (at, space.format), (normed, rows)))?;
        self.product((stream, affine.weight, normed, sums, rows))?;
        let params = VisionPrepareParams {
            sums: sums.0,
            rotated: space.keys().0,
            values: space.values().0,
            ..Self::prepared((space, affine, (image, first)))?
        };
        // The last part also fills its last group.
        let blocks = rows.next_multiple_of(GROUP);
        Ok(stream.launch((&self.prepare, warps(blocks)?, &params))?)
    }

    /// Queues the attention of a part of an image and its residual.
    fn attend_part(
        &self,
        (stream, space, weights, (image, (first, rows))): (
            &Stream,
            &Space,
            &BlockWeights,
            (ImageRows, (usize, usize)),
        ),
    ) -> Result<()> {
        let at = space.row(image.first + first);
        let (normed, _) = space.scratch();
        let queries = normed.offset(ATTEND_ROWS * WIDTH * 2);
        let attended = queries.offset(ATTEND_ROWS * WIDTH * 2);
        let sums = attended.offset(ATTEND_ROWS * WIDTH * 2);
        let affine = Self::slice((weights.qkv, 0, WIDTH))?;
        self.normalize((stream, weights.norm1, (at, space.format), (normed, rows)))?;
        self.product((stream, affine.weight, normed, sums, rows))?;
        let prepared = VisionPrepareParams {
            sums: sums.0,
            rotated: queries.0,
            ..Self::prepared((space, affine, (image, first)))?
        };
        stream.launch((&self.prepare, warps(rows)?, &prepared))?;
        let attend = VisionAttendParams {
            queries: queries.0,
            keys: space.keys().0,
            values: space.values().0,
            attended: attended.0,
            rows: small(rows)?,
            patches: prepared.patches,
            stride: prepared.stride,
            reserved: 0,
        };
        let blocks = rows.div_ceil(QUERIES) * HEADS;
        stream.launch((&self.attend, warps(blocks)?, &attend))?;
        self.step((
            stream,
            &Step {
                affine: weights.proj,
                inputs: attended,
                sums,
                outputs: at,
                finish: Finish::Residual,
                residual: space.format,
                rows,
            },
        ))
    }

    /// Queues the merger over the first `tokens` tokens of the space, into [`Space::output`]. Its weights have taken the
    /// place of the keys.
    ///
    /// # Errors
    ///
    /// Fails if the tokens do not fit the space or the driver refuses.
    pub fn merge(
        &self,
        (stream, space, weights, tokens): (&Stream, &Space, &MergerWeights, usize),
    ) -> Result<()> {
        if tokens * PATCHES_PER_TOKEN > space.patches {
            return Err(invalid(format!(
                "{tokens} tokens do not fit a space for {} patches",
                space.patches
            )));
        }

        for (first, rows) in parts((tokens, MERGE_ROWS)) {
            let patches = rows * PATCHES_PER_TOKEN;
            let at = space.row(first * PATCHES_PER_TOKEN);
            let (normed, _) = space.scratch();
            let hidden = normed.offset(MERGE_ROWS * MERGED * 2);
            let sums = hidden.offset(MERGE_ROWS * MERGED * 2);
            self.normalize((stream, weights.norm, (at, space.format), (normed, patches)))?;
            self.step((
                stream,
                &Step {
                    affine: weights.fc1,
                    inputs: normed,
                    sums,
                    outputs: hidden,
                    finish: Finish::GeluExact,
                    residual: space.format,
                    rows,
                },
            ))?;
            self.step((
                stream,
                &Step {
                    affine: weights.fc2,
                    inputs: hidden,
                    sums,
                    outputs: space.output().offset(first * HIDDEN * 2),
                    finish: Finish::Plain,
                    residual: space.format,
                    rows,
                },
            ))?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod space {
        use super::*;

        /// The end of a part.
        fn end((from, bytes): (DevicePtr, usize)) -> u64 {
            from.offset(bytes).0
        }

        #[test]
        fn a_ring_of_288_slots_holds_the_largest_image() {
            let ring = 288 * crate::moe::SLOT_STRIDE;
            assert!(Space::bytes((65_536, Rows::Narrow)) <= ring);
            assert_eq!(Space::format((65_536, ring)), Some(Rows::Narrow));
            // 12,000 tokens, a picture of 12 million pixels.
            assert_eq!(Space::format((48_000, ring)), Some(Rows::Wide));
            assert_eq!(Space::format((70_000, ring)), None);
        }

        #[test]
        fn capacity_is_what_bytes_asks_for() {
            for format in [Rows::Wide, Rows::Narrow] {
                let capacity = |bytes| Space::capacity((bytes, format));
                for patches in [0, 20_000, 65_536] {
                    let bytes = Space::bytes((patches, format));
                    assert!(capacity(bytes) >= patches.max(1));
                    assert!(capacity(bytes - 1) < capacity(bytes));
                }

                assert_eq!(capacity(1 << 20), 0);
            }
        }

        #[test]
        fn nothing_reaches_past_the_end() {
            for format in [Rows::Wide, Rows::Narrow] {
                let bytes = Space::bytes((0, format));
                let space = Space::at((DevicePtr(4096), bytes, format)).unwrap();
                let limit = 4096 + bytes as u64;
                let output = space.patches() / PATCHES_PER_TOKEN * HIDDEN * 2;
                assert!(end((space.output(), output)) <= limit);
                assert!(end((space.values(), space.patches() * WIDTH * 2)) <= limit);
                assert_eq!(
                    end((space.rows(), space.patches() * format.bytes())),
                    space.keys().0
                );
                assert!(Space::at((DevicePtr(4096), 1 << 20, format)).is_err());
            }
        }

        #[test]
        fn the_scratch_holds_every_step() {
            let free = VisionKernels::frequencies_at();
            let embed = ATTEND_ROWS * (PATCH_VALUES * 2 + WIDTH * 4);
            let keys = ATTEND_ROWS * (WIDTH * 2 + 2 * WIDTH * 4);
            let attend = ATTEND_ROWS * (3 * WIDTH * 2 + WIDTH * 4);
            let hidden = MLP_ROWS * (WIDTH * 2 + PADDED_MLP * 2 + PADDED_MLP * 4);
            let merge = MERGE_ROWS * (MERGED * 2 + MERGED * 2 + MERGED * 4);
            for step in [embed, keys, attend, hidden, merge] {
                assert!(step <= free, "{step} of {free}");
            }
        }
    }

    mod bytes {
        use super::*;

        /// The end of the last of some loads.
        fn last_byte(loads: &[Load]) -> u64 {
            loads
                .iter()
                .map(|(_, place)| match place {
                    Place::Values(at, values) => at.offset(values * 2).0,
                    Place::Matrix { weight, .. } => {
                        let bytes = weight.shape().device_bytes(WeightFormat::Bf16);
                        weight.tiles().offset(bytes).0
                    }
                })
                .max()
                .unwrap()
        }

        #[test]
        fn matches_the_layouts() {
            let base = DevicePtr(4096);
            let block = BlockWeights::at(base).unwrap().loads(0);
            assert_eq!(last_byte(&block), 4096 + BlockWeights::bytes() as u64);
            let merger = MergerWeights::at(base).unwrap().loads();
            assert_eq!(last_byte(&merger), 4096 + MergerWeights::bytes() as u64);
            let embed = EmbedWeights::at(base).unwrap().loads();
            assert!(last_byte(&embed) <= 4096 + BlockWeights::bytes() as u64);
        }

        #[test]
        fn names_every_tensor_of_the_tower() {
            let base = DevicePtr(4096);
            let blocks = BlockWeights::at(base).unwrap();
            let count = (0..27)
                .map(|index| blocks.loads(index).len())
                .sum::<usize>()
                + MergerWeights::at(base).unwrap().loads().len()
                + EmbedWeights::at(base).unwrap().loads().len();
            assert_eq!(count, 333);
        }
    }
}
