//! Wide-tile linear layers for prompt passes. See `docs/spec/prompt-path.md`, "Wide-tile dense products".
//!
//! The kernels of [`crate::dense`], [`crate::hyper`] and the shared expert of [`crate::moe`] compute 16 rows for 8 tokens
//! a block, so a prompt chunk of 512 rows reads each tile of weights 64 times. These compute up to 256 rows for up to
//! 256 tokens a block from shared memory, over the same weights, with the same bits: each output is summed in the
//! same chains of columns, added in the same order, and finished with the same arithmetic. Decode windows keep the
//! narrow kernels.

use crate::dense::{
    Activations, LinearShape, MAX_TOKENS, Output, Product, WeightFormat, share_columns,
};
use crate::params::dense::DenseWideParams;
use crate::params::hyper::HyperReadParams;
use crate::params::moe::MoeParams;
use crate::{KernelError, Result};
use gravel_sys::cuda::{Context, DevicePtr, Dims, Function, Stream};

/// The wide-tile kernels.
pub static DENSE_WIDE_IMAGE: &crate::arch::KernelImage = &crate::arch::DENSE_WIDE;

/// The name errors carry.
const FAMILY: &str = "dense_wide";
/// Columns of one stage of a block's ring, `WIDE_STEP`.
const STEP: u32 = 32;
/// Stages of the ring, `WIDE_STAGES`.
const STAGES: u32 = 4;
/// Rows of a warp's share of a block.
const WARP_ROWS: u32 = 64;
/// Tokens of a warp's share of a block.
const WARP_TOKENS: u32 = 32;
/// Rows of a tile of the weight layout.
const TILE_ROWS: u32 = 16;
/// Warps of a split block, `SPLIT_WARPS`.
const SPLIT_WARPS: u32 = 8;
/// Columns that a split block's warps load together, `SPLIT_AHEAD` tensor core steps.
const SPLIT_STEP: u32 = 64;
/// Shared memory a block may use without asking for more.
const DEFAULT_SHARED: u32 = 48 << 10;
/// Values of one token's streams.
const STREAM_WIDTH: u32 = 8192;
/// Values of one stream.
const HIDDEN: u32 = 2048;
/// Streams.
const STREAMS: u32 = 4;
/// Outputs of a hyper-connection's `down` before the injection rows, and the columns of its `up`.
const RANK: u32 = 256;
/// Columns a warp of `hyper_down` sums, `HYPER_WIDTH / HYPER_DOWN_WARPS` in `hyper.cu`.
const HYPER_DOWN_SHARE: u32 = 256;
/// The shared expert's hidden width.
const EXPERT_HIDDEN: u32 = 512;
/// Columns a warp of the shared expert's gate and up sums, `GATE_UP_STEPS * 16` in `moe.cu`.
const GATED_SHARE: u32 = 512;

/// The rows and tokens of one block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tiles {
    /// Rows, all parts together.
    pub rows: u32,
    /// Tokens.
    pub tokens: u32,
}

impl Tiles {
    /// Every compiled shape.
    pub const ALL: [Self; 6] = [
        Self::new((64, 64)),
        Self::new((64, 128)),
        Self::new((128, 64)),
        Self::new((128, 128)),
        Self::new((64, 256)),
        Self::new((256, 64)),
    ];

    /// The split block of a hyper-connection's `down`: 64 rows for 32 tokens, whose 8 warps each sum another chain
    /// of columns, straight from memory. Only [`Finish::HyperDown`] has it.
    pub const SPLIT: Self = Self::new((WARP_ROWS, WARP_TOKENS));

    /// A shape of rows and tokens.
    #[must_use]
    pub const fn new((rows, tokens): (u32, u32)) -> Self {
        Self { rows, tokens }
    }

    /// Threads of a block: a warp per 64 rows and 32 tokens, or the split block's warps.
    fn threads(self) -> u32 {
        if self == Self::SPLIT {
            return SPLIT_WARPS * 32;
        }

        self.rows / WARP_ROWS * (self.tokens / WARP_TOKENS) * 32
    }

    /// Bytes of shared memory of a block: the ring of weights and activations, or the split block's chain sums.
    fn shared_bytes(self, format: WeightFormat) -> u32 {
        if self == Self::SPLIT {
            return SPLIT_WARPS * WARP_ROWS * WARP_TOKENS * 4;
        }

        STAGES * (self.rows * STEP * value_bytes(format) + self.tokens * STEP * 2)
    }
}

/// Bytes of one weight value.
fn value_bytes(format: WeightFormat) -> u32 {
    match format {
        WeightFormat::Bf16 => 2,
        WeightFormat::Int8Rows => 1,
    }
}

/// What a launch does with its sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Finish {
    /// A linear layer, as [`crate::dense::DenseKernels::product`].
    Plain,
    /// A hyper-connection's `down` and `inject`.
    HyperDown,
    /// A hyper-connection's `up`, its gate and the mean over the four streams.
    HyperUp,
    /// The shared expert's gate and up and the gated unit.
    Gated,
}

impl Finish {
    /// Every finish.
    const ALL: [Self; 4] = [Self::Plain, Self::HyperDown, Self::HyperUp, Self::Gated];

    /// The kernels' name for it.
    fn name(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::HyperDown => "hyper_down",
            Self::HyperUp => "hyper_up",
            Self::Gated => "gated",
        }
    }

    /// Parts of the weight that one output combines.
    fn parts(self) -> u32 {
        match self {
            Self::Plain | Self::HyperDown => 1,
            Self::HyperUp => STREAMS,
            Self::Gated => 2,
        }
    }
}

/// The kernels' name for a format.
fn format_name(format: WeightFormat) -> &'static str {
    match format {
        WeightFormat::Bf16 => "bf16",
        WeightFormat::Int8Rows => "int8",
    }
}

/// One launch.
#[derive(Clone, Copy, Debug)]
pub struct WideLaunch {
    /// What it computes.
    pub finish: Finish,
    /// The format of the weights.
    pub format: WeightFormat,
    /// The block shape, or `None` for the measured best one.
    pub tiles: Option<Tiles>,
    /// The parameters.
    pub params: DenseWideParams,
}

/// One kernel.
#[derive(Clone, Debug)]
struct Kernel {
    /// What it computes.
    finish: Finish,
    /// Its weights.
    format: WeightFormat,
    /// Its block.
    tiles: Tiles,
    /// The function.
    function: Function,
}

/// The wide-tile kernels, loaded on one context.
#[derive(Clone, Debug)]
pub struct WideKernels {
    /// Every finish, format and shape.
    kernels: Vec<Kernel>,
    /// The shape of every launch that does not name one, if not the measured best.
    forced: Option<Tiles>,
}

/// Builds an error of this family.
fn invalid(reason: String) -> KernelError {
    KernelError::Invalid {
        kernel: FAMILY,
        reason,
    }
}

/// The shape that fits the shared memory of every card from Pascal on: 32 KiB with BF16 weights.
pub const FITS_EVERY_CARD: Tiles = Tiles::new((64, 64));

/// The block shape for a launch, measured on the 5070 with chunks of 512 tokens (`docs/spec/kernel-measurements.md`,
/// "Wide-tile dense products"). Blocks of 128 rows by 64 tokens were the fastest or within 2% of it for every plain
/// shape in both formats; wider ones lose because a block of 8 warps holds a whole SM's registers.
fn best(finish: Finish) -> Tiles {
    match finish {
        Finish::HyperDown => Tiles::SPLIT,
        Finish::Gated => Tiles::new((64, 64)),
        Finish::Plain | Finish::HyperUp => Tiles::new((128, 64)),
    }
}

impl WideKernels {
    /// Loads the kernels on `context`, and lets those that need it use more than 48 KiB of shared memory. Shapes that
    /// need more than the card allows a block (Pascal's 48 KiB, Turing's 64 KiB) are left out, and a launch that would
    /// pick one takes [`FITS_EVERY_CARD`] instead: the bits are the same in every shape.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects the image, a kernel is missing, or the card has too little shared memory.
    pub fn load(context: &Context) -> Result<Self> {
        let module = DENSE_WIDE_IMAGE.load(context)?;
        let limit = context.device().shared_per_block_optin()?;
        let mut kernels = Vec::new();
        for finish in Finish::ALL {
            for format in [WeightFormat::Bf16, WeightFormat::Int8Rows] {
                for tiles in Tiles::ALL {
                    let name = format!(
                        "dense_wide_{}_{}_{}x{}",
                        format_name(format),
                        finish.name(),
                        tiles.rows,
                        tiles.tokens
                    );
                    let bytes = tiles.shared_bytes(format);
                    if bytes > limit.max(DEFAULT_SHARED) {
                        continue;
                    }

                    let function = if bytes > DEFAULT_SHARED {
                        module.function_with_shared((&name, bytes))?
                    } else {
                        module.function(&name)?
                    };

                    kernels.push(Kernel {
                        finish,
                        format,
                        tiles,
                        function,
                    });
                }
            }
        }

        for format in [WeightFormat::Bf16, WeightFormat::Int8Rows] {
            let name = format!("dense_wide_{}_hyper_down_split", format_name(format));
            let bytes = Tiles::SPLIT.shared_bytes(format);
            if bytes > limit.max(DEFAULT_SHARED) {
                continue;
            }

            kernels.push(Kernel {
                finish: Finish::HyperDown,
                format,
                tiles: Tiles::SPLIT,
                function: module.function_with_shared((&name, bytes))?,
            });
        }

        Ok(Self {
            kernels,
            forced: None,
        })
    }

    /// The measured best shape for `finish`, or [`FITS_EVERY_CARD`] if the card's shared memory left it out.
    fn best_loaded(&self, (finish, format): (Finish, WeightFormat)) -> Tiles {
        let tiles = best(finish);
        let loaded = self
            .kernels
            .iter()
            .any(|kernel| (kernel.finish, kernel.format, kernel.tiles) == (finish, format, tiles));
        if loaded {
            return tiles;
        }

        FITS_EVERY_CARD
    }

    /// The same kernels, with every launch that names no shape in `tiles` instead of the measured best one. For
    /// tests and measurements.
    #[must_use]
    pub fn forcing(&self, tiles: Tiles) -> Self {
        Self {
            kernels: self.kernels.clone(),
            forced: Some(tiles),
        }
    }

    /// Returns every kernel with the size of its Rust parameter struct.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        self.kernels
            .iter()
            .map(|kernel| (&kernel.function, size_of::<DenseWideParams>()))
            .collect()
    }

    /// Queues one launch.
    ///
    /// # Errors
    ///
    /// Fails if the parameters do not describe whole chains of columns, the token count is out of range, the shape
    /// does not hold every part, or the driver refuses.
    pub fn launch(&self, (stream, launch): (&Stream, &WideLaunch)) -> Result<()> {
        let WideLaunch {
            finish,
            format,
            tiles,
            params,
        } = *launch;
        let DenseWideParams {
            rows,
            cols,
            tokens,
            share,
            ..
        } = params;
        if tokens == 0 || tokens > MAX_TOKENS {
            return Err(invalid(format!("{tokens} tokens is not 1 to {MAX_TOKENS}")));
        }

        let whole = share > 0 && share.is_multiple_of(STEP) && cols.is_multiple_of(share);
        if rows == 0 || !whole {
            return Err(invalid(format!(
                "[{rows}, {cols}] in chains of {share} columns"
            )));
        }

        let tiles = tiles
            .or(self.forced)
            .unwrap_or_else(|| self.best_loaded((finish, format)));
        if tiles == Tiles::SPLIT && !share.is_multiple_of(SPLIT_STEP) {
            return Err(invalid(format!(
                "split blocks take chains of a multiple of {SPLIT_STEP} columns, not {share}"
            )));
        }

        let kernel = self
            .kernels
            .iter()
            .find(|kernel| (kernel.finish, kernel.format, kernel.tiles) == (finish, format, tiles))
            .ok_or_else(|| invalid(format!("no {tiles:?} kernel")))?;
        let part_rows = tiles.rows / finish.parts();
        let dims = Dims {
            blocks: rows.div_ceil(part_rows) * tokens.div_ceil(tiles.tokens),
            threads: tiles.threads(),
            shared_bytes: tiles.shared_bytes(format),
        };
        debug_assert!(part_rows.is_multiple_of(TILE_ROWS));
        Ok(stream.launch((&kernel.function, dims, &params))?)
    }

    /// Queues a product with the measured best block shape. Unlike the narrow kernels it takes BF16 activations
    /// only.
    ///
    /// # Errors
    ///
    /// Fails on FP16 activations, a token count out of range, or if the driver refuses.
    pub fn product(&self, (stream, product): (&Stream, &Product)) -> Result<()> {
        self.product_with((stream, product, None))
    }

    /// Queues a product with a given block shape, for measuring them.
    ///
    /// # Errors
    ///
    /// As [`Self::product`], and if no kernel has that shape.
    pub fn product_with(
        &self,
        (stream, product, tiles): (&Stream, &Product, Option<Tiles>),
    ) -> Result<()> {
        let Activations::Bf16(inputs) = product.inputs else {
            return Err(invalid("FP16 activations".to_owned()));
        };
        let LinearShape { rows, cols } = product.weight.shape();
        let (output_f32, output_bf16) = match product.output {
            Output::F32(at) => (at, DevicePtr::NULL),
            Output::Bf16(at) => (DevicePtr::NULL, at),
        };
        let params = DenseWideParams {
            weights: product.weight.tiles().0,
            scales: product.weight.scales().0,
            inputs: inputs.0,
            output_f32: output_f32.0,
            output_bf16: output_bf16.0,
            rows,
            cols,
            tokens: product.tokens,
            share: share_columns(cols),
            ..DenseWideParams::default()
        };
        let launch = WideLaunch {
            finish: Finish::Plain,
            format: product.weight.format(),
            tiles,
            params,
        };
        self.launch((stream, &launch))
    }

    /// Queues the two products of a hyper-connection's read, `down` with `inject` and `up` with the mean, in place of
    /// `hyper_down` and `hyper_up`. `hyper_norm` must have run with the same parameters.
    ///
    /// # Errors
    ///
    /// Fails if the token count is out of range or the driver refuses.
    pub fn hyper(
        &self,
        (stream, read, format): (&Stream, &HyperReadParams, WeightFormat),
    ) -> Result<()> {
        let down = DenseWideParams {
            weights: read.down,
            scales: read.down_scales,
            inputs: read.normed,
            output_bf16: read.low,
            extra: read.injection,
            rows: read.down_rows,
            cols: STREAM_WIDTH,
            tokens: read.tokens,
            share: HYPER_DOWN_SHARE,
            ..DenseWideParams::default()
        };
        let up = DenseWideParams {
            weights: read.up,
            scales: read.up_scales,
            inputs: read.low,
            output_bf16: read.mixed,
            extra: read.normed,
            part_bytes: u64::from(HIDDEN * RANK * value_bytes(format)),
            rows: HIDDEN,
            cols: RANK,
            tokens: read.tokens,
            share: RANK,
            part_scales: HIDDEN,
            ..DenseWideParams::default()
        };
        for (finish, params) in [(Finish::HyperDown, down), (Finish::HyperUp, up)] {
            let launch = WideLaunch {
                finish,
                format,
                tiles: None,
                params,
            };
            self.launch((stream, &launch))?;
        }

        Ok(())
    }

    /// Queues the shared expert of an expert block, gate and up with the gated unit and then down, into the scratch
    /// that its combine reads. The caller then clears the shared weights of `block`, so that the expert kernels skip
    /// the shared expert.
    ///
    /// # Errors
    ///
    /// Fails if the block has no shared expert, its gate and up are not laid out alike, or the driver refuses.
    pub fn shared_expert(&self, (stream, block): (&Stream, &MoeParams)) -> Result<()> {
        if block.shared_gate_weights == 0 {
            return Err(invalid("the block has no shared expert".to_owned()));
        }

        let format = match block.shared_gate_scales {
            0 => WeightFormat::Bf16,
            _ => WeightFormat::Int8Rows,
        };
        let part_bytes = block
            .shared_up_weights
            .wrapping_sub(block.shared_gate_weights);
        let scale_bytes = block
            .shared_up_scales
            .wrapping_sub(block.shared_gate_scales);
        if !scale_bytes.is_multiple_of(4) || scale_bytes / 4 > u64::from(u32::MAX) {
            return Err(invalid(format!(
                "the shared expert's scales are {scale_bytes} B apart"
            )));
        }

        let gated = DenseWideParams {
            weights: block.shared_gate_weights,
            scales: block.shared_gate_scales,
            inputs: block.x,
            output_bf16: block.shared_hidden,
            part_bytes,
            rows: EXPERT_HIDDEN,
            cols: HIDDEN,
            tokens: block.rows,
            share: GATED_SHARE,
            part_scales: u32::try_from(scale_bytes / 4).unwrap_or(u32::MAX),
            ..DenseWideParams::default()
        };
        let down = DenseWideParams {
            weights: block.shared_down_weights,
            scales: block.shared_down_scales,
            inputs: block.shared_hidden,
            output_f32: block.shared_output,
            rows: HIDDEN,
            cols: EXPERT_HIDDEN,
            tokens: block.rows,
            share: EXPERT_HIDDEN,
            ..DenseWideParams::default()
        };
        for (finish, params) in [(Finish::Gated, gated), (Finish::Plain, down)] {
            let launch = WideLaunch {
                finish,
                format,
                tiles: None,
                params,
            };
            self.launch((stream, &launch))?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Finish, Tiles, WeightFormat};

    mod shared_bytes {
        use super::{Tiles, WeightFormat};

        #[test]
        fn holds_four_stages_of_weights_and_activations() {
            let tiles = Tiles::new((128, 128));
            assert_eq!(tiles.shared_bytes(WeightFormat::Bf16), 4 * (8192 + 8192));
            assert_eq!(
                tiles.shared_bytes(WeightFormat::Int8Rows),
                4 * (4096 + 8192)
            );
            assert!(
                Tiles::ALL
                    .iter()
                    .all(|tiles| tiles.shared_bytes(WeightFormat::Bf16) <= 99 << 10)
            );
        }

        #[test]
        fn the_fallback_shape_fits_pascal_in_both_formats() {
            assert!(Tiles::ALL.contains(&crate::dense_wide::FITS_EVERY_CARD));
            for format in [WeightFormat::Bf16, WeightFormat::Int8Rows] {
                assert!(crate::dense_wide::FITS_EVERY_CARD.shared_bytes(format) <= 48 << 10);
            }
        }
    }

    mod threads {
        use super::Tiles;

        #[test]
        fn has_a_warp_per_64_rows_and_32_tokens() {
            assert_eq!(Tiles::new((128, 128)).threads(), 256);
            assert_eq!(Tiles::new((64, 64)).threads(), 64);
            assert!(Tiles::ALL.iter().all(|tiles| tiles.threads() <= 256));
        }
    }

    mod parts {
        use super::{Finish, Tiles};

        #[test]
        fn fit_whole_tiles_into_every_shape() {
            for finish in Finish::ALL {
                for tiles in Tiles::ALL {
                    let rows = tiles.rows / finish.parts();
                    assert!(rows.is_multiple_of(16), "{finish:?} {tiles:?}");
                }
            }
        }
    }
}
