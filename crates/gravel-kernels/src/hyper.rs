//! Hyper-connections: reading the streams into a block input, the residual injection and the final
//! mixer. See `docs/spec/decode-contract.md`.
//!
//! A read takes three launches. A block's residual is normally not a launch of its own: the read that
//! follows it applies it first, through [`Read::pending`].

use crate::dense::{Linear, LinearShape, MAX_TOKENS, WeightFormat};
use crate::dense_wide::WideKernels;
use crate::params::hyper::{HyperInjectParams, HyperReadParams};
use crate::{KernelError, Result, TILE_ROWS, TILE_TOKENS, WARP};
use gravel_sys::cuda::{Context, DevicePtr, Dims, Function, Module, Stream};

/// The hyper-connection kernels.
pub const HYPER_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hyper.cubin"));

/// The name errors carry.
const FAMILY: &str = "hyper";
/// Values of one token's streams.
const WIDTH: u32 = 8192;
/// Values of a hidden vector.
const HIDDEN: u32 = 2048;
/// Streams.
const STREAMS: u32 = 4;
/// Outputs of `down`.
const RANK: u32 = 256;
/// Warps of a `down` block.
const DOWN_WARPS: u32 = 32;
/// Warps of an `up` block: one per stream.
const UP_WARPS: u32 = STREAMS;
/// Threads of a norm or residual block.
const ELEMENT_THREADS: u32 = 256;

/// Device bytes of scratch one read of `tokens` tokens needs, aligned to 8 bytes. Reads that follow
/// each other on one stream can share it.
#[must_use]
pub fn scratch_bytes(tokens: u32) -> usize {
    tokens as usize * (WIDTH + RANK) as usize * 2
}

/// The weights of one hyper-connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HyperWeights {
    /// `input_mix_weight_down`, with `block_inject_weight` stacked below it at row 256.
    down: Linear,
    /// `input_mix_weight_up`.
    up: Linear,
    /// `hc_norm`, BF16 as in the checkpoint.
    norm: DevicePtr,
}

impl HyperWeights {
    /// The shape of `down` with `inject` at row 256, for every hyper-connection around a block.
    pub const DOWN_AND_INJECT: LinearShape = LinearShape {
        rows: RANK + STREAMS,
        cols: WIDTH,
    };
    /// The shape of `down` in the final mixer, which injects nothing.
    pub const DOWN_OF_MIXER: LinearShape = LinearShape {
        rows: RANK,
        cols: WIDTH,
    };
    /// The shape of `up`.
    pub const UP: LinearShape = LinearShape {
        rows: WIDTH,
        cols: RANK,
    };

    /// Groups uploaded weights. `norm` is the address of 8,192 BF16 values, aligned to 8 bytes.
    ///
    /// # Errors
    ///
    /// Fails if a shape is not one of the constants above.
    pub fn new((down, up, norm): (Linear, Linear, DevicePtr)) -> Result<Self> {
        let known = [Self::DOWN_AND_INJECT, Self::DOWN_OF_MIXER].contains(&down.shape());
        if known && up.shape() == Self::UP {
            return Ok(Self { down, up, norm });
        }

        Err(invalid(format!(
            "unexpected weights {:?} and {:?}",
            down.shape(),
            up.shape()
        )))
    }

    /// Whether this is the final mixer.
    fn is_mixer(&self) -> bool {
        self.down.shape() == Self::DOWN_OF_MIXER
    }
}

/// A block's residual, `X + y * iw`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Residual {
    /// The block's output, BF16 `[tokens, 2048]`.
    pub output: DevicePtr,
    /// Its injection weights, BF16 `[tokens, 4]`.
    pub injection: DevicePtr,
}

/// One read of the streams.
#[derive(Clone, Copy, Debug)]
pub struct Read {
    /// The weights.
    pub weights: HyperWeights,
    /// The streams, BF16 `[tokens, 4, 2048]`. A pending residual updates them in place.
    pub streams: DevicePtr,
    /// The previous block's residual, applied first. Its buffers may be this read's outputs.
    pub pending: Option<Residual>,
    /// Receives the block input, BF16 `[tokens, 2048]`.
    pub mixed: DevicePtr,
    /// Receives the injection weights, BF16 `[tokens, 4]`. The final mixer has none and ignores it.
    pub injection: DevicePtr,
    /// Scratch of [`scratch_bytes`].
    pub scratch: DevicePtr,
    /// Tokens, 1 to [`MAX_TOKENS`].
    pub tokens: u32,
}

/// The hyper-connection kernels, loaded on one context.
#[derive(Clone, Debug)]
pub struct HyperKernels {
    /// `hyper_norm`.
    norm: Function,
    /// `hyper_down_bf16`.
    down_bf16: Function,
    /// `hyper_down_int8`.
    down_int8: Function,
    /// `hyper_up_bf16`.
    up_bf16: Function,
    /// `hyper_up_int8`.
    up_int8: Function,
    /// `hyper_inject`.
    inject: Function,
}

/// Builds an error of this family.
fn invalid(reason: String) -> KernelError {
    KernelError::Invalid {
        kernel: FAMILY,
        reason,
    }
}

/// Checks a token count.
fn check_tokens(tokens: u32) -> Result<()> {
    if (1..=MAX_TOKENS).contains(&tokens) {
        return Ok(());
    }

    Err(invalid(format!("{tokens} tokens is not 1 to {MAX_TOKENS}")))
}

impl HyperKernels {
    /// Loads the kernels on `context`.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects the image or a kernel is missing.
    pub fn load(context: &Context) -> Result<Self> {
        let module = Module::load(context, HYPER_IMAGE)?;
        Ok(Self {
            norm: module.function("hyper_norm")?,
            down_bf16: module.function("hyper_down_bf16")?,
            down_int8: module.function("hyper_down_int8")?,
            up_bf16: module.function("hyper_up_bf16")?,
            up_int8: module.function("hyper_up_int8")?,
            inject: module.function("hyper_inject")?,
        })
    }

    /// Returns every kernel with the size of its Rust parameter struct, to check against the sizes
    /// the driver reads from the compiled image.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        let read = size_of::<HyperReadParams>();
        vec![
            (&self.norm, read),
            (&self.down_bf16, read),
            (&self.down_int8, read),
            (&self.up_bf16, read),
            (&self.up_int8, read),
            (&self.inject, size_of::<HyperInjectParams>()),
        ]
    }

    /// Queues a read: three launches.
    ///
    /// # Errors
    ///
    /// Fails if the token count is out of range or the driver refuses a launch.
    pub fn read(&self, (stream, read): (&Stream, &Read)) -> Result<()> {
        let params = self.normalize((stream, read))?;
        let HyperWeights { down, up, .. } = read.weights;
        let token_tiles = read.tokens.div_ceil(TILE_TOKENS);
        let function = match down.format() {
            WeightFormat::Bf16 => &self.down_bf16,
            WeightFormat::Int8Rows => &self.down_int8,
        };
        let dims = Dims {
            blocks: params.down_rows.div_ceil(TILE_ROWS) * token_tiles,
            threads: WARP * DOWN_WARPS,
            shared_bytes: 0,
        };
        stream.launch((function, dims, &params))?;
        let function = match up.format() {
            WeightFormat::Bf16 => &self.up_bf16,
            WeightFormat::Int8Rows => &self.up_int8,
        };
        let dims = Dims {
            blocks: HIDDEN / TILE_ROWS * token_tiles,
            threads: WARP * UP_WARPS,
            shared_bytes: 0,
        };
        Ok(stream.launch((function, dims, &params))?)
    }

    /// Queues a read as [`Self::read`] does, with the wide-tile products of prompt passes. The bits are the same.
    ///
    /// # Errors
    ///
    /// Fails if the token count is out of range or the driver refuses a launch.
    pub fn read_wide(&self, (stream, read, wide): (&Stream, &Read, &WideKernels)) -> Result<()> {
        let params = self.normalize((stream, read))?;
        wide.hyper((stream, &params, read.weights.down.format()))
    }

    /// Queues the pending residual and the norm of a read, and returns the parameters of the read.
    fn normalize(&self, (stream, read): (&Stream, &Read)) -> Result<HyperReadParams> {
        check_tokens(read.tokens)?;
        let HyperWeights { down, up, norm } = read.weights;
        let pending = read.pending;
        let injection = if read.weights.is_mixer() {
            DevicePtr::NULL
        } else {
            read.injection
        };
        let params = HyperReadParams {
            streams: read.streams.0,
            block_output: pending.map_or(0, |residual| residual.output.0),
            block_injection: pending.map_or(0, |residual| residual.injection.0),
            norm: norm.0,
            down: down.tiles().0,
            down_scales: down.scales().0,
            up: up.tiles().0,
            up_scales: up.scales().0,
            normed: read.scratch.0,
            low: read.scratch.offset((read.tokens * WIDTH) as usize * 2).0,
            mixed: read.mixed.0,
            injection: injection.0,
            down_rows: down.shape().rows,
            tokens: read.tokens,
        };
        let dims = Dims {
            blocks: read.tokens * STREAMS,
            threads: ELEMENT_THREADS,
            shared_bytes: 0,
        };
        stream.launch((&self.norm, dims, &params))?;
        Ok(params)
    }

    /// Queues a residual on its own, in place, one launch. This is for places where no read follows,
    /// such as before the PLE block.
    ///
    /// # Errors
    ///
    /// Fails if the token count is out of range or the driver refuses the launch.
    pub fn inject(
        &self,
        (stream, streams, residual, tokens): (&Stream, DevicePtr, &Residual, u32),
    ) -> Result<()> {
        check_tokens(tokens)?;
        let params = HyperInjectParams {
            streams: streams.0,
            block_output: residual.output.0,
            block_injection: residual.injection.0,
            tokens,
            reserved: 0,
        };
        let dims = Dims {
            blocks: tokens * WIDTH / 4 / ELEMENT_THREADS,
            threads: ELEMENT_THREADS,
            shared_bytes: 0,
        };
        Ok(stream.launch((&self.inject, dims, &params))?)
    }
}

#[cfg(test)]
mod tests {
    use super::{HyperWeights, Linear, LinearShape, WeightFormat, check_tokens, scratch_bytes};
    use gravel_sys::cuda::DevicePtr;

    mod check_tokens_range {
        use super::check_tokens;

        #[test]
        fn takes_1_to_1024() {
            assert!(check_tokens(1).is_ok() && check_tokens(1024).is_ok());
            assert!(check_tokens(0).is_err() && check_tokens(1025).is_err());
        }
    }

    mod scratch_bytes_size {
        use super::scratch_bytes;

        #[test]
        fn holds_the_normed_streams_and_the_low_rank_activations() {
            assert_eq!(scratch_bytes(2), 2 * (8192 * 2 + 256 * 2));
        }
    }

    mod new {
        use super::{DevicePtr, HyperWeights, Linear, LinearShape, WeightFormat};

        #[test]
        fn refuses_other_shapes() {
            let linear = |shape| Linear::at((DevicePtr(16), shape, WeightFormat::Bf16)).unwrap();
            let odd = LinearShape {
                rows: 128,
                cols: 8192,
            };
            let up = linear(HyperWeights::UP);
            assert!(HyperWeights::new((linear(odd), up, DevicePtr(16))).is_err());
            let down = linear(HyperWeights::DOWN_AND_INJECT);
            assert!(HyperWeights::new((down, up, DevicePtr(16))).is_ok());
        }
    }
}
