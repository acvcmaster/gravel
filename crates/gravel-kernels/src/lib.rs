//! The CUDA kernels, compiled by nvcc at build time and embedded in the binary.
//!
//! Each kernel's launch shape lives here, next to the embedded images, so callers pass only a
//! parameter struct. Launches are one warp per block: the shapes never assume a minimum number of
//! blocks or SMs, and scale down to any card.

#![forbid(unsafe_code)]

pub mod arch;
pub mod dense;
pub mod dense_wide;
pub mod dflash;
pub mod expert;
pub mod fixture;
pub mod gdn;
pub mod head;
pub mod hyper;
pub mod moe;
pub mod mtp;
pub mod params;
pub mod ple;
pub mod qsa;
pub mod soak;
pub mod vision;

use gravel_sys::cuda::{Context, CudaError, Dims, Function, Stream};
use params::{
    DoorbellParams, DownE2m1Params, DownFp4Params, EXPERT_HIDDEN, EXPERT_INPUT, GateUpE2m1Params,
    GateUpFp4Params, GroupParams, HostTrafficParams, NoopParams, QuantizeF16Params,
    QuantizeF32Params, TiledGroupParams,
};

/// The header generated from [`params`] when this crate was built.
pub const GENERATED_HEADER: &str = include_str!(concat!(env!("OUT_DIR"), "/gravel_params.h"));

/// The decode-shape expert kernels.
pub static EXPERT_E2M1_IMAGE: &arch::KernelImage = &arch::EXPERT_E2M1;
/// The W4A4 expert kernels.
pub static EXPERT_FP4_IMAGE: &arch::KernelImage = &arch::EXPERT_FP4;
/// The measurement kernels.
pub static PROBE_IMAGE: &arch::KernelImage = &arch::PROBE;

/// The tile-major group kernels of the decode path.
pub static EXPERT_TILED_IMAGE: &arch::KernelImage = &arch::EXPERT_TILED;
/// Kernels that measure what limits expert throughput; the engine does not use them.
pub static LIMIT_PROBE_IMAGE: &arch::KernelImage = &arch::LIMIT_PROBE;

/// Threads per block of every tile kernel: exactly one warp, as `mma.sync` requires.
const WARP: u32 = 32;
/// Weight rows covered by one tile.
const TILE_ROWS: u32 = 16;
/// Tokens covered by one tile.
const TILE_TOKENS: u32 = 8;
/// Threads per block of [`Kernels::host_traffic`].
pub const HOST_TRAFFIC_THREADS: u32 = 256;
/// Bytes one thread of [`Kernels::host_traffic`] moves.
pub const HOST_TRAFFIC_THREAD_BYTES: usize = 64;

/// An error launching a kernel.
#[derive(Debug, thiserror::Error)]
pub enum KernelError {
    /// The driver refused.
    #[error(transparent)]
    Cuda(#[from] CudaError),
    /// No kernel variant of this build runs on the card.
    #[error(
        "no kernel variant{} runs on compute capability {}.{}; this build has: {supported}",
        forced_note(forced.as_deref()),
        capability.0,
        capability.1
    )]
    Unsupported {
        /// The card's compute capability.
        capability: (u32, u32),
        /// The variant that `GRAVEL_KERNELS` asked for, if it is set.
        forced: Option<String>,
        /// The variants of this build, in words.
        supported: String,
    },
    /// The driver is older than the toolkit that compiled the card's variant can rely on.
    #[error(
        "the kernel variant {variant} needs a driver for CUDA {} or later, and this one supports CUDA {}",
        gravel_sys::cuda::version_text(*needed),
        gravel_sys::cuda::version_text(*found)
    )]
    DriverTooOld {
        /// The variant picked for the card.
        variant: &'static str,
        /// The driver's CUDA version, as `cuDriverGetVersion` reports it.
        found: u32,
        /// The oldest that the variant runs on.
        needed: u32,
    },
    /// No AMD kernel variant of this build runs on the card.
    #[error("no kernel variant{} runs on {gfx}; this build has: {supported}", forced_note(forced.as_deref()))]
    UnsupportedAmd {
        /// The card's gfx name, such as `gfx906`.
        gfx: String,
        /// The variant that `GRAVEL_KERNELS` asked for, if it is set.
        forced: Option<String>,
        /// The variants of this build, in words.
        supported: String,
    },
    /// The variant picked for the card does not have a unit, such as a measurement kernel built for one variant.
    #[error("the kernel variant {variant} has no {unit}.cu")]
    MissingUnit {
        /// The unit.
        unit: &'static str,
        /// The variant.
        variant: &'static str,
    },
    /// A launch was asked to do something its kernel does not support.
    #[error("{kernel}: {reason}")]
    Invalid {
        /// The kernel.
        kernel: &'static str,
        /// What was wrong.
        reason: String,
    },
}

/// Names the variant that `GRAVEL_KERNELS` forced, for [`KernelError::Unsupported`].
fn forced_note(forced: Option<&str>) -> String {
    forced.map_or_else(String::new, |name| {
        format!(" named {name} (by {})", arch::FORCE_VARIABLE)
    })
}

/// The result of a kernel operation.
pub type Result<T> = std::result::Result<T, KernelError>;

/// Every kernel, loaded on one context.
#[derive(Clone, Debug)]
pub struct Kernels {
    /// `expert_gate_up_e2m1`.
    gate_up_e2m1: Function,
    /// `expert_down_e2m1`.
    down_e2m1: Function,
    /// `fp4_quantize_f16`.
    quantize_f16: Function,
    /// `fp4_quantize_f32`.
    quantize_f32: Function,
    /// `expert_gate_up_fp4`.
    gate_up_fp4: Function,
    /// `expert_down_fp4`.
    down_fp4: Function,
    /// `noop`.
    noop: Function,
    /// `host_traffic`.
    host_traffic: Function,
    /// `doorbell`.
    doorbell: Function,
    /// `tiled_gate_up`.
    tiled_gate_up: Function,
    /// `tiled_down`.
    tiled_down: Function,
    /// `expert_gate_up_e2m1_group`.
    gate_up_e2m1_group: Function,
    /// `expert_down_e2m1_group`.
    down_e2m1_group: Function,
    /// `expert_gate_up_fp4_group`.
    gate_up_fp4_group: Function,
    /// `expert_down_fp4_group`.
    down_fp4_group: Function,
}

/// The block count of a tile kernel with `rows` output rows and `tokens` tokens.
fn tile_blocks((rows, tokens): (u32, u32)) -> u32 {
    rows.div_ceil(TILE_ROWS) * tokens.div_ceil(TILE_TOKENS)
}

/// Builds the launch dimensions of a tile kernel.
fn tile_dims(blocks: u32) -> Dims {
    Dims {
        blocks,
        threads: WARP,
        shared_bytes: 0,
    }
}

/// Converts a compile-time width to `u32`; every width here is far below the limit.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the widths are small constants"
)]
const fn width(value: usize) -> u32 {
    value as u32
}

impl Kernels {
    /// Loads every module on `context`.
    ///
    /// # Errors
    ///
    /// Fails if the driver rejects an image or a kernel is missing.
    pub fn load(context: &Context) -> Result<Self> {
        let e2m1 = EXPERT_E2M1_IMAGE.load(context)?;
        let fp4 = EXPERT_FP4_IMAGE.load(context)?;
        let probe = PROBE_IMAGE.load(context)?;
        let tiled = EXPERT_TILED_IMAGE.load(context)?;
        Ok(Self {
            gate_up_e2m1: e2m1.function("expert_gate_up_e2m1")?,
            down_e2m1: e2m1.function("expert_down_e2m1")?,
            quantize_f16: fp4.function("fp4_quantize_f16")?,
            quantize_f32: fp4.function("fp4_quantize_f32")?,
            gate_up_fp4: fp4.function("expert_gate_up_fp4")?,
            down_fp4: fp4.function("expert_down_fp4")?,
            noop: probe.function("noop")?,
            host_traffic: probe.function("host_traffic")?,
            doorbell: probe.function("doorbell")?,
            tiled_gate_up: tiled.function("tiled_gate_up")?,
            tiled_down: tiled.function("tiled_down")?,
            gate_up_e2m1_group: e2m1.function("expert_gate_up_e2m1_group")?,
            down_e2m1_group: e2m1.function("expert_down_e2m1_group")?,
            gate_up_fp4_group: fp4.function("expert_gate_up_fp4_group")?,
            down_fp4_group: fp4.function("expert_down_fp4_group")?,
        })
    }

    /// Returns every kernel with the size of its Rust parameter struct, to check against the sizes
    /// the driver reads from the compiled images.
    #[must_use]
    pub fn param_sizes(&self) -> Vec<(&Function, usize)> {
        vec![
            (&self.gate_up_e2m1, size_of::<GateUpE2m1Params>()),
            (&self.down_e2m1, size_of::<DownE2m1Params>()),
            (&self.quantize_f16, size_of::<QuantizeF16Params>()),
            (&self.quantize_f32, size_of::<QuantizeF32Params>()),
            (&self.gate_up_fp4, size_of::<GateUpFp4Params>()),
            (&self.down_fp4, size_of::<DownFp4Params>()),
            (&self.noop, size_of::<NoopParams>()),
            (&self.host_traffic, size_of::<HostTrafficParams>()),
            (&self.doorbell, size_of::<DoorbellParams>()),
            (&self.tiled_gate_up, size_of::<TiledGroupParams>()),
            (&self.tiled_down, size_of::<TiledGroupParams>()),
            (&self.gate_up_e2m1_group, size_of::<GroupParams>()),
            (&self.down_e2m1_group, size_of::<GroupParams>()),
            (&self.gate_up_fp4_group, size_of::<GroupParams>()),
            (&self.down_fp4_group, size_of::<GroupParams>()),
        ]
    }

    /// Queues gate, up and the gated unit in the decode shape.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn gate_up_e2m1(&self, (stream, params): (&Stream, &GateUpE2m1Params)) -> Result<()> {
        let dims = tile_dims(tile_blocks((width(EXPERT_HIDDEN), params.tokens)));
        Ok(stream.launch((&self.gate_up_e2m1, dims, params))?)
    }

    /// Queues down in the decode shape.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn down_e2m1(&self, (stream, params): (&Stream, &DownE2m1Params)) -> Result<()> {
        let dims = tile_dims(tile_blocks((width(EXPERT_INPUT), params.tokens)));
        Ok(stream.launch((&self.down_e2m1, dims, params))?)
    }

    /// Queues W4A4 quantization of `tokens` tokens of FP16 activations.
    ///
    /// # Errors
    ///
    /// Fails if `values` is not a positive multiple of 512, or the driver refuses the launch.
    pub fn quantize_f16(
        &self,
        (stream, params, tokens): (&Stream, &QuantizeF16Params, u32),
    ) -> Result<()> {
        let dims = quantize_dims(("fp4_quantize_f16", params.values, tokens))?;
        Ok(stream.launch((&self.quantize_f16, dims, params))?)
    }

    /// Queues W4A4 quantization of `tokens` tokens of FP32 activations.
    ///
    /// # Errors
    ///
    /// Fails if `values` is not a positive multiple of 512, or the driver refuses the launch.
    pub fn quantize_f32(
        &self,
        (stream, params, tokens): (&Stream, &QuantizeF32Params, u32),
    ) -> Result<()> {
        let dims = quantize_dims(("fp4_quantize_f32", params.values, tokens))?;
        Ok(stream.launch((&self.quantize_f32, dims, params))?)
    }

    /// Queues W4A4 gate, up and the gated unit.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn gate_up_fp4(&self, (stream, params): (&Stream, &GateUpFp4Params)) -> Result<()> {
        let dims = tile_dims(tile_blocks((width(EXPERT_HIDDEN), params.tokens)));
        Ok(stream.launch((&self.gate_up_fp4, dims, params))?)
    }

    /// Queues W4A4 down.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn down_fp4(&self, (stream, params): (&Stream, &DownFp4Params)) -> Result<()> {
        let dims = tile_dims(tile_blocks((width(EXPERT_INPUT), params.tokens)));
        Ok(stream.launch((&self.down_fp4, dims, params))?)
    }

    /// Queues gate, up and the gated unit of `experts` tile-major experts in one launch.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn tiled_gate_up(
        &self,
        (stream, params, experts): (&Stream, &TiledGroupParams, u32),
    ) -> Result<()> {
        let dims = tile_dims(32 * experts);
        Ok(stream.launch((&self.tiled_gate_up, dims, params))?)
    }

    /// Queues down of `experts` tile-major experts in one launch.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn tiled_down(
        &self,
        (stream, params, experts): (&Stream, &TiledGroupParams, u32),
    ) -> Result<()> {
        let dims = tile_dims(128 * experts);
        Ok(stream.launch((&self.tiled_down, dims, params))?)
    }

    /// Queues gate, up and the gated unit of `experts` experts in one launch, in the decode shape.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn gate_up_e2m1_group(
        &self,
        (stream, params, experts): (&Stream, &GroupParams, u32),
    ) -> Result<()> {
        let dims = tile_dims(params.tiles_per_expert * experts);
        Ok(stream.launch((&self.gate_up_e2m1_group, dims, params))?)
    }

    /// Queues down of `experts` experts in one launch, in the decode shape.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn down_e2m1_group(
        &self,
        (stream, params, experts): (&Stream, &GroupParams, u32),
    ) -> Result<()> {
        let dims = tile_dims(params.tiles_per_expert * experts);
        Ok(stream.launch((&self.down_e2m1_group, dims, params))?)
    }

    /// Queues W4A4 gate, up and the gated unit of `experts` experts in one launch.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn gate_up_fp4_group(
        &self,
        (stream, params, experts): (&Stream, &GroupParams, u32),
    ) -> Result<()> {
        let dims = tile_dims(params.tiles_per_expert * experts);
        Ok(stream.launch((&self.gate_up_fp4_group, dims, params))?)
    }

    /// Queues W4A4 down of `experts` experts in one launch.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn down_fp4_group(
        &self,
        (stream, params, experts): (&Stream, &GroupParams, u32),
    ) -> Result<()> {
        let dims = tile_dims(params.tiles_per_expert * experts);
        Ok(stream.launch((&self.down_fp4_group, dims, params))?)
    }

    /// Queues the empty kernel in a single warp.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn noop(&self, (stream, params): (&Stream, &NoopParams)) -> Result<()> {
        Ok(stream.launch((&self.noop, tile_dims(1), params))?)
    }

    /// Queues host-memory traffic over `bytes`, rounded down to whole blocks.
    ///
    /// # Errors
    ///
    /// Fails if `bytes` is under one block or the block count overflows, or the driver refuses.
    pub fn host_traffic(
        &self,
        (stream, params, bytes): (&Stream, &HostTrafficParams, usize),
    ) -> Result<()> {
        let per_block = HOST_TRAFFIC_THREADS as usize * HOST_TRAFFIC_THREAD_BYTES;
        let blocks = u32::try_from(bytes / per_block)
            .ok()
            .filter(|blocks| *blocks > 0);
        let Some(blocks) = blocks else {
            return Err(KernelError::Invalid {
                kernel: "host_traffic",
                reason: format!("{bytes} B is not between one block and the grid limit"),
            });
        };

        let dims = Dims {
            blocks,
            threads: HOST_TRAFFIC_THREADS,
            shared_bytes: 0,
        };
        Ok(stream.launch((&self.host_traffic, dims, params))?)
    }

    /// Queues one side of a doorbell ping-pong: one thread that runs until the round trips finish or
    /// its spin limit runs out.
    ///
    /// # Errors
    ///
    /// Fails if the driver refuses the launch.
    pub fn doorbell(&self, (stream, params): (&Stream, &DoorbellParams)) -> Result<()> {
        let dims = Dims {
            blocks: 1,
            threads: 1,
            shared_bytes: 0,
        };
        Ok(stream.launch((&self.doorbell, dims, params))?)
    }
}

/// Builds the dimensions of a quantization launch: one warp per 512 values per token.
fn quantize_dims((kernel, values, tokens): (&'static str, u32, u32)) -> Result<Dims> {
    if values == 0 || !values.is_multiple_of(512) {
        return Err(KernelError::Invalid {
            kernel,
            reason: format!("{values} values is not a positive multiple of 512"),
        });
    }

    Ok(tile_dims(tokens * (values / 512)))
}

#[cfg(test)]
mod tests {
    use super::{GENERATED_HEADER, params, quantize_dims, tile_blocks};

    mod generated_header {
        use super::{GENERATED_HEADER, params};

        #[test]
        fn matches_the_rust_structs() {
            assert_eq!(
                GENERATED_HEADER,
                params::generate_header(),
                "gravel_params.h is stale; rebuild, and never hand-edit it"
            );
        }

        #[test]
        fn asserts_every_field_offset_and_struct_size() {
            for layout in params::FAMILIES.iter().copied().flatten() {
                let size = format!("sizeof({}) == {}", layout.name, layout.size);
                assert!(GENERATED_HEADER.contains(&size), "missing {size}");
                for field in layout.fields {
                    let offset = format!(
                        "__builtin_offsetof({}, {}) == {}",
                        layout.name, field.name, field.offset
                    );
                    assert!(GENERATED_HEADER.contains(&offset), "missing {offset}");
                }
            }
        }
    }

    mod tile_blocks_count {
        use super::tile_blocks;

        #[test]
        fn rounds_rows_and_tokens_up_to_whole_tiles() {
            assert_eq!(tile_blocks((512, 1)), 32);
            assert_eq!(tile_blocks((512, 8)), 32);
            assert_eq!(tile_blocks((512, 9)), 64);
            assert_eq!(tile_blocks((17, 1)), 2);
        }
    }

    mod quantize_dims_shape {
        use super::quantize_dims;

        #[test]
        fn uses_one_warp_per_512_values_and_refuses_other_widths() {
            assert_eq!(quantize_dims(("k", 2048, 3)).unwrap().blocks, 12);
            assert!(quantize_dims(("k", 100, 3)).is_err());
            assert!(quantize_dims(("k", 0, 3)).is_err());
        }
    }
}
