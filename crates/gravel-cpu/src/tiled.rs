//! Kernels for experts stored tile-major, the layout of a VRAM slot (`kernels/nvidia/common/expert_tiled.cu`).
//!
//! A tile is 16 rows. It is a run of steps, each covering 16 consecutive columns in 144 bytes: 128 of
//! codes, then one E4M3 block scale per row. Codes of two rows alternate every 2 bytes, so after the
//! nibbles are expanded to bytes, each 32-bit lane holds four consecutive columns of one row. That is
//! what `vpdpbusd` and `vpmaddubsw` multiply, so weights stay bytes and are never widened.
//!
//! An activation becomes a 24-bit fixed-point number with a power-of-two scale for its vector, offset by
//! 2^23 and split into three unsigned bytes. The inputs and the hidden values are BF16, whose 8
//! significant bits fit exactly down to 2^-16 of the vector's peak, so a sum has no quantization error
//! worth naming. That matters because hidden values are rounded to BF16: with 16 bits, errors near 1e-4
//! pushed some of them over a rounding midpoint, and the host's output then differed from a card's.
//!
//! The offset's share is subtracted per step in integers, which makes each step's sum exact. A step then
//! costs one conversion and one multiply-add per four rows. **A row's result has the same bits whether it
//! runs alone or with others,** because the operations and their order do not depend on the batch. A
//! test checks this.
//!
//! The largest integer: a lane adds 8 products per step, at most `8 * 12 * 2^24`, below `2^31`.
//!
//! The kernels are per architecture: `x86_64.rs` with AVX2 and AVX-VNNI, `aarch64.rs` with NEON. Both compute every
//! step's integer sum exactly over the same columns per lane and then do the same floating-point operations in the same
//! order, so they give the same bits (`docs/spec/macos.md`).

/// Rows of one tile.
pub const TILE_ROWS: usize = 16;
/// Bytes of one step: 8 code bytes and one scale for each of 16 rows.
pub const STEP_BYTES: usize = 144;
/// Bytes of codes at the start of a step.
const STEP_CODE_BYTES: usize = 128;
/// Groups of four rows in a tile.
const QUADS: usize = TILE_ROWS / 4;
/// Steps decoded at once for a group of tokens. The decoded weights then take 8 KiB.
const STEPS_PER_PASS: usize = 16;
/// Tokens that share one decoding of the weights.
const TOKENS_PER_PASS: usize = 8;

/// One tile's results for one token.
pub type TileOut = [f32; TILE_ROWS];

/// Added to an activation to make it unsigned; its half is the fixed-point value of a vector's peak power of two.
const OFFSET: i32 = 1 << 23;

/// One tile times some tokens.
pub struct TileJob<'a> {
    /// The tile's steps.
    pub steps: &'a [[u8; STEP_BYTES]],
    /// Every token's input, `[tokens, steps]`.
    pub inputs: &'a [StepInput],
    /// The tokens of `inputs` to run.
    pub tokens: &'a [u32],
    /// One result per token in `tokens`, before any token or global factor.
    pub out: &'a mut [TileOut],
}

/// What [`hidden_bf16`] works on, element by element.
pub struct Hidden<'a> {
    /// The gate results.
    pub gate: &'a [f32],
    /// The up results.
    pub up: &'a [f32],
    /// The hidden values.
    pub out: &'a mut [f32],
}

/// The smallest peak that is not treated as zero. Its scale still fits an `f32`.
const SMALLEST_PEAK: f32 = f32::from_bits((127 - 100) << 23);

#[cfg(target_arch = "x86_64")]
mod x86_64;
#[cfg(target_arch = "x86_64")]
pub use x86_64::{
    StepInput, bf16_to_f32, hidden_bf16, quantize, tile_avx2 as tile_base, tile_vnni,
};

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "aarch64")]
pub use aarch64::{StepInput, bf16_to_f32, hidden_bf16, quantize, tile_neon as tile_base};

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
compile_error!("the CPU kernels exist for x86-64 and arm64 only");
