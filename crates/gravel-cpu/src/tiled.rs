//! Kernels for experts stored tile-major, the layout of a VRAM slot (`kernels/expert_tiled.cu`).
//!
//! A tile is 16 rows. It is a run of steps, each covering 16 consecutive columns in 144 bytes: 128 of
//! codes, then one E4M3 block scale per row. Codes of two rows alternate every 2 bytes, so after the
//! nibbles are expanded to bytes, each 32-bit lane holds four consecutive columns of one row. That is
//! what `vpdpbusd` and `vpmaddubsw` multiply, so weights stay bytes and are never widened.
//!
//! An activation is quantized to 16 bits, offset by 32768 and split into a high and a low byte, both
//! unsigned. The offset's share is subtracted per step in integers, which makes each step's sum exact.
//! A step then costs one conversion and one multiply-add per four rows. **A row's result has the same
//! bits whether it runs alone or with others,** because the operations and their order do not depend
//! on the batch. A test checks this.
//!
//! The largest integer: a lane adds 8 products per step, at most `8 * 12 * 65535`, far below an `i32`.

#![allow(
    clippy::wildcard_imports,
    reason = "this module uses dozens of intrinsics"
)]

use crate::avx2::{load_floats, peak, store_floats};
use crate::format::E2M1_DOUBLED;
use std::arch::x86_64::*;
use std::iter::zip;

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

/// The 16 activations of one step, offset by 32768 and split into bytes. Each half covers 8 columns
/// as `[k0..4, k0..4, k4..8, k4..8]`, to meet two rows at once.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct StepInput {
    /// The low bytes.
    low: [[u8; 16]; 2],
    /// The high bytes.
    high: [[u8; 16]; 2],
}

impl StepInput {
    /// An input of zeros.
    pub const ZERO: Self = Self {
        low: [[0; 16]; 2],
        high: [[128; 16]; 2],
    };
}

/// Four rows of one step, decoded.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct QuadWeights {
    /// `2 * e2m1` for columns 0 to 7 and 8 to 15.
    weights: [[i8; 32]; 2],
    /// What the activation offset adds to each lane.
    offset: [i32; 8],
    /// The block scale of each lane.
    scale: [f32; 8],
}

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

/// Loads 16 bytes into both halves of a vector.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn broadcast(bytes: &[u8; 16]) -> __m256i {
    // SAFETY: the array holds the sixteen bytes read.
    _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) })
}

/// Decodes unsigned E4M3 scales to `f32`. `0x7f`, which validated weights never hold, decodes as 480.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn decode_scales(bytes: &[u8; 8]) -> __m256 {
    // SAFETY: the array holds the eight bytes read.
    let loaded = unsafe { _mm_loadl_epi64(bytes.as_ptr().cast()) };
    let wide = _mm256_cvtepu8_epi32(loaded);
    let shifted = _mm256_slli_epi32::<20>(wide);
    let normal = _mm256_add_epi32(shifted, _mm256_set1_epi32(120 << 23));
    // A subnormal is `mantissa * 2^-9`, read here as `2^-6 * (1 + mantissa / 8) - 2^-6`.
    let raised = _mm256_castsi256_ps(_mm256_add_epi32(shifted, _mm256_set1_epi32(121 << 23)));
    let subnormal = _mm256_sub_ps(raised, _mm256_set1_ps(0.015_625));
    let is_subnormal = _mm256_cmpgt_epi32(_mm256_set1_epi32(8), wide);
    _mm256_blendv_ps(
        _mm256_castsi256_ps(normal),
        subnormal,
        _mm256_castsi256_ps(is_subnormal),
    )
}

/// Spreads a step's scales over the lanes of its four quads: `[s0 s1 s0 s1 | s2 s3 s2 s3]`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn quad_scales(step: &[u8; STEP_BYTES]) -> [__m256; QUADS] {
    let (halves, _) = step[STEP_CODE_BYTES..].as_chunks::<8>();
    let first = _mm256_castps_pd(decode_scales(&halves[0]));
    let second = _mm256_castps_pd(decode_scales(&halves[1]));
    [
        _mm256_castpd_ps(_mm256_permute4x64_pd::<0b01_01_00_00>(first)),
        _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_11_10_10>(first)),
        _mm256_castpd_ps(_mm256_permute4x64_pd::<0b01_01_00_00>(second)),
        _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_11_10_10>(second)),
    ]
}

/// Decodes four rows of one step to bytes, columns 0 to 7 and 8 to 15.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn decode_quad(codes: &[u8; 32]) -> (__m256i, __m256i) {
    // SAFETY: the array holds the 32 bytes read.
    let bytes = unsafe { _mm256_loadu_si256(codes.as_ptr().cast()) };
    // SAFETY: the table holds the sixteen bytes read.
    let table =
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(E2M1_DOUBLED.as_ptr().cast()) });
    let mask = _mm256_set1_epi8(0x0f);
    let low = _mm256_shuffle_epi8(table, _mm256_and_si256(bytes, mask));
    let high = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16::<4>(bytes), mask));
    (
        _mm256_unpacklo_epi8(low, high),
        _mm256_unpackhi_epi8(low, high),
    )
}

/// Adds the two lanes of each row and puts the 16 rows in order.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn collect_rows((sums, out): ([__m256; QUADS], &mut TileOut)) {
    let (halves, _) = out.as_chunks_mut::<8>();
    for (half, pair) in zip(halves, sums.as_chunks::<2>().0) {
        // `[r0 r1 r4 r5 | r2 r3 r6 r7]` from each half of the quads, then the two halves in order.
        let (first, second) = (_mm256_castps_pd(pair[0]), _mm256_castps_pd(pair[1]));
        let added = _mm256_add_ps(
            _mm256_castpd_ps(_mm256_unpacklo_pd(first, second)),
            _mm256_castpd_ps(_mm256_unpackhi_pd(first, second)),
        );
        let ordered = _mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(added));
        store_floats((_mm256_castpd_ps(ordered), half));
    }
}

/// `vpdpbusd` summed over both halves of a step, through AVX-VNNI.
#[inline]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
fn dot_vnni((first, second): (__m256i, __m256i), (low, high): (__m256i, __m256i)) -> __m256i {
    let sum = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), first, low);
    _mm256_dpbusd_avx_epi32(sum, second, high)
}

/// [`dot_vnni`] through `vpmaddubsw`. A 16-bit lane adds 4 products of at most `255 * 12`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn dot_avx2((first, second): (__m256i, __m256i), (low, high): (__m256i, __m256i)) -> __m256i {
    let sum = _mm256_add_epi16(
        _mm256_maddubs_epi16(first, low),
        _mm256_maddubs_epi16(second, high),
    );
    _mm256_madd_epi16(sum, _mm256_set1_epi16(1))
}

/// Defines the tile kernels of one instruction set around its byte dot product.
macro_rules! tile_kernels {
    ($name:ident, $alone:ident, $decode:ident, $shared:ident, $dot:ident, $features:literal) => {
        /// One tile for one token, decoding as it goes.
        #[inline]
        #[target_feature(enable = $features)]
        fn $alone((steps, inputs): (&[[u8; STEP_BYTES]], &[StepInput]), out: &mut TileOut) {
            let mut sums = [_mm256_setzero_ps(); QUADS];
            let ones = _mm256_set1_epi8(-128);
            for (step, input) in zip(steps, inputs) {
                let scales = quad_scales(step);
                let low = (broadcast(&input.low[0]), broadcast(&input.low[1]));
                let high = (broadcast(&input.high[0]), broadcast(&input.high[1]));
                let codes = step[..STEP_CODE_BYTES].as_chunks::<32>().0;
                for (quad, sum) in sums.iter_mut().enumerate() {
                    let weights = decode_quad(&codes[quad]);
                    let offset = _mm256_slli_epi32::<8>($dot((ones, ones), weights));
                    let upper = _mm256_slli_epi32::<8>($dot(high, weights));
                    let total = _mm256_add_epi32(upper, $dot(low, weights));
                    let total = _mm256_cvtepi32_ps(_mm256_sub_epi32(total, offset));
                    *sum = _mm256_fmadd_ps(total, scales[quad], *sum);
                }
            }

            collect_rows((sums, out));
        }

        /// Decodes some steps for several tokens.
        #[inline]
        #[target_feature(enable = $features)]
        fn $decode(steps: &[[u8; STEP_BYTES]], decoded: &mut [[QuadWeights; QUADS]]) {
            let ones = _mm256_set1_epi8(-128);
            for (step, quads) in zip(steps, decoded) {
                let scales = quad_scales(step);
                let codes = step[..STEP_CODE_BYTES].as_chunks::<32>().0;
                for ((codes, scale), quad) in zip(zip(codes, scales), quads) {
                    let weights = decode_quad(codes);
                    let offset = _mm256_slli_epi32::<8>($dot((ones, ones), weights));
                    store_floats((scale, &mut quad.scale));
                    // SAFETY: the field is 32 bytes at offset 0 of a type aligned to 32.
                    unsafe { _mm256_store_si256(quad.weights[0].as_mut_ptr().cast(), weights.0) };
                    // SAFETY: the field is 32 bytes at offset 32 of a type aligned to 32.
                    unsafe { _mm256_store_si256(quad.weights[1].as_mut_ptr().cast(), weights.1) };
                    // SAFETY: the field is 32 bytes at offset 64 of a type aligned to 32.
                    unsafe { _mm256_store_si256(quad.offset.as_mut_ptr().cast(), offset) };
                }
            }
        }

        /// Adds some decoded steps to one token's sums.
        #[inline]
        #[target_feature(enable = $features)]
        fn $shared(
            (decoded, inputs): (&[[QuadWeights; QUADS]], &[StepInput]),
            sums: &mut [__m256; QUADS],
        ) {
            let mut local = *sums;
            for (quads, input) in zip(decoded, inputs) {
                let low = (broadcast(&input.low[0]), broadcast(&input.low[1]));
                let high = (broadcast(&input.high[0]), broadcast(&input.high[1]));
                for (quad, sum) in zip(quads, local.iter_mut()) {
                    // SAFETY: the field is 32 bytes at offset 0 of a type aligned to 32.
                    let first = unsafe { _mm256_load_si256(quad.weights[0].as_ptr().cast()) };
                    // SAFETY: the field is 32 bytes at offset 32 of a type aligned to 32.
                    let second = unsafe { _mm256_load_si256(quad.weights[1].as_ptr().cast()) };
                    // SAFETY: the field is 32 bytes at offset 64 of a type aligned to 32.
                    let offset = unsafe { _mm256_load_si256(quad.offset.as_ptr().cast()) };
                    let upper = _mm256_slli_epi32::<8>($dot(high, (first, second)));
                    let total = _mm256_add_epi32(upper, $dot(low, (first, second)));
                    let total = _mm256_cvtepi32_ps(_mm256_sub_epi32(total, offset));
                    *sum = _mm256_fmadd_ps(total, load_floats(&quad.scale), *sum);
                }
            }

            *sums = local;
        }

        /// One tile for every token of the job.
        #[target_feature(enable = $features)]
        pub fn $name(job: TileJob<'_>) {
            let TileJob {
                steps,
                inputs,
                tokens,
                out,
            } = job;
            let count = steps.len();
            let input = |token: &u32| &inputs[*token as usize * count..][..count];
            if let ([token], [out]) = (tokens, &mut *out) {
                $alone((steps, input(token)), out);
                return;
            }

            let empty = QuadWeights {
                weights: [[0; 32]; 2],
                offset: [0; 8],
                scale: [0.0; 8],
            };
            let mut decoded = [[empty; QUADS]; STEPS_PER_PASS];
            for (tokens, out) in zip(
                tokens.chunks(TOKENS_PER_PASS),
                out.chunks_mut(TOKENS_PER_PASS),
            ) {
                let mut sums = [[_mm256_setzero_ps(); QUADS]; TOKENS_PER_PASS];
                for (pass, steps) in steps.chunks(STEPS_PER_PASS).enumerate() {
                    let decoded = &mut decoded[..steps.len()];
                    $decode(steps, decoded);
                    let start = pass * STEPS_PER_PASS;
                    for (token, sums) in zip(tokens, &mut sums) {
                        $shared((decoded, &input(token)[start..][..steps.len()]), sums);
                    }
                }

                for (sums, out) in zip(sums, out) {
                    collect_rows((sums, out));
                }
            }
        }
    };
}

tile_kernels!(
    tile_avx2,
    alone_avx2,
    decode_avx2,
    shared_avx2,
    dot_avx2,
    "avx2,fma,f16c"
);

tile_kernels!(
    tile_vnni,
    alone_vnni,
    decode_vnni,
    shared_vnni,
    dot_vnni,
    "avx2,fma,f16c,avxvnni"
);

/// Quantizes a vector to 16 bits with its peak at 32767. Returns the factor to multiply a sum of
/// `2 * e2m1 * quantized` by, or `None` if a value is not finite.
#[target_feature(enable = "avx2,fma,f16c")]
pub fn quantize((values, out): (&[f32], &mut [StepInput])) -> Option<f32> {
    let largest = peak(values)?;
    let usable = largest >= f32::MIN_POSITIVE;
    let scale = _mm256_set1_ps(if usable { 32767.0 / largest } else { 0.0 });
    let byte_mask = _mm256_set1_epi16(0xff);
    for (pair, step) in zip(values.as_chunks::<8>().0.as_chunks::<2>().0, out) {
        let first = _mm256_cvtps_epi32(_mm256_mul_ps(load_floats(&pair[0]), scale));
        let second = _mm256_cvtps_epi32(_mm256_mul_ps(load_floats(&pair[1]), scale));
        let packed = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(first, second));
        let offset = _mm256_xor_si256(packed, _mm256_set1_epi16(i16::MIN));
        // Both byte halves of 16 values, each then 16 bytes in column order.
        let low = _mm256_and_si256(offset, byte_mask);
        let high = _mm256_srli_epi16::<8>(offset);
        let bytes = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(low, high));
        for (half, target) in [
            (_mm256_castsi256_si128(bytes), &mut step.low),
            (_mm256_extracti128_si256::<1>(bytes), &mut step.high),
        ] {
            let columns = [
                _mm_shuffle_epi32::<0b01_01_00_00>(half),
                _mm_shuffle_epi32::<0b11_11_10_10>(half),
            ];
            for (column, target) in zip(columns, target) {
                // SAFETY: the array holds the sixteen bytes written.
                unsafe { _mm_storeu_si128(target.as_mut_ptr().cast(), column) };
            }
        }
    }

    Some(if usable { largest / 32767.0 * 0.5 } else { 0.0 })
}

/// Converts BF16 bit patterns to `f32`. The length is a multiple of 8.
#[target_feature(enable = "avx2,fma,f16c")]
pub fn bf16_to_f32((source, out): (&[u16], &mut [f32])) {
    for (values, floats) in zip(source.as_chunks::<8>().0, out.as_chunks_mut::<8>().0) {
        // SAFETY: the array holds the eight values read.
        let loaded = unsafe { _mm_loadu_si128(values.as_ptr().cast()) };
        let wide = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(loaded));
        store_floats((_mm256_castsi256_ps(wide), floats));
    }
}
