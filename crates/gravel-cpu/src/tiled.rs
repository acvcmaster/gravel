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

#![allow(
    clippy::cast_precision_loss,
    reason = "the only integer converted to `f32` is a power of two"
)]
#![allow(
    clippy::wildcard_imports,
    reason = "this module uses dozens of intrinsics"
)]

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

/// The bytes of a fixed-point activation.
const PLANES: usize = 3;
/// Added to an activation to make it unsigned.
const OFFSET: i32 = 1 << 23;

/// The 16 activations of one step, offset and split into byte planes, the lowest first. Each half of a
/// plane covers 8 columns as `[k0..4, k0..4, k4..8, k4..8]`, to meet two rows at once.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub struct StepInput {
    /// The planes.
    planes: [[[u8; 16]; 2]; PLANES],
}

impl StepInput {
    /// An input of zeros.
    pub const ZERO: Self = Self {
        planes: [[[0; 16]; 2], [[0; 16]; 2], [[128; 16]; 2]],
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

/// Loads eight floats from an array.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn load_floats(values: &[f32; 8]) -> __m256 {
    // SAFETY: the array holds the eight values read.
    unsafe { _mm256_loadu_ps(values.as_ptr()) }
}

/// Stores eight floats to an array.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn store_floats((values, out): (__m256, &mut [f32; 8])) {
    // SAFETY: the array holds the eight values written.
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), values) };
}

/// `e^x` of each lane, with a relative error near `2e-7` and arguments clamped to `f32`'s range.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn exp_lanes(x: __m256) -> __m256 {
    let x = _mm256_max_ps(
        _mm256_min_ps(x, _mm256_set1_ps(88.0)),
        _mm256_set1_ps(-87.0),
    );
    let whole = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
        _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)),
    );
    let r = _mm256_fnmadd_ps(whole, _mm256_set1_ps(0.693_359_4), x);
    let r = _mm256_fnmadd_ps(whole, _mm256_set1_ps(-2.121_944_4e-4), r);
    let mut poly = _mm256_set1_ps(1.0 / 5040.0);
    for coefficient in [
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(coefficient));
    }

    let exponent = _mm256_add_epi32(_mm256_cvtps_epi32(whole), _mm256_set1_epi32(127));
    _mm256_mul_ps(poly, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(exponent)))
}

/// The largest magnitude of a vector, or `None` if a value is not finite.
#[target_feature(enable = "avx2,fma,f16c")]
fn peak(values: &[f32]) -> Option<f32> {
    let sign = _mm256_set1_ps(-0.0);
    let infinity = _mm256_set1_ps(f32::INFINITY);
    let mut largest = _mm256_setzero_ps();
    let mut bad = _mm256_setzero_ps();
    for chunk in values.as_chunks::<8>().0 {
        let magnitude = _mm256_andnot_ps(sign, load_floats(chunk));
        bad = _mm256_or_ps(bad, _mm256_cmp_ps::<_CMP_NLT_UQ>(magnitude, infinity));
        largest = _mm256_max_ps(largest, magnitude);
    }

    if _mm256_movemask_ps(bad) != 0 {
        return None;
    }

    let mut lanes = [0.0; 8];
    store_floats((largest, &mut lanes));
    Some(lanes.into_iter().fold(0.0, f32::max))
}

/// Loads 16 bytes into both halves of a vector.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn broadcast(bytes: &[u8; 16]) -> __m256i {
    // SAFETY: the array holds the sixteen bytes read.
    _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) })
}

/// Loads a step's planes, each as its two halves.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn load_planes(input: &StepInput) -> [(__m256i, __m256i); PLANES] {
    let [low, middle, high] = &input.planes;
    [
        (broadcast(&low[0]), broadcast(&low[1])),
        (broadcast(&middle[0]), broadcast(&middle[1])),
        (broadcast(&high[0]), broadcast(&high[1])),
    ]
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
                let [low, middle, high] = load_planes(input);
                let codes = step[..STEP_CODE_BYTES].as_chunks::<32>().0;
                for (quad, sum) in sums.iter_mut().enumerate() {
                    let weights = decode_quad(&codes[quad]);
                    let offset = _mm256_slli_epi32::<16>($dot((ones, ones), weights));
                    let upper = _mm256_slli_epi32::<8>($dot(high, weights));
                    let upper = _mm256_add_epi32(upper, $dot(middle, weights));
                    let upper = _mm256_slli_epi32::<8>(upper);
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
                    let offset = _mm256_slli_epi32::<16>($dot((ones, ones), weights));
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
                let [low, middle, high] = load_planes(input);
                for (quad, sum) in zip(quads, local.iter_mut()) {
                    // SAFETY: the field is 32 bytes at offset 0 of a type aligned to 32.
                    let first = unsafe { _mm256_load_si256(quad.weights[0].as_ptr().cast()) };
                    // SAFETY: the field is 32 bytes at offset 32 of a type aligned to 32.
                    let second = unsafe { _mm256_load_si256(quad.weights[1].as_ptr().cast()) };
                    // SAFETY: the field is 32 bytes at offset 64 of a type aligned to 32.
                    let offset = unsafe { _mm256_load_si256(quad.offset.as_ptr().cast()) };
                    let upper = _mm256_slli_epi32::<8>($dot(high, (first, second)));
                    let upper = _mm256_add_epi32(upper, $dot(middle, (first, second)));
                    let upper = _mm256_slli_epi32::<8>(upper);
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

/// Rounds each lane to BF16, to nearest with ties to even, and keeps it as `f32`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn round_bf16(values: __m256) -> __m256 {
    let bits = _mm256_castps_si256(values);
    let odd = _mm256_and_si256(_mm256_srli_epi32::<16>(bits), _mm256_set1_epi32(1));
    let raised = _mm256_add_epi32(_mm256_add_epi32(bits, _mm256_set1_epi32(0x7fff)), odd);
    _mm256_castsi256_ps(_mm256_and_si256(raised, _mm256_set1_epi32(!0xffff)))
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

/// `silu(gate) * up` with gate, up, silu and the product each rounded to BF16. The reference rounds
/// there, and so do the kernels of the cards (`kernels/nvidia/common/moe.cu`). The host must round in the same places,
/// or a row's output would depend on which tier holds its experts. Lengths are multiples of 8.
#[target_feature(enable = "avx2,fma,f16c")]
pub fn hidden_bf16(job: Hidden<'_>) {
    let Hidden { gate, up, out } = job;
    let one = _mm256_set1_ps(1.0);
    let inputs = zip(gate.as_chunks::<8>().0, up.as_chunks::<8>().0);
    for ((gate, up), out) in zip(inputs, out.as_chunks_mut::<8>().0) {
        let gate = round_bf16(load_floats(gate));
        let up = round_bf16(load_floats(up));
        let negated = _mm256_sub_ps(_mm256_setzero_ps(), gate);
        let silu = round_bf16(_mm256_div_ps(gate, _mm256_add_ps(one, exp_lanes(negated))));
        store_floats((round_bf16(_mm256_mul_ps(silu, up)), out));
    }
}

/// The smallest peak that is not treated as zero. Its scale still fits an `f32`.
const SMALLEST_PEAK: f32 = f32::from_bits((127 - 100) << 23);

/// Converts a vector to fixed point. Returns the factor to multiply a sum of `2 * e2m1 * fixed` by, or
/// `None` if a value is not finite. A vector whose peak is below `2^-100` counts as zero.
#[target_feature(enable = "avx2,fma,f16c")]
pub fn quantize((values, out): (&[f32], &mut [StepInput])) -> Option<f32> {
    let largest = peak(values)?;
    let usable = largest >= SMALLEST_PEAK;
    // The power of two below the peak, so that every value is below 2^23 after scaling.
    let power = f32::from_bits(largest.to_bits() & 0x7f80_0000);
    let scale = if usable {
        (OFFSET / 2) as f32 / power
    } else {
        0.0
    };
    let scale = _mm256_set1_ps(scale);
    // In each half, the first bytes of four numbers, then the second and the third.
    let gather = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10,
        14, 3, 7, 11, 15,
    );
    for (pair, step) in zip(values.as_chunks::<8>().0.as_chunks::<2>().0, out) {
        for (half, columns) in pair.iter().enumerate() {
            let fixed = _mm256_cvtps_epi32(_mm256_mul_ps(load_floats(columns), scale));
            let unsigned = _mm256_add_epi32(fixed, _mm256_set1_epi32(OFFSET));
            let gathered = _mm256_shuffle_epi8(unsigned, gather);
            for (plane, first) in (0..).zip(&mut step.planes) {
                let lanes = _mm256_setr_epi32(plane, plane, 4 + plane, 4 + plane, 0, 0, 0, 0);
                let bytes = _mm256_permutevar8x32_epi32(gathered, lanes);
                let target = first[half].as_mut_ptr();
                let bytes = _mm256_castsi256_si128(bytes);
                // SAFETY: the array holds the sixteen bytes written.
                unsafe { _mm_storeu_si128(target.cast(), bytes) };
            }
        }
    }

    Some(if usable {
        power / (OFFSET / 2) as f32 * 0.5
    } else {
        0.0
    })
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
