// The 16-bit m16n8k16 products of `mma.sync` on RDNA's matrix cores: one 16x16x16 WMMA (gfx11 and gfx12, wave32) with
// the operands and the result moved between `mma.sync`'s registers and WMMA's by shuffles. `GRAVEL_WMMA` is 11 or 12,
// set by the variant's `arch.cuh`.
//
// The registers of `mma.sync.m16n8k16` (PTX ISA), for lane 4g + x: a0 holds row g at k = 2x, 2x + 1; a1 row g + 8; a2
// and a3 the same rows at k + 8; b0 column g at k = 2x, 2x + 1 and b1 at k + 8; d0, d1 row g, columns 2x, 2x + 1; d2, d3
// row g + 8.
//
// The product is computed transposed, D^T = B^T A^T, so that WMMA's 16 rows are the 8 columns of B (and 8 of zeros) and
// its 16 columns the rows of A. WMMA's registers (AMD's RDNA3 and RDNA4 ISA guides, "WMMA"), for lane l:
//
//   gfx11: A holds row l % 16, k = 0 to 15; B column l % 16, k = 0 to 15 (lanes 16 to 31 repeat lanes 0 to 15);
//          D element i holds row 2i + l / 16, column l % 16.
//   gfx12: A holds row l % 16, k = 8 (l / 16) to 8 (l / 16) + 7; B column l % 16, the same k;
//          D element i holds row i + 8 (l / 16), column l % 16.
//
// WMMA multiplies onto zero and the result is added to the accumulator in FP32, so the sum rounds once more than on
// NVIDIA's tensor core, whose order of summation differs anyway. 24 shuffles bring the operands, 16 the result.
// These layouts are from AMD's documentation and unmeasured here: `crates/gravel-kernels/tests/parity.rs` on an AMD
// card pins them down, and the forced-only `*_fma` variants compute the same products without WMMA, to tell a layout
// error from anything else (`docs/spec/amd.md`).
#pragma once

#if GRAVEL_WMMA == 11
/// The 16 operand values of one gfx11 WMMA lane.
typedef __bf16 gravel_wmma_bf16 __attribute__((ext_vector_type(16)));
/// The 16 operand values of one gfx11 WMMA lane, FP16.
typedef _Float16 gravel_wmma_f16 __attribute__((ext_vector_type(16)));
/// The words of one lane's operand.
#define GRAVEL_WMMA_WORDS 8
#elif GRAVEL_WMMA == 12
/// The 8 operand values of one gfx12 WMMA lane.
typedef __bf16 gravel_wmma_bf16 __attribute__((ext_vector_type(8)));
/// The 8 operand values of one gfx12 WMMA lane, FP16.
typedef _Float16 gravel_wmma_f16 __attribute__((ext_vector_type(8)));
/// The words of one lane's operand.
#define GRAVEL_WMMA_WORDS 4
#else
#error "GRAVEL_WMMA must be 11 or 12"
#endif

/// The 8 FP32 results of one WMMA lane.
typedef float gravel_wmma_f32 __attribute__((ext_vector_type(8)));

/// The words of one lane's operand, as WMMA takes them.
struct WmmaOperand {
  unsigned words[GRAVEL_WMMA_WORDS];
};

/// One WMMA of 16x16x16 onto zero.
template <bool Bf16>
__device__ __forceinline__ gravel_wmma_f32 wmma_once(const WmmaOperand &a, const WmmaOperand &b) {
  const gravel_wmma_f32 zero = {};
  if constexpr (Bf16) {
    const auto x = __builtin_bit_cast(gravel_wmma_bf16, a);
    const auto y = __builtin_bit_cast(gravel_wmma_bf16, b);
#if GRAVEL_WMMA == 11
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x, y, zero);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(x, y, zero);
#endif
  } else {
    const auto x = __builtin_bit_cast(gravel_wmma_f16, a);
    const auto y = __builtin_bit_cast(gravel_wmma_f16, b);
#if GRAVEL_WMMA == 11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, y, zero);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, y, zero);
#endif
  }
}

/// D = A * B + D, m16n8k16, on the matrix core. All 32 lanes call it together.
template <bool Bf16>
__device__ __forceinline__ void wmma_mma(Tile &c, const unsigned a[4], const unsigned b[2]) {
  const unsigned lane = __lane_id();
  const unsigned row = lane & 15u;       // WMMA's row of B^T (a column of B) and column of A^T (a row of A)
  const unsigned upper = lane >> 4;      // which half of the wavefront
  const unsigned source = (row & 7u) * 4u;
  const bool column_exists = row < 8u;   // B has 8 columns; WMMA's rows 8 to 15 are zero
  const bool lower_rows = row < 8u;      // rows 0 to 7 of A are in a0 and a2, rows 8 to 15 in a1 and a3
  WmmaOperand left;                      // B^T
  WmmaOperand right;                     // A^T
#pragma unroll
  for (unsigned x = 0; x < 4; ++x) {
    const unsigned b0 = __shfl(b[0], source + x, 32);
    const unsigned b1 = __shfl(b[1], source + x, 32);
    const unsigned a0 = __shfl(a[0], source + x, 32);
    const unsigned a1 = __shfl(a[1], source + x, 32);
    const unsigned a2 = __shfl(a[2], source + x, 32);
    const unsigned a3 = __shfl(a[3], source + x, 32);
    const unsigned low_k = lower_rows ? a0 : a1;   // k = 2x, 2x + 1
    const unsigned high_k = lower_rows ? a2 : a3;  // k = 8 + 2x, 9 + 2x
#if GRAVEL_WMMA == 11
    left.words[x] = column_exists ? b0 : 0u;
    left.words[4 + x] = column_exists ? b1 : 0u;
    right.words[x] = low_k;
    right.words[4 + x] = high_k;
#else
    left.words[x] = column_exists ? (upper ? b1 : b0) : 0u;
    right.words[x] = upper ? high_k : low_k;
#endif
  }

  const gravel_wmma_f32 product = wmma_once<Bf16>(left, right);
  // Lane 4g + x wants D[g][2x], D[g][2x + 1], D[g + 8][2x] and D[g + 8][2x + 1], that is WMMA's rows 2x and 2x + 1 of
  // columns g and g + 8.
  const unsigned g = lane >> 2;
  const unsigned x = lane & 3u;
  float found[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
#if GRAVEL_WMMA == 11
    // Row 2i + h is element i of lanes 16h + column.
    const float d0 = __shfl(product[i], g, 32);
    const float d1 = __shfl(product[i], g + 16, 32);
    const float d2 = __shfl(product[i], g + 8, 32);
    const float d3 = __shfl(product[i], g + 24, 32);
#else
    // Row r < 8 is element r of lanes 0 to 15.
    const float d0 = __shfl(product[2 * i], g, 32);
    const float d1 = __shfl(product[2 * i + 1], g, 32);
    const float d2 = __shfl(product[2 * i], g + 8, 32);
    const float d3 = __shfl(product[2 * i + 1], g + 8, 32);
#endif
    if (x == i) {
      found[0] = d0;
      found[1] = d1;
      found[2] = d2;
      found[3] = d3;
    }
  }

  (void)upper;
  c = Tile{__float_as_uint(__uint_as_float(c.d0) + found[0]), __float_as_uint(__uint_as_float(c.d1) + found[1]),
           __float_as_uint(__uint_as_float(c.d2) + found[2]), __float_as_uint(__uint_as_float(c.d3) + found[3])};
}

/// D = A * B + D with FP16 A and B, m16n8k16.
__device__ __forceinline__ void mma_f16(Tile &c, const unsigned a[4], const unsigned b[2]) { wmma_mma<false>(c, a, b); }

/// D = A * B + D with BF16 A and B, m16n8k16.
__device__ __forceinline__ void mma_bf16(Tile &c, const unsigned a[4], const unsigned b[2]) { wmma_mma<true>(c, a, b); }
