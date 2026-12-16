// The 16-bit m16n8k16 matrix products of `mma.sync` as FP32 fused multiply-adds, for RDNA 2 (gfx10.3), which has no
// matrix cores, and for the forced-only `*_fma` variants of the later families. The algorithm of NVIDIA's portable path
// (`portable_base.cuh`, run here as `sm_120_fp32`): every BF16 and FP16 operand widens to FP32 exactly, and each output
// sums its 16 products in k order onto the accumulator. The registers are those of `mma.sync.m16n8k16` in the PTX ISA:
// for lane 4g + x, a0 holds row g at k = 2x, 2x + 1; a1 row g + 8 at the same k; a2 and a3 the same rows at k + 8; b0
// column g at k = 2x, 2x + 1 and b1 at k + 8; d0 and d1 row g, columns 2x and 2x + 1; d2 and d3 row g + 8.
#pragma once

/// D = A * B + D, m16n8k16, in FP32 fused multiply-adds: 32 shuffles and 64 fused multiply-adds a lane. All 32 lanes
/// call it together.
template <bool Bf16>
__device__ __forceinline__ void portable_mma(Tile &c, const unsigned a[4], const unsigned b[2]) {
  const unsigned lane = portable_lane();
  const unsigned quad = lane & ~3u;
  const unsigned column = (lane & 3u) * 8u;
  float d0 = __uint_as_float(c.d0);
  float d1 = __uint_as_float(c.d1);
  float d2 = __uint_as_float(c.d2);
  float d3 = __uint_as_float(c.d3);
#pragma unroll
  for (unsigned half = 0; half < 2; ++half) {
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      const float2 top = portable_widen<Bf16>(__shfl(a[2 * half], quad + j, 32));
      const float2 bottom = portable_widen<Bf16>(__shfl(a[2 * half + 1], quad + j, 32));
      const float2 left = portable_widen<Bf16>(__shfl(b[half], column + j, 32));
      const float2 right = portable_widen<Bf16>(__shfl(b[half], column + 4 + j, 32));
      d0 = fmaf(top.y, left.y, fmaf(top.x, left.x, d0));
      d1 = fmaf(top.y, right.y, fmaf(top.x, right.x, d1));
      d2 = fmaf(bottom.y, left.y, fmaf(bottom.x, left.x, d2));
      d3 = fmaf(bottom.y, right.y, fmaf(bottom.x, right.x, d3));
    }
  }

  c = Tile{__float_as_uint(d0), __float_as_uint(d1), __float_as_uint(d2), __float_as_uint(d3)};
}

/// D = A * B + D with FP16 A and B, m16n8k16.
__device__ __forceinline__ void mma_f16(Tile &c, const unsigned a[4], const unsigned b[2]) {
  portable_mma<false>(c, a, b);
}

/// D = A * B + D with BF16 A and B, m16n8k16.
__device__ __forceinline__ void mma_bf16(Tile &c, const unsigned a[4], const unsigned b[2]) {
  portable_mma<true>(c, a, b);
}
