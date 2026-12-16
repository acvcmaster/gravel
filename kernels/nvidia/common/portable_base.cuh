// The primitives of `native_base.cuh` in sm_60 instructions, for the variants below sm_80 (Pascal, Volta, Turing) and
// for `sm_120_fp32`, which builds the same sources for the cards here. See `docs/spec/gpu-archs.md`, "Below compute
// capability 8.0".
//
// - The 16-bit tensor core products become FP32 fused multiply-adds: every BF16 and FP16 operand widens to FP32
//   exactly, and each output sums its 16 products in k order onto the accumulator. The tensor core sums in another
//   order, so the bits differ from the variants from sm_80 on, by rounding only.
// - Rounding to BF16 is integer arithmetic, with the same bits as `cvt.rn.bf16.f32` (`emulation_check.cu`).
// - `cp.async` copies become plain 16-byte loads and stores, finished when they return.
// - The warp sum is five shuffles; acquire and release at system scope are volatile accesses with a system fence.
//
// The standard names are defined unless GRAVEL_EMULATION_CHECK is, so the check can hold both forms of the rounding.
#pragma once

/// Every lane of a warp.
#define GRAVEL_FULL_WARP 0xffffffffu

/// The lane of this thread in its warp.
__device__ __forceinline__ unsigned portable_lane() {
  unsigned lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  return lane;
}

/// Widens the two FP16 lanes of a word to FP32, exactly, the low lane to `x`.
__device__ __forceinline__ float2 portable_f16x2_to_f32x2(unsigned pair) {
  return float2{f16_to_f32(static_cast<unsigned short>(pair & 0xffffu)),
                f16_to_f32(static_cast<unsigned short>(pair >> 16))};
}

/// Widens the two BF16 lanes of a word to FP32, exactly, the low lane to `x`.
__device__ __forceinline__ float2 portable_bf16x2_to_f32x2(unsigned pair) {
  return float2{__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u)};
}

/// Widens one word of two 16-bit lanes, BF16 or FP16.
template <bool Bf16> __device__ __forceinline__ float2 portable_widen(unsigned pair) {
  if constexpr (Bf16) {
    return portable_bf16x2_to_f32x2(pair);
  } else {
    return portable_f16x2_to_f32x2(pair);
  }
}

/// D = A * B + D, m16n8k16, in FP32 fused multiply-adds. The registers are those of `mma.sync.m16n8k16` in the PTX
/// ISA: for lane 4g + x, a0 holds row g at k = 2x, 2x + 1; a1 row g + 8 at the same k; a2 and a3 the same rows at
/// k + 8; b0 column g at k = 2x, 2x + 1 and b1 at k + 8; d0 and d1 row g, columns 2x and 2x + 1; d2 and d3 row g + 8.
/// (`tensor_core.cuh` describes the same product with its rows and k relabelled.) A lane gathers its two rows from
/// the four lanes of its quad and its two columns from lanes 8x to 8x + 7: 32 shuffles and 64 fused multiply-adds.
/// All 32 lanes must call it together, as with the instruction.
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
      const float2 top = portable_widen<Bf16>(__shfl_sync(GRAVEL_FULL_WARP, a[2 * half], quad + j));
      const float2 bottom = portable_widen<Bf16>(__shfl_sync(GRAVEL_FULL_WARP, a[2 * half + 1], quad + j));
      const float2 left = portable_widen<Bf16>(__shfl_sync(GRAVEL_FULL_WARP, b[half], column + j));
      const float2 right = portable_widen<Bf16>(__shfl_sync(GRAVEL_FULL_WARP, b[half], column + 4 + j));
      d0 = fmaf(top.y, left.y, fmaf(top.x, left.x, d0));
      d1 = fmaf(top.y, right.y, fmaf(top.x, right.x, d1));
      d2 = fmaf(bottom.y, left.y, fmaf(bottom.x, left.x, d2));
      d3 = fmaf(bottom.y, right.y, fmaf(bottom.x, right.x, d3));
    }
  }

  c = Tile{__float_as_uint(d0), __float_as_uint(d1), __float_as_uint(d2), __float_as_uint(d3)};
}

/// Rounds to BF16, to nearest with ties to even: add just under half a unit of the last place, plus the lowest kept
/// bit, and truncate. Infinities and overflow to infinity come out right; a NaN becomes 0x7fff.
__device__ __forceinline__ unsigned short portable_f32_to_bf16(float value) {
  const unsigned bits = __float_as_uint(value);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return 0x7fffu;
  }

  return static_cast<unsigned short>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

/// Rounds two values to BF16, `low` to the low lane.
__device__ __forceinline__ unsigned portable_f32x2_to_bf16x2(float low, float high) {
  return static_cast<unsigned>(portable_f32_to_bf16(low)) |
         (static_cast<unsigned>(portable_f32_to_bf16(high)) << 16);
}

#ifndef GRAVEL_EMULATION_CHECK
/// D = A * B + D with FP16 A and B, m16n8k16.
__device__ __forceinline__ void mma_f16(Tile &c, const unsigned a[4], const unsigned b[2]) {
  portable_mma<false>(c, a, b);
}

/// D = A * B + D with BF16 A and B, m16n8k16.
__device__ __forceinline__ void mma_bf16(Tile &c, const unsigned a[4], const unsigned b[2]) {
  portable_mma<true>(c, a, b);
}

/// Rounds to BF16, to nearest with ties to even.
__device__ __forceinline__ unsigned short f32_to_bf16(float value) { return portable_f32_to_bf16(value); }

/// Rounds two values to BF16, `low` to the low lane.
__device__ __forceinline__ unsigned f32x2_to_bf16x2(float low, float high) {
  return portable_f32x2_to_bf16x2(low, high);
}

/// Copies 16 bytes into shared memory, or writes 16 zeros there if `valid` is false. The copy has finished when this
/// returns, so the groups below are empty.
__device__ __forceinline__ void copy_async(unsigned to, const void *from, bool valid) {
  uint4 value = make_uint4(0u, 0u, 0u, 0u);
  if (valid) {
    value = __ldcg(static_cast<const uint4 *>(from));
  }

  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(to), "r"(value.x), "r"(value.y), "r"(value.z),
               "r"(value.w)
               : "memory");
}

/// Nothing to close: every copy has finished.
__device__ __forceinline__ void commit_copies() {}

/// Nothing to wait for: every copy has finished.
template <unsigned N> __device__ __forceinline__ void wait_copies() {}

/// The sum of `value` over the lanes of the full warp, in every lane.
__device__ __forceinline__ unsigned warp_add(unsigned value) {
#pragma unroll
  for (unsigned distance = 16; distance > 0; distance /= 2) {
    value += __shfl_xor_sync(GRAVEL_FULL_WARP, value, distance);
  }

  return value;
}

/// Reads a word of memory that another device or the host writes, and orders every later access after it.
__device__ __forceinline__ unsigned load_acquire_sys(const unsigned *word) {
  const unsigned seen = *const_cast<const volatile unsigned *>(word);
  __threadfence_system();
  return seen;
}

/// The 64-bit form of `load_acquire_sys`.
__device__ __forceinline__ unsigned long long load_acquire_sys(const unsigned long long *word) {
  const unsigned long long seen = *const_cast<const volatile unsigned long long *>(word);
  __threadfence_system();
  return seen;
}

/// Writes a 32-bit word that another device or the host reads, after every earlier access.
#define STORE_RELEASE_SYS_32(word, value)                                                                     \
  do {                                                                                                         \
    __threadfence_system();                                                                                    \
    *static_cast<volatile unsigned *>(word) = (value);                                                         \
  } while (0)

/// The 64-bit form of `STORE_RELEASE_SYS_32`.
#define STORE_RELEASE_SYS_64(word, value)                                                                     \
  do {                                                                                                         \
    __threadfence_system();                                                                                    \
    *static_cast<volatile unsigned long long *>(word) = (value);                                               \
  } while (0)
#endif
