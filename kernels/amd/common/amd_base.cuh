// The primitives of `kernels/nvidia/common/native_base.cuh` for AMD's RDNA, except the 16-bit matrix products, which
// each variant takes from `amd_mma_fma.cuh` or `amd_mma_wmma.cuh`. The algorithms are those of NVIDIA's portable path
// below sm_80 (`portable_base.cuh`), which runs on the cards here as `sm_120_fp32`:
//
// - Rounding to BF16 is integer arithmetic, with the bits of `cvt.rn.bf16.f32`.
// - `cp.async` copies become plain 16-byte loads and stores into LDS, finished when they return.
// - The warp sum is five shuffles.
// - Acquire and release at system scope are HIP's scoped atomics, which order accesses to fine-grained (coherent)
//   host memory, the kind `hipHostMalloc` returns by default and the mailboxes live in.
#pragma once

/// Every lane of a warp.
#define GRAVEL_FULL_WARP 0xffffffffu

/// The lane of this thread in its wavefront.
__device__ __forceinline__ unsigned portable_lane() { return __lane_id(); }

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

/// Rounds to BF16, to nearest with ties to even: add just under half a unit of the last place, plus the lowest kept
/// bit, and truncate. Infinities and overflow to infinity come out right; a NaN becomes 0x7fff.
__device__ __forceinline__ unsigned short f32_to_bf16(float value) {
  const unsigned bits = __float_as_uint(value);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return 0x7fffu;
  }

  return static_cast<unsigned short>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

/// Rounds two values to BF16, `low` to the low lane.
__device__ __forceinline__ unsigned f32x2_to_bf16x2(float low, float high) {
  return static_cast<unsigned>(f32_to_bf16(low)) | (static_cast<unsigned>(f32_to_bf16(high)) << 16);
}

/// Copies 16 bytes into LDS at the shared address `to`, or writes 16 zeros there if `valid` is false. The copy has
/// finished when this returns, so the groups below are empty.
__device__ __forceinline__ void copy_async(unsigned to, const void *from, bool valid) {
  uint4 value = make_uint4(0u, 0u, 0u, 0u);
  if (valid) {
    value = *static_cast<const uint4 *>(from);
  }

  *(__attribute__((address_space(3))) uint4 *)(static_cast<size_t>(to)) = value;
}

/// Nothing to close: every copy has finished.
__device__ __forceinline__ void commit_copies() {}

/// Nothing to wait for: every copy has finished.
template <unsigned N> __device__ __forceinline__ void wait_copies() {}

/// The sum of `value` over the lanes of the full warp, in every lane.
__device__ __forceinline__ unsigned warp_add(unsigned value) {
#pragma unroll
  for (unsigned distance = 16; distance > 0; distance /= 2) {
    value += __shfl_xor(value, distance, 32);
  }

  return value;
}

/// Reads a word of memory that another device or the host writes, and orders every later access after it.
__device__ __forceinline__ unsigned load_acquire_sys(const unsigned *word) {
  return __hip_atomic_load(word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

/// The 64-bit form of `load_acquire_sys`.
__device__ __forceinline__ unsigned long long load_acquire_sys(const unsigned long long *word) {
  return __hip_atomic_load(word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

/// Writes a 32-bit word that another device or the host reads, after every earlier access.
#define STORE_RELEASE_SYS_32(word, value)                                                                     \
  __hip_atomic_store(static_cast<unsigned *>(word), static_cast<unsigned>(value), __ATOMIC_RELEASE,            \
                     __HIP_MEMORY_SCOPE_SYSTEM)

/// The 64-bit form of `STORE_RELEASE_SYS_32`.
#define STORE_RELEASE_SYS_64(word, value)                                                                     \
  __hip_atomic_store(static_cast<unsigned long long *>(word), static_cast<unsigned long long>(value),           \
                     __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)
