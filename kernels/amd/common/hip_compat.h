// Maps the CUDA names that `kernels/nvidia/common/` uses onto HIP for AMD's RDNA cards, in wave32. `build.rs` puts it
// before every AMD unit with `-include`, so the shared sources compile unchanged. See `docs/spec/amd.md`.
//
// The kernels are written for 32-lane warps (`GRAVEL_WARP`). RDNA runs wave32 natively, and every AMD variant is built
// for it; HIP's own `_sync` warp functions take 64-bit masks, so they are switched off (`HIP_DISABLE_WARP_SYNC_BUILTINS`
// on the command line) and the 32-bit forms below take their place. Every caller passes the full warp.
#pragma once

#include <hip/hip_runtime.h>

#ifndef HIP_DISABLE_WARP_SYNC_BUILTINS
#error "AMD units are built with -DHIP_DISABLE_WARP_SYNC_BUILTINS (crates/gravel-kernels/build/amd.rs)"
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "the kernels need wave32"
#endif

/// The lane `source` of the warp's `value`, in every lane. The mask is the full warp in every caller.
template <class T> __device__ __forceinline__ T __shfl_sync(unsigned, T value, int source, int width = 32) {
  return __shfl(value, source, width);
}

/// The value of lane `lane ^ mask`.
template <class T> __device__ __forceinline__ T __shfl_xor_sync(unsigned, T value, int mask, int width = 32) {
  return __shfl_xor(value, mask, width);
}

/// The value of lane `lane - distance`, or the lane's own below `distance`.
template <class T> __device__ __forceinline__ T __shfl_up_sync(unsigned, T value, unsigned distance, int width = 32) {
  return __shfl_up(value, distance, width);
}

/// The value of lane `lane + distance`, or the lane's own beyond the warp.
template <class T>
__device__ __forceinline__ T __shfl_down_sync(unsigned, T value, unsigned distance, int width = 32) {
  return __shfl_down(value, distance, width);
}

/// One bit per lane of the warp whose predicate is true. In wave32 the ballot has 32 bits.
__device__ __forceinline__ unsigned __ballot_sync(unsigned, int predicate) {
  return static_cast<unsigned>(__ballot(predicate));
}

/// Orders the warp's memory accesses and waits for its lanes. A wave32 wavefront executes in lock step, so this is
/// the fence pair around the wave barrier.
__device__ __forceinline__ void __syncwarp() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

/// A load that CUDA keeps out of L1. RDNA's L0 is write-through and not coherent across workgroups either way, and
/// every reader of such data runs after a launch boundary or a fence, so a plain load does.
template <class T> __device__ __forceinline__ T __ldcg(const T *from) { return *from; }

/// The offset of a pointer into shared memory (LDS), as CUDA's 32-bit shared address.
__device__ __forceinline__ size_t __cvta_generic_to_shared(const void *pointer) {
  return reinterpret_cast<size_t>((__attribute__((address_space(3))) const void *)pointer);
}

/// Stops the wavefront: a kernel that reaches a primitive this architecture lacks fails loudly.
#ifndef __trap
#define __trap() __builtin_trap()
#endif

/// Core clocks in the sense of `clock64()`'s callers, which bound waits assuming at most 4 clocks a nanosecond. RDNA's
/// cycle counter is the shader clock, which gfx11 reads as a 20-bit register that wraps within a millisecond, so the
/// constant 100 MHz wall clock stands in, scaled to exactly 4 a nanosecond: a wait lasts what its limit says.
__device__ __forceinline__ long long gravel_clock64() { return wall_clock64() * 40; }

/// See `gravel_clock64`.
#define clock64() gravel_clock64()

/// Loads 16 bytes in one access from memory that another device writes: volatile, so that it keeps its place after a
/// wait and is never served from a register.
__device__ __forceinline__ void gravel_load_volatile16(unsigned out[4], const void *from) {
  typedef unsigned word4 __attribute__((ext_vector_type(4)));
  const word4 value = *static_cast<const volatile word4 *>(from);
  out[0] = value.x;
  out[1] = value.y;
  out[2] = value.z;
  out[3] = value.w;
}
