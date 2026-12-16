// The block barrier, the timer and the 16-byte global accesses that `moe.cuh` writes as PTX for NVIDIA, for AMD's
// RDNA. `moe.cuh` includes this instead of its PTX when `GRAVEL_AMD` is set.
#pragma once

/// Waits for every thread of the block.
#define BARRIER() __syncthreads()

/// Ticks of RDNA's constant-rate wall clock (`s_memrealtime`) per microsecond: 100 MHz on every RDNA card, which
/// `hipDeviceAttributeWallClockRate` reports and the host checks when it opens the card.
#define GRAVEL_WALL_CLOCK_PER_US 100ull

/// Reads the wall clock in nanoseconds, as NVIDIA's `%globaltimer`. Only differences are used, for time limits.
__device__ __forceinline__ unsigned long long now_ns() {
  return static_cast<unsigned long long>(wall_clock64()) * (1000ull / GRAVEL_WALL_CLOCK_PER_US);
}

/// Loads 16 bytes in one access.
__device__ __forceinline__ void load_words(unsigned out[4], const void *from) {
  const uint4 value = *static_cast<const uint4 *>(from);
  out[0] = value.x;
  out[1] = value.y;
  out[2] = value.z;
  out[3] = value.w;
}

/// Loads 16 bytes in one access from memory that another device writes. Unlike `load_words`, it keeps its place
/// after a wait.
__device__ __forceinline__ void load_mapped(unsigned out[4], const void *from) { gravel_load_volatile16(out, from); }

/// Stores 16 bytes in one access.
__device__ __forceinline__ void store_words(void *to, const unsigned in[4]) {
  *static_cast<uint4 *>(to) = make_uint4(in[0], in[1], in[2], in[3]);
}
