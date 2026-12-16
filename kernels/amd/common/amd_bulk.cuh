// The copy ring of `moe_wide.cu` for AMD's RDNA, which has neither bulk copies nor mbarriers: the algorithm of NVIDIA's
// portable path (`portable_bulk.cuh`). The issuing warp copies with plain 16-byte loads and stores into LDS, and a word
// of LDS stands in for the stage's barrier: each lane of the issuing warp adds 1 once its copies are stored, so phase n
// has completed when the word reaches 32 (n + 1). The data in LDS, and so every result, is the same as with bulk copies.
#pragma once

/// The barrier's word: the low half of the 64-bit mbarrier slot.
__device__ __forceinline__ unsigned *ring_word(unsigned long long *bar) { return reinterpret_cast<unsigned *>(bar); }

/// Initializes a stage's barrier, from one thread: no arrivals yet.
__device__ __forceinline__ void ring_init(unsigned long long *bar) {
  *const_cast<volatile unsigned *>(ring_word(bar)) = 0u;
}

/// Nothing to publish: the block barrier that follows initialization orders it before every use.
__device__ __forceinline__ void ring_init_done() {}

/// Nothing to arm: the barrier counts lanes, not bytes.
__device__ __forceinline__ void ring_expect(unsigned long long *, unsigned) {}

/// Copies `bytes`, a multiple of 16 with both ends 16-byte aligned, into LDS, and returns once it is there.
__device__ __forceinline__ void bulk_copy(void *to, const void *from, unsigned bytes, unsigned long long *) {
  uint4 *target = static_cast<uint4 *>(to);
  const uint4 *source = static_cast<const uint4 *>(from);
  for (unsigned unit = 0; unit < bytes / 16; ++unit) {
    target[unit] = source[unit];
  }
}

/// Ends a stage's copies, from every lane of the issuing warp: the lane's stores are made visible to the block, then
/// it arrives. Every lane must call it, or the phase never completes.
__device__ __forceinline__ void ring_issued(unsigned long long *bar) {
  __threadfence_block();
  atomicAdd(ring_word(bar), 1u);
}

/// Waits until a stage's barrier has completed the phase of the given parity: until the number of completed phases,
/// arrivals / 32, has the other parity.
__device__ __forceinline__ void ring_wait(unsigned long long *bar, unsigned parity) {
  const volatile unsigned *word = ring_word(bar);
  while (((*word / GRAVEL_WARP) & 1u) == parity) {
  }

  __threadfence_block();
}
