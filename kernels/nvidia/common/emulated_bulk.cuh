// The copy ring of `native_bulk.cuh` in sm_80 instructions: 16-byte `cp.async` copies, and an mbarrier that each
// lane of the issuing warp arrives on once its copies have landed (`cp.async.mbarrier.arrive.noinc`). The data in
// shared memory, and so every result, is the same as with bulk copies.
#pragma once

/// Initializes a stage's barrier, from one thread: one arrival a phase from each lane of the issuing warp.
__device__ __forceinline__ void ring_init(unsigned long long *bar) {
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" : : "r"(address), "r"(GRAVEL_WARP) : "memory");
}

/// Nothing to publish: the block barrier that follows initialization orders it before every use.
__device__ __forceinline__ void ring_init_done() {}

/// Nothing to arm: the barrier counts lanes, not bytes.
__device__ __forceinline__ void ring_expect(unsigned long long *, unsigned) {}

/// Starts copying `bytes`, a multiple of 16 with both ends 16-byte aligned, into shared memory.
__device__ __forceinline__ void bulk_copy(void *to, const void *from, unsigned bytes,
                                          unsigned long long *) {
  const unsigned target = static_cast<unsigned>(__cvta_generic_to_shared(to));
  const char *source = static_cast<const char *>(from);
  for (unsigned offset = 0; offset < bytes; offset += 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :
                 : "r"(target + offset), "l"(source + offset)
                 : "memory");
  }
}

/// Ends a stage's copies, from every lane of the issuing warp: the lane arrives once all its copies so far have
/// landed. Every lane must call it, or the phase never completes.
__device__ __forceinline__ void ring_issued(unsigned long long *bar) {
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" : : "r"(address) : "memory");
}

/// Waits until a stage's mbarrier has completed the phase of the given parity.
__device__ __forceinline__ void ring_wait(unsigned long long *bar, unsigned parity) {
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  unsigned done = 0;
  while (done == 0) {
    asm volatile("{ .reg .pred __$ready; mbarrier.test_wait.parity.shared.b64 __$ready, [%1], %2; "
                 "selp.u32 %0, 1, 0, __$ready; }"
                 : "=r"(done)
                 : "r"(address), "r"(parity)
                 : "memory");
  }
}
