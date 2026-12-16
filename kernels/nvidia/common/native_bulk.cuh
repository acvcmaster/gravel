// The copy ring of `moe_wide.cu` on bulk copies and transaction-counting mbarriers, sm_90 and later.
//
// One thread arms a stage's barrier with the bytes it expects (`ring_expect`), lanes of the first warp start
// bulk copies that complete on it (`bulk_copy`), and every thread waits on the phase (`ring_wait`).
#pragma once

/// Initializes a stage's barrier, from one thread: one arrival a phase, the arming one.
__device__ __forceinline__ void ring_init(unsigned long long *bar) {
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(address) : "memory");
}

/// Makes the initialized barriers visible to the copy engine, from the thread that initialized them.
__device__ __forceinline__ void ring_init_done() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

/// Arms a stage's barrier for `bytes` of copies, from one lane of the issuing warp.
__device__ __forceinline__ void ring_expect(unsigned long long *bar, unsigned bytes) {
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile(
      "{ .reg .b64 __$ignored; mbarrier.arrive.expect_tx.shared::cta.b64 __$ignored, [%0], %1; }"
      :
      : "r"(address), "r"(bytes)
      : "memory");
}

/// Starts a bulk copy of `bytes` into shared memory, completing on `bar`.
__device__ __forceinline__ void bulk_copy(void *to, const void *from, unsigned bytes,
                                          unsigned long long *bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      :
      : "r"(static_cast<unsigned>(__cvta_generic_to_shared(to))), "l"(from), "r"(bytes),
        "r"(static_cast<unsigned>(__cvta_generic_to_shared(bar)))
      : "memory");
}

/// Ends a stage's copies, from every lane of the issuing warp. Bulk copies count themselves: nothing to do.
__device__ __forceinline__ void ring_issued(unsigned long long *) {}

/// Waits until a stage's mbarrier has completed the phase of the given parity.
__device__ __forceinline__ void ring_wait(unsigned long long *bar, unsigned parity) {
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  unsigned done = 0;
  while (done == 0) {
    asm volatile("{ .reg .pred __$ready; mbarrier.try_wait.parity.shared::cta.b64 __$ready, [%1], %2; "
                 "selp.u32 %0, 1, 0, __$ready; }"
                 : "=r"(done)
                 : "r"(address), "r"(parity)
                 : "memory");
  }
}
