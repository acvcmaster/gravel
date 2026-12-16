// The primitives that every variant from sm_80 on has as instructions: the 16-bit tensor core products, rounding to
// BF16, `cp.async`, the warp sum and the system-scope acquire and release. `portable_base.cuh` has the same names in
// sm_60 instructions, for the variants below sm_80 (`docs/spec/gpu-archs.md`, "Below compute capability 8.0").
//
// Needs `Tile`, so `tensor_core.cuh` includes it through `arch.cuh`.
#pragma once

/// D = A * B + D with FP16 A and B, m16n8k16.
__device__ __forceinline__ void mma_f16(Tile &c, const unsigned a[4], const unsigned b[2]) {
  unsigned d0, d1, d2, d3;
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c.d0), "r"(c.d1),
        "r"(c.d2), "r"(c.d3));
  c = Tile{d0, d1, d2, d3};
}

/// D = A * B + D with BF16 A and B, m16n8k16.
__device__ __forceinline__ void mma_bf16(Tile &c, const unsigned a[4], const unsigned b[2]) {
  unsigned d0, d1, d2, d3;
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c.d0), "r"(c.d1),
        "r"(c.d2), "r"(c.d3));
  c = Tile{d0, d1, d2, d3};
}

/// Rounds to BF16, to nearest with ties to even.
__device__ __forceinline__ unsigned short f32_to_bf16(float value) {
  unsigned short half;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(half) : "f"(value));
  return half;
}

/// Rounds two values to BF16, `low` to the low lane.
__device__ __forceinline__ unsigned f32x2_to_bf16x2(float low, float high) {
  unsigned lanes;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lanes) : "f"(high), "f"(low));
  return lanes;
}

/// Starts copying 16 bytes into shared memory, or writing 16 zeros there if `valid` is false.
__device__ __forceinline__ void copy_async(unsigned to, const void *from, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(to), "l"(from), "r"(valid ? 16u : 0u)
               : "memory");
}

/// Closes the group of copies started since the last one.
__device__ __forceinline__ void commit_copies() { asm volatile("cp.async.commit_group;" ::: "memory"); }

/// Waits until at most `N` groups of copies are still running.
template <unsigned N> __device__ __forceinline__ void wait_copies() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

/// The sum of `value` over the lanes of the full warp, in every lane.
__device__ __forceinline__ unsigned warp_add(unsigned value) { return __reduce_add_sync(0xffffffffu, value); }

/// Reads a word of memory that another device or the host writes, and orders every later access after it.
__device__ __forceinline__ unsigned load_acquire_sys(const unsigned *word) {
  unsigned seen;
  asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(seen) : "l"(word) : "memory");
  return seen;
}

/// The 64-bit form of `load_acquire_sys`.
__device__ __forceinline__ unsigned long long load_acquire_sys(const unsigned long long *word) {
  unsigned long long seen;
  asm volatile("ld.global.acquire.sys.b64 %0, [%1];" : "=l"(seen) : "l"(word) : "memory");
  return seen;
}

/// Writes a 32-bit word that another device or the host reads, after every earlier access. A macro and not a
/// function: inlined through a function, the store schedules differently in `moe_plan`, and the sm_120a cubins
/// would no longer be byte for byte those of before.
#define STORE_RELEASE_SYS_32(word, value)                                                                     \
  asm volatile("st.global.release.sys.b32 [%0], %1;" : : "l"(word), "r"(value) : "memory")

/// The 64-bit form of `STORE_RELEASE_SYS_32`.
#define STORE_RELEASE_SYS_64(word, value)                                                                     \
  asm volatile("st.global.release.sys.b64 [%0], %1;" : : "l"(word), "l"(value) : "memory")
