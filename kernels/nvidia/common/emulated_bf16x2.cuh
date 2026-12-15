// The BF16 pair arithmetic of `native_bf16x2.cuh` as sm_80 fused multiply-adds, which round once, as the
// add and multiply do. Same bits for every input that is not NaN (`emulation_check.cu`).
//
// The standard names are defined unless GRAVEL_EMULATION_CHECK is, so the check can hold both forms.
#pragma once

/// a + b as a * 1 + b.
__device__ __forceinline__ unsigned emulated_add_bf16x2(unsigned a, unsigned b) {
  unsigned lanes;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(lanes) : "r"(a), "r"(0x3f803f80u), "r"(b));
  return lanes;
}

/// a * b as a * b + (-0), which keeps the sign of a zero product.
__device__ __forceinline__ unsigned emulated_mul_bf16x2(unsigned a, unsigned b) {
  unsigned lanes;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(lanes) : "r"(a), "r"(b), "r"(0x80008000u));
  return lanes;
}

#ifndef GRAVEL_EMULATION_CHECK
/// Adds two BF16 pairs lane by lane.
__device__ __forceinline__ unsigned add_bf16x2(unsigned a, unsigned b) { return emulated_add_bf16x2(a, b); }

/// Multiplies two BF16 pairs lane by lane. Exact for E2M1 times E4M3: 2 and 4 bits of significand.
__device__ __forceinline__ unsigned mul_bf16x2(unsigned a, unsigned b) { return emulated_mul_bf16x2(a, b); }
#endif
