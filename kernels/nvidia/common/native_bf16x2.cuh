// BF16 pair arithmetic, in the instructions of sm_90 and later.
#pragma once

/// Adds two BF16 pairs lane by lane.
__device__ __forceinline__ unsigned add_bf16x2(unsigned a, unsigned b) {
  unsigned lanes;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(lanes) : "r"(a), "r"(b));
  return lanes;
}

/// Multiplies two BF16 pairs lane by lane. Exact for E2M1 times E4M3: 2 and 4 bits of significand.
__device__ __forceinline__ unsigned mul_bf16x2(unsigned a, unsigned b) {
  unsigned lanes;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(lanes) : "r"(a), "r"(b));
  return lanes;
}
