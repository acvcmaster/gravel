// The BF16 pair arithmetic of `native_bf16x2.cuh` in FP32, for the variants below sm_80, which have no BF16
// instructions. Each lane widens exactly, adds or multiplies in FP32 and rounds once more to BF16 with
// `portable_f32_to_bf16`. `emulation_check.cu` compares both with the instructions over every pair of BF16 values.
//
// The standard names are defined unless GRAVEL_EMULATION_CHECK is, so the check can hold both forms.
#pragma once

/// a + b, lane by lane, through FP32.
__device__ __forceinline__ unsigned portable_add_bf16x2(unsigned a, unsigned b) {
  const float2 x = portable_bf16x2_to_f32x2(a);
  const float2 y = portable_bf16x2_to_f32x2(b);
  return portable_f32x2_to_bf16x2(__fadd_rn(x.x, y.x), __fadd_rn(x.y, y.y));
}

/// a * b, lane by lane, through FP32. The product of two BF16 values has at most 16 significant bits, so the FP32
/// product is exact unless it is subnormal.
__device__ __forceinline__ unsigned portable_mul_bf16x2(unsigned a, unsigned b) {
  const float2 x = portable_bf16x2_to_f32x2(a);
  const float2 y = portable_bf16x2_to_f32x2(b);
  return portable_f32x2_to_bf16x2(__fmul_rn(x.x, y.x), __fmul_rn(x.y, y.y));
}

#ifndef GRAVEL_EMULATION_CHECK
/// Adds two BF16 pairs lane by lane.
__device__ __forceinline__ unsigned add_bf16x2(unsigned a, unsigned b) { return portable_add_bf16x2(a, b); }

/// Multiplies two BF16 pairs lane by lane. Exact for E2M1 times E4M3: 2 and 4 bits of significand.
__device__ __forceinline__ unsigned mul_bf16x2(unsigned a, unsigned b) { return portable_mul_bf16x2(a, b); }
#endif
