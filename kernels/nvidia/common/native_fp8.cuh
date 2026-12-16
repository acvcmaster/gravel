// The E4M3 conversions to and from FP16 and FP32, in the instructions of sm_89 and later.
#pragma once

/// Decodes two E4M3 bytes to FP16, the low byte to the low lane.
__device__ __forceinline__ unsigned e4m3x2_to_f16x2(unsigned short bytes) {
  unsigned lanes;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(lanes) : "h"(bytes));
  return lanes;
}

/// Rounds a non-negative value to an E4M3 byte, to nearest with ties to even, saturating at 448.
__device__ __forceinline__ unsigned char f32_to_e4m3(float value) {
  unsigned short bytes;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(bytes) : "f"(value), "f"(0.0f));
  return static_cast<unsigned char>(bytes);
}
