// The E2M1 conversions and the block-scaled FP4 tensor core, in the instructions of sm_120a.
#pragma once

/// The FP4 tensor core is present: `mma_fp4` runs.
#define GRAVEL_FP4_MMA 1

/// D = A * B + D with E2M1 A and B and block scales, m16n8k64. Blocks hold 16 values.
__device__ __forceinline__ void mma_fp4(Tile &c, const unsigned a[4], const unsigned b[2],
                                        unsigned scale_a, unsigned scale_b) {
  unsigned d0, d1, d2, d3;
  asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1."
      "f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},%14,{0,0},%15,{0,0};"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c.d0), "r"(c.d1),
        "r"(c.d2), "r"(c.d3), "r"(scale_a), "r"(scale_b));
  c = Tile{d0, d1, d2, d3};
}

/// Decodes one byte of two E2M1 codes to FP16, low nibble to the low lane.
__device__ __forceinline__ unsigned e2m1x2_to_f16x2(unsigned short byte) {
  unsigned lanes;
  asm("{ .reg .b8 __$low, __$high; mov.b16 {__$low, __$high}, %1; "
      "cvt.rn.f16x2.e2m1x2 %0, __$low; }"
      : "=r"(lanes)
      : "h"(byte));
  return lanes;
}

/// Decodes one byte of two E2M1 codes to BF16, low nibble to the low lane.
__device__ __forceinline__ unsigned e2m1x2_to_bf16x2(unsigned short byte) {
  unsigned lanes;
  asm("{ .reg .b8 __$low, __$high; mov.b16 {__$low, __$high}, %1; "
      "cvt.rn.bf16x2.e2m1x2 %0, __$low; }"
      : "=r"(lanes)
      : "h"(byte));
  return lanes;
}

/// Decodes two E4M3 bytes to BF16, the low byte to the low lane.
__device__ __forceinline__ unsigned e4m3x2_to_bf16x2(unsigned short bytes) {
  unsigned lanes;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(lanes) : "h"(bytes));
  return lanes;
}

/// Rounds two values to E2M1 codes in one byte, low nibble from `low`. Rounds to nearest with ties
/// to the even code and saturates at +-6.
__device__ __forceinline__ unsigned char f32x2_to_e2m1x2(float low, float high) {
  unsigned short byte;
  asm("{ .reg .b8 __$byte; cvt.rn.satfinite.e2m1x2.f32 __$byte, %2, %1; "
      "mov.b16 %0, {__$byte, 0}; }"
      : "=h"(byte)
      : "f"(low), "f"(high));
  return static_cast<unsigned char>(byte);
}
