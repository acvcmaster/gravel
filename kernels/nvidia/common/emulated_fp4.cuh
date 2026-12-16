// The E2M1 weight decode of `native_fp4.cuh` in sm_80 instructions, with the same bits for every input
// (`emulation_check.cu`). There is no FP4 arithmetic (the owner's decision of 2026-12-15): `mma_fp4` and the rounding
// of activations to E2M1 trap, GRAVEL_FP4_MMA is 0, and the host refuses the W4A4 paths on such a variant
// (`gravel_kernels::arch::Variant::fp4_mma`).
//
// Needs `e4m3x2_to_f16x2`, so it comes after an FP8 header. The standard names are defined unless
// GRAVEL_EMULATION_CHECK is, so the check can hold both forms.
#pragma once

/// Decodes one byte of two E2M1 codes to FP16. `prmt` looks up the high byte of each magnitude in an
/// 8-entry table: 0, 0.5, 1, 1.5, 2, 3, 4 and 6 are 0x00, 0x38, 0x3c, 0x3e, 0x40, 0x42, 0x44 and 0x46. The low
/// bytes are 0, and the sign bits move to the top of each lane.
__device__ __forceinline__ unsigned emulated_e2m1x2_to_f16x2(unsigned short byte) {
  const unsigned code = byte;
  const unsigned select = ((code & 0x07u) << 4) | ((code & 0x70u) << 8);
  return __byte_perm(0x3e3c3800u, 0x46444240u, select) | ((code & 0x08u) << 12) |
         ((code & 0x80u) << 24);
}

/// Decodes one byte of two E2M1 codes to BF16: two table lookups, for the high bytes (0x00, 0x3f, 0x3f, 0x3f,
/// 0x40, 0x40, 0x40, 0x40) and the low bytes (0x00, 0x00, 0x80, 0xc0, 0x00, 0x40, 0x80, 0xc0).
__device__ __forceinline__ unsigned emulated_e2m1x2_to_bf16x2(unsigned short byte) {
  const unsigned code = byte;
  const unsigned high = __byte_perm(0x3f3f3f00u, 0x40404040u, ((code & 0x07u) << 4) | ((code & 0x70u) << 8));
  const unsigned low = __byte_perm(0xc0800000u, 0xc0804000u, (code & 0x07u) | ((code & 0x70u) << 4));
  return high | low | ((code & 0x08u) << 12) | ((code & 0x80u) << 24);
}

/// Decodes two E4M3 bytes to BF16 through FP16 and FP32, all exact.
__device__ __forceinline__ unsigned emulated_e4m3x2_to_bf16x2(unsigned short bytes) {
  const unsigned halves = e4m3x2_to_f16x2(bytes);
  const float low = f16_to_f32(static_cast<unsigned short>(halves & 0xffffu));
  const float high = f16_to_f32(static_cast<unsigned short>(halves >> 16));
  unsigned lanes;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lanes) : "f"(high), "f"(low));
  return lanes;
}

#ifndef GRAVEL_EMULATION_CHECK
/// The FP4 tensor core is absent: `mma_fp4` traps.
#define GRAVEL_FP4_MMA 0

/// Stands in for the block-scaled FP4 product, which this architecture lacks. The host never launches a kernel
/// that reaches it; if one does, the launch fails loudly instead of computing something else.
__device__ __forceinline__ void mma_fp4(Tile &, const unsigned[4], const unsigned[2], unsigned, unsigned) {
  __trap();
}

/// Decodes one byte of two E2M1 codes to FP16, low nibble to the low lane.
__device__ __forceinline__ unsigned e2m1x2_to_f16x2(unsigned short byte) {
  return emulated_e2m1x2_to_f16x2(byte);
}

/// Decodes one byte of two E2M1 codes to BF16, low nibble to the low lane.
__device__ __forceinline__ unsigned e2m1x2_to_bf16x2(unsigned short byte) {
  return emulated_e2m1x2_to_bf16x2(byte);
}

/// Decodes two E4M3 bytes to BF16, the low byte to the low lane.
__device__ __forceinline__ unsigned e4m3x2_to_bf16x2(unsigned short bytes) {
  return emulated_e4m3x2_to_bf16x2(bytes);
}

/// Stands in for rounding activations to E2M1, which only the W4A4 paths do. Not emulated, as `mma_fp4` is not.
__device__ __forceinline__ unsigned char f32x2_to_e2m1x2(float, float) {
  __trap();
  return 0;
}
#endif
