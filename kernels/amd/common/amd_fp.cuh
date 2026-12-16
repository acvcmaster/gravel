// The E4M3 and E2M1 weight decode and the BF16 pair arithmetic for AMD's RDNA, which has none of NVIDIA's conversion
// instructions. The algorithms are those of NVIDIA's emulated and portable headers (`emulated_fp8.cuh`,
// `emulated_fp4.cuh`, `portable_bf16x2.cuh`), whose bits `emulation_check.cu` compares with the instructions on the
// cards here: every E2M1 and E4M3 value is exact in FP16 and BF16, so the decoded weights are the same bits everywhere.
//
// There is no FP4 arithmetic (the owner's decision of 2026-12-15): RDNA has no FP4 matrix core, so `mma_fp4` and the
// rounding of activations to E2M1 and E4M3 trap, GRAVEL_FP4_MMA is 0, and the host refuses `--prompt-fp4` on every AMD
// variant.
#pragma once

/// Decodes two E4M3 bytes to FP16. The 7 bits of exponent and significand, moved to the top of an FP16 significand,
/// are the value times 2^-8, subnormals included, so one exact multiply by 256 decodes them. 0x7f and 0xff are NaN.
__device__ __forceinline__ unsigned e4m3x2_to_f16x2(unsigned short bytes) {
  const unsigned code = bytes;
  const unsigned shifted = ((code & 0x007fu) << 7) | ((code & 0x7f00u) << 15);
  unsigned lanes = mul_f16x2(shifted, 0x5c005c00u);
  lanes |= ((code & 0x0080u) << 8) | ((code & 0x8000u) << 16);
  lanes = (code & 0x007fu) == 0x007fu ? (lanes & 0xffff0000u) | 0x7fffu : lanes;
  return (code & 0x7f00u) == 0x7f00u ? (lanes & 0x0000ffffu) | 0x7fff0000u : lanes;
}

/// Decodes one byte of two E2M1 codes to FP16, low nibble to the low lane: the 3 magnitude bits index the high bytes
/// 0x00, 0x38, 0x3c, 0x3e, 0x40, 0x42, 0x44 and 0x46 (0 to 6); the low bytes are 0, and the sign bits move to the top.
__device__ __forceinline__ unsigned e2m1x2_to_f16x2(unsigned short byte) {
  const unsigned code = byte;
  const unsigned select = ((code & 0x07u) << 4) | ((code & 0x70u) << 8);
  return __byte_perm(0x3e3c3800u, 0x46444240u, select) | ((code & 0x08u) << 12) | ((code & 0x80u) << 24);
}

/// Decodes one byte of two E2M1 codes to BF16, low nibble to the low lane: two table lookups, for the high and the low
/// bytes.
__device__ __forceinline__ unsigned e2m1x2_to_bf16x2(unsigned short byte) {
  const unsigned code = byte;
  const unsigned high = __byte_perm(0x3f3f3f00u, 0x40404040u, ((code & 0x07u) << 4) | ((code & 0x70u) << 8));
  const unsigned low = __byte_perm(0xc0800000u, 0xc0804000u, (code & 0x07u) | ((code & 0x70u) << 4));
  return high | low | ((code & 0x08u) << 12) | ((code & 0x80u) << 24);
}

/// Decodes two E4M3 bytes to BF16 through FP16 and FP32, all exact.
__device__ __forceinline__ unsigned e4m3x2_to_bf16x2(unsigned short bytes) {
  const unsigned halves = e4m3x2_to_f16x2(bytes);
  return f32x2_to_bf16x2(f16_to_f32(static_cast<unsigned short>(halves & 0xffffu)),
                         f16_to_f32(static_cast<unsigned short>(halves >> 16)));
}

/// a + b, lane by lane, through FP32.
__device__ __forceinline__ unsigned add_bf16x2(unsigned a, unsigned b) {
  const float2 x = portable_bf16x2_to_f32x2(a);
  const float2 y = portable_bf16x2_to_f32x2(b);
  return f32x2_to_bf16x2(__fadd_rn(x.x, y.x), __fadd_rn(x.y, y.y));
}

/// a * b, lane by lane, through FP32. Exact for E2M1 times E4M3: 2 and 4 bits of significand.
__device__ __forceinline__ unsigned mul_bf16x2(unsigned a, unsigned b) {
  const float2 x = portable_bf16x2_to_f32x2(a);
  const float2 y = portable_bf16x2_to_f32x2(b);
  return f32x2_to_bf16x2(__fmul_rn(x.x, y.x), __fmul_rn(x.y, y.y));
}

/// The FP4 matrix core is absent.
#define GRAVEL_FP4_MMA 0

/// Stands in for the block-scaled FP4 product. The host never launches a kernel that reaches it; if one does, the
/// launch fails loudly instead of computing something else.
__device__ __forceinline__ void mma_fp4(Tile &, const unsigned[4], const unsigned[2], unsigned, unsigned) { __trap(); }

/// Stands in for rounding activations to E2M1, which only the W4A4 paths do.
__device__ __forceinline__ unsigned char f32x2_to_e2m1x2(float, float) {
  __trap();
  return 0;
}

/// Stands in for rounding to E4M3, which only the W4A4 paths do.
__device__ __forceinline__ unsigned char f32_to_e4m3(float) {
  __trap();
  return 0;
}
