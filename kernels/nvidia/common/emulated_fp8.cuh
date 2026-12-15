// The E4M3 decode of `native_fp8.cuh` in sm_80 instructions, with the same bits for every input (`emulation_check.cu`
// compares them on an sm_120a card). Rounding to E4M3 is W4A4 only and traps.
//
// The standard names are defined unless GRAVEL_EMULATION_CHECK is, so the check can hold both forms.
#pragma once

/// Decodes two E4M3 bytes to FP16. The 7 bits of exponent and significand, moved to the top of an FP16
/// significand, are the value times 2^-8, subnormals included, so one exact multiply by 256 decodes them.
/// 0x7f and 0xff are NaN.
__device__ __forceinline__ unsigned emulated_e4m3x2_to_f16x2(unsigned short bytes) {
  const unsigned code = bytes;
  const unsigned shifted = ((code & 0x007fu) << 7) | ((code & 0x7f00u) << 15);
  unsigned lanes;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(lanes) : "r"(shifted), "r"(0x5c005c00u));
  lanes |= ((code & 0x0080u) << 8) | ((code & 0x8000u) << 16);
  lanes = (code & 0x007fu) == 0x007fu ? (lanes & 0xffff0000u) | 0x7fffu : lanes;
  return (code & 0x7f00u) == 0x7f00u ? (lanes & 0x0000ffffu) | 0x7fff0000u : lanes;
}

#ifndef GRAVEL_EMULATION_CHECK
/// Decodes two E4M3 bytes to FP16, the low byte to the low lane.
__device__ __forceinline__ unsigned e4m3x2_to_f16x2(unsigned short bytes) {
  return emulated_e4m3x2_to_f16x2(bytes);
}

/// Stands in for rounding to E4M3, which only the W4A4 paths do (the block scales of rounded activations). The
/// owner decided on 2026-12-15 that there is no FP4 arithmetic without the FP4 tensor core, so this is not emulated:
/// the host never launches a kernel that reaches it, and if one does, the launch fails loudly.
__device__ __forceinline__ unsigned char f32_to_e4m3(float) {
  __trap();
  return 0;
}
#endif
