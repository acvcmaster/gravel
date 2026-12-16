// The int4 expert codes of the AMD pack (`docs/spec/amd.md`, "The AMD pack"): symmetric int4 with a BF16 scale per group of
// 32, from `compressed-tensors`' `pack-quantized` form. A 32-bit word holds 8 codes, code i in bits 4i to 4i + 3, each
// stored as q + 8, and the weight is q * scale. The codes become exact BF16 or FP16 integers here; the scale is applied in
// FP32 after a group's products (`int4_scale`), so the weights reach the matrix core without rounding.
#pragma once

/// Codes 0 and 4 of a word (bits 0-3 and 16-19) as two BF16 integers q = code - 8, low code to the low lane. Shift the
/// word right by 4 i for codes i and i + 4. `0x4300 | code` is BF16 128 + code, so one subtract of 136 leaves q exactly.
__device__ __forceinline__ unsigned int4x2_to_bf16x2(unsigned word) {
  return add_bf16x2((word & 0x000f000fu) | 0x43004300u, 0xc308c308u);
}

/// Codes 0 and 4 of a word as two FP16 integers q = code - 8: `0x6400 | code` is FP16 1024 + code, minus 1032.
__device__ __forceinline__ unsigned int4x2_to_f16x2(unsigned word) {
  return add_f16x2((word & 0x000f000fu) | 0x64006400u, 0xe408e408u);
}

/// The scale of a group, widened exactly from BF16.
__device__ __forceinline__ float int4_scale(unsigned short scale) {
  return __uint_as_float(static_cast<unsigned>(scale) << 16);
}
