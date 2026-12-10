// Shared pieces of the expert block: BF16 conversions, the weight loaders and the work table.
#pragma once

#include "gravel_params.h"
#include "tensor_core.cuh"

/// Routed experts per layer.
#define MOE_EXPERTS 256u
/// Routed experts selected per row.
#define MOE_PER_ROW 8u
/// Rows one job computes: the columns of a tensor core tile.
#define MOE_JOB_ROWS 8u
/// Units of one job, in both expert kernels: 32 gate+up tiles, or 32 groups of 4 down tiles.
#define MOE_JOB_UNITS 32u
/// Bytes of one step of tile-major NVFP4 weights.
#define MOE_STEP_BYTES 144u
/// Bytes of one tile-major NVFP4 matrix.
#define MOE_MATRIX_BYTES 589824u
/// Distance between two expert slots. Same as `moe::SLOT_STRIDE`.
#define MOE_SLOT_STRIDE 1773568ull
/// Rows a window may have. Same as `moe::MAX_ROWS`.
#define MOE_MAX_ROWS 1024u
/// Bytes of one step of tile-major BF16 weights: 16 bytes for each of 32 threads.
#define MOE_BF16_STEP_BYTES 512u

/// Rounds to BF16, to nearest with ties to even.
__device__ __forceinline__ unsigned short f32_to_bf16(float value) {
  unsigned short bits;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
  return bits;
}

/// Widens BF16 to FP32.
__device__ __forceinline__ float bf16_to_f32(unsigned short bits) {
  return acc_to_f32(static_cast<unsigned>(bits) << 16);
}

/// Rounds to BF16 and back.
__device__ __forceinline__ float round_bf16(float value) { return bf16_to_f32(f32_to_bf16(value)); }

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

/// Multiplies two BF16 pairs lane by lane. Exact for E2M1 times E4M3: 2 and 4 bits of significand.
__device__ __forceinline__ unsigned mul_bf16x2(unsigned a, unsigned b) {
  unsigned lanes;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(lanes) : "r"(a), "r"(b));
  return lanes;
}

/// Loads 16 bytes in one access.
__device__ __forceinline__ void load_words(unsigned out[4], const void *from) {
  asm("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
      : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
      : "l"(from));
}

/// One thread's undecoded share of a step of NVFP4 weights.
struct PackedStep {
  unsigned codes;
  unsigned short scales;
};

/// Loads this thread's share of a step of NVFP4 weights. The layout is `expert::tile_weights`.
__device__ __forceinline__ PackedStep load_packed(const unsigned char *step, unsigned t) {
  return PackedStep{*reinterpret_cast<const unsigned *>(step + t * 4),
                    *reinterpret_cast<const unsigned short *>(step + 128 + (t / 4) * 2)};
}

/// Decodes a share of a step into the A registers.
__device__ __forceinline__ void decode_packed(unsigned a[4], PackedStep step) {
  const unsigned both = e4m3x2_to_bf16x2(step.scales);
  const unsigned scale0 = (both & 0xffffu) | (both << 16);
  const unsigned scale1 = (both >> 16) | (both & 0xffff0000u);
  a[0] = mul_bf16x2(e2m1x2_to_bf16x2(step.codes & 0xffu), scale0);
  a[1] = mul_bf16x2(e2m1x2_to_bf16x2((step.codes >> 16) & 0xffu), scale1);
  a[2] = mul_bf16x2(e2m1x2_to_bf16x2((step.codes >> 8) & 0xffu), scale0);
  a[3] = mul_bf16x2(e2m1x2_to_bf16x2(step.codes >> 24), scale1);
}
