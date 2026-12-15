// Shared inline PTX for the Gravel kernels: tensor core products and the format conversions.
//
// Register layout of the m16n8 shapes, measured on sm_120 with unit-vector probes. For thread `t`
// of a warp, let `g = t / 4` and `x = t % 4`:
//
//   k16 A: a0, a2 hold row 2g; a1, a3 hold row 2g+1; a0, a1 hold k = 4x, 4x+1; a2, a3 k = 4x+2, 4x+3.
//   k16 B: column g; b0 holds k = 4x, 4x+1; b1 holds k = 4x+2, 4x+3.
//   k64 A: a0, a2 hold row 2g; a1, a3 hold row 2g+1; a0, a1 hold k from 8x; a2, a3 k from 32+8x.
//   k64 B: column g; b0 holds k from 8x; b1 holds k from 32+8x.
//   D: d0, d1 are row 2g, columns 2x and 2x+1; d2, d3 are row 2g+1, same columns.
//   k64 scale A: threads x=0 and x=1 hold rows 2g and 2g+1. Byte i scales k from 16i to 16i+15.
//   k64 scale B: thread x=0 holds column g, with the same bytes. Other threads' words are ignored.
//   Scale bytes are read as unsigned: the sign bit is ignored, and 0x7f is NaN.
//
// Note that the blocks of k64 are not contiguous within a thread: block 0 is the a0 of threads 0 and
// 1. Lanes run low to high, so a little-endian load of NVFP4 bytes (low nibble first) is already in
// lane order. The parity tests in crates/gravel-kernels/tests/parity.rs pin all of this down.
#pragma once

/// Threads of a tile's warp.
#define GRAVEL_WARP 32

/// Rows of a tensor core tile.
#define GRAVEL_TILE_ROWS 16

/// Tokens (columns) of a tensor core tile.
#define GRAVEL_TILE_COLS 8

/// The E4M3 encoding of 1.0, four times over.
#define GRAVEL_UNIT_SCALES 0x38383838u

/// Accumulators of one thread of a tile.
struct Tile {
  unsigned d0, d1, d2, d3;
};

/// D = A * B + D with FP16 A and B, m16n8k16.
__device__ __forceinline__ void mma_f16(Tile &c, const unsigned a[4], const unsigned b[2]) {
  unsigned d0, d1, d2, d3;
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c.d0), "r"(c.d1),
        "r"(c.d2), "r"(c.d3));
  c = Tile{d0, d1, d2, d3};
}

/// D = A * B + D with BF16 A and B, m16n8k16.
__device__ __forceinline__ void mma_bf16(Tile &c, const unsigned a[4], const unsigned b[2]) {
  unsigned d0, d1, d2, d3;
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c.d0), "r"(c.d1),
        "r"(c.d2), "r"(c.d3));
  c = Tile{d0, d1, d2, d3};
}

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

/// Decodes two E4M3 bytes to FP16, the low byte to the low lane.
__device__ __forceinline__ unsigned e4m3x2_to_f16x2(unsigned short bytes) {
  unsigned lanes;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(lanes) : "h"(bytes));
  return lanes;
}

/// Multiplies two FP16 pairs lane by lane.
__device__ __forceinline__ unsigned mul_f16x2(unsigned a, unsigned b) {
  unsigned lanes;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(lanes) : "r"(a), "r"(b));
  return lanes;
}

/// Rounds to FP16, to nearest with ties to even.
__device__ __forceinline__ unsigned short f32_to_f16(float value) {
  unsigned short half;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(half) : "f"(value));
  return half;
}

/// Widens FP16 to FP32.
__device__ __forceinline__ float f16_to_f32(unsigned short half) {
  float value;
  asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(half));
  return value;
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

/// Rounds a non-negative value to an E4M3 byte, to nearest with ties to even, saturating at 448.
__device__ __forceinline__ unsigned char f32_to_e4m3(float value) {
  unsigned short bytes;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(bytes) : "f"(value), "f"(0.0f));
  return static_cast<unsigned char>(bytes);
}

/// Rounds a block of 16 activations, already multiplied by 1 / input_scale, to NVFP4: an E4M3 scale of
/// max|y| / 6 and E2M1 codes relative to it, low nibble first. The rule is inferred; see
/// `gravel_model::nvfp4::quantize_activations`, which computes the same.
__device__ __forceinline__ void quantize_block(const float y[16], unsigned char *codes,
                                               unsigned char *scale) {
  float largest = 0.0f;
  for (unsigned i = 0; i < 16; ++i) {
    largest = fmaxf(largest, fabsf(y[i]));
  }

  const unsigned char byte = f32_to_e4m3(largest * (1.0f / 6.0f));
  const float decoded = f16_to_f32(static_cast<unsigned short>(e4m3x2_to_f16x2(byte) & 0xffffu));
  *scale = byte;
  for (unsigned i = 0; i < 8; ++i) {
    const float low = decoded > 0.0f ? y[i * 2] / decoded : 0.0f;
    const float high = decoded > 0.0f ? y[i * 2 + 1] / decoded : 0.0f;
    codes[i] = f32x2_to_e2m1x2(low, high);
  }
}

/// Reinterprets the bits of an accumulator.
__device__ __forceinline__ float acc_to_f32(unsigned bits) {
  union {
    unsigned u;
    float f;
  } pun;
  pun.u = bits;
  return pun.f;
}

/// SiLU, x * sigmoid(x), in a form that stays finite for large negative x.
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

/// The hidden row of the gated unit: silu(gate) * up.
__device__ __forceinline__ float gated(float gate, float up) { return silu(gate) * up; }
