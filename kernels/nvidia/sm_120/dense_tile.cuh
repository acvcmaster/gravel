// Tile-major linear layers: the weight layout and one warp's share of a product.
//
// A weight is [tiles of 16 rows][chunks of columns][32 threads]{16 bytes}, so each thread makes one
// 16-byte load per chunk and a warp's chunk is 512 contiguous bytes. With g = thread / 4 and
// x = thread % 4, a thread holds rows r0 = 2g and r1 = 2g + 1 and, per 16 columns, k = 4x to 4x + 3:
//
//   BF16, 16 columns a chunk: (r0,k) (r0,k+1) (r1,k) (r1,k+1) (r0,k+2) (r0,k+3) (r1,k+2) (r1,k+3).
//   Int8, 32 columns a chunk, two groups of 8 codes: (r0,k) (r1,k) (r0,k+1) (r1,k+1), then k+2, k+3.
//
// Missing rows of the last tile are stored as zeros.
#pragma once
#include "tensor_core.cuh"

/// Bytes of one chunk of one tile.
#define DENSE_CHUNK_BYTES 512
/// Chunks whose loads are issued together, before the first product waits for them.
#define DENSE_AHEAD 4

/// Adds two BF16 pairs lane by lane.
__device__ __forceinline__ unsigned add_bf16x2(unsigned a, unsigned b) {
  unsigned lanes;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(lanes) : "r"(a), "r"(b));
  return lanes;
}

/// Adds two FP16 pairs lane by lane.
__device__ __forceinline__ unsigned add_f16x2(unsigned a, unsigned b) {
  unsigned lanes;
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(lanes) : "r"(a), "r"(b));
  return lanes;
}

/// Rounds to BF16, to nearest with ties to even.
__device__ __forceinline__ unsigned short f32_to_bf16(float value) {
  unsigned short half;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(half) : "f"(value));
  return half;
}

/// Rounds two values to BF16, `low` to the low lane.
__device__ __forceinline__ unsigned f32x2_to_bf16x2(float low, float high) {
  unsigned lanes;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lanes) : "f"(high), "f"(low));
  return lanes;
}

/// Widens BF16 to FP32, exactly.
__device__ __forceinline__ float bf16_to_f32(unsigned short half) {
  return acc_to_f32(static_cast<unsigned>(half) << 16);
}

/// Decodes the int8 codes in bytes 0 and 2 to BF16, exactly: (128 + low 7 bits) - (128 or 256).
__device__ __forceinline__ unsigned int8x2_to_bf16x2(unsigned codes) {
  return add_bf16x2((codes & 0x007f007fu) | 0x43004300u, (codes & 0x00800080u) | 0xc300c300u);
}

/// Decodes the int8 codes in bytes 0 and 2 to FP16, exactly: (1024 + code + 128) - 1152.
__device__ __forceinline__ unsigned int8x2_to_f16x2(unsigned codes) {
  return add_f16x2((codes & 0x00ff00ffu) ^ 0x64806480u, 0xe480e480u);
}

/// BF16 activations: the operand is the stored bytes.
struct ActivationBf16 {
  static constexpr bool IS_BF16 = true;

  /// D += A * B with BF16 A.
  static __device__ __forceinline__ void bf16_step(Tile &out, const unsigned a[4], const uint2 b) {
    const unsigned lanes[2] = {b.x, b.y};
    mma_bf16(out, a, lanes);
  }
};

/// FP16 activations.
struct ActivationF16 {
  static constexpr bool IS_BF16 = false;

  /// D += A * B with BF16 A. An FP16 value is split exactly into two BF16 values, because it has 11
  /// significant bits and BF16 has 8.
  static __device__ __forceinline__ void bf16_step(Tile &out, const unsigned a[4], const uint2 b) {
    unsigned high[2];
    unsigned low[2];
    split(b.x, high[0], low[0]);
    split(b.y, high[1], low[1]);
    mma_bf16(out, a, high);
    mma_bf16(out, a, low);
  }

  /// Splits an FP16 pair into BF16 pairs that add up to it.
  static __device__ __forceinline__ void split(unsigned pair, unsigned &high, unsigned &low) {
    const float first = f16_to_f32(static_cast<unsigned short>(pair));
    const float second = f16_to_f32(static_cast<unsigned short>(pair >> 16));
    high = f32x2_to_bf16x2(first, second);
    low = f32x2_to_bf16x2(first - bf16_to_f32(static_cast<unsigned short>(high)),
                          second - bf16_to_f32(static_cast<unsigned short>(high >> 16)));
  }
};

/// BF16 weights.
struct WeightBf16 {
  /// Columns of a chunk.
  static constexpr unsigned COLUMNS = 16;
  /// Tensor core steps of a chunk.
  static constexpr unsigned STEPS = 1;

  /// Adds one step of a loaded chunk.
  template <class Activation>
  static __device__ __forceinline__ void step(Tile &out, const uint4 chunk, unsigned, const uint2 b) {
    const unsigned a[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
    Activation::bf16_step(out, a, b);
  }
};

/// Int8 weights, without their row scales.
struct WeightInt8 {
  /// Columns of a chunk.
  static constexpr unsigned COLUMNS = 32;
  /// Tensor core steps of a chunk.
  static constexpr unsigned STEPS = 2;

  /// Adds one step of a loaded chunk.
  template <class Activation>
  static __device__ __forceinline__ void step(Tile &out, const uint4 chunk, unsigned index,
                                              const uint2 b) {
    const unsigned first = index == 0 ? chunk.x : chunk.z;
    const unsigned second = index == 0 ? chunk.y : chunk.w;
    const unsigned lanes[2] = {b.x, b.y};
    if constexpr (Activation::IS_BF16) {
      const unsigned a[4] = {int8x2_to_bf16x2(first), int8x2_to_bf16x2(first >> 8),
                             int8x2_to_bf16x2(second), int8x2_to_bf16x2(second >> 8)};
      mma_bf16(out, a, lanes);
    } else {
      const unsigned a[4] = {int8x2_to_f16x2(first), int8x2_to_f16x2(first >> 8),
                             int8x2_to_f16x2(second), int8x2_to_f16x2(second >> 8)};
      mma_f16(out, a, lanes);
    }
  }
};

/// Adds `N` chunks to the tile, issuing all their loads first. `input(k)` returns the four 16-bit
/// activations of this thread's token at columns k to k + 3.
template <class Weight, class Activation, unsigned N, class Input>
__device__ __forceinline__ void dense_chunks(Tile &out, const uint4 *weights, bool rows_valid,
                                             unsigned column, const Input &input) {
  uint4 chunk[N];
  uint2 b[N * Weight::STEPS];
#pragma unroll
  for (unsigned i = 0; i < N; ++i) {
    chunk[i] = rows_valid ? weights[i * GRAVEL_WARP] : uint4{0, 0, 0, 0};
  }

#pragma unroll
  for (unsigned i = 0; i < N * Weight::STEPS; ++i) {
    b[i] = input(column + i * 16);
  }

#pragma unroll
  for (unsigned i = 0; i < N * Weight::STEPS; ++i) {
    Weight::template step<Activation>(out, chunk[i / Weight::STEPS], i % Weight::STEPS, b[i]);
  }
}

/// Accumulates `chunks` chunks of one tile, starting at chunk `first`. `tile` is the tile's first
/// byte, `thread` the index in the warp, and `rows_valid` false if both of its rows are missing.
template <class Weight, class Activation, class Input>
__device__ __forceinline__ void dense_accumulate(Tile &out, const unsigned char *tile, unsigned thread,
                                                 bool rows_valid, unsigned first, unsigned chunks,
                                                 const Input &input) {
  const uint4 *weights =
      reinterpret_cast<const uint4 *>(tile + static_cast<unsigned long long>(first) * DENSE_CHUNK_BYTES) +
      thread;
  unsigned column = first * Weight::COLUMNS + (thread % 4) * 4;
  unsigned done = 0;
  for (; done + DENSE_AHEAD <= chunks; done += DENSE_AHEAD) {
    dense_chunks<Weight, Activation, DENSE_AHEAD>(out, weights, rows_valid, column, input);
    weights += DENSE_AHEAD * GRAVEL_WARP;
    column += DENSE_AHEAD * Weight::COLUMNS;
  }

  for (; done < chunks; ++done) {
    dense_chunks<Weight, Activation, 1>(out, weights, rows_valid, column, input);
    weights += GRAVEL_WARP;
    column += Weight::COLUMNS;
  }
}
