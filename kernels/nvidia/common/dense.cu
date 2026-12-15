// Linear layers, output[t][r] = sum_k weights[r][k] * inputs[t][k], over tile-major weights, and the
// kernels that build those weights from the checkpoint's row-major BF16.
#include "dense_tile.cuh"
#include "gravel_params.h"

/// Threads of a block of the weight-building kernels.
#define PACK_THREADS 256

/// Reads the activations of one token.
struct StoredInput {
  /// The token's row.
  const unsigned short *row;
  /// Whether the token exists.
  bool valid;

  /// The four values at columns k to k + 3.
  __device__ __forceinline__ uint2 operator()(unsigned k) const {
    return valid ? *reinterpret_cast<const uint2 *>(row + k) : uint2{0, 0};
  }
};

/// One block computes 16 rows for 8 tokens. Its warps split the columns and add their parts in warp
/// order, so the result does not depend on timing.
template <class Weight, class Activation>
__device__ __forceinline__ void dense_product(const DenseParams &p) {
  extern __shared__ float4 parts[];
  const unsigned warp = threadIdx.x / GRAVEL_WARP;
  const unsigned t = threadIdx.x % GRAVEL_WARP;
  const unsigned warps = blockDim.x / GRAVEL_WARP;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned token_tiles = (p.tokens + GRAVEL_TILE_COLS - 1) / GRAVEL_TILE_COLS;
  const unsigned tile = blockIdx.x / token_tiles;
  const unsigned first_token = (blockIdx.x % token_tiles) * GRAVEL_TILE_COLS;
  const unsigned r0 = tile * GRAVEL_TILE_ROWS + g * 2;
  const unsigned chunks = p.cols / Weight::COLUMNS;
  const unsigned share = chunks / warps;
  const unsigned long long tile_bytes = static_cast<unsigned long long>(chunks) * DENSE_CHUNK_BYTES;
  const StoredInput input{p.inputs + static_cast<unsigned long long>(first_token + g) * p.cols,
                          first_token + g < p.tokens};
  Tile out{0, 0, 0, 0};
  dense_accumulate<Weight, Activation>(out, p.weights + tile * tile_bytes, t, r0 < p.rows, warp * share,
                                       share, input);

  float4 sum{acc_to_f32(out.d0), acc_to_f32(out.d1), acc_to_f32(out.d2), acc_to_f32(out.d3)};
  if (warps > 1) {
    parts[threadIdx.x] = sum;
    __syncthreads();
    if (warp != 0) {
      return;
    }

    for (unsigned other = 1; other < warps; ++other) {
      const float4 part = parts[other * GRAVEL_WARP + t];
      sum.x += part.x;
      sum.y += part.y;
      sum.z += part.z;
      sum.w += part.w;
    }
  }

  const float value[2][2] = {{sum.x, sum.y}, {sum.z, sum.w}};
#pragma unroll
  for (unsigned row = 0; row < 2; ++row) {
    if (r0 + row >= p.rows) {
      continue;
    }

    const float scale = p.scales == nullptr ? 1.0f : p.scales[r0 + row];
#pragma unroll
    for (unsigned column = 0; column < 2; ++column) {
      const unsigned token = first_token + x * 2 + column;
      if (token >= p.tokens) {
        continue;
      }

      const unsigned long long at = static_cast<unsigned long long>(token) * p.rows + r0 + row;
      const float result = value[row][column] * scale;
      if (p.output_f32 != nullptr) {
        p.output_f32[at] = result;
      } else {
        p.output_bf16[at] = f32_to_bf16(result);
      }
    }
  }
}

/// BF16 weights, BF16 activations.
extern "C" __global__ void dense_bf16_by_bf16(DenseParams p) {
  dense_product<WeightBf16, ActivationBf16>(p);
}

/// BF16 weights, FP16 activations.
extern "C" __global__ void dense_bf16_by_f16(DenseParams p) {
  dense_product<WeightBf16, ActivationF16>(p);
}

/// Int8 weights, BF16 activations.
extern "C" __global__ void dense_int8_by_bf16(DenseParams p) {
  dense_product<WeightInt8, ActivationBf16>(p);
}

/// Int8 weights, FP16 activations.
extern "C" __global__ void dense_int8_by_f16(DenseParams p) {
  dense_product<WeightInt8, ActivationF16>(p);
}

/// Computes one row's int8 scale per block: the largest magnitude over 127.
extern "C" __global__ void dense_row_scales(DensePackParams p) {
  __shared__ unsigned largest[PACK_THREADS];
  const unsigned short *row = p.source + static_cast<unsigned long long>(blockIdx.x) * p.cols;
  unsigned magnitude = 0;
  for (unsigned k = threadIdx.x; k < p.cols; k += PACK_THREADS) {
    magnitude = max(magnitude, static_cast<unsigned>(row[k] & 0x7fff));
  }

  largest[threadIdx.x] = magnitude;
  __syncthreads();
  if (threadIdx.x != 0) {
    return;
  }

  for (unsigned i = 1; i < PACK_THREADS; ++i) {
    magnitude = max(magnitude, largest[i]);
  }

  p.scales[blockIdx.x] = bf16_to_f32(static_cast<unsigned short>(magnitude)) / 127.0f;
}

/// Reads one source value's bits, or zero past the last row.
__device__ __forceinline__ unsigned source_bits(const DensePackParams &p, unsigned row, unsigned k) {
  return row < p.rows ? p.source[static_cast<unsigned long long>(row) * p.cols + k] : 0u;
}

/// Rounds one source value to its row's int8 grid, ties to even.
__device__ __forceinline__ unsigned source_code(const DensePackParams &p, unsigned row, unsigned k) {
  if (row >= p.rows || p.scales[row] == 0.0f) {
    return 0;
  }

  const float value = bf16_to_f32(static_cast<unsigned short>(source_bits(p, row, k)));
  const float code = fminf(fmaxf(rintf(value / p.scales[row]), -127.0f), 127.0f);
  return static_cast<unsigned>(static_cast<int>(code)) & 0xffu;
}

/// Gathers one thread's 16 bytes of one chunk.
template <bool INT8>
__device__ __forceinline__ void dense_pack(const DensePackParams &p) {
  const unsigned columns = INT8 ? WeightInt8::COLUMNS : WeightBf16::COLUMNS;
  const unsigned chunks = p.cols / columns;
  const unsigned tiles = (p.rows + GRAVEL_TILE_ROWS - 1) / GRAVEL_TILE_ROWS;
  const unsigned long long unit =
      static_cast<unsigned long long>(blockIdx.x) * PACK_THREADS + threadIdx.x;
  if (unit >= static_cast<unsigned long long>(tiles) * chunks * GRAVEL_WARP) {
    return;
  }

  const unsigned t = static_cast<unsigned>(unit % GRAVEL_WARP);
  const unsigned chunk = static_cast<unsigned>((unit / GRAVEL_WARP) % chunks);
  const unsigned tile = static_cast<unsigned>(unit / GRAVEL_WARP / chunks);
  const unsigned row = tile * GRAVEL_TILE_ROWS + (t / 4) * 2;
  const unsigned first = chunk * columns + (t % 4) * 4;
  unsigned words[4];
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    if (INT8) {
      const unsigned k = first + (i / 2) * 16 + (i % 2) * 2;
      words[i] = source_code(p, row, k) | (source_code(p, row + 1, k) << 8) |
                 (source_code(p, row, k + 1) << 16) | (source_code(p, row + 1, k + 1) << 24);
    } else {
      const unsigned k = first + (i / 2) * 2;
      words[i] = source_bits(p, row + i % 2, k) | (source_bits(p, row + i % 2, k + 1) << 16);
    }
  }

  reinterpret_cast<uint4 *>(p.target)[unit] = uint4{words[0], words[1], words[2], words[3]};
}

/// Reorders row-major BF16 into tiles.
extern "C" __global__ void dense_pack_bf16(DensePackParams p) { dense_pack<false>(p); }

/// Rounds row-major BF16 to int8 tiles, using the scales `dense_row_scales` wrote.
extern "C" __global__ void dense_pack_int8(DensePackParams p) { dense_pack<true>(p); }
