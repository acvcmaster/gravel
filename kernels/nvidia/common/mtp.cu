// What the MTP drafter needs besides the target's own kernels: its input, which is made of the target's streams and the
// next token's embedding. The maths is in docs/spec/drafting.md.
#include "dense_tile.cuh"
#include "gravel_params.h"

/// Values of a stream.
#define MTP_HIDDEN 2048
/// Threads of every block here.
#define MTP_THREADS 256
/// Values of a stream for each of them.
#define MTP_SHARE (MTP_HIDDEN / MTP_THREADS)
/// The variance floor.
#define MTP_EPSILON 1e-6f

/// The first value of a row.
template <class T> __device__ __forceinline__ T *row_at(T *values, unsigned row) {
  return values + static_cast<unsigned long long>(row) * MTP_HIDDEN;
}

/// Normalizes a token's embedding, or NaN for an id outside the vocabulary. One block for each row of `groups` weights: the
/// embedding has one group, and a row's four streams have four.
extern "C" __global__ void mtp_norm(MtpNormParams p) {
  __shared__ float partial[MTP_THREADS / GRAVEL_WARP];
  const unsigned row = blockIdx.x;
  const unsigned lane = threadIdx.x % GRAVEL_WARP;
  const unsigned short *from = row_at(p.input, p.ids == nullptr ? row : min(p.ids[row], 248319u));
  const bool valid = p.ids == nullptr || p.ids[row] < 248320u;
  const unsigned short *weight = row_at(p.weight, row % p.groups);
  const unsigned first = threadIdx.x * MTP_SHARE;
  const uint4 loaded = reinterpret_cast<const uint4 *>(from)[threadIdx.x];
  const unsigned words[4] = {loaded.x, loaded.y, loaded.z, loaded.w};
  float values[MTP_SHARE];
  float squares = 0.0f;
#pragma unroll
  for (unsigned i = 0; i < MTP_SHARE; ++i) {
    const unsigned short bits = static_cast<unsigned short>(words[i / 2] >> (i % 2 * 16));
    values[i] = valid ? bf16_to_f32(bits) : NAN;
    squares += values[i] * values[i];
  }

#pragma unroll
  for (unsigned distance = GRAVEL_WARP / 2; distance > 0; distance /= 2) {
    squares += __shfl_xor_sync(0xffffffffu, squares, distance);
  }

  if (lane == 0) {
    partial[threadIdx.x / GRAVEL_WARP] = squares;
  }

  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (unsigned warp = 0; warp < MTP_THREADS / GRAVEL_WARP; ++warp) {
    total += partial[warp];
  }

  const float scale = 1.0f / sqrtf(total / static_cast<float>(MTP_HIDDEN) + MTP_EPSILON);
  unsigned short *to = row_at(p.output, row);
#pragma unroll
  for (unsigned i = 0; i < MTP_SHARE; ++i) {
    to[first + i] = f32_to_bf16(values[i] * scale * (1.0f + bf16_to_f32(weight[first + i])));
  }
}

/// Adds a token's projection to each of the row's four projected streams, in place. One block for each stream.
extern "C" __global__ void mtp_fuse(MtpFuseParams p) {
  const unsigned short *token = row_at(p.tokens, blockIdx.x / 4);
  unsigned short *stream = row_at(p.streams, blockIdx.x);
#pragma unroll
  for (unsigned i = 0; i < MTP_SHARE; ++i) {
    const unsigned at = threadIdx.x * MTP_SHARE + i;
    stream[at] = f32_to_bf16(bf16_to_f32(stream[at]) + bf16_to_f32(token[at]));
  }
}

/// Copies a row's four streams. One block.
extern "C" __global__ void mtp_keep(MtpKeepParams p) {
  const uint4 *from = reinterpret_cast<const uint4 *>(p.from);
  uint4 *to = reinterpret_cast<uint4 *>(p.to);
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    to[i * MTP_THREADS + threadIdx.x] = from[i * MTP_THREADS + threadIdx.x];
  }
}
