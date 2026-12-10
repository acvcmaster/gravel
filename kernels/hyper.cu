// Hyper-connections: reading the four streams into one block input, and adding a block's output back.
//
//   N  = norm(X), per stream              a = silu(down(N) / 4)       g = sigmoid(up(a))
//   x  = mean over streams of g * N       iw = 2 * sigmoid(inject(N) / 4)
//
// A read is three launches. `hyper_norm` first applies the residual of the previous block if there is
// one, in place, then writes N. `hyper_down` multiplies by `down` and `inject`, stored as one stacked
// weight. `hyper_up` multiplies by `up`, gates and averages. Computing N inside `hyper_down` saves a
// launch, but every block of it then repeats the whole norm: that was measured to be slower.
// Values are rounded to BF16 where `text-decoder.md` says.
#include "dense_tile.cuh"
#include "gravel_params.h"

/// Streams of X.
#define HYPER_STREAMS 4
/// Values of one stream.
#define HYPER_HIDDEN 2048
/// Values of X for one token.
#define HYPER_WIDTH (HYPER_STREAMS * HYPER_HIDDEN)
/// Outputs of `down`.
#define HYPER_RANK 256
/// The variance floor of the norm.
#define HYPER_EPSILON 1e-6f
/// Warps of a `hyper_down` block.
#define HYPER_DOWN_WARPS 32
/// Threads of a block of the elementwise kernels.
#define HYPER_THREADS 256
/// Warps of such a block.
#define HYPER_WARPS (HYPER_THREADS / GRAVEL_WARP)
/// Pairs of loads a `hyper_norm` thread makes: its 4 values twice, 256 threads * 8 = 2048.
#define HYPER_NORM_STEPS 2

/// Rounds to BF16 and widens again.
__device__ __forceinline__ float round_bf16(float value) { return bf16_to_f32(f32_to_bf16(value)); }

/// The logistic function.
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

/// One value of X + y * iw, each step rounded.
__device__ __forceinline__ float residual(float x, float y, float weight) {
  return round_bf16(x + round_bf16(y * weight));
}

/// Applies the residual, in place, to four consecutive values at `at`. With `y` null it only reads.
__device__ __forceinline__ void read_streams(float values[4], unsigned short *at, const unsigned short *y,
                                             float weight) {
  const ushort4 x = *reinterpret_cast<const ushort4 *>(at);
  values[0] = bf16_to_f32(x.x);
  values[1] = bf16_to_f32(x.y);
  values[2] = bf16_to_f32(x.z);
  values[3] = bf16_to_f32(x.w);
  if (y == nullptr) {
    return;
  }

  const ushort4 added = *reinterpret_cast<const ushort4 *>(y);
  values[0] = residual(values[0], bf16_to_f32(added.x), weight);
  values[1] = residual(values[1], bf16_to_f32(added.y), weight);
  values[2] = residual(values[2], bf16_to_f32(added.z), weight);
  values[3] = residual(values[3], bf16_to_f32(added.w), weight);
  *reinterpret_cast<uint2 *>(at) =
      uint2{f32x2_to_bf16x2(values[0], values[1]), f32x2_to_bf16x2(values[2], values[3])};
}

/// The residual if one is pending, and the norm: one block per stream of one token.
extern "C" __global__ void hyper_norm(HyperReadParams p) {
  __shared__ float squares[HYPER_WARPS];
  const unsigned token = blockIdx.x / HYPER_STREAMS;
  const unsigned stream = blockIdx.x % HYPER_STREAMS;
  const unsigned warp = threadIdx.x / GRAVEL_WARP;
  const unsigned long long base = static_cast<unsigned long long>(token) * HYPER_WIDTH;
  const unsigned start = stream * HYPER_HIDDEN;
  const unsigned short *output = nullptr;
  float weight = 0.0f;
  if (p.block_output != nullptr) {
    output = p.block_output + static_cast<unsigned long long>(token) * HYPER_HIDDEN;
    weight = bf16_to_f32(p.block_injection[token * HYPER_STREAMS + stream]);
  }

  float values[HYPER_NORM_STEPS][4];
  float square = 0.0f;
#pragma unroll
  for (unsigned step = 0; step < HYPER_NORM_STEPS; ++step) {
    const unsigned k = (step * HYPER_THREADS + threadIdx.x) * 4;
    read_streams(values[step], p.streams + base + start + k, output == nullptr ? nullptr : output + k,
                 weight);
    square += values[step][0] * values[step][0] + values[step][1] * values[step][1] +
              values[step][2] * values[step][2] + values[step][3] * values[step][3];
  }

#pragma unroll
  for (unsigned distance = GRAVEL_WARP / 2; distance > 0; distance /= 2) {
    square += __shfl_xor_sync(0xffffffffu, square, distance);
  }

  if (threadIdx.x % GRAVEL_WARP == 0) {
    squares[warp] = square;
  }

  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (unsigned i = 0; i < HYPER_WARPS; ++i) {
    total += squares[i];
  }

  const float scale = 1.0f / sqrtf(total / HYPER_HIDDEN + HYPER_EPSILON);
#pragma unroll
  for (unsigned step = 0; step < HYPER_NORM_STEPS; ++step) {
    const unsigned k = start + (step * HYPER_THREADS + threadIdx.x) * 4;
    const ushort4 w = *reinterpret_cast<const ushort4 *>(p.norm + k);
    *reinterpret_cast<uint2 *>(p.normed + base + k) =
        uint2{f32x2_to_bf16x2((values[step][0] * scale) * (1.0f + bf16_to_f32(w.x)),
                              (values[step][1] * scale) * (1.0f + bf16_to_f32(w.y))),
              f32x2_to_bf16x2((values[step][2] * scale) * (1.0f + bf16_to_f32(w.z)),
                              (values[step][3] * scale) * (1.0f + bf16_to_f32(w.w)))};
  }
}

/// Reads the activations of one token.
struct RowInput {
  /// The token's row.
  const unsigned short *row;
  /// Whether the token exists.
  bool valid;

  /// The four values at columns k to k + 3.
  __device__ __forceinline__ uint2 operator()(unsigned k) const {
    return valid ? *reinterpret_cast<const uint2 *>(row + k) : uint2{0, 0};
  }
};

/// Stores one output of the stacked product: a value of `a`, or an injection weight.
__device__ __forceinline__ void store_down(const HyperReadParams &p, unsigned token, unsigned row,
                                           float value) {
  const float scale = p.down_scales == nullptr ? 1.0f : p.down_scales[row];
  const float raw = round_bf16(round_bf16(value * scale) * 0.25f);
  if (row < HYPER_RANK) {
    p.low[static_cast<unsigned long long>(token) * HYPER_RANK + row] = f32_to_bf16(silu(raw));
  } else {
    p.injection[token * HYPER_STREAMS + row - HYPER_RANK] =
        f32_to_bf16(2.0f * round_bf16(sigmoid(raw)));
  }
}

/// `down` and `inject`. One block computes 16 rows for 8 tokens, and its warps split the columns.
template <class Weight>
__device__ __forceinline__ void hyper_down(const HyperReadParams &p) {
  __shared__ float4 parts[HYPER_DOWN_WARPS * GRAVEL_WARP];
  const unsigned warp = threadIdx.x / GRAVEL_WARP;
  const unsigned t = threadIdx.x % GRAVEL_WARP;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned token_tiles = (p.tokens + GRAVEL_TILE_COLS - 1) / GRAVEL_TILE_COLS;
  const unsigned tile = blockIdx.x / token_tiles;
  const unsigned first_token = (blockIdx.x % token_tiles) * GRAVEL_TILE_COLS;
  const unsigned token = first_token + g;
  const unsigned chunks = HYPER_WIDTH / Weight::COLUMNS;
  const unsigned share = chunks / HYPER_DOWN_WARPS;
  const unsigned r0 = tile * GRAVEL_TILE_ROWS + g * 2;
  const RowInput input{p.normed + static_cast<unsigned long long>(token) * HYPER_WIDTH, token < p.tokens};
  Tile out{0, 0, 0, 0};
  dense_accumulate<Weight, ActivationBf16>(
      out, p.down + static_cast<unsigned long long>(tile) * chunks * DENSE_CHUNK_BYTES, t,
      r0 < p.down_rows, warp * share, share, input);
  parts[threadIdx.x] =
      float4{acc_to_f32(out.d0), acc_to_f32(out.d1), acc_to_f32(out.d2), acc_to_f32(out.d3)};
  __syncthreads();
  if (warp != 0) {
    return;
  }

  float4 sum = parts[t];
  for (unsigned other = 1; other < HYPER_DOWN_WARPS; ++other) {
    const float4 part = parts[other * GRAVEL_WARP + t];
    sum.x += part.x;
    sum.y += part.y;
    sum.z += part.z;
    sum.w += part.w;
  }

  const float value[4] = {sum.x, sum.y, sum.z, sum.w};
#pragma unroll
  for (unsigned lane = 0; lane < 4; ++lane) {
    const unsigned out_row = r0 + lane / 2;
    const unsigned out_token = first_token + x * 2 + lane % 2;
    if (out_row < p.down_rows && out_token < p.tokens) {
      store_down(p, out_token, out_row, value[lane]);
    }
  }
}

/// `down` and `inject` in BF16.
extern "C" __global__ void hyper_down_bf16(HyperReadParams p) { hyper_down<WeightBf16>(p); }

/// `down` and `inject` in int8.
extern "C" __global__ void hyper_down_int8(HyperReadParams p) { hyper_down<WeightInt8>(p); }

/// `up`, the gate and the mean. One block computes 16 values of x for 8 tokens, from the same 16 rows
/// of every stream, one stream to a warp.
template <class Weight>
__device__ __forceinline__ void hyper_up(const HyperReadParams &p) {
  __shared__ float4 gated[HYPER_STREAMS * GRAVEL_WARP];
  const unsigned stream = threadIdx.x / GRAVEL_WARP;
  const unsigned t = threadIdx.x % GRAVEL_WARP;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned token_tiles = (p.tokens + GRAVEL_TILE_COLS - 1) / GRAVEL_TILE_COLS;
  const unsigned tile = blockIdx.x / token_tiles;
  const unsigned first_token = (blockIdx.x % token_tiles) * GRAVEL_TILE_COLS;
  const unsigned token = first_token + g;
  const unsigned chunks = HYPER_RANK / Weight::COLUMNS;
  const unsigned r0 = tile * GRAVEL_TILE_ROWS + g * 2;
  const unsigned at = stream * HYPER_HIDDEN + r0;

  // Issued before the product, so that the two latencies overlap.
  unsigned pair[2] = {0, 0};
  float scale[2] = {1.0f, 1.0f};
#pragma unroll
  for (unsigned column = 0; column < 2; ++column) {
    const unsigned out_token = first_token + x * 2 + column;
    if (out_token < p.tokens) {
      pair[column] = *reinterpret_cast<const unsigned *>(
          p.normed + static_cast<unsigned long long>(out_token) * HYPER_WIDTH + at);
    }
  }

  if (p.up_scales != nullptr) {
    const float2 both = *reinterpret_cast<const float2 *>(p.up_scales + at);
    scale[0] = both.x;
    scale[1] = both.y;
  }

  const RowInput input{p.low + static_cast<unsigned long long>(token) * HYPER_RANK, token < p.tokens};
  Tile out{0, 0, 0, 0};
  dense_accumulate<Weight, ActivationBf16>(
      out,
      p.up + static_cast<unsigned long long>(stream * (HYPER_HIDDEN / GRAVEL_TILE_ROWS) + tile) * chunks *
                 DENSE_CHUNK_BYTES,
      t, true, 0, chunks, input);
  const unsigned raw[4] = {out.d0, out.d1, out.d2, out.d3};
  float value[4];
#pragma unroll
  for (unsigned lane = 0; lane < 4; ++lane) {
    const float normed =
        bf16_to_f32(static_cast<unsigned short>(pair[lane % 2] >> (lane / 2 * 16)));
    const float gate = round_bf16(sigmoid(round_bf16(acc_to_f32(raw[lane]) * scale[lane / 2])));
    value[lane] = round_bf16(gate * normed);
  }

  gated[threadIdx.x] = float4{value[0], value[1], value[2], value[3]};
  __syncthreads();
  if (stream != 0) {
    return;
  }

  float4 total = gated[t];
#pragma unroll
  for (unsigned s = 1; s < HYPER_STREAMS; ++s) {
    const float4 part = gated[s * GRAVEL_WARP + t];
    total.x += part.x;
    total.y += part.y;
    total.z += part.z;
    total.w += part.w;
  }

  if (first_token + x * 2 < p.tokens) {
    *reinterpret_cast<unsigned *>(
        p.mixed + static_cast<unsigned long long>(first_token + x * 2) * HYPER_HIDDEN + r0) =
        f32x2_to_bf16x2(total.x * 0.25f, total.z * 0.25f);
  }

  if (first_token + x * 2 + 1 < p.tokens) {
    *reinterpret_cast<unsigned *>(
        p.mixed + static_cast<unsigned long long>(first_token + x * 2 + 1) * HYPER_HIDDEN + r0) =
        f32x2_to_bf16x2(total.y * 0.25f, total.w * 0.25f);
  }
}

/// `up` in BF16.
extern "C" __global__ void hyper_up_bf16(HyperReadParams p) { hyper_up<WeightBf16>(p); }

/// `up` in int8.
extern "C" __global__ void hyper_up_int8(HyperReadParams p) { hyper_up<WeightInt8>(p); }

/// The residual alone, in place, for places where no read follows.
extern "C" __global__ void hyper_inject(HyperInjectParams p) {
  const unsigned long long at =
      (static_cast<unsigned long long>(blockIdx.x) * HYPER_THREADS + threadIdx.x) * 4;
  const unsigned token = static_cast<unsigned>(at / HYPER_WIDTH);
  const unsigned k = static_cast<unsigned>(at % HYPER_WIDTH);
  if (token >= p.tokens) {
    return;
  }

  const unsigned short *output =
      p.block_output + static_cast<unsigned long long>(token) * HYPER_HIDDEN + k % HYPER_HIDDEN;
  float values[4];
  read_streams(values, p.streams + at, output,
               bf16_to_f32(p.block_injection[token * HYPER_STREAMS + k / HYPER_HIDDEN]));
}
