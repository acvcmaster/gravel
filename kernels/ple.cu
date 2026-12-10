// The n-gram embedding (PLE) of layer 1, apart from its two linear projections.
//
// Sums run in FP64, as the reference's do: there are few of them, and the results then differ from the
// reference only where an FP32 projection does. Every place that rounds to BF16 is one the spec lists.
#include "gravel_params.h"
#include "tensor_core.cuh"

/// Values of one stream, and of one token's embedding.
#define PLE_HIDDEN 2048
/// Values of one token's streams, and channels of the convolution.
#define PLE_WIDTH 8192
/// Outputs of the stacked projections per token: the keys of every stream, then the values.
#define PLE_PROJECTED (PLE_WIDTH + PLE_HIDDEN)
/// Positions of history.
#define PLE_HISTORY 9
/// Distance between the convolution's taps.
#define PLE_DILATION 3
/// Threads of a block of the gate kernel.
#define GATE_THREADS 256
/// Values each of them handles.
#define GATE_VALUES (PLE_HIDDEN / GATE_THREADS)
/// Threads of a block of the channel-wise kernels, one channel each.
#define CHANNEL_THREADS 256
/// Bytes each thread of `ple_rows` handles.
#define ROW_BYTES 16

/// Widens BF16, which is exact.
__device__ __forceinline__ float widen(unsigned short value) {
  return __int_as_float(static_cast<int>(static_cast<unsigned>(value) << 16));
}

/// Rounds to BF16, to nearest with ties to even. A NaN stays one.
__device__ __forceinline__ unsigned short narrow(float value) {
  if (value != value) {
    return 0x7fc0;
  }

  const unsigned raw = static_cast<unsigned>(__float_as_int(value));
  return static_cast<unsigned short>((raw + 0x7fffu + ((raw >> 16) & 1u)) >> 16);
}

/// `narrow`, as a float.
__device__ __forceinline__ float rounded(float value) { return widen(narrow(value)); }

/// Waits for the rows, then decodes them. One block per token, `PLE_HIDDEN / ROW_BYTES` threads.
extern "C" __global__ void ple_rows(PleRowsParams p) {
  __shared__ unsigned arrived;
  if (threadIdx.x == 0) {
    const unsigned long long start = clock64();
    // The wait is measured in core clocks, at most 4 per nanosecond on any card of this family. A
    // slower clock only makes the limit longer.
    const unsigned long long limit = p.limit_ns * 4;
    unsigned word = *p.ready;
    // A fault of another block ends the wait too, so a long window does not wait once per batch of blocks.
    while (word == 0 && *const_cast<volatile unsigned *>(p.fault) == 0 && clock64() - start < limit) {
      word = *p.ready;
    }

    arrived = word == 1;
    if (word != 1) {
      *p.fault = 1;
      __threadfence_system();
    }
  }

  // The fence keeps the loads of the rows behind the load of the word.
  __threadfence_system();
  __syncthreads();
  const unsigned at = blockIdx.x * PLE_HIDDEN + threadIdx.x * ROW_BYTES;
  if (arrived == 0) {
    for (unsigned i = 0; i < ROW_BYTES; ++i) {
      p.embedding[at + i] = 0x7fc0;
    }

    return;
  }

  unsigned words[4];
  asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(words[0]), "=r"(words[1]), "=r"(words[2]), "=r"(words[3])
               : "l"(p.rows + at));
  for (unsigned i = 0; i < ROW_BYTES / 2; ++i) {
    const unsigned short pair = static_cast<unsigned short>(words[i / 2] >> (i % 2 * 16));
    const unsigned lanes = e4m3x2_to_f16x2(pair);
    // FP8 has 4 significant bits, so neither conversion rounds.
    p.embedding[at + i * 2] = narrow(f16_to_f32(static_cast<unsigned short>(lanes)));
    p.embedding[at + i * 2 + 1] = narrow(f16_to_f32(static_cast<unsigned short>(lanes >> 16)));
  }
}

/// Adds one value of every thread of a block; each thread gets the sum.
__device__ __forceinline__ double block_sum(double value, double *shared) {
  shared[threadIdx.x] = value;
  __syncthreads();
  if (threadIdx.x < 16) {
    double partial = 0.0;
    for (unsigned i = 0; i < GATE_THREADS / 16; ++i) {
      partial += shared[threadIdx.x * 16 + i];
    }

    shared[threadIdx.x + GATE_THREADS] = partial;
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    double total = 0.0;
    for (unsigned i = 0; i < 16; ++i) {
      total += shared[GATE_THREADS + i];
    }

    shared[GATE_THREADS + 16] = total;
  }

  __syncthreads();
  const double total = shared[GATE_THREADS + 16];
  __syncthreads();
  return total;
}

/// `rsqrt(mean(x^2) + 1e-6)` from the sum of squares of a stream.
__device__ __forceinline__ float inverse_rms(double squares) {
  const float mean = static_cast<float>(squares / PLE_HIDDEN);
  return 1.0f / sqrtf(mean + 1e-6f);
}

/// One stream of one token: block `4 * token + stream`.
extern "C" __global__ void ple_gate(PleGateParams p) {
  __shared__ double shared[GATE_THREADS + 17];
  const unsigned token = blockIdx.x / 4;
  const unsigned stream = blockIdx.x % 4;
  const unsigned first = threadIdx.x * GATE_VALUES;
  const unsigned in_stream = stream * PLE_HIDDEN + first;
  const unsigned long long in_window =
      static_cast<unsigned long long>(token) * PLE_WIDTH + in_stream;
  const float *projected = p.projected + static_cast<unsigned long long>(token) * PLE_PROJECTED;
  const float *keys = projected + in_stream;
  const float *values = projected + PLE_WIDTH + first;

  float key[GATE_VALUES];
  float query[GATE_VALUES];
  double key_squares = 0.0;
  double query_squares = 0.0;
  for (unsigned i = 0; i < GATE_VALUES; ++i) {
    // The projection of the unscaled embedding times the scale is the projection of the embedding.
    key[i] = rounded(keys[i] * p.scale);
    query[i] = widen(p.streams[in_window + i]);
    key_squares += static_cast<double>(key[i]) * key[i];
    query_squares += static_cast<double>(query[i]) * query[i];
  }

  const float key_rms = inverse_rms(block_sum(key_squares, shared));
  const float query_rms = inverse_rms(block_sum(query_squares, shared));
  double products = 0.0;
  for (unsigned i = 0; i < GATE_VALUES; ++i) {
    const float k = rounded((key[i] * key_rms) * (1.0f + widen(p.norm_key[in_stream + i])));
    const float q = rounded((query[i] * query_rms) * (1.0f + widen(p.norm_query[in_stream + i])));
    products += static_cast<double>(rounded(k * q));
  }

  const float sum = rounded(static_cast<float>(block_sum(products, shared)));
  const float inner = rounded(sum / sqrtf(static_cast<float>(PLE_HIDDEN)));
  const float magnitude = rounded(sqrtf(fmaxf(fabsf(inner), rounded(1e-6f))));
  const float root = inner == 0.0f ? 0.0f : copysignf(magnitude, inner);
  const float gate = rounded(1.0f / (1.0f + expf(-root)));

  float gated[GATE_VALUES];
  double gated_squares = 0.0;
  for (unsigned i = 0; i < GATE_VALUES; ++i) {
    gated[i] = rounded(gate * rounded(values[i] * p.scale));
    p.gated[in_window + i] = narrow(gated[i]);
    gated_squares += static_cast<double>(gated[i]) * gated[i];
  }

  const float gated_rms = inverse_rms(block_sum(gated_squares, shared));
  for (unsigned i = 0; i < GATE_VALUES; ++i) {
    p.normed[in_window + i] =
        narrow((gated[i] * gated_rms) * (1.0f + widen(p.norm_conv[in_stream + i])));
  }
}

/// One channel per thread; block `32 * token + channel / 256`.
extern "C" __global__ void ple_conv(PleConvParams p) {
  const unsigned blocks = PLE_WIDTH / CHANNEL_THREADS;
  const int token = static_cast<int>(blockIdx.x / blocks);
  const unsigned channel = blockIdx.x % blocks * CHANNEL_THREADS + threadIdx.x;
  const unsigned long long at = static_cast<unsigned long long>(token) * PLE_WIDTH + channel;

  double total = 0.0;
  for (int tap = 0; tap < 4; ++tap) {
    const int from = token - (3 - tap) * PLE_DILATION;
    const unsigned short *rows = from < 0 ? p.history : p.normed;
    const int row = from < 0 ? from + PLE_HISTORY : from;
    const float input = widen(rows[static_cast<unsigned long long>(row) * PLE_WIDTH + channel]);
    total += static_cast<double>(widen(p.weights[channel * 4 + tap])) * input;
  }

  const float convolved = rounded(static_cast<float>(total));
  const float addition = rounded(widen(p.gated[at]) + rounded(silu(convolved)));
  p.output[at] = narrow(widen(p.streams[at]) + addition);
}

/// One channel per thread; block `channel / 256`. A thread reads its whole channel before it writes any
/// of it, so the update is safe in place.
extern "C" __global__ void ple_commit(PleCommitParams p) {
  const unsigned channel = blockIdx.x * CHANNEL_THREADS + threadIdx.x;
  unsigned short kept[PLE_HISTORY];
  for (unsigned i = 0; i < PLE_HISTORY; ++i) {
    const unsigned from = i + p.rows;
    kept[i] = from < PLE_HISTORY
                  ? p.history[from * PLE_WIDTH + channel]
                  : p.normed[static_cast<unsigned long long>(from - PLE_HISTORY) * PLE_WIDTH + channel];
  }

  for (unsigned i = 0; i < PLE_HISTORY; ++i) {
    p.history[i * PLE_WIDTH + channel] = kept[i];
  }
}
