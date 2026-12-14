// Gated DeltaNet: the convolution, the delta rule and the gated norm of a window, and the commit.
//
// One block per value head. A thread of `gdn_delta` holds 128 cells of S in registers while it goes
// through the rows, so S is read once per window and the committed copy is never written. `gdn_commit` replays the stored k, change and decay of each row
// with the same operations on the same values, so it gives the same bits as single steps would.
//
// A prompt chunk is always committed whole, so `gdn_delta_prompt` writes the cells it holds at the chunk's end
// instead, which are the bits the replay would give, and `gdn_history` then keeps the convolution's last rows. The
// history is a launch of its own because two value heads read the same q and k channels of it.
//
// The products and sums that reach S are explicit `fmaf` calls: the compiler must not be free to
// contract them differently in the two kernels.
#include "gravel_params.h"
#include "dense_tile.cuh"

#define HEADS 32u
#define DIM 128u
#define CHANNELS 8192u
#define PROJECTED 12352u
#define Z_AT 8192u
#define B_AT 12288u
#define A_AT 12320u
#define CONV_PAST 3u

/// Rows staged in shared memory at a time. A longer window loops over groups of this many.
#define GROUP 8u

/// The variance floor of the norms.
#define EPSILON 1e-6f

/// sqrt(128), to FP32.
#define ROOT_DIM 11.313708498984761f

/// Rounds to the nearest BF16 value.
__device__ __forceinline__ float round_bf16(float value) { return bf16_to_f32(f32_to_bf16(value)); }

/// The logistic function.
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

/// log(1 + exp(x)), the identity above 20.
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

/// Adds eight partial sums pairwise.
__device__ __forceinline__ float total(const float lanes[8]) {
  return ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
         ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
}

/// The sum of squares of 128 values in shared memory.
__device__ __forceinline__ float sum_squares(const float *values) {
  const float4 *quads = reinterpret_cast<const float4 *>(values);
  float lanes[8] = {};
#pragma unroll
  for (unsigned i = 0; i < DIM / 4; ++i) {
    const float4 v = quads[i];
    const unsigned half = (i % 2) * 4;
    lanes[half] = fmaf(v.x, v.x, lanes[half]);
    lanes[half + 1] = fmaf(v.y, v.y, lanes[half + 1]);
    lanes[half + 2] = fmaf(v.z, v.z, lanes[half + 2]);
    lanes[half + 3] = fmaf(v.w, v.w, lanes[half + 3]);
  }

  return total(lanes);
}

/// Adds the correction along the key to a column of S.
__device__ __forceinline__ void correct(float column[DIM], const float *key, float change) {
  const float4 *quads = reinterpret_cast<const float4 *>(key);
#pragma unroll
  for (unsigned i = 0; i < DIM; i += 4) {
    const float4 k = quads[i / 4];
    column[i] = fmaf(k.x, change, column[i]);
    column[i + 1] = fmaf(k.y, change, column[i + 1]);
    column[i + 2] = fmaf(k.z, change, column[i + 2]);
    column[i + 3] = fmaf(k.w, change, column[i + 3]);
  }
}

/// Adds a partial sum over the four threads that share columns: each has a quarter of the keys.
__device__ __forceinline__ float across_quarters(float part) {
  const float pair = part + __shfl_xor_sync(~0u, part, 8);
  return pair + __shfl_xor_sync(~0u, pair, 16);
}

/// The part of S one thread works on: 4 columns by a quarter of the key dimension, `[32][4]`. Threads of
/// a warp with the same index modulo 8 share the columns. Wide parts mean few loads of k and q from
/// shared memory, which are the same for every column and would otherwise limit the recurrence.
struct Part {
  float cells[DIM / 4][4];

  /// Decays the part and returns the inner products of its columns with the key.
  __device__ __forceinline__ float4 decay_and_recall(const float4 *key, float decay) {
    float lanes[4][2] = {};
#pragma unroll
    for (unsigned i = 0; i < DIM / 4; i += 4) {
      const float4 k = key[i / 4];
      const float part[4] = {k.x, k.y, k.z, k.w};
#pragma unroll
      for (unsigned r = 0; r < 4; ++r) {
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
          float &cell = cells[i + r][j];
          cell = cell * decay;
          lanes[j][r % 2] = fmaf(cell, part[r], lanes[j][r % 2]);
        }
      }
    }

    return sum(lanes);
  }

  /// Adds the corrections along the key and returns the inner products of the columns with the query.
  __device__ __forceinline__ float4 correct_and_read(const float4 *key, const float4 *query,
                                                     const float change[4]) {
    float lanes[4][2] = {};
#pragma unroll
    for (unsigned i = 0; i < DIM / 4; i += 4) {
      const float4 k = key[i / 4];
      const float4 q = query[i / 4];
      const float keys[4] = {k.x, k.y, k.z, k.w};
      const float queries[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (unsigned r = 0; r < 4; ++r) {
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
          float &cell = cells[i + r][j];
          cell = fmaf(keys[r], change[j], cell);
          lanes[j][r % 2] = fmaf(cell, queries[r], lanes[j][r % 2]);
        }
      }
    }

    return sum(lanes);
  }

  /// The sums over the whole key dimension.
  static __device__ __forceinline__ float4 sum(const float lanes[4][2]) {
    return make_float4(across_quarters(lanes[0][0] + lanes[0][1]),
                       across_quarters(lanes[1][0] + lanes[1][1]),
                       across_quarters(lanes[2][0] + lanes[2][1]),
                       across_quarters(lanes[3][0] + lanes[3][1]));
  }
};

/// One projected channel at a row of the window, or of the committed history before it.
__device__ __forceinline__ unsigned short tap(const GdnDeltaParams &p, unsigned channel, int row) {
  return row >= 0 ? p.memory.projected[row * PROJECTED + channel]
                  : p.memory.history[(row + CONV_PAST) * CHANNELS + channel];
}

/// Convolves one channel over a group of rows, through silu, into one column of shared memory. All loads
/// are issued before the first is used, because each one waits for the L2.
__device__ __forceinline__ void convolve(const GdnDeltaParams &p, unsigned channel, unsigned first,
                                         unsigned rows, float *out) {
  const ushort4 packed = reinterpret_cast<const ushort4 *>(p.conv)[channel];
  const float weights[4] = {bf16_to_f32(packed.x), bf16_to_f32(packed.y), bf16_to_f32(packed.z),
                            bf16_to_f32(packed.w)};
  unsigned short taps[GROUP + CONV_PAST];
#pragma unroll
  for (unsigned i = 0; i < GROUP + CONV_PAST; ++i) {
    taps[i] = i < rows + CONV_PAST
                  ? tap(p, channel, static_cast<int>(first + i) - static_cast<int>(CONV_PAST))
                  : static_cast<unsigned short>(0);
  }

#pragma unroll
  for (unsigned t = 0; t < GROUP; ++t) {
    if (t < rows) {
      float sum = weights[0] * bf16_to_f32(taps[t]);
      sum = fmaf(weights[1], bf16_to_f32(taps[t + 1]), sum);
      sum = fmaf(weights[2], bf16_to_f32(taps[t + 2]), sum);
      sum = fmaf(weights[3], bf16_to_f32(taps[t + 3]), sum);
      out[t * DIM] = round_bf16(silu(round_bf16(sum)));
    }
  }
}

/// Runs one sequence's window for one value head and writes the gated output. A window (`PROMPT` false) leaves
/// what the commit needs and does not change S; a prompt chunk (`PROMPT` true) writes S at its end instead.
template <bool PROMPT>
__device__ __forceinline__ void delta_head(const GdnDeltaParams &p, unsigned head) {
  __shared__ __align__(16) float keys[GROUP][DIM];
  __shared__ __align__(16) float queries[GROUP][DIM];
  __shared__ __align__(16) float values[GROUP][DIM];
  __shared__ float scales[2][GROUP];
  __shared__ float betas[GROUP];
  __shared__ float decays[GROUP];
  const unsigned c = threadIdx.x;
  const unsigned key_head = head / 2;
  const unsigned channel = key_head * DIM + c;

  // This thread's part of S, and where its columns and its quarter of the keys start.
  const unsigned quarter = (c % 32) / 8;
  const unsigned columns = (c / 32) * 32 + (c % 8) * 4;
  float4 *state = reinterpret_cast<float4 *>(
      p.memory.state + (head * DIM + quarter * (DIM / 4)) * DIM + columns);
  Part part;
#pragma unroll
  for (unsigned i = 0; i < DIM / 4; ++i) {
    const float4 cells = state[i * (DIM / 4)];
    part.cells[i][0] = cells.x;
    part.cells[i][1] = cells.y;
    part.cells[i][2] = cells.z;
    part.cells[i][3] = cells.w;
  }

  for (unsigned first = 0; first < p.tokens; first += GROUP) {
    const unsigned rows = min(GROUP, p.tokens - first);
    convolve(p, channel, first, rows, &queries[0][c]);
    convolve(p, CHANNELS / 4 + channel, first, rows, &keys[0][c]);
    convolve(p, CHANNELS / 2 + head * DIM + c, first, rows, &values[0][c]);
    if (c < rows) {
      const unsigned short *projected = p.memory.projected + (first + c) * PROJECTED;
      const float raw_decay = bf16_to_f32(projected[A_AT + head]) + bf16_to_f32(p.dt_bias[head]);
      // Not `expf`, whose error near 1 is a whole ulp: it repeats at every step of a head that forgets
      // slowly, and grows with the sequence.
      const float log_decay = -expf(bf16_to_f32(p.a_log[head])) * softplus(raw_decay);
      const float decay = 1.0f + expm1f(log_decay);
      betas[c] = round_bf16(sigmoid(bf16_to_f32(projected[B_AT + head])));
      decays[c] = decay;
      if (!PROMPT) {
        p.memory.decays[(first + c) * HEADS + head] = decay;
      }
    }

    __syncthreads();
    if (c % GROUP < rows && c < 2 * GROUP) {
      const float *source = c < GROUP ? keys[c] : queries[c - GROUP];
      scales[c / GROUP][c % GROUP] = 1.0f / sqrtf(sum_squares(source) + EPSILON);
    }

    __syncthreads();
    for (unsigned t = 0; t < rows; ++t) {
      const float key = keys[t][c] * scales[0][t];
      keys[t][c] = key;
      queries[t][c] = queries[t][c] * scales[1][t] / ROOT_DIM;
      if (!PROMPT && head % 2 == 0) {
        p.memory.keys[((first + t) * (HEADS / 2) + key_head) * DIM + c] = key;
      }
    }

    __syncthreads();
    for (unsigned t = 0; t < rows; ++t) {
      const float4 *key = reinterpret_cast<const float4 *>(&keys[t][quarter * (DIM / 4)]);
      const float4 *query = reinterpret_cast<const float4 *>(&queries[t][quarter * (DIM / 4)]);
      float4 *slot = reinterpret_cast<float4 *>(&values[t][columns]);
      const float4 recalled = part.decay_and_recall(key, decays[t]);
      const float4 value = *slot;
      const float beta = betas[t];
      const float change[4] = {(value.x - recalled.x) * beta, (value.y - recalled.y) * beta,
                               (value.z - recalled.z) * beta, (value.w - recalled.w) * beta};
      const float4 read = part.correct_and_read(key, query, change);
      if (quarter == 0) {
        *slot = make_float4(round_bf16(read.x), round_bf16(read.y), round_bf16(read.z),
                            round_bf16(read.w));
        if (!PROMPT) {
          *reinterpret_cast<float4 *>(p.memory.changes + ((first + t) * HEADS + head) * DIM +
                                      columns) =
              make_float4(change[0], change[1], change[2], change[3]);
        }
      }
    }

    __syncthreads();
    if (c < rows) {
      scales[0][c] = 1.0f / sqrtf(sum_squares(values[c]) / DIM + EPSILON);
    }

    const unsigned at = head * DIM + c;
    unsigned short gates[GROUP];
#pragma unroll
    for (unsigned t = 0; t < GROUP; ++t) {
      gates[t] = t < rows ? p.memory.projected[(first + t) * PROJECTED + Z_AT + at]
                          : static_cast<unsigned short>(0);
    }

    const float norm = bf16_to_f32(p.norm[c]);
    __syncthreads();
#pragma unroll
    for (unsigned t = 0; t < GROUP; ++t) {
      if (t < rows) {
        const float normed = round_bf16(values[t][c] * scales[0][t]);
        const float weighted = round_bf16(norm * normed);
        const float gate = sigmoid(bf16_to_f32(gates[t]));
        p.gated[(first + t) * HEADS * DIM + at] = f32_to_bf16(weighted * gate);
      }
    }

    __syncthreads();
  }

  // Only this thread read these cells, at the start.
  if (PROMPT) {
#pragma unroll
    for (unsigned i = 0; i < DIM / 4; ++i) {
      state[i * (DIM / 4)] =
          make_float4(part.cells[i][0], part.cells[i][1], part.cells[i][2], part.cells[i][3]);
    }
  }
}

/// One window of one sequence.
extern "C" __global__ void gdn_delta(GdnDeltaParams p) { delta_head<false>(p, blockIdx.x); }

/// One prompt chunk of one sequence, committed whole: S is written at its end. `gdn_history` follows.
extern "C" __global__ void gdn_delta_prompt(GdnDeltaParams p) { delta_head<true>(p, blockIdx.x); }

/// Moves a layer's window buffers to the rows of a segment, and the state to its slot.
__device__ __forceinline__ GdnLayerMemory segment_memory(GdnLayerMemory memory, const GdnSlotMemory &slot,
                                                         unsigned first) {
  memory.state = slot.state;
  memory.history = slot.history;
  memory.projected += first * PROJECTED;
  memory.keys += first * (HEADS / 2) * DIM;
  memory.changes += first * HEADS * DIM;
  memory.decays += first * HEADS;
  return memory;
}

/// A window of several sequences, each segment as a window of its own. Blocks past the last segment have
/// nothing to do.
extern "C" __global__ void gdn_delta_batch(GdnBatchParams p) {
  const unsigned index = blockIdx.x / HEADS;
  if (index >= p.batch->count) {
    return;
  }

  const BatchSegment segment = p.batch->segments[index];
  GdnDeltaParams window = p.window;
  window.memory = segment_memory(window.memory, p.slots[segment.slot], segment.first);
  window.gated += segment.first * HEADS * DIM;
  window.tokens = segment.rows;
  delta_head<false>(window, blockIdx.x % HEADS);
}

/// Keeps the last 3 of the first `count` rows of the window, after the history, as the history of the 256
/// convolution channels with the index of one value head.
__device__ __forceinline__ void keep_history(const GdnLayerMemory &memory, unsigned head, unsigned count) {
  const unsigned c = threadIdx.x;
#pragma unroll
  for (unsigned half = 0; half < 2; ++half) {
    const unsigned channel = (head * 2 + half) * DIM + c;
    unsigned short kept[CONV_PAST];
#pragma unroll
    for (unsigned i = 0; i < CONV_PAST; ++i) {
      const int from = static_cast<int>(count + i) - static_cast<int>(CONV_PAST);
      kept[i] = from >= 0 ? memory.projected[from * PROJECTED + channel]
                          : memory.history[(from + CONV_PAST) * CHANNELS + channel];
    }

#pragma unroll
    for (unsigned i = 0; i < CONV_PAST; ++i) {
      memory.history[i * CHANNELS + channel] = kept[i];
    }
  }
}

/// Applies the first rows of the last window to one value head of one layer, and to the 256
/// convolution channels with the same index.
__device__ __forceinline__ void commit_head(const GdnLayerMemory &memory, unsigned head, unsigned count) {
  __shared__ __align__(16) float keys[GROUP][DIM];
  const unsigned c = threadIdx.x;
  keep_history(memory, head, count);

  float column[DIM];
  float *cells = memory.state + head * DIM * DIM + c;
#pragma unroll
  for (unsigned i = 0; i < DIM; ++i) {
    column[i] = cells[i * DIM];
  }

  for (unsigned first = 0; first < count; first += GROUP) {
    const unsigned rows = min(GROUP, count - first);
    for (unsigned t = 0; t < rows; ++t) {
      keys[t][c] = memory.keys[((first + t) * (HEADS / 2) + head / 2) * DIM + c];
    }

    __syncthreads();
    for (unsigned t = 0; t < rows; ++t) {
      const unsigned row = (first + t) * HEADS + head;
      const float decay = memory.decays[row];
#pragma unroll
      for (unsigned i = 0; i < DIM; ++i) {
        column[i] = column[i] * decay;
      }

      correct(column, keys[t], memory.changes[row * DIM + c]);
    }

    __syncthreads();
  }

#pragma unroll
  for (unsigned i = 0; i < DIM; ++i) {
    cells[i * DIM] = column[i];
  }
}

/// The commit of a window of one sequence.
extern "C" __global__ void gdn_commit(GdnCommitParams p) {
  const GdnLayerMemory memory = p.layers[blockIdx.x / HEADS];
  commit_head(memory, blockIdx.x % HEADS, p.rows);
}

/// The commit of a window of several sequences: block `(segment * layers + layer) * 32 + head`.
extern "C" __global__ void gdn_commit_batch(GdnBatchCommitParams p) {
  const unsigned unit = blockIdx.x / HEADS;
  const unsigned layer = unit % p.layer_count;
  const BatchSegment segment = p.batch->segments[unit / p.layer_count];
  const GdnLayerMemory memory =
      segment_memory(p.layers[layer], p.slots[layer * p.slot_count + segment.slot], segment.first);
  commit_head(memory, blockIdx.x % HEADS, segment.rows);
}

/// The history after a prompt chunk of one sequence, which `gdn_delta_prompt` read: its last 3 rows.
extern "C" __global__ void gdn_history(GdnDeltaParams p) { keep_history(p.memory, blockIdx.x, p.tokens); }
