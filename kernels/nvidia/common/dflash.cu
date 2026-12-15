// The DFlash 2 drafter, except for its linear layers, which are those of `dense.cu`. The maths is in
// docs/spec/drafting.md.
//
// Sums and products stay FP32 inside a kernel and are rounded to BF16 once, at its output. Cells of committed
// positions are in a ring of 2048, at `position % 2048`. A block's own cells never get there.
#include "dense_tile.cuh"
#include "gravel_params.h"

/// Values of a row.
#define DFLASH_HIDDEN 2048
/// Values of a position's features.
#define DFLASH_FEATURES 10240
/// Layers.
#define DFLASH_LAYERS 5
/// Channels that share a correction.
#define DFLASH_GROUP 16
/// Groups.
#define DFLASH_GROUPS 128
/// Query heads.
#define DFLASH_HEADS 16
/// Key and value heads.
#define DFLASH_KV_HEADS 2
/// Dimensions of a head.
#define DFLASH_DIM 128
/// Cells a row sees, and cells of the ring.
#define DFLASH_CELLS 2048
/// Width of the gated unit.
#define DFLASH_FEED 6144
/// Rank of the selector.
#define DFLASH_RANK 256
/// Candidates of a proposal.
#define DFLASH_CANDIDATES 16
/// Threads of the kernels that work on a row.
#define DFLASH_THREADS 256
/// Values of a row for each of them.
#define DFLASH_SHARE (DFLASH_HIDDEN / DFLASH_THREADS)
/// The variance floor.
#define DFLASH_EPSILON 1e-6f
/// Threads of an attention block.
#define DFLASH_ATTEND_THREADS 512
/// Groups of 16 threads that each sum a part of the cells' values.
#define DFLASH_PARTS (DFLASH_ATTEND_THREADS / 16)

/// Words of one row of `head_sample`'s support before its ids and before its logits.
#define SUPPORT_WORDS 196
#define SUPPORT_IDS 4
#define SUPPORT_LOGITS 132

/// The first value of a row.
template <class T> __device__ __forceinline__ T *row_at(T *values, unsigned row, unsigned width) {
  return values + static_cast<unsigned long long>(row) * width;
}

/// Copies 256 threads' 16 bytes of one row.
extern "C" __global__ void dflash_tap(DflashTapParams p) {
  const uint4 *from = reinterpret_cast<const uint4 *>(row_at(p.input, blockIdx.x, DFLASH_HIDDEN));
  uint4 *to = reinterpret_cast<uint4 *>(row_at(p.features, blockIdx.x, DFLASH_FEATURES));
  to[threadIdx.x] = from[threadIdx.x];
}

/// Copies the anchor's embedding to row 0 and the mask token's to the others. An anchor outside the vocabulary gives
/// NaN, which makes the selection refuse the rows.
extern "C" __global__ void dflash_embed(DflashEmbedParams p) {
  const unsigned id = blockIdx.x == 0 ? p.control->anchor : p.mask;
  uint4 values{0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u};
  if (id < 248320) {
    values = reinterpret_cast<const uint4 *>(row_at(p.table, id, DFLASH_HIDDEN))[threadIdx.x];
  }

  reinterpret_cast<uint4 *>(row_at(p.rows, blockIdx.x, DFLASH_HIDDEN))[threadIdx.x] = values;
}

/// One value of the grouped convolution of a side, unrounded.
__device__ __forceinline__ float convolved(const unsigned short *rows, const unsigned short *corrections,
                                           const unsigned short *base, unsigned side, unsigned row,
                                           unsigned channel) {
  const unsigned short *own = row_at(corrections, row, 4 * DFLASH_GROUPS);
  float sum = 0.0f;
#pragma unroll
  for (unsigned tap = 0; tap < 2; ++tap) {
    if (tap > row) {
      continue;
    }

    const unsigned kernel = side * 2 + tap;
    const float weight = bf16_to_f32(base[kernel * DFLASH_HIDDEN + channel]) +
                         bf16_to_f32(own[kernel * DFLASH_GROUPS + channel / DFLASH_GROUP]);
    sum += weight * bf16_to_f32(row_at(rows, row - tap, DFLASH_HIDDEN)[channel]);
  }

  return sum;
}

/// Convolves a sublayer's input.
extern "C" __global__ void dflash_convolve(DflashConvolveParams p) {
  unsigned short *to = row_at(p.output, blockIdx.x, DFLASH_HIDDEN);
#pragma unroll
  for (unsigned i = 0; i < DFLASH_SHARE; ++i) {
    const unsigned channel = threadIdx.x * DFLASH_SHARE + i;
    to[channel] = f32_to_bf16(convolved(p.input, p.corrections, p.base, 0, blockIdx.x, channel));
  }
}

/// Sums a value over the warp.
__device__ __forceinline__ float warp_total(float value) {
#pragma unroll
  for (unsigned distance = GRAVEL_WARP / 2; distance > 0; distance /= 2) {
    value += __shfl_xor_sync(0xffffffffu, value, distance);
  }

  return value;
}

/// Sums a value over `WARPS` warps, in a fixed order.
template <unsigned WARPS> __device__ __forceinline__ float block_total(float value, float (&memory)[WARPS]) {
  value = warp_total(value);
  if (threadIdx.x % GRAVEL_WARP == 0) {
    memory[threadIdx.x / GRAVEL_WARP] = value;
  }

  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (unsigned warp = 0; warp < WARPS; ++warp) {
    total += memory[warp];
  }

  return total;
}

/// Convolves a sublayer's output, adds it to the rows and normalizes them for the next sublayer.
extern "C" __global__ void dflash_finish(DflashFinishParams p) {
  __shared__ float partial[DFLASH_THREADS / GRAVEL_WARP];
  const unsigned row = blockIdx.x;
  unsigned short *residual = row_at(p.residual, row, DFLASH_HIDDEN);
  float values[DFLASH_SHARE];
  float squares = 0.0f;
#pragma unroll
  for (unsigned i = 0; i < DFLASH_SHARE; ++i) {
    const unsigned channel = threadIdx.x * DFLASH_SHARE + i;
    float value = bf16_to_f32(residual[channel]);
    if (p.outputs != nullptr) {
      const float output = convolved(p.outputs, p.corrections, p.base, 1, row, channel);
      const unsigned short sum = f32_to_bf16(value + bf16_to_f32(f32_to_bf16(output)));
      residual[channel] = sum;
      value = bf16_to_f32(sum);
    }

    values[i] = value;
    squares += value * value;
  }

  const float mean = block_total(squares, partial) / static_cast<float>(DFLASH_HIDDEN);
  const float scale = 1.0f / sqrtf(mean + DFLASH_EPSILON);
  unsigned short *to = row_at(p.normed, row, DFLASH_HIDDEN);
#pragma unroll
  for (unsigned i = 0; i < DFLASH_SHARE; ++i) {
    const unsigned channel = threadIdx.x * DFLASH_SHARE + i;
    to[channel] = f32_to_bf16(values[i] * scale * bf16_to_f32(p.weight[channel]));
  }
}

/// Normalizes one head and rotates it by its position. One warp: thread `t` has dimensions `t` and `t + 64`, and
/// `t + 32` and `t + 96`.
__device__ __forceinline__ void rotate_head(const unsigned short *from, const unsigned short *weight,
                                            const float *frequencies, unsigned position, unsigned short *to) {
  const unsigned t = threadIdx.x % GRAVEL_WARP;
  float values[4];
  float squares = 0.0f;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    values[i] = bf16_to_f32(from[t + i * 32]);
    squares += values[i] * values[i];
  }

  const float mean = warp_total(squares) / static_cast<float>(DFLASH_DIM);
  const float scale = 1.0f / sqrtf(mean + DFLASH_EPSILON);
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    values[i] *= scale * bf16_to_f32(weight[t + i * 32]);
  }

#pragma unroll
  for (unsigned i = 0; i < 2; ++i) {
    float sine;
    float cosine;
    sincosf(static_cast<float>(position) * frequencies[t + i * 32], &sine, &cosine);
    const float a = values[i];
    const float b = values[i + 2];
    to[t + i * 32] = f32_to_bf16(a * cosine - b * sine);
    to[t + i * 32 + 64] = f32_to_bf16(b * cosine + a * sine);
  }
}

/// The queries, keys and values of a block: one warp for each of a row's 18 heads. The last two also copy the values.
extern "C" __global__ void dflash_block_heads(DflashRotateParams p) {
  const unsigned row = blockIdx.x / (DFLASH_HEADS + DFLASH_KV_HEADS);
  const unsigned head = blockIdx.x % (DFLASH_HEADS + DFLASH_KV_HEADS);
  const unsigned position = p.control->position + row;
  const unsigned short *projected =
      row_at(p.projected, row, (DFLASH_HEADS + 2 * DFLASH_KV_HEADS) * DFLASH_DIM);
  if (head < DFLASH_HEADS) {
    unsigned short *to = row_at(p.queries, row * DFLASH_HEADS + head, DFLASH_DIM);
    rotate_head(projected + head * DFLASH_DIM, p.norms, p.frequencies, position, to);
    return;
  }

  const unsigned cell = row * DFLASH_KV_HEADS + head - DFLASH_HEADS;
  rotate_head(projected + head * DFLASH_DIM, p.norms + DFLASH_DIM, p.frequencies, position,
              row_at(p.keys, cell, DFLASH_DIM));
  const unsigned short *values = projected + (head + DFLASH_KV_HEADS) * DFLASH_DIM;
  unsigned short *to = row_at(p.values, cell, DFLASH_DIM);
#pragma unroll
  for (unsigned i = threadIdx.x; i < DFLASH_DIM; i += GRAVEL_WARP) {
    to[i] = values[i];
  }
}

/// The cells of committed positions: one warp for each row, layer and KV head.
extern "C" __global__ void dflash_append(DflashRotateParams p) {
  const unsigned row = blockIdx.x / (DFLASH_LAYERS * DFLASH_KV_HEADS);
  const unsigned unit = blockIdx.x % (DFLASH_LAYERS * DFLASH_KV_HEADS);
  const unsigned layer = unit / DFLASH_KV_HEADS;
  const unsigned head = unit % DFLASH_KV_HEADS;
  const unsigned position = p.position + row;
  const unsigned short *projected =
      row_at(p.projected, row, DFLASH_LAYERS * 2 * DFLASH_KV_HEADS * DFLASH_DIM) +
      layer * 2 * DFLASH_KV_HEADS * DFLASH_DIM;
  const unsigned cell = unit * DFLASH_CELLS + position % DFLASH_CELLS;
  rotate_head(projected + head * DFLASH_DIM, p.norms + (layer * 2 + 1) * DFLASH_DIM, p.frequencies, position,
              row_at(p.keys, cell, DFLASH_DIM));
  const unsigned short *values = projected + (DFLASH_KV_HEADS + head) * DFLASH_DIM;
  unsigned short *to = row_at(p.values, cell, DFLASH_DIM);
#pragma unroll
  for (unsigned i = threadIdx.x; i < DFLASH_DIM; i += GRAVEL_WARP) {
    to[i] = values[i];
  }
}

/// The cells that one row sees, in the order of their positions.
struct SeenCells {
  /// The block's first position.
  unsigned block;
  /// The first position seen.
  unsigned first;
  /// How many, at most 2048.
  unsigned count;

  /// The keys or values of a cell for a KV head.
  __device__ __forceinline__ const unsigned short *at(unsigned index, unsigned kv_head,
                                                      const unsigned short *own,
                                                      const unsigned short *ring) const {
    const unsigned position = first + index;
    if (position >= block) {
      return row_at(own, (position - block) * DFLASH_KV_HEADS + kv_head, DFLASH_DIM);
    }

    return row_at(ring, kv_head * DFLASH_CELLS + position % DFLASH_CELLS, DFLASH_DIM);
  }
};

/// Shared memory of an attention block.
struct AttendMemory {
  /// The query.
  float query[DFLASH_DIM];
  /// Each cell's score, then its weight.
  float weights[DFLASH_CELLS];
  /// Each part's weighted values.
  float sums[DFLASH_PARTS][DFLASH_DIM];
  /// For reductions.
  float partial[DFLASH_ATTEND_THREADS / GRAVEL_WARP];
};

/// One row and query head: scores, softmax and the weighted values.
extern "C" __global__ void dflash_attend(DflashAttendParams p) {
  __shared__ AttendMemory memory;
  const unsigned row = blockIdx.x / DFLASH_HEADS;
  const unsigned head = blockIdx.x % DFLASH_HEADS;
  const unsigned kv_head = head / (DFLASH_HEADS / DFLASH_KV_HEADS);
  const unsigned t = threadIdx.x;
  const unsigned position = p.control->position + row;
  const unsigned oldest = position + 1 > DFLASH_CELLS ? position + 1 - DFLASH_CELLS : 0;
  const unsigned first = min(max(oldest, p.control->floor), p.control->position);
  const SeenCells cells{p.control->position, first, position + 1 - first};
  if (t < DFLASH_DIM) {
    memory.query[t] = bf16_to_f32(row_at(p.queries, blockIdx.x, DFLASH_DIM)[t]);
  }

  __syncthreads();
  // A cell's score takes one thread: 16 loads of 8 values.
  float largest = -INFINITY;
  for (unsigned index = t; index < cells.count; index += DFLASH_ATTEND_THREADS) {
    const uint4 *key =
        reinterpret_cast<const uint4 *>(cells.at(index, kv_head, p.block_keys, p.ring_keys));
    uint4 loaded[DFLASH_DIM / 8];
#pragma unroll
    for (unsigned i = 0; i < DFLASH_DIM / 8; ++i) {
      loaded[i] = key[i];
    }

    float score = 0.0f;
#pragma unroll
    for (unsigned i = 0; i < DFLASH_DIM / 8; ++i) {
      const unsigned words[4] = {loaded[i].x, loaded[i].y, loaded[i].z, loaded[i].w};
#pragma unroll
      for (unsigned word = 0; word < 4; ++word) {
        score += memory.query[i * 8 + word * 2] * acc_to_f32(words[word] << 16);
        score += memory.query[i * 8 + word * 2 + 1] * acc_to_f32(words[word] & 0xffff0000u);
      }
    }

    // 1 / sqrt(128).
    score *= 0.08838834764831845f;
    memory.weights[index] = score;
    largest = fmaxf(largest, score);
  }

#pragma unroll
  for (unsigned distance = GRAVEL_WARP / 2; distance > 0; distance /= 2) {
    largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, distance));
  }

  if (t % GRAVEL_WARP == 0) {
    memory.partial[t / GRAVEL_WARP] = largest;
  }

  __syncthreads();
#pragma unroll
  for (unsigned warp = 0; warp < DFLASH_ATTEND_THREADS / GRAVEL_WARP; ++warp) {
    largest = fmaxf(largest, memory.partial[warp]);
  }

  __syncthreads();
  float total = 0.0f;
  for (unsigned index = t; index < cells.count; index += DFLASH_ATTEND_THREADS) {
    const float weight = expf(memory.weights[index] - largest);
    memory.weights[index] = weight;
    total += weight;
  }

  total = block_total(total, memory.partial);
  // 16 threads share a cell's values, 8 each, and 32 such groups share the cells.
  const unsigned part = t / 16;
  const unsigned share = t % 16;
  float sums[8] = {};
  for (unsigned index = part; index < cells.count; index += DFLASH_PARTS) {
    const uint4 loaded = reinterpret_cast<const uint4 *>(
        cells.at(index, kv_head, p.block_values, p.ring_values))[share];
    const unsigned words[4] = {loaded.x, loaded.y, loaded.z, loaded.w};
    const float weight = memory.weights[index];
#pragma unroll
    for (unsigned word = 0; word < 4; ++word) {
      sums[word * 2] += weight * acc_to_f32(words[word] << 16);
      sums[word * 2 + 1] += weight * acc_to_f32(words[word] & 0xffff0000u);
    }
  }

#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    memory.sums[part][share * 8 + i] = sums[i];
  }

  __syncthreads();
  if (t >= DFLASH_DIM) {
    return;
  }

  float sum = 0.0f;
#pragma unroll
  for (unsigned other = 0; other < DFLASH_PARTS; ++other) {
    sum += memory.sums[other][t];
  }

  row_at(p.output, row, DFLASH_HIDDEN)[head * DFLASH_DIM + t] = f32_to_bf16(sum / total);
}

/// The gated unit: one block for each 2048 values of a row.
extern "C" __global__ void dflash_gate(DflashGateParams p) {
  const unsigned row = blockIdx.x / (DFLASH_FEED / DFLASH_HIDDEN);
  const unsigned first = blockIdx.x % (DFLASH_FEED / DFLASH_HIDDEN) * DFLASH_HIDDEN + threadIdx.x * DFLASH_SHARE;
  const unsigned short *projected = row_at(p.projected, row, 2 * DFLASH_FEED);
  unsigned short *to = row_at(p.output, row, DFLASH_FEED);
#pragma unroll
  for (unsigned i = 0; i < DFLASH_SHARE; ++i) {
    const float gate = bf16_to_f32(projected[first + i]);
    const float up = bf16_to_f32(projected[DFLASH_FEED + first + i]);
    to[first + i] = f32_to_bf16(gated(gate, up));
  }
}

/// The scores of one proposal's candidates after each candidate of the proposal before it. Thread `r` has one of the
/// 256 dimensions of the codebooks, which may be in mapped host memory.
extern "C" __global__ void dflash_lattice(DflashLatticeParams p) {
  __shared__ float partial[DFLASH_THREADS / GRAVEL_WARP][DFLASH_CANDIDATES][DFLASH_CANDIDATES];
  const unsigned slot = blockIdx.x;
  const unsigned r = threadIdx.x;
  const unsigned lane = r % GRAVEL_WARP;
  const unsigned warp = r / GRAVEL_WARP;
  const unsigned *support = p.support + slot * SUPPORT_WORDS;
  const float hidden = bf16_to_f32(row_at(p.projected, slot, DFLASH_RANK)[r]);
  float before[DFLASH_CANDIDATES];
  float after[DFLASH_CANDIDATES];
#pragma unroll
  for (unsigned i = 0; i < DFLASH_CANDIDATES; ++i) {
    const unsigned previous =
        slot == 0 ? p.control->anchor : p.support[(slot - 1) * SUPPORT_WORDS + SUPPORT_IDS + i];
    const unsigned id = support[SUPPORT_IDS + i];
    before[i] = bf16_to_f32(row_at(p.predecessors, min(previous, 248319u), DFLASH_RANK)[r]) * hidden;
    after[i] = bf16_to_f32(row_at(p.successors, min(id, 248319u), DFLASH_RANK)[r]);
  }

#pragma unroll
  for (unsigned b = 0; b < DFLASH_CANDIDATES; ++b) {
#pragma unroll
    for (unsigned a = 0; a < DFLASH_CANDIDATES; ++a) {
      const float sum = warp_total(before[b] * after[a]);
      if (lane == 0) {
        partial[warp][b][a] = sum;
      }
    }
  }

  __syncthreads();
  const unsigned b = r / DFLASH_CANDIDATES;
  const unsigned a = r % DFLASH_CANDIDATES;
  float score = acc_to_f32(support[SUPPORT_LOGITS + a]);
#pragma unroll
  for (unsigned other = 0; other < DFLASH_THREADS / GRAVEL_WARP; ++other) {
    score += partial[other][b][a];
  }

  p.scores[(slot * DFLASH_CANDIDATES + b) * DFLASH_CANDIDATES + a] = score;
  if (b == 0) {
    p.ids[slot * DFLASH_CANDIDATES + a] = support[SUPPORT_IDS + a];
  }
}
