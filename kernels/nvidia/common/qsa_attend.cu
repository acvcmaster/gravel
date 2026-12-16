// Sparse attention over the selected cells, and the gate.
//
// `qsa_flash` goes over the cells once with an online softmax, so the attention matrix never reaches
// memory. The cells of one row and KV head are split over `lanes` warps: a lane takes every lanes-th tile of
// 16 cells and writes a partial result, and `qsa_merge` combines them.
#include "qsa.cuh"

/// What a lane block works on.
struct Lane {
  /// The row of the window.
  unsigned row;
  /// The row of the batch.
  unsigned batch_row;
  /// The KV head.
  unsigned kv_head;
  /// The lane.
  unsigned lane;
};

/// Finds a block's lane.
__device__ __forceinline__ Lane lane_of(const QsaParams &p, unsigned block) {
  const unsigned unit = block / p.lanes;
  return Lane{p.first_row + unit / QSA_KV_HEADS, unit / QSA_KV_HEADS, unit % QSA_KV_HEADS,
              block % p.lanes};
}

/// The first value of a lane's partial result.
__device__ __forceinline__ float *lane_partial(const QsaParams &p, const Lane &at, unsigned lane) {
  const unsigned index = (at.batch_row * QSA_KV_HEADS + at.kv_head) * p.lanes + lane;
  return p.partial + static_cast<unsigned long long>(index) * QSA_PARTIAL;
}

/// Scores, softmax and weighted sum of a lane's cells in one pass.
///
/// Weights are relative to the largest score so far, `exp(score - largest)`. When a tile raises that
/// maximum, the sums so far are scaled down to match.
__device__ __forceinline__ void flash_lane(const QsaParams &p, unsigned block) {
  __shared__ float exchanged[16][8];
  const Lane at = lane_of(p, block);
  const unsigned g = threadIdx.x / 4;
  const unsigned x = threadIdx.x % 4;
  const RowCells cells = row_cells(p, at.row);
  QueryShare queries;
  load_queries(queries, p, at.row, at.kv_head);
  const unsigned tiles = (cells.entries() + 3) / 4;
  Tile sums[16] = {};
  float largest = -INFINITY;
  float total = 0.0f;
  for (unsigned tile = at.lane; tile < tiles; tile += p.lanes) {
    const unsigned entry = tile * 4 + g / 2;
    const Tile dots = score_cells(p, queries, cells.group(entry), at.kv_head);
    const unsigned slot = (g % 2) * 2;
    const bool first = cells.attended(entry, slot);
    const bool second = cells.attended(entry, slot + 1);
    exchanged[g * 2][x * 2] = first ? round_bf16(acc_to_f32(dots.d0)) * 0.0625f : -INFINITY;
    exchanged[g * 2][x * 2 + 1] = first ? round_bf16(acc_to_f32(dots.d1)) * 0.0625f : -INFINITY;
    exchanged[g * 2 + 1][x * 2] = second ? round_bf16(acc_to_f32(dots.d2)) * 0.0625f : -INFINITY;
    exchanged[g * 2 + 1][x * 2 + 1] = second ? round_bf16(acc_to_f32(dots.d3)) * 0.0625f : -INFINITY;
    __syncwarp();

    // From here the thread stands for head g and the 4 cells of entry x.
    float scores[4];
    float tile_largest = largest;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      scores[i] = exchanged[x * 4 + i][g];
      tile_largest = fmaxf(tile_largest, scores[i]);
    }

    tile_largest = max_over_head(tile_largest);
    __syncwarp();
    const float rescale = largest == tile_largest ? 1.0f : expf(largest - tile_largest);
    largest = tile_largest;
    float powers[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      powers[i] = expf(scores[i] - largest);
    }

    total = total * rescale +
            sum_over_head((powers[0] + powers[1]) + (powers[2] + powers[3]));
    if (x == 0) {
      exchanged[0][g] = rescale;
    }

    __syncwarp();
    const float left = exchanged[0][x * 2];
    const float right = exchanged[0][x * 2 + 1];
    __syncwarp();
    if (tile != at.lane) {
#pragma unroll
      for (unsigned i = 0; i < 16; ++i) {
        sums[i].d0 = __float_as_uint(acc_to_f32(sums[i].d0) * left);
        sums[i].d2 = __float_as_uint(acc_to_f32(sums[i].d2) * left);
        sums[i].d1 = __float_as_uint(acc_to_f32(sums[i].d1) * right);
        sums[i].d3 = __float_as_uint(acc_to_f32(sums[i].d3) * right);
      }
    }

    const uint2 weights = make_uint2(
        f32x2_to_bf16x2(powers[0], powers[1]),
        f32x2_to_bf16x2(powers[2], powers[3]));
    mix_cells(sums, p, cells.group(tile * 4 + x), at.kv_head, weights, cells.mask(tile * 4 + x));
  }

  float *partial = lane_partial(p, at, at.lane);
  store_sums(partial, sums);
  if (x == 0) {
    partial[QSA_HEADS_PER_KV * QSA_HEAD_DIM + g] = largest;
    partial[QSA_HEADS_PER_KV * QSA_HEAD_DIM + QSA_HEADS_PER_KV + g] = total;
  }
}

/// One sequence's window.
extern "C" __global__ void qsa_flash(QsaParams p) { flash_lane(p, blockIdx.x); }

/// A mixed window, each segment as a window of its own.
extern "C" __global__ void qsa_flash_batch(QsaBatchParams p) {
  const unsigned units = QSA_KV_HEADS * p.window.lanes;
  const unsigned index = p.batch->segment_of[blockIdx.x / units];
  const unsigned first = p.batch->segments[index].first;
  flash_lane(segment_window(p, index), blockIdx.x - first * units);
}

/// Rounds an attention output and multiplies it by the rounded sigmoid of its BF16 gate.
__device__ __forceinline__ float gated_value(float value, unsigned gate) {
  return round_bf16(value) * round_bf16(1.0f / (1.0f + expf(-bf16_to_f32(gate))));
}

/// Gates this thread's 8 values of one head and writes them.
__device__ __forceinline__ void gate_and_store(const QsaParams &p, unsigned row, unsigned head,
                                               const float values[8]) {
  const unsigned t = threadIdx.x;
  const unsigned short *gates =
      p.projected + row * QSA_PROJECTED + (head * 2 + 1) * QSA_HEAD_DIM + t * 8;
  const uint4 loaded = *reinterpret_cast<const uint4 *>(gates);
  const unsigned raw[4] = {loaded.x, loaded.y, loaded.z, loaded.w};
  unsigned packed[4];
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    packed[i] = f32x2_to_bf16x2(gated_value(values[i * 2], raw[i]),
                                gated_value(values[i * 2 + 1], raw[i] >> 16));
  }

  *reinterpret_cast<uint4 *>(p.gated + (row * QSA_HEADS + head) * QSA_HEAD_DIM + t * 8) =
      make_uint4(packed[0], packed[1], packed[2], packed[3]);
}

/// Adds this thread's 8 values of one lane's partial sum, times `factor`.
__device__ __forceinline__ void add_lane(float values[8], const float *sums, float factor) {
  const float4 low = *reinterpret_cast<const float4 *>(sums);
  const float4 high = *reinterpret_cast<const float4 *>(sums + 4);
  values[0] += low.x * factor;
  values[1] += low.y * factor;
  values[2] += low.z * factor;
  values[3] += low.w * factor;
  values[4] += high.x * factor;
  values[5] += high.y * factor;
  values[6] += high.z * factor;
  values[7] += high.w * factor;
}

/// Merges the lanes of one head, then gates. One warp per head.
__device__ __forceinline__ void merge_head(const QsaParams &p, unsigned block) {
  const unsigned head = block % QSA_HEADS;
  const unsigned batch_row = block / QSA_HEADS;
  const Lane at{p.first_row + batch_row, batch_row, head / QSA_HEADS_PER_KV, 0};
  const unsigned in_kv = head % QSA_HEADS_PER_KV;
  const unsigned offset = in_kv * QSA_HEAD_DIM + threadIdx.x * 8;
  const unsigned largest_at = QSA_HEADS_PER_KV * QSA_HEAD_DIM + in_kv;
  const unsigned total_at = largest_at + QSA_HEADS_PER_KV;
  float largest = -INFINITY;
  for (unsigned lane = 0; lane < p.lanes; ++lane) {
    largest = fmaxf(largest, lane_partial(p, at, lane)[largest_at]);
  }

  float values[8] = {};
  float total = 0.0f;
  for (unsigned lane = 0; lane < p.lanes; ++lane) {
    const float *partial = lane_partial(p, at, lane);
    const float factor = expf(partial[largest_at] - largest);
    total += partial[total_at] * factor;
    add_lane(values, partial + offset, factor);
  }

  const float inverse = 1.0f / total;
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    values[i] *= inverse;
  }

  gate_and_store(p, at.row, head, values);
}

/// One sequence's window.
extern "C" __global__ void qsa_merge(QsaParams p) { merge_head(p, blockIdx.x); }

/// A mixed window, each segment as a window of its own.
extern "C" __global__ void qsa_merge_batch(QsaBatchParams p) {
  const unsigned index = p.batch->segment_of[blockIdx.x / QSA_HEADS];
  const unsigned first = p.batch->segments[index].first;
  merge_head(segment_window(p, index), blockIdx.x - first * QSA_HEADS);
}
