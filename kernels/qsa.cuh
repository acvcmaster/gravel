// Shared pieces of the sparse attention kernels.
//
// Cells are stored by group of 4 positions, because selection picks whole groups. A thread of a tensor
// core tile then finds its share of a step in 16 contiguous bytes:
//
//   keys:       [group][kv head 2][quad 64][slot 4][4]   the quad holds dims 4q to 4q+3
//   values:     [group][kv head 2][dim 256][slot 4]
//   compressed: [group / 16][step 8][thread 32][row 2][4] thread (g, x) holds groups 2g and 2g+1 of
//                                                        the tile, dims 16 step + 4x to +3
//
// Only `key_cell`, `value_cell`, `load_key_tile`, `load_value_tile` and the two stores in qsa_state.cu
// know the cell format. An int8 format keeps the same order with one byte per value, and adds one scale per cell and KV head
// in a separate array.
#pragma once
#include "dense_tile.cuh"
#include "gravel_params.h"

/// Query heads.
#define QSA_HEADS 16u
/// Key and value heads.
#define QSA_KV_HEADS 2u
/// Query heads served by one KV head.
#define QSA_HEADS_PER_KV 8u
/// Dimensions per head.
#define QSA_HEAD_DIM 256u
/// Indexer query heads.
#define QSA_INDEX_HEADS 4u
/// Dimensions per indexer head.
#define QSA_INDEX_DIM 128u
/// Groups the selection keeps.
#define QSA_BUDGET 512u
/// Positions per group.
#define QSA_GROUP 4u
/// Values per group and KV head in either cell array.
#define QSA_CELL_VALUES 1024u
/// Positions whose raw indexer keys are kept.
#define QSA_RAW_RING 2048u
/// Values per row of the stacked input projection.
#define QSA_PROJECTED 9856ull
/// First value of `k_proj` in a projected row; each head of `q_proj` has 256 queries then 256 gates.
#define QSA_OFFSET_K 8192u
/// First value of `v_proj` in a projected row.
#define QSA_OFFSET_V 8704u
/// First value of `index_qk_proj` in a projected row.
#define QSA_OFFSET_INDEX 9216u
/// Values of one lane's partial result: 8 heads of 256, then 8 maxima and 8 sums.
#define QSA_PARTIAL 2064u

/// Rows of rotations that a segment of a mixed window has room for: its own, up to 8, and 3 before them.
#define QSA_SEGMENT_ROTATIONS 11u

/// The window of one segment: the whole window's parameters at the segment's rows and state.
__device__ __forceinline__ QsaParams segment_window(const QsaBatchParams &p, unsigned index) {
  const BatchSegment *at = &p.batch->segments[index];
  const BatchSegment segment = *at;
  const QsaSlotMemory state = p.slots[segment.slot];
  const unsigned long long first = segment.first;
  QsaParams window = p.window;
  window.position = &at->position;
  window.keys = state.keys;
  window.values = state.values;
  window.compressed = state.compressed;
  window.raw_keys = state.raw_keys;
  window.projected += first * QSA_PROJECTED;
  window.rotations += index * QSA_SEGMENT_ROTATIONS * 64;
  window.queries += first * QSA_HEADS * QSA_HEAD_DIM;
  window.index_queries += first * QSA_INDEX_HEADS * QSA_INDEX_DIM;
  window.scores += first * window.score_stride;
  window.selected += first * QSA_BUDGET;
  window.selected_count += first;
  window.partial += first * QSA_KV_HEADS * window.lanes * QSA_PARTIAL;
  window.gated += first * QSA_HEADS * QSA_HEAD_DIM;
  window.rows = segment.rows;
  window.first_row = 0;
  window.batch_rows = segment.rows;
  return window;
}

/// Rounds an FP32 value to the nearest BF16 value, kept in FP32.
__device__ __forceinline__ float round_bf16(float value) { return bf16_to_f32(f32_to_bf16(value)); }

/// The first value of one KV head of one group, in either cell array.
__device__ __forceinline__ unsigned long long group_base(unsigned group, unsigned kv_head) {
  return (static_cast<unsigned long long>(group) * QSA_KV_HEADS + kv_head) * QSA_CELL_VALUES;
}

/// Loads a 16-byte share of an A operand stored as {first row: 4 values, second row: 4 values}.
__device__ __forceinline__ uint4 load_share(const unsigned short *from) {
  return *reinterpret_cast<const uint4 *>(from);
}

/// Multiplies a share loaded by `load_share` with B words.
__device__ __forceinline__ void mma_share(Tile &tile, uint4 share, unsigned low, unsigned high) {
  const unsigned a[4] = {share.x, share.z, share.y, share.w};
  const unsigned b[2] = {low, high};
  mma_bf16(tile, a, b);
}

/// The cells one row attends to: its selected groups, then the incomplete group.
struct RowCells {
  /// The selected groups.
  const unsigned *selected;
  /// How many there are.
  unsigned count;
  /// The incomplete group.
  unsigned tail_group;
  /// Cells of the incomplete group up to and including the row itself, 0 to 3.
  unsigned tail_cells;

  /// Entries, counting the incomplete group.
  __device__ __forceinline__ unsigned entries() const { return count + (tail_cells > 0 ? 1 : 0); }

  /// The group of an entry; entries past the end give group 0, whose cells the caller masks.
  __device__ __forceinline__ unsigned group(unsigned entry) const {
    if (entry < count) {
      return selected[entry];
    }

    return entry == count && tail_cells > 0 ? tail_group : 0;
  }

  /// A mask of the BF16 values in slots 0 and 1, then 2 and 3, that the row attends to. The other slots of
  /// the incomplete group may never have been written, so they can hold NaN, which a zero weight keeps.
  __device__ __forceinline__ uint2 mask(unsigned entry) const {
    const unsigned slots = entry < count ? QSA_GROUP : entry == count ? tail_cells : 0;
    const unsigned low = slots >= 2 ? 0xffffffffu : slots == 1 ? 0xffffu : 0u;
    const unsigned high = slots >= 4 ? 0xffffffffu : slots == 3 ? 0xffffu : 0u;
    return make_uint2(low, high);
  }

  /// Whether the row attends to a slot of an entry.
  __device__ __forceinline__ bool attended(unsigned entry, unsigned slot) const {
    return entry < count || (entry == count && slot < tail_cells);
  }
};

/// Finds the cells of one row of the window.
__device__ __forceinline__ RowCells row_cells(const QsaParams &p, unsigned row) {
  const unsigned seen = *p.position + row + 1;
  return RowCells{p.selected + row * QSA_BUDGET, p.selected_count[row], seen / QSA_GROUP,
                  seen % QSA_GROUP};
}

/// The 8 query heads of one KV head as B operands, for one thread.
struct QueryShare {
  /// 16 steps of 4 values.
  uint2 words[16];
};

/// Loads the queries of one row and KV head.
__device__ __forceinline__ void load_queries(QueryShare &share, const QsaParams &p, unsigned row,
                                             unsigned kv_head) {
  const unsigned g = threadIdx.x / 4;
  const unsigned x = threadIdx.x % 4;
  const unsigned short *head =
      p.queries +
      (static_cast<unsigned long long>(row) * QSA_HEADS + kv_head * QSA_HEADS_PER_KV + g) *
          QSA_HEAD_DIM +
      x * 4;
#pragma unroll
  for (unsigned step = 0; step < 16; ++step) {
    share.words[step] = *reinterpret_cast<const uint2 *>(head + step * 16);
  }
}

/// Scores 16 cells against 8 heads. The thread's cells are 2g and 2g+1 of the tile, all from `group`.
__device__ __forceinline__ Tile score_cells(const QsaParams &p, const QueryShare &queries,
                                            unsigned group, unsigned kv_head) {
  const unsigned g = threadIdx.x / 4;
  const unsigned x = threadIdx.x % 4;
  const unsigned short *base = p.keys + group_base(group, kv_head) + x * 16 + (g % 2) * 8;
  Tile tile{0, 0, 0, 0};
#pragma unroll
  for (unsigned half = 0; half < 2; ++half) {
    uint4 shares[8];
#pragma unroll
    for (unsigned step = 0; step < 8; ++step) {
      shares[step] = load_share(base + (half * 8 + step) * 64);
    }

#pragma unroll
    for (unsigned step = 0; step < 8; ++step) {
      const uint2 query = queries.words[half * 8 + step];
      mma_share(tile, shares[step], query.x, query.y);
    }
  }

  return tile;
}

/// Adds the values of 16 cells, weighted, to 16 tiles of 16 dims by 8 heads. The thread's cells are
/// the 4 slots of `group`, with their BF16 weights for head g and their mask.
__device__ __forceinline__ void mix_cells(Tile sums[16], const QsaParams &p, unsigned group,
                                          unsigned kv_head, uint2 weights, uint2 mask) {
  const unsigned g = threadIdx.x / 4;
  const unsigned short *base = p.values + group_base(group, kv_head) + g * 8;
#pragma unroll
  for (unsigned half = 0; half < 2; ++half) {
    uint4 shares[8];
#pragma unroll
    for (unsigned tile = 0; tile < 8; ++tile) {
      shares[tile] = load_share(base + (half * 8 + tile) * 64);
      shares[tile].x &= mask.x;
      shares[tile].y &= mask.y;
      shares[tile].z &= mask.x;
      shares[tile].w &= mask.y;
    }

#pragma unroll
    for (unsigned tile = 0; tile < 8; ++tile) {
      mma_share(sums[half * 8 + tile], shares[tile], weights.x, weights.y);
    }
  }
}

/// Writes a lane's sums, `[8 heads, 256 dims]`.
__device__ __forceinline__ void store_sums(float *partial, const Tile sums[16]) {
  const unsigned g = threadIdx.x / 4;
  const unsigned x = threadIdx.x % 4;
  float *head = partial + x * 2 * QSA_HEAD_DIM + g * 2;
#pragma unroll
  for (unsigned tile = 0; tile < 16; ++tile) {
    float *to = head + tile * 16;
    *reinterpret_cast<float2 *>(to) =
        make_float2(acc_to_f32(sums[tile].d0), acc_to_f32(sums[tile].d2));
    *reinterpret_cast<float2 *>(to + QSA_HEAD_DIM) =
        make_float2(acc_to_f32(sums[tile].d1), acc_to_f32(sums[tile].d3));
  }
}

/// Reduces a value over the 4 threads that share a head.
__device__ __forceinline__ float sum_over_head(float value) {
  value += __shfl_xor_sync(0xffffffffu, value, 1);
  return value + __shfl_xor_sync(0xffffffffu, value, 2);
}

/// The largest value over the 4 threads that share a head.
__device__ __forceinline__ float max_over_head(float value) {
  value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 1));
  return fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 2));
}
