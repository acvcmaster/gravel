// Sparse attention: the window's rotations, and everything a row writes before selection.
#include "qsa.cuh"

/// Warps of one row in `qsa_prepare`: 16 queries, 2 keys, 2 values, 4 indexer queries, 1 indexer key.
#define PREPARE_UNITS 25u

/// The position of a row before the first token.
#define QSA_NO_PLACE 0xffffffffu

/// Stores this thread's cosine and sine of a position. The angle is FP32, as in the reference; its cosine is
/// taken in FP64 so that the BF16 rounding sees what a correct FP32 cosine would give.
__device__ __forceinline__ void store_rotation(unsigned short *row, unsigned position, float frequency) {
  const float angle = static_cast<float>(position) * frequency;
  double sine;
  double cosine;
  sincos(static_cast<double>(angle), &sine, &cosine);
  row[threadIdx.x] = f32_to_bf16(static_cast<float>(cosine));
  row[32 + threadIdx.x] = f32_to_bf16(static_cast<float>(sine));
}

/// Cosines and sines of the window's positions, and of the 3 before it.
__device__ __forceinline__ void rotation_row(const QsaParams &p, unsigned block) {
  const unsigned i = threadIdx.x;
  const unsigned shifted = *p.position + block;
  if (shifted < 3) {
    return;
  }

  store_rotation(p.rotations + block * 64, shifted - 3, p.frequencies[i]);
}

/// The rotations of one sequence's window.
extern "C" __global__ void qsa_rotations(QsaParams p) { rotation_row(p, blockIdx.x); }

/// As `qsa_rotations`, from the positions of each row in time, rows and columns, which take the angles in turn. They are
/// equal for text. A prompt with images needs this, because its positions do not follow from the token count. A mixed window
/// has `QSA_SEGMENT_ROTATIONS` rows for each segment.
extern "C" __global__ void qsa_rotations_at(QsaPlaceParams p) {
  const unsigned i = threadIdx.x;
  const unsigned place = p.places[blockIdx.x * 3 + i % 3];
  if (place == QSA_NO_PLACE) {
    return;
  }

  store_rotation(p.rotations + blockIdx.x * 64, place, p.frequencies[i]);
}

/// The rotations of every segment: block `11 * segment + row`.
extern "C" __global__ void qsa_rotations_batch(QsaBatchParams p) {
  const unsigned index = blockIdx.x / QSA_SEGMENT_ROTATIONS;
  const unsigned row = blockIdx.x % QSA_SEGMENT_ROTATIONS;
  if (index < p.batch->count && row < p.batch->segments[index].rows + 3) {
    rotation_row(segment_window(p, index), row);
  }
}

/// RMS-normalizes one head of 32 * N dims, N per thread, and rounds each value to BF16. The sum is
/// FP64, so the result is the reference's for the same inputs.
template <int N>
__device__ __forceinline__ void normalize(float values[N], const unsigned short *weights) {
  double sum = 0.0;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    sum += static_cast<double>(values[i]) * static_cast<double>(values[i]);
  }

#pragma unroll
  for (int lane = 16; lane > 0; lane /= 2) {
    sum += __shfl_xor_sync(0xffffffffu, sum, lane);
  }

  const float mean = static_cast<float>(sum / (32 * N));
  const float scale = 1.0f / sqrtf(mean + 1e-6f);
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const float weight = 1.0f + bf16_to_f32(weights[threadIdx.x * N + i]);
    values[i] = round_bf16((values[i] * scale) * weight);
  }
}

/// Rotates the first 64 dims of a head, with the reference's roundings.
template <int N> __device__ __forceinline__ void rotate(float values[N], const unsigned short *row) {
  constexpr unsigned half = 32 / N;
  const unsigned t = threadIdx.x;
  float others[N];
#pragma unroll
  for (int i = 0; i < N; ++i) {
    others[i] = __shfl_xor_sync(0xffffffffu, values[i], half);
  }

  if (t >= 2 * half) {
    return;
  }

  const unsigned first = (t % half) * N;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const float cosine = bf16_to_f32(row[first + i]);
    const float sine = bf16_to_f32(row[32 + first + i]);
    const float turned = t < half ? -others[i] : others[i];
    values[i] = round_bf16(round_bf16(values[i] * cosine) + round_bf16(turned * sine));
  }
}

/// Loads this thread's N values of a projected head.
template <int N>
__device__ __forceinline__ void load_head(float values[N], const unsigned short *head) {
#pragma unroll
  for (int i = 0; i < N; i += 4) {
    const uint2 loaded = *reinterpret_cast<const uint2 *>(head + threadIdx.x * N + i);
    values[i] = bf16_to_f32(loaded.x);
    values[i + 1] = bf16_to_f32(loaded.x >> 16);
    values[i + 2] = bf16_to_f32(loaded.y);
    values[i + 3] = bf16_to_f32(loaded.y >> 16);
  }
}

/// Packs 4 values into 8 bytes of BF16.
__device__ __forceinline__ uint2 pack4(const float *values) {
  return make_uint2(f32x2_to_bf16x2(values[0], values[1]), f32x2_to_bf16x2(values[2], values[3]));
}

/// Appends one head of a position's key to its cell.
__device__ __forceinline__ void store_key(const QsaParams &p, unsigned position, unsigned kv_head,
                                          const float values[8]) {
  unsigned short *cell = p.keys + group_base(position / QSA_GROUP, kv_head) +
                         (position % QSA_GROUP) * 4 + threadIdx.x * 32;
  *reinterpret_cast<uint2 *>(cell) = pack4(values);
  *reinterpret_cast<uint2 *>(cell + 16) = pack4(values + 4);
}

/// Appends one head of a position's value to its cell.
__device__ __forceinline__ void store_value(const QsaParams &p, unsigned position,
                                            unsigned kv_head, const float values[8]) {
  unsigned short *cell = p.values + group_base(position / QSA_GROUP, kv_head) +
                         position % QSA_GROUP + threadIdx.x * 32;
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    cell[i * 4] = f32_to_bf16(values[i]);
  }
}

/// Keeps a row's raw indexer key, and compresses its group if the row completes one. Raw keys of rows
/// in this window come from the projection, because their warps may not have stored them yet.
__device__ __forceinline__ void index_key(const QsaParams &p, unsigned row, unsigned position) {
  const unsigned t = threadIdx.x;
  const unsigned offset = QSA_OFFSET_INDEX + QSA_INDEX_HEADS * QSA_INDEX_DIM;
  float values[4];
  load_head<4>(values, p.projected + row * QSA_PROJECTED + offset);
  *reinterpret_cast<uint2 *>(p.raw_keys + (position % QSA_RAW_RING) * QSA_INDEX_DIM + t * 4) =
      pack4(values);
  if (position % QSA_GROUP != QSA_GROUP - 1) {
    return;
  }

  double sums[4] = {values[0], values[1], values[2], values[3]};
#pragma unroll
  for (unsigned back = 1; back < QSA_GROUP; ++back) {
    if (back <= row) {
      load_head<4>(values, p.projected + (row - back) * QSA_PROJECTED + offset);
    } else {
      const unsigned short *raw =
          p.raw_keys + ((position - back) % QSA_RAW_RING) * QSA_INDEX_DIM + t * 4;
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) {
        values[i] = bf16_to_f32(raw[i]);
      }
    }

#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      sums[i] += values[i];
    }
  }

#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    values[i] = round_bf16(static_cast<float>(sums[i] / QSA_GROUP));
  }

  normalize<4>(values, p.norms + 640);
  // Rotation `row` is the group's first position: the table starts 3 positions before the window.
  rotate<4>(values, p.rotations + row * 64);
  const unsigned group = position / QSA_GROUP;
  const unsigned in_tile = group % GRAVEL_TILE_ROWS;
  const unsigned thread = (in_tile / 2) * 4 + t % 4;
  unsigned short *share = p.compressed +
                          (group / GRAVEL_TILE_ROWS) * 16ull * QSA_INDEX_DIM + (t / 4) * 256 +
                          thread * 8 + (in_tile % 2) * 4;
  *reinterpret_cast<uint2 *>(share) = pack4(values);
}

/// Writes one row's queries, key and value cells, indexer queries and indexer key. One warp per head.
__device__ __forceinline__ void prepare_unit(const QsaParams &p, unsigned block) {
  const unsigned row = block / PREPARE_UNITS;
  const unsigned unit = block % PREPARE_UNITS;
  const unsigned t = threadIdx.x;
  const unsigned position = *p.position + row;
  const unsigned short *projected = p.projected + row * QSA_PROJECTED;
  const unsigned short *rotation = p.rotations + (row + 3) * 64;
  if (unit == 24) {
    index_key(p, row, position);
    return;
  }

  if (unit >= 20) {
    float values[4];
    const unsigned head = unit - 20;
    load_head<4>(values, projected + QSA_OFFSET_INDEX + head * QSA_INDEX_DIM);
    normalize<4>(values, p.norms + 512);
    rotate<4>(values, rotation);
    unsigned short *to =
        p.index_queries + (row * QSA_INDEX_HEADS + head) * QSA_INDEX_DIM + t * 4;
    *reinterpret_cast<uint2 *>(to) = pack4(values);
    return;
  }

  float values[8];
  if (unit >= 18) {
    load_head<8>(values, projected + QSA_OFFSET_V + (unit - 18) * QSA_HEAD_DIM);
    store_value(p, position, unit - 18, values);
    return;
  }

  if (unit >= 16) {
    load_head<8>(values, projected + QSA_OFFSET_K + (unit - 16) * QSA_HEAD_DIM);
    normalize<8>(values, p.norms + 256);
    rotate<8>(values, rotation);
    store_key(p, position, unit - 16, values);
    return;
  }

  load_head<8>(values, projected + unit * 2 * QSA_HEAD_DIM);
  normalize<8>(values, p.norms);
  rotate<8>(values, rotation);
  unsigned short *to = p.queries + (row * QSA_HEADS + unit) * QSA_HEAD_DIM + t * 8;
  *reinterpret_cast<uint2 *>(to) = pack4(values);
  *reinterpret_cast<uint2 *>(to + 4) = pack4(values + 4);
}

/// One sequence's window.
extern "C" __global__ void qsa_prepare(QsaParams p) { prepare_unit(p, blockIdx.x); }

/// A mixed window, each segment as a window of its own.
extern "C" __global__ void qsa_prepare_batch(QsaBatchParams p) {
  const unsigned index = p.batch->segment_of[blockIdx.x / PREPARE_UNITS];
  const unsigned first = p.batch->segments[index].first;
  prepare_unit(segment_window(p, index), blockIdx.x - first * PREPARE_UNITS);
}
