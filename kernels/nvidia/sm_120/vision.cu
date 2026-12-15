// The vision tower around its linear layers, which are those of `dense.cu`. See docs/spec/vision.md.
//
// Attention reads its operands in this order, so that a thread finds its share of a step in 8 contiguous bytes:
//
//   queries: [row][head 16][72]
//   keys:    [head 16][key][72]
//   values:  [head 16][group of 16 keys][72][slot 16]   slot 4x + j holds key {2x, 2x+1, 8+2x, 9+2x}[j] of the group
//
// The slots follow from the tensor core's layouts: a thread that computed the scores of those four keys holds them as
// the same four columns of the next product.
#include "dense_tile.cuh"
#include "gravel_params.h"

/// Width of the tower.
#define VISION_WIDTH 1152u
/// Attention heads.
#define VISION_HEADS 16u
/// Width of a head.
#define VISION_HEAD_DIM 72u
/// Pairs of a head that a rotation turns, the second value half a head after the first.
#define VISION_PAIRS 36u
/// Keys of a group.
#define VISION_GROUP 16u
/// Steps of 16 dims that cover a head. The second half of the last one is empty.
#define VISION_STEPS 5u
/// Tiles of 8 dims in a head.
#define VISION_READS 9u
/// Query tiles of a warp. More would reuse each loaded key more often, but the registers run out.
#define VISION_QUERY_TILES 2u
/// Queries of a warp.
#define VISION_QUERIES (VISION_QUERY_TILES * GRAVEL_TILE_ROWS)

/// `VisionFinishParams::kind`, as `Finish` in vision.rs has it. 0 only adds the bias.
#define VISION_GELU_TANH 1u
#define VISION_GELU_EXACT 2u
#define VISION_RESIDUAL 3u

/// Reads a value of a row between blocks, which is FP32 or BF16.
__device__ __forceinline__ float read_row(const void *rows, unsigned long long at, bool wide) {
  return wide ? static_cast<const float *>(rows)[at] : bf16_to_f32(static_cast<const unsigned short *>(rows)[at]);
}

/// Writes one.
__device__ __forceinline__ void write_row(void *rows, unsigned long long at, bool wide, float value) {
  if (wide) {
    static_cast<float *>(rows)[at] = value;
  } else {
    static_cast<unsigned short *>(rows)[at] = f32_to_bf16(value);
  }
}

/// Adds the bias and the learned position to an embedded patch, and rounds once. One warp per patch.
extern "C" __global__ void vision_embed(VisionEmbedParams p) {
  const unsigned row = blockIdx.x;
  const VisionTap *taps = p.taps + static_cast<unsigned long long>(row) * 4;
  for (unsigned i = threadIdx.x; i < VISION_WIDTH; i += GRAVEL_WARP) {
    float position = 0.0f;
#pragma unroll
    for (unsigned tap = 0; tap < 4; ++tap) {
      position += bf16_to_f32(p.learned[static_cast<unsigned long long>(taps[tap].index) * VISION_WIDTH + i]) *
                  taps[tap].weight;
    }

    const unsigned long long at = static_cast<unsigned long long>(row) * VISION_WIDTH + i;
    write_row(p.rows_out, at, p.wide != 0, p.sums[at] + bf16_to_f32(p.bias[i]) + position);
  }
}

/// Sums a value over the warp.
__device__ __forceinline__ double warp_sum(double value) {
#pragma unroll
  for (unsigned distance = GRAVEL_WARP / 2; distance > 0; distance /= 2) {
    value += __shfl_xor_sync(0xffffffffu, value, distance);
  }

  return value;
}

/// Layer norm. One warp per row. The sums are FP64, so that they do not depend on the order.
extern "C" __global__ void vision_norm(VisionNormParams p) {
  constexpr unsigned share = VISION_WIDTH / GRAVEL_WARP;
  const unsigned long long row = static_cast<unsigned long long>(blockIdx.x) * VISION_WIDTH;
  float values[share];
  double sum = 0.0;
#pragma unroll
  for (unsigned i = 0; i < share; ++i) {
    values[i] = read_row(p.inputs, row + i * GRAVEL_WARP + threadIdx.x, p.wide != 0);
    sum += values[i];
  }

  const double mean = warp_sum(sum) / VISION_WIDTH;
  double squares = 0.0;
#pragma unroll
  for (unsigned i = 0; i < share; ++i) {
    const double gap = values[i] - mean;
    squares += gap * gap;
  }

  const float scale = static_cast<float>(1.0 / sqrt(warp_sum(squares) / VISION_WIDTH + 1e-6));
  unsigned short *out = p.outputs + row;
#pragma unroll
  for (unsigned i = 0; i < share; ++i) {
    const unsigned at = i * GRAVEL_WARP + threadIdx.x;
    const float centred = static_cast<float>(values[i] - mean) * scale;
    out[at] = f32_to_bf16(centred * bf16_to_f32(p.weight[at]) + bf16_to_f32(p.bias[at]));
  }
}

/// Adds the bias to a linear layer's sums and then applies the activation or adds the residual. One warp per row.
extern "C" __global__ void vision_finish(VisionFinishParams p) {
  const unsigned long long row = static_cast<unsigned long long>(blockIdx.x) * p.width;
  for (unsigned i = threadIdx.x; i < p.width; i += GRAVEL_WARP) {
    float value = p.sums[row + i] + (i < p.biased ? bf16_to_f32(p.bias[i]) : 0.0f);
    if (p.kind == VISION_GELU_TANH) {
      // sqrt(2 / pi)
      value = 0.5f * value * (1.0f + tanhf(0.7978845608f * (value + 0.044715f * value * value * value)));
    }

    if (p.kind == VISION_GELU_EXACT) {
      // x Φ(x); erfc keeps the small results of negative inputs.
      value = 0.5f * value * erfcf(-0.7071067812f * value);
    }

    const bool wide = p.kind == VISION_RESIDUAL && p.wide != 0;
    if (p.kind == VISION_RESIDUAL) {
      value += read_row(p.outputs, row + i, wide);
    }

    write_row(p.outputs, row + i, wide, value);
  }
}

/// Reads a projected value with its bias.
__device__ __forceinline__ float projected(const VisionPrepareParams &p, unsigned long long row, unsigned at) {
  return p.sums[row * p.width + at] + bf16_to_f32(p.bias[at]);
}

/// Rotates the heads of a row by its patch's place, and stores them as queries or as keys. With keys come the values. One
/// warp per row; the rows after the image's last one only fill the last group of values with zeros.
extern "C" __global__ void vision_prepare(VisionPrepareParams p) {
  const unsigned local = blockIdx.x;
  const unsigned long long patch = p.first + local;
  const unsigned token = static_cast<unsigned>(patch / 4);
  const float row = static_cast<float>(token / p.token_columns * 2 + (patch / 2) % 2);
  const float column = static_cast<float>(token % p.token_columns * 2 + patch % 2);
  const bool is_patch = patch < p.patches;
  for (unsigned i = threadIdx.x; is_patch && i < VISION_HEADS * VISION_PAIRS; i += GRAVEL_WARP) {
    const unsigned head = i / VISION_PAIRS;
    const unsigned pair = i % VISION_PAIRS;
    const float place = pair < VISION_PAIRS / 2 ? row : column;
    const float angle = place * p.frequencies[pair % (VISION_PAIRS / 2)];
    float sine;
    float cosine;
    sincosf(angle, &sine, &cosine);
    const float a = projected(p, local, head * VISION_HEAD_DIM + pair);
    const float b = projected(p, local, head * VISION_HEAD_DIM + pair + VISION_PAIRS);
    unsigned short *to =
        p.values == nullptr ? p.rotated + (static_cast<unsigned long long>(local) * VISION_HEADS + head) * VISION_HEAD_DIM
                            : p.rotated + (static_cast<unsigned long long>(head) * p.stride + patch) * VISION_HEAD_DIM;
    to[pair] = f32_to_bf16(a * cosine - b * sine);
    to[pair + VISION_PAIRS] = f32_to_bf16(b * cosine + a * sine);
  }

  if (p.values == nullptr) {
    return;
  }

  const unsigned key = static_cast<unsigned>(patch % VISION_GROUP);
  const unsigned slot = key % 8 / 2 * 4 + key / 8 * 2 + key % 2;
  for (unsigned i = threadIdx.x; i < VISION_WIDTH; i += GRAVEL_WARP) {
    const unsigned long long head = i / VISION_HEAD_DIM;
    const unsigned long long group = head * (p.stride / VISION_GROUP) + patch / VISION_GROUP;
    p.values[(group * VISION_HEAD_DIM + i % VISION_HEAD_DIM) * VISION_GROUP + slot] =
        is_patch ? f32_to_bf16(projected(p, local, VISION_WIDTH + i)) : 0;
  }
}

/// The largest value among the 4 threads that share two queries.
__device__ __forceinline__ float max_over_queries(float value) {
  value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 1));
  return fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 2));
}

/// The sum over the 4 threads that share two queries.
__device__ __forceinline__ float sum_over_queries(float value) {
  value += __shfl_xor_sync(0xffffffffu, value, 1);
  return value + __shfl_xor_sync(0xffffffffu, value, 2);
}

/// Scales the two lanes of an accumulator that belong to one query.
__device__ __forceinline__ void scale_lanes(unsigned &low, unsigned &high, float by) {
  union {
    float f;
    unsigned u;
  } first, second;
  first.f = acc_to_f32(low) * by;
  second.f = acc_to_f32(high) * by;
  low = first.u;
  high = second.u;
}

/// Attention of 32 queries of one head over every patch of the image, with an online softmax: weights are relative to
/// the largest score so far, and when a group raises that, the sums so far are scaled down to match. One warp.
extern "C" __global__ void vision_attend(VisionAttendParams p) {
  const unsigned head = blockIdx.x % VISION_HEADS;
  const unsigned first_query = blockIdx.x / VISION_HEADS * VISION_QUERIES;
  const unsigned g = threadIdx.x / 4;
  const unsigned x = threadIdx.x % 4;

  // Dims 4x to 4x + 3 of each step, for queries 2g and 2g + 1 of each tile.
  unsigned queries[VISION_QUERY_TILES][VISION_STEPS][4];
#pragma unroll
  for (unsigned tile = 0; tile < VISION_QUERY_TILES; ++tile) {
#pragma unroll
    for (unsigned lane = 0; lane < 2; ++lane) {
      const unsigned query = first_query + tile * GRAVEL_TILE_ROWS + g * 2 + lane;
      const unsigned short *from =
          p.queries + (static_cast<unsigned long long>(query) * VISION_HEADS + head) * VISION_HEAD_DIM + x * 4;
#pragma unroll
      for (unsigned step = 0; step < VISION_STEPS; ++step) {
        const bool exists = query < p.rows && (step < VISION_STEPS - 1 || x < 2);
        const uint2 words = exists ? *reinterpret_cast<const uint2 *>(from + step * 16) : uint2{0, 0};
        queries[tile][step][lane] = words.x;
        queries[tile][step][lane + 2] = words.y;
      }
    }
  }

  const unsigned short *keys = p.keys + (static_cast<unsigned long long>(head) * p.stride + g) * VISION_HEAD_DIM + x * 4;
  const unsigned short *values =
      p.values + static_cast<unsigned long long>(head) * p.stride * VISION_HEAD_DIM + g * VISION_GROUP + x * 4;
  Tile sums[VISION_QUERY_TILES][VISION_READS] = {};
  float largest[VISION_QUERY_TILES][2];
  float totals[VISION_QUERY_TILES][2] = {};
#pragma unroll
  for (unsigned tile = 0; tile < VISION_QUERY_TILES; ++tile) {
    largest[tile][0] = -INFINITY;
    largest[tile][1] = -INFINITY;
  }

  const unsigned groups = p.stride / VISION_GROUP;
  for (unsigned group = 0; group < groups; ++group) {
    // Keys g and 8 + g of the group, then the values.
    uint2 key_words[2][VISION_STEPS];
    uint2 value_words[VISION_READS];
#pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
#pragma unroll
      for (unsigned step = 0; step < VISION_STEPS; ++step) {
        const bool exists = step < VISION_STEPS - 1 || x < 2;
        key_words[half][step] =
            exists ? *reinterpret_cast<const uint2 *>(keys + half * 8 * VISION_HEAD_DIM + step * 16) : uint2{0, 0};
      }
    }

#pragma unroll
    for (unsigned read = 0; read < VISION_READS; ++read) {
      value_words[read] = *reinterpret_cast<const uint2 *>(values + read * 8 * VISION_GROUP);
    }

    // Which of this thread's four keys the image has.
    const unsigned first_key = group * VISION_GROUP + x * 2;
    const bool has[4] = {first_key < p.patches, first_key + 1 < p.patches, first_key + 8 < p.patches,
                         first_key + 9 < p.patches};
#pragma unroll
    for (unsigned tile = 0; tile < VISION_QUERY_TILES; ++tile) {
      Tile dots[2] = {};
#pragma unroll
      for (unsigned half = 0; half < 2; ++half) {
#pragma unroll
        for (unsigned step = 0; step < VISION_STEPS; ++step) {
          const unsigned b[2] = {key_words[half][step].x, key_words[half][step].y};
          mma_bf16(dots[half], queries[tile][step], b);
        }
      }

      const float scores[2][4] = {
          {acc_to_f32(dots[0].d0), acc_to_f32(dots[0].d1), acc_to_f32(dots[1].d0), acc_to_f32(dots[1].d1)},
          {acc_to_f32(dots[0].d2), acc_to_f32(dots[0].d3), acc_to_f32(dots[1].d2), acc_to_f32(dots[1].d3)}};
      unsigned weights[4];
#pragma unroll
      for (unsigned lane = 0; lane < 2; ++lane) {
        // 1 / sqrt(72)
        constexpr float scale = 0.1178511302f;
        float top = largest[tile][lane];
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
          top = has[i] ? fmaxf(top, scores[lane][i] * scale) : top;
        }

        top = max_over_queries(top);
        if (top > largest[tile][lane]) {
          const float rescale = expf(largest[tile][lane] - top);
          largest[tile][lane] = top;
          totals[tile][lane] *= rescale;
#pragma unroll
          for (unsigned read = 0; read < VISION_READS; ++read) {
            Tile &sum = sums[tile][read];
            if (lane == 0) {
              scale_lanes(sum.d0, sum.d1, rescale);
            } else {
              scale_lanes(sum.d2, sum.d3, rescale);
            }
          }
        }

        float powers[4];
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
          powers[i] = has[i] ? expf(scores[lane][i] * scale - top) : 0.0f;
          totals[tile][lane] += powers[i];
        }

        weights[lane] = f32x2_to_bf16x2(powers[0], powers[1]);
        weights[lane + 2] = f32x2_to_bf16x2(powers[2], powers[3]);
      }

#pragma unroll
      for (unsigned read = 0; read < VISION_READS; ++read) {
        const unsigned b[2] = {value_words[read].x, value_words[read].y};
        mma_bf16(sums[tile][read], weights, b);
      }
    }

    keys += VISION_GROUP * VISION_HEAD_DIM;
    values += VISION_GROUP * VISION_HEAD_DIM;
  }

#pragma unroll
  for (unsigned tile = 0; tile < VISION_QUERY_TILES; ++tile) {
#pragma unroll
    for (unsigned lane = 0; lane < 2; ++lane) {
      const float share = 1.0f / sum_over_queries(totals[tile][lane]);
      const unsigned query = first_query + tile * GRAVEL_TILE_ROWS + g * 2 + lane;
      if (query >= p.rows) {
        continue;
      }

      unsigned short *to = p.attended + static_cast<unsigned long long>(query) * VISION_WIDTH + head * VISION_HEAD_DIM + x * 2;
#pragma unroll
      for (unsigned read = 0; read < VISION_READS; ++read) {
        const Tile &sum = sums[tile][read];
        const float low = acc_to_f32(lane == 0 ? sum.d0 : sum.d2);
        const float high = acc_to_f32(lane == 0 ? sum.d1 : sum.d3);
        *reinterpret_cast<unsigned *>(to + read * 8) = f32x2_to_bf16x2(low * share, high * share);
      }
    }
  }
}
