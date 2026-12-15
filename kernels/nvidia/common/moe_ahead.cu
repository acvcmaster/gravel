// The router ahead: the next layer's router on this layer's expert input, for the host to copy in the experts that the next
// layer is likely to take before it plans.
//
// One launch per layer, on a stream beside the expert block. The blocks compute the logits as `moe_logits` does, in FP32
// and without rounding them, and the last block to finish ranks them, merges the rows and writes the layer's record to
// mapped host memory:
//
//   word 0          the window number, written last with release semantics: the record is complete once it matches
//   word 1          how many experts follow
//   byte 16 on      the experts, each once, best first: by their best rank in any row, then by index
#include "moe.cuh"

/// Router steps loaded ahead of the tensor core.
#define AHEAD_BATCH 8u
/// Warps sharing the columns of one tile of logits.
#define AHEAD_SLICES 8u
/// Steps each of them computes.
#define AHEAD_STEPS (GRAVEL_EXPERT_INPUT / 16 / AHEAD_SLICES)

/// Maps a logit and an expert to a key that orders by logit, then by lowest expert. Both zeros compare equal.
__device__ __forceinline__ unsigned long long ahead_key(float logit, unsigned expert) {
  unsigned bits = __float_as_uint(logit);
  bits = (bits & 0x7fffffffu) == 0 ? 0 : bits;
  const unsigned ordered = (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
  return (static_cast<unsigned long long>(ordered) << 8) | (MOE_EXPERTS - 1 - expert);
}

/// Computes the logits of 16 experts for 8 rows in each block, as `moe_logits` does, and lets the last block to finish
/// rank them and write the record.
extern "C" __global__ void moe_ahead(MoeAheadParams p) {
  __shared__ float parts[AHEAD_SLICES][GRAVEL_WARP][4];
  __shared__ unsigned long long keys[MOE_EXPERTS];
  __shared__ unsigned order[MOE_EXPERTS];
  __shared__ unsigned is_last;
  const unsigned t = threadIdx.x % GRAVEL_WARP;
  const unsigned slice = threadIdx.x / GRAVEL_WARP;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned tiles = MOE_EXPERTS / GRAVEL_TILE_ROWS;
  const unsigned first = blockIdx.x / tiles * MOE_JOB_ROWS;
  const unsigned r0 = blockIdx.x % tiles * GRAVEL_TILE_ROWS + g * 2;
  const bool valid = first + g < p.rows;
  const unsigned offset = slice * AHEAD_STEPS * 16 + x * 4;
  const unsigned short *row0 = p.router + r0 * GRAVEL_EXPERT_INPUT + offset;
  const unsigned short *row1 = row0 + GRAVEL_EXPERT_INPUT;
  const unsigned short *input = p.x + (first + g) * GRAVEL_EXPERT_INPUT + offset;
  Tile acc{0, 0, 0, 0};
  for (unsigned step = 0; step < AHEAD_STEPS; step += AHEAD_BATCH) {
    unsigned long long w0[AHEAD_BATCH], w1[AHEAD_BATCH], v[AHEAD_BATCH];
#pragma unroll
    for (unsigned i = 0; i < AHEAD_BATCH; ++i) {
      w0[i] = *reinterpret_cast<const unsigned long long *>(row0 + (step + i) * 16);
      w1[i] = *reinterpret_cast<const unsigned long long *>(row1 + (step + i) * 16);
      v[i] = valid ? *reinterpret_cast<const unsigned long long *>(input + (step + i) * 16) : 0ull;
    }

#pragma unroll
    for (unsigned i = 0; i < AHEAD_BATCH; ++i) {
      const unsigned a[4] = {static_cast<unsigned>(w0[i]), static_cast<unsigned>(w1[i]),
                             static_cast<unsigned>(w0[i] >> 32), static_cast<unsigned>(w1[i] >> 32)};
      const unsigned b[2] = {static_cast<unsigned>(v[i]), static_cast<unsigned>(v[i] >> 32)};
      mma_bf16(acc, a, b);
    }
  }

  float *part = parts[slice][t];
  part[0] = acc_to_f32(acc.d0);
  part[1] = acc_to_f32(acc.d1);
  part[2] = acc_to_f32(acc.d2);
  part[3] = acc_to_f32(acc.d3);
  BARRIER();
  if (slice == 0) {
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned from = 0; from < AHEAD_SLICES; ++from) {
      for (unsigned i = 0; i < 4; ++i) {
        sum[i] += parts[from][t][i];
      }
    }

    for (unsigned i = 0; i < 2; ++i) {
      const unsigned row = first + x * 2 + i;
      if (row < p.rows) {
        p.logits[row * MOE_EXPERTS + r0] = sum[i];
        p.logits[row * MOE_EXPERTS + r0 + 1] = sum[2 + i];
      }
    }
  }

  // The last block sees every block's logits: each made them visible before it counted itself.
  __threadfence();
  BARRIER();
  if (threadIdx.x == 0) {
    is_last = atomicAdd(p.arrived, 1u) == gridDim.x - 1;
  }

  BARRIER();
  if (!is_last) {
    return;
  }

  __threadfence();
  const unsigned expert = threadIdx.x;
  unsigned best = 0xffffffffu;
  for (unsigned row = 0; row < p.rows; ++row) {
    keys[expert] = ahead_key(__ldcg(p.logits + row * MOE_EXPERTS + expert), expert);
    BARRIER();
    // A key's rank is the number of larger keys; keys are distinct.
    const unsigned long long mine = keys[expert];
    unsigned rank = 0;
    for (unsigned other = 0; other < MOE_EXPERTS && rank < p.best; ++other) {
      rank += keys[other] > mine;
    }

    best = rank < p.best && rank < best ? rank : best;
    BARRIER();
  }

  const bool chosen = best != 0xffffffffu;
  order[expert] = chosen ? best << 8 | expert : 0xffffffffu;
  const unsigned count = __syncthreads_count(chosen);
  if (chosen) {
    const unsigned mine = order[expert];
    unsigned place = 0;
    for (unsigned other = 0; other < MOE_EXPERTS; ++other) {
      place += order[other] < mine;
    }

    reinterpret_cast<unsigned char *>(p.record)[GRAVEL_AHEAD_IDS_AT + place] =
        static_cast<unsigned char>(expert);
  }

  if (expert == 0) {
    p.record[1] = count;
    *p.arrived = 0;
  }

  __threadfence_system();
  BARRIER();
  if (expert == 0) {
    const unsigned window = *p.window;
    asm volatile("st.global.release.sys.b32 [%0], %1;" : : "l"(p.record), "r"(window) : "memory");
  }
}
