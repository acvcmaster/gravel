// The expert block of one layer: logits, route, plan, gate+up, down, combine.
//
// Every kernel takes the same parameter struct and runs on a grid fixed at load, so a window can be
// captured as a graph. How much work there is comes from device memory: block b of an expert kernel
// takes units b, b + blocks, b + 2 * blocks and so on until the plan's count. No block waits for
// another, so any number of blocks and SMs works.
//
// Nothing here depends on the order in which blocks run. Each expert output of a row has its own
// place, and the combine adds them in ascending expert order.
#include "moe.cuh"

/// Waits for every thread of the block.
#define BARRIER() asm volatile("bar.sync 0;" ::: "memory")

/// Maps a BF16 logit and an expert to a key that orders by logit, then by lowest expert. Both zeros
/// compare equal, as they do in the reference.
__device__ __forceinline__ unsigned routing_key(unsigned short logit, unsigned expert) {
  const unsigned bits = (logit & 0x7fffu) == 0 ? 0 : logit;
  const unsigned ordered = (bits & 0x8000u) != 0 ? 0x7fffu - (bits & 0x7fffu) : 0x8000u + bits;
  return (ordered << 8) | (MOE_EXPERTS - 1 - expert);
}

/// Returns the logit of a key.
__device__ __forceinline__ float key_logit(unsigned key) {
  const unsigned ordered = key >> 8;
  const unsigned bits = ordered >= 0x8000u ? ordered - 0x8000u : 0x8000u | (0x7fffu - ordered);
  return bf16_to_f32(static_cast<unsigned short>(bits));
}

/// Rounds a double to BF16 once, by rounding to odd in between.
__device__ __forceinline__ float round_bf16_once(double value) {
  const float nearest = static_cast<float>(value);
  if (static_cast<double>(nearest) == value) {
    return round_bf16(nearest);
  }

  const unsigned bits = __float_as_uint(nearest);
  const bool away = fabs(static_cast<double>(nearest)) > fabs(value);
  return round_bf16(acc_to_f32((away ? bits - 1 : bits) | 1u));
}

/// Router steps loaded ahead of the tensor core.
#define LOGIT_BATCH 8u
/// Warps sharing the columns of one tile of logits.
#define LOGIT_SLICES 8u
/// Steps each of them computes.
#define LOGIT_STEPS (GRAVEL_EXPERT_INPUT / 16 / LOGIT_SLICES)

/// Computes router logits. One block of 8 warps covers 16 experts and 8 rows, each warp an eighth of
/// the columns. The megabyte of weights is read by 16 blocks, because one SM alone takes several times
/// as long to load it.
extern "C" __global__ void moe_logits(MoeParams p) {
  __shared__ float parts[LOGIT_SLICES][GRAVEL_WARP][4];
  const unsigned t = threadIdx.x % GRAVEL_WARP;
  const unsigned slice = threadIdx.x / GRAVEL_WARP;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned tiles = MOE_EXPERTS / GRAVEL_TILE_ROWS;
  const unsigned first = blockIdx.x / tiles * MOE_JOB_ROWS;
  const unsigned r0 = blockIdx.x % tiles * GRAVEL_TILE_ROWS + g * 2;
  const bool valid = first + g < p.rows;
  const unsigned offset = slice * LOGIT_STEPS * 16 + x * 4;
  const unsigned short *row0 = p.router + r0 * GRAVEL_EXPERT_INPUT + offset;
  const unsigned short *row1 = row0 + GRAVEL_EXPERT_INPUT;
  const unsigned short *input = p.x + (first + g) * GRAVEL_EXPERT_INPUT + offset;
  Tile acc{0, 0, 0, 0};
  for (unsigned step = 0; step < LOGIT_STEPS; step += LOGIT_BATCH) {
    unsigned long long w0[LOGIT_BATCH], w1[LOGIT_BATCH], v[LOGIT_BATCH];
#pragma unroll
    for (unsigned i = 0; i < LOGIT_BATCH; ++i) {
      w0[i] = *reinterpret_cast<const unsigned long long *>(row0 + (step + i) * 16);
      w1[i] = *reinterpret_cast<const unsigned long long *>(row1 + (step + i) * 16);
      v[i] = valid ? *reinterpret_cast<const unsigned long long *>(input + (step + i) * 16) : 0ull;
    }

#pragma unroll
    for (unsigned i = 0; i < LOGIT_BATCH; ++i) {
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
  if (slice != 0) {
    return;
  }

  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (unsigned from = 0; from < LOGIT_SLICES; ++from) {
    for (unsigned i = 0; i < 4; ++i) {
      sum[i] += parts[from][t][i];
    }
  }

  for (unsigned i = 0; i < 2; ++i) {
    const unsigned row = first + x * 2 + i;
    if (row < p.rows) {
      *reinterpret_cast<unsigned *>(p.logits + row * MOE_EXPERTS + r0) =
          f32_to_bf16(sum[i]) | static_cast<unsigned>(f32_to_bf16(sum[2 + i])) << 16;
    }
  }
}

/// Picks one row's experts from its logits. Rows get a block each, so that the ranking and the FP64
/// weights of a window spread over the SMs.
extern "C" __global__ void moe_route(MoeParams p) {
  __shared__ __align__(16) unsigned keys[MOE_EXPERTS];
  __shared__ unsigned picked[MOE_PER_ROW];
  __shared__ double exponentials[MOE_PER_ROW];
  const unsigned row = blockIdx.x;
  const unsigned t = threadIdx.x;
  keys[t] = routing_key(p.logits[row * MOE_EXPERTS + t], t);
  BARRIER();

  // A key's rank is the number of larger keys; keys are distinct.
  const unsigned mine = keys[t];
  unsigned rank = 0;
  for (unsigned other = 0; other < MOE_EXPERTS && rank < MOE_PER_ROW; other += 4) {
    const uint4 four = *reinterpret_cast<const uint4 *>(&keys[other]);
    rank += (four.x > mine) + (four.y > mine) + (four.z > mine) + (four.w > mine);
  }

  if (rank < MOE_PER_ROW) {
    picked[rank] = mine;
  }

  BARRIER();
  // One thread per rank. The weights follow the reference: exponentials relative to the largest logit
  // and their sum in FP64, then one rounding.
  if (t < MOE_PER_ROW) {
    exponentials[t] = exp(static_cast<double>(key_logit(picked[t])) -
                          static_cast<double>(key_logit(picked[0])));
  }

  BARRIER();
  if (t >= MOE_PER_ROW) {
    return;
  }

  const unsigned expert = MOE_EXPERTS - 1 - (picked[t] & 0xffu);
  double total = 0.0;
  unsigned place = 0;
  for (unsigned i = 0; i < MOE_PER_ROW; ++i) {
    total += exponentials[i];
    place += MOE_EXPERTS - 1 - (picked[i] & 0xffu) < expert;
  }

  p.experts[row * MOE_PER_ROW + place] = static_cast<unsigned short>(expert);
  p.weights[row * MOE_PER_ROW + place] = round_bf16_once(exponentials[t] / total);
  if (p.report != nullptr) {
    p.report[row * MOE_PER_ROW + place] = static_cast<unsigned short>(expert);
  }
}

/// Counters of the plan packed for one prefix sum, 20 bits each: evaluations on this card, jobs, and
/// misses.
__device__ __forceinline__ unsigned long long pack_counts(unsigned runs, unsigned jobs,
                                                          unsigned misses) {
  return runs | (static_cast<unsigned long long>(jobs) << 20) |
         (static_cast<unsigned long long>(misses) << 40);
}

/// Groups the window's selections by expert and posts the misses. One block with one thread per
/// expert: prefix sums over experts give every thread the places it writes to.
extern "C" __global__ void moe_plan(MoeParams p) {
  __shared__ unsigned long long sums[2][MOE_EXPERTS + 1];
  __shared__ unsigned resident[MOE_MAX_ROWS];
  const unsigned expert = threadIdx.x;
  const unsigned slot = p.residency[expert];
  const bool here = slot < p.slot_count;
  for (unsigned row = expert; row < p.rows; row += MOE_EXPERTS) {
    resident[row] = 0;
  }

  BARRIER();
  unsigned count = 0;
  for (unsigned row = 0; row < p.rows; ++row) {
    unsigned word[4];
    load_words(word, p.experts + row * MOE_PER_ROW);
    for (unsigned rank = 0; rank < MOE_PER_ROW; ++rank) {
      if (((word[rank / 2] >> (rank % 2 * 16)) & 0xffffu) == expert) {
        count += 1;
        if (here) {
          atomicOr(&resident[row], 1u << rank);
        }
      }
    }
  }

  const unsigned jobs = (count + MOE_JOB_ROWS - 1) / MOE_JOB_ROWS;
  const unsigned long long own =
      here ? pack_counts(count, jobs, 0) : pack_counts(0, 0, count);
  // Exclusive prefix sum: shift by one expert, then double the distance 8 times.
  sums[0][expert + 1] = own;
  if (expert == 0) {
    sums[0][0] = 0;
  }

  BARRIER();
  unsigned long long before = sums[0][expert];
  const unsigned long long last = sums[0][MOE_EXPERTS];
  for (unsigned distance = 1, turn = 0; distance < MOE_EXPERTS; distance *= 2, turn ^= 1) {
    sums[turn][expert] = before;
    BARRIER();
    before += expert >= distance ? sums[turn][expert - distance] : 0;
    BARRIER();
  }

  const unsigned long long total = expert == MOE_EXPERTS - 1 ? before + last : 0;
  const unsigned first_run = before & 0xfffffu;
  const unsigned first_job = (before >> 20) & 0xfffffu;
  const unsigned first_miss = (before >> 40) & 0xfffffu;
  unsigned index = 0;
  for (unsigned row = 0; row < p.rows && index < count; ++row) {
    for (unsigned rank = 0; rank < MOE_PER_ROW; ++rank) {
      if (p.experts[row * MOE_PER_ROW + rank] != expert) {
        continue;
      }

      const float weight = p.weights[row * MOE_PER_ROW + rank];
      if (here) {
        p.runs[first_run + index] = MoeRun{row, rank, weight, 0};
      } else {
        *reinterpret_cast<unsigned long long *>(p.mailbox.entries + (first_miss + index) * 2) =
            row | (expert << 16) |
            (static_cast<unsigned long long>(__float_as_uint(weight)) << 32);
      }

      index += 1;
    }
  }

  for (unsigned job = 0; here && job < jobs; ++job) {
    const unsigned done = job * MOE_JOB_ROWS;
    const unsigned rows = count - done < MOE_JOB_ROWS ? count - done : MOE_JOB_ROWS;
    p.jobs[first_job + job] = MoeJob{slot, first_run + done, rows, expert};
  }

  for (unsigned row = expert; row < p.rows; row += MOE_EXPERTS) {
    p.resident[row] = resident[row];
  }

  // The inputs of rows with a miss, 16 bytes from each thread.
  for (unsigned row = 0; row < p.rows; ++row) {
    if (resident[row] == 0xffu) {
      continue;
    }

    unsigned word[4];
    load_words(word, p.x + row * GRAVEL_EXPERT_INPUT + expert * 8);
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p.mailbox.inputs + row * GRAVEL_EXPERT_INPUT + expert * 8), "r"(word[0]),
                   "r"(word[1]), "r"(word[2]), "r"(word[3])
                 : "memory");
  }

  __threadfence_system();
  BARRIER();
  if (expert != MOE_EXPERTS - 1) {
    return;
  }

  const unsigned misses = static_cast<unsigned>(total >> 40);
  p.plan->jobs = static_cast<unsigned>(total >> 20) & 0xfffffu;
  p.plan->misses = misses;
  if (misses == 0) {
    return;
  }

  p.mailbox.request[1] = p.rows;
  p.mailbox.request[2] = misses;
  p.mailbox.request[3] = p.layer;
  asm volatile("st.global.release.sys.b32 [%0], %1;"
               :
               : "l"(p.mailbox.request), "r"(*p.window)
               : "memory");
}

/// What one block of an expert kernel computes.
struct Work {
  /// Whether this is the shared expert.
  bool shared;
  /// The job, for a routed expert.
  MoeJob job;
  /// The first row, for the shared expert.
  unsigned first;
  /// Rows computed, 1 to 8.
  unsigned rows;
  /// The unit within the job.
  unsigned part;
};

/// Units of work in the window: the shared expert's jobs come first.
__device__ __forceinline__ unsigned unit_count(const MoeParams &p) {
  const unsigned shared_jobs = (p.rows + MOE_JOB_ROWS - 1) / MOE_JOB_ROWS;
  return (shared_jobs + p.plan->jobs) * MOE_JOB_UNITS;
}

/// Looks up a unit.
__device__ __forceinline__ Work work_of(const MoeParams &p, unsigned unit) {
  const unsigned shared_jobs = (p.rows + MOE_JOB_ROWS - 1) / MOE_JOB_ROWS;
  const unsigned index = unit / MOE_JOB_UNITS;
  Work work;
  work.part = unit % MOE_JOB_UNITS;
  work.shared = index < shared_jobs;
  if (work.shared) {
    work.job = MoeJob{0, 0, 0, 0};
    work.first = index * MOE_JOB_ROWS;
    work.rows = p.rows - work.first < MOE_JOB_ROWS ? p.rows - work.first : MOE_JOB_ROWS;
    return work;
  }

  work.job = p.jobs[index - shared_jobs];
  work.first = 0;
  work.rows = work.job.rows;
  return work;
}

/// Gate+up steps loaded ahead of the tensor core.
#define GATE_UP_BATCH 4u
/// Warps sharing the columns of one gate+up tile.
#define GATE_UP_SLICES 4u
/// Steps each of them computes.
#define GATE_UP_STEPS (GRAVEL_EXPERT_INPUT / 16 / GATE_UP_SLICES)

/// Runs this warp's share of the columns for one tile of both matrices.
template <bool Shared>
__device__ __forceinline__ void gate_up_slice(Tile &gate, Tile &up, const unsigned char *gate_base,
                                              const unsigned char *up_base,
                                              const unsigned short *input, bool valid, unsigned t) {
  const unsigned step_bytes = Shared ? MOE_BF16_STEP_BYTES : MOE_STEP_BYTES;
  for (unsigned step = 0; step < GATE_UP_STEPS; step += GATE_UP_BATCH) {
    PackedStep gate_packed[GATE_UP_BATCH], up_packed[GATE_UP_BATCH];
    unsigned gate_words[GATE_UP_BATCH][4], up_words[GATE_UP_BATCH][4];
    unsigned long long v[GATE_UP_BATCH];
#pragma unroll
    for (unsigned i = 0; i < GATE_UP_BATCH; ++i) {
      const unsigned offset = (step + i) * step_bytes;
      if constexpr (Shared) {
        load_words(gate_words[i], gate_base + offset + t * 16);
        load_words(up_words[i], up_base + offset + t * 16);
      } else {
        gate_packed[i] = load_packed(gate_base + offset, t);
        up_packed[i] = load_packed(up_base + offset, t);
      }

      v[i] = valid ? *reinterpret_cast<const unsigned long long *>(input + (step + i) * 16) : 0ull;
    }

#pragma unroll
    for (unsigned i = 0; i < GATE_UP_BATCH; ++i) {
      const unsigned b[2] = {static_cast<unsigned>(v[i]), static_cast<unsigned>(v[i] >> 32)};
      if constexpr (Shared) {
        mma_bf16(gate, gate_words[i], b);
        mma_bf16(up, up_words[i], b);
      } else {
        unsigned a[4];
        decode_packed(a, gate_packed[i]);
        mma_bf16(gate, a, b);
        decode_packed(a, up_packed[i]);
        mma_bf16(up, a, b);
      }
    }
  }
}

/// Reads this thread's 4 activations of a row from column `k` on, or zeros for a missing row.
struct RowInput {
  /// The row.
  const unsigned short *row;
  /// Whether it exists.
  bool valid;

  /// Reads them.
  __device__ __forceinline__ uint2 operator()(unsigned k) const {
    return valid ? *reinterpret_cast<const uint2 *>(row + k) : uint2{0, 0};
  }
};

/// The hidden value as the reference rounds it: gate, up, silu and the product each to BF16.
__device__ __forceinline__ unsigned hidden_value(float gate, float up) {
  return f32_to_bf16(round_bf16(silu(round_bf16(gate))) * round_bf16(up));
}

/// Gate, up and the gated unit. One block of 4 warps computes one tile of 16 hidden rows, each warp a
/// quarter of the columns, so a block waits for a quarter as many loads in sequence.
extern "C" __global__ void moe_gate_up(MoeParams p) {
  __shared__ float parts[GATE_UP_SLICES][GRAVEL_WARP][8];
  const unsigned t = threadIdx.x % GRAVEL_WARP;
  const unsigned slice = threadIdx.x / GRAVEL_WARP;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned units = unit_count(p);
  for (unsigned unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const Work work = work_of(p, unit);
    const unsigned char *slot = p.slots + work.job.slot * MOE_SLOT_STRIDE;
    const bool valid = g < work.rows;
    const unsigned row = !valid ? 0 : work.shared ? work.first + g : p.runs[work.job.first + g].row;
    const unsigned short *input =
        p.x + row * GRAVEL_EXPERT_INPUT + slice * GATE_UP_STEPS * 16 + x * 4;
    Tile gate{0, 0, 0, 0};
    Tile up{0, 0, 0, 0};
    const bool int8 = work.shared && p.shared_gate_scales != nullptr;
    if (int8) {
      // Two of the 16-column steps make an int8 chunk.
      const unsigned chunks = GATE_UP_STEPS / WeightInt8::STEPS;
      const unsigned tile_bytes = work.part * 64 * DENSE_CHUNK_BYTES;
      const RowInput values{p.x + row * GRAVEL_EXPERT_INPUT, valid};
      dense_accumulate<WeightInt8, ActivationBf16>(gate, p.shared_gate_weights + tile_bytes, t, true,
                                                   slice * chunks, chunks, values);
      dense_accumulate<WeightInt8, ActivationBf16>(up, p.shared_up_weights + tile_bytes, t, true,
                                                   slice * chunks, chunks, values);
    } else if (work.shared) {
      const unsigned offset = (work.part * 128 + slice * GATE_UP_STEPS) * MOE_BF16_STEP_BYTES;
      gate_up_slice<true>(gate, up, p.shared_gate_weights + offset, p.shared_up_weights + offset,
                          input, valid, t);
    } else {
      const unsigned offset = (work.part * 128 + slice * GATE_UP_STEPS) * MOE_STEP_BYTES;
      gate_up_slice<false>(gate, up, slot + offset, slot + MOE_MATRIX_BYTES + offset, input, valid,
                           t);
    }

    float *part = parts[slice][t];
    part[0] = acc_to_f32(gate.d0);
    part[1] = acc_to_f32(gate.d1);
    part[2] = acc_to_f32(gate.d2);
    part[3] = acc_to_f32(gate.d3);
    part[4] = acc_to_f32(up.d0);
    part[5] = acc_to_f32(up.d1);
    part[6] = acc_to_f32(up.d2);
    part[7] = acc_to_f32(up.d3);
    BARRIER();
    if (slice == 0) {
      const float *scalars = reinterpret_cast<const float *>(slot + 3 * MOE_MATRIX_BYTES);
      const unsigned r0 = work.part * GRAVEL_TILE_ROWS + g * 2;
      // One factor for each of this thread's two rows: int8 weights have a scale per row.
      float gate_factor[2] = {1.0f, 1.0f};
      float up_factor[2] = {1.0f, 1.0f};
      for (unsigned i = 0; i < 2; ++i) {
        if (int8) {
          gate_factor[i] = p.shared_gate_scales[r0 + i];
          up_factor[i] = p.shared_up_scales[r0 + i];
        } else if (!work.shared) {
          gate_factor[i] = scalars[0];
          up_factor[i] = scalars[2];
        }
      }

      float sum[8];
      for (unsigned i = 0; i < 8; ++i) {
        sum[i] = ((parts[0][t][i] + parts[1][t][i]) + parts[2][t][i]) + parts[3][t][i];
      }

      for (unsigned i = 0; i < 2; ++i) {
        const unsigned column = x * 2 + i;
        if (column >= work.rows) {
          continue;
        }

        const unsigned low = hidden_value(sum[i] * gate_factor[0], sum[4 + i] * up_factor[0]);
        const unsigned high = hidden_value(sum[2 + i] * gate_factor[1], sum[6 + i] * up_factor[1]);
        unsigned short *hidden = work.shared
                                     ? p.shared_hidden + (work.first + column) * GRAVEL_EXPERT_HIDDEN
                                     : p.hidden + (work.job.first + column) * GRAVEL_EXPERT_HIDDEN;
        *reinterpret_cast<unsigned *>(hidden + r0) = low | (high << 16);
      }
    }

    BARRIER();
  }
}

/// Down steps loaded ahead of the tensor core.
#define DOWN_BATCH 8u

/// Runs one tile of a down projection.
template <bool Shared>
__device__ __forceinline__ void down_tile(Tile &out, const unsigned char *base,
                                          const unsigned short *input, bool valid, unsigned t) {
  const unsigned step_bytes = Shared ? MOE_BF16_STEP_BYTES : MOE_STEP_BYTES;
  for (unsigned step = 0; step < GRAVEL_EXPERT_HIDDEN / 16; step += DOWN_BATCH) {
    PackedStep packed[DOWN_BATCH];
    unsigned words[DOWN_BATCH][4];
    unsigned long long v[DOWN_BATCH];
#pragma unroll
    for (unsigned i = 0; i < DOWN_BATCH; ++i) {
      const unsigned char *at = base + (step + i) * step_bytes;
      if constexpr (Shared) {
        load_words(words[i], at + t * 16);
      } else {
        packed[i] = load_packed(at, t);
      }

      v[i] = valid ? *reinterpret_cast<const unsigned long long *>(input + (step + i) * 16) : 0ull;
    }

#pragma unroll
    for (unsigned i = 0; i < DOWN_BATCH; ++i) {
      const unsigned b[2] = {static_cast<unsigned>(v[i]), static_cast<unsigned>(v[i] >> 32)};
      if constexpr (Shared) {
        mma_bf16(out, words[i], b);
      } else {
        unsigned a[4];
        decode_packed(a, packed[i]);
        mma_bf16(out, a, b);
      }
    }
  }
}

/// Down. One block of 4 warps computes 4 tiles of 16 outputs. A routed expert's output is stored
/// multiplied by its weight.
extern "C" __global__ void moe_down(MoeParams p) {
  const unsigned t = threadIdx.x % GRAVEL_WARP;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned units = unit_count(p);
  for (unsigned unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const Work work = work_of(p, unit);
    const unsigned tile = work.part * 4 + threadIdx.x / GRAVEL_WARP;
    const unsigned char *slot = p.slots + work.job.slot * MOE_SLOT_STRIDE;
    const bool valid = g < work.rows;
    const unsigned short *hidden =
        work.shared ? p.shared_hidden + (work.first + g) * GRAVEL_EXPERT_HIDDEN
                    : p.hidden + (work.job.first + g) * GRAVEL_EXPERT_HIDDEN;
    Tile out{0, 0, 0, 0};
    const bool int8 = work.shared && p.shared_down_scales != nullptr;
    if (int8) {
      dense_accumulate<WeightInt8, ActivationBf16>(
          out, p.shared_down_weights + tile * 16 * DENSE_CHUNK_BYTES, t, true, 0, 16,
          RowInput{hidden, valid});
    } else if (work.shared) {
      down_tile<true>(out, p.shared_down_weights + tile * 32 * MOE_BF16_STEP_BYTES, hidden + x * 4,
                      valid, t);
    } else {
      down_tile<false>(out, slot + 2 * MOE_MATRIX_BYTES + tile * 32 * MOE_STEP_BYTES, hidden + x * 4,
                       valid, t);
    }

    const unsigned r0 = tile * GRAVEL_TILE_ROWS + g * 2;
    float factor[2] = {1.0f, 1.0f};
    if (int8) {
      factor[0] = p.shared_down_scales[r0];
      factor[1] = p.shared_down_scales[r0 + 1];
    } else if (!work.shared) {
      factor[0] = reinterpret_cast<const float *>(slot + 3 * MOE_MATRIX_BYTES)[4];
      factor[1] = factor[0];
    }

    const float low[2] = {acc_to_f32(out.d0), acc_to_f32(out.d1)};
    const float high[2] = {acc_to_f32(out.d2), acc_to_f32(out.d3)};
    for (unsigned i = 0; i < 2; ++i) {
      const unsigned column = x * 2 + i;
      if (column >= work.rows) {
        continue;
      }

      float *to;
      float weight = 1.0f;
      if (work.shared) {
        to = p.shared_output + (work.first + column) * GRAVEL_EXPERT_INPUT;
      } else {
        const MoeRun run = p.runs[work.job.first + column];
        to = p.outputs + (run.row * MOE_PER_ROW + run.rank) * GRAVEL_EXPERT_INPUT;
        weight = run.weight;
      }

      to[r0] = low[i] * (factor[0] * weight);
      to[r0 + 1] = high[i] * (factor[1] * weight);
    }
  }
}

/// Reads the global nanosecond timer.
__device__ __forceinline__ unsigned long long now_ns() {
  unsigned long long value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
  return value;
}

/// Waits for the host's reply. Returns whether its partial sums can be used, and records a fault if
/// not: a timeout as code 0, a host failure as its status.
__device__ __forceinline__ bool wait_for_host(const MoeParams &p) {
  const unsigned window = *p.window;
  const unsigned long long start = now_ns();
  unsigned seen = 0;
  bool arrived = false;
  do {
    asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(seen) : "l"(p.mailbox.reply) : "memory");
    arrived = seen == window;
  } while (!arrived && now_ns() - start < p.timeout_ns);

  const unsigned status =
      arrived ? *const_cast<const volatile unsigned *>(p.mailbox.reply + 1) : 0;
  if (arrived && status == 0) {
    return true;
  }

  p.mailbox.fault[1] = status;
  asm volatile("st.global.release.sys.b32 [%0], %1;" : : "l"(p.mailbox.fault), "r"(window) : "memory");
  return false;
}

/// Adds everything up for one row per block and rounds once. Rows without misses never touch the
/// mailbox.
extern "C" __global__ void moe_combine(MoeParams p) {
  __shared__ float products[256];
  __shared__ float sums[16];
  __shared__ float gate;
  __shared__ unsigned use_host;
  const unsigned row = blockIdx.x;
  if (row >= p.rows) {
    return;
  }

  const unsigned t = threadIdx.x;
  const unsigned resident = p.resident[row];
  const unsigned short *input = p.x + row * GRAVEL_EXPERT_INPUT + t * 8;
  const unsigned short *switch_weights = p.shared_switch + t * 8;
  float product = 0.0f;
  for (unsigned i = 0; i < 8; ++i) {
    product += bf16_to_f32(input[i]) * bf16_to_f32(switch_weights[i]);
  }

  products[t] = product;
  if (t == 0) {
    use_host = resident != 0xffu && wait_for_host(p) ? 1 : 0;
  }

  BARRIER();
  if (t < 16) {
    float sum = 0.0f;
    for (unsigned i = 0; i < 16; ++i) {
      sum += products[t * 16 + i];
    }

    sums[t] = sum;
  }

  BARRIER();
  if (t == 0) {
    float sum = 0.0f;
    for (unsigned i = 0; i < 16; ++i) {
      sum += sums[i];
    }

    gate = round_bf16(1.0f / (1.0f + expf(-round_bf16(sum))));
  }

  BARRIER();
  // Each thread takes 8 outputs in two runs of 4, so the host's sums cross the bus 16 bytes at a time.
  for (unsigned first = t * 4; first < GRAVEL_EXPERT_INPUT; first += blockDim.x * 4) {
    unsigned host[4] = {0, 0, 0, 0};
    if (use_host != 0) {
      asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(host[0]), "=r"(host[1]), "=r"(host[2]), "=r"(host[3])
                   : "l"(p.mailbox.partial + row * GRAVEL_EXPERT_INPUT + first)
                   : "memory");
    }

    for (unsigned i = 0; i < 4; ++i) {
      const unsigned at = row * GRAVEL_EXPERT_INPUT + first + i;
      float total = 0.0f;
      for (unsigned rank = 0; rank < MOE_PER_ROW; ++rank) {
        if ((resident >> rank & 1u) != 0) {
          total += p.outputs[(row * MOE_PER_ROW + rank) * GRAVEL_EXPERT_INPUT + first + i];
        }
      }

      if (p.partial != nullptr) {
        p.partial[at] = total;
      }

      if (use_host != 0) {
        total += acc_to_f32(host[i]);
      }

      p.y[at] = f32_to_bf16(total + gate * p.shared_output[at]);
    }
  }
}
