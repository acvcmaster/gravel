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

/// Counters of the plan, packed for one prefix sum. A window has at most 8,192 evaluations, and at most 1,280
/// jobs, as an expert's last job may have fewer than 8 rows.
struct PlanCounts {
  /// Evaluations on this card.
  unsigned runs;
  /// Their jobs.
  unsigned jobs;
  /// Evaluations for the host.
  unsigned misses;
  /// Evaluations for the peer.
  unsigned peer_runs;
  /// Their jobs.
  unsigned peer_jobs;

  /// Packs them into 14, 11, 14, 14 and 11 bits.
  __device__ __forceinline__ unsigned long long pack() const {
    return runs | (static_cast<unsigned long long>(jobs) << 14) |
           (static_cast<unsigned long long>(misses) << 25) |
           (static_cast<unsigned long long>(peer_runs) << 39) |
           (static_cast<unsigned long long>(peer_jobs) << 53);
  }

  /// Unpacks them.
  static __device__ __forceinline__ PlanCounts unpack(unsigned long long packed) {
    return PlanCounts{static_cast<unsigned>(packed) & 0x3fffu,
                      static_cast<unsigned>(packed >> 14) & 0x7ffu,
                      static_cast<unsigned>(packed >> 25) & 0x3fffu,
                      static_cast<unsigned>(packed >> 39) & 0x3fffu,
                      static_cast<unsigned>(packed >> 53)};
  }
};

/// Writes a row's input to mapped memory for another tier, 16 bytes from each thread.
__device__ __forceinline__ void post_input(const MoeParams &p, unsigned short *inputs, unsigned row,
                                           unsigned thread) {
  const unsigned at = row * GRAVEL_EXPERT_INPUT + thread * 8;
  unsigned word[4];
  load_words(word, p.x + at);
  store_words(inputs + at, word);
}

/// Groups the window's selections by expert and posts what this card does not hold: to the peer, if there is
/// one that holds the expert, or else to the host. One block with one thread per expert: prefix sums over
/// experts give every thread the places it writes to.
///
/// Bit `r` of a row's word in `resident` says that its expert of rank `r` runs on this card, and bit
/// `r + 8` that it runs on the peer.
template <bool Peer>
__device__ __forceinline__ void plan_window(const MoeParams &p) {
  __shared__ unsigned long long sums[2][MOE_EXPERTS + 1];
  __shared__ unsigned resident[MOE_MAX_ROWS];
  const unsigned expert = threadIdx.x;
  const unsigned slot = p.residency[expert];
  const bool here = slot < p.slot_count;
  const unsigned peer_slot = Peer && !here ? p.peer.residency[expert] : 0xffffffffu;
  const bool there = peer_slot != 0xffffffffu;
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
        if (here || there) {
          atomicOr(&resident[row], (here ? 0x1u : 0x100u) << rank);
        }
      }
    }
  }

  const unsigned jobs = (count + MOE_JOB_ROWS - 1) / MOE_JOB_ROWS;
  const PlanCounts own = here    ? PlanCounts{count, jobs, 0, 0, 0}
                         : there ? PlanCounts{0, 0, 0, count, jobs}
                                 : PlanCounts{0, 0, count, 0, 0};
  // Exclusive prefix sum: shift by one expert, then double the distance 8 times.
  sums[0][expert + 1] = own.pack();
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

  const PlanCounts first = PlanCounts::unpack(before);
  unsigned index = 0;
  for (unsigned row = 0; row < p.rows && index < count; ++row) {
    for (unsigned rank = 0; rank < MOE_PER_ROW; ++rank) {
      if (p.experts[row * MOE_PER_ROW + rank] != expert) {
        continue;
      }

      const float weight = p.weights[row * MOE_PER_ROW + rank];
      if (here) {
        p.runs[first.runs + index] = MoeRun{row, rank, weight, 0};
      } else {
        // The host can run the peer's share too, so that share has entries in the fallback mailbox.
        unsigned *entries = there ? p.peer.fallback.entries + (first.peer_runs + index) * 2
                                  : p.mailbox.entries + (first.misses + index) * 2;
        *reinterpret_cast<unsigned long long *>(entries) =
            row | (expert << 16) |
            (static_cast<unsigned long long>(__float_as_uint(weight)) << 32);
        if (there) {
          const unsigned run[4] = {row, rank, __float_as_uint(weight), 0};
          store_words(p.peer.runs + first.peer_runs + index, run);
        }
      }

      index += 1;
    }
  }

  for (unsigned job = 0; (here || there) && job < jobs; ++job) {
    const unsigned done = job * MOE_JOB_ROWS;
    const unsigned rows = count - done < MOE_JOB_ROWS ? count - done : MOE_JOB_ROWS;
    if (here) {
      p.jobs[first.jobs + job] = MoeJob{slot, first.runs + done, rows, expert};
    } else {
      const unsigned words[4] = {peer_slot, first.peer_runs + done, rows, expert};
      store_words(p.peer.jobs + first.peer_jobs + job, words);
    }
  }

  for (unsigned row = expert; row < p.rows; row += MOE_EXPERTS) {
    p.resident[row] = resident[row];
  }

  for (unsigned row = 0; row < p.rows; ++row) {
    const unsigned held = resident[row];
    if (((held | held >> 8) & 0xffu) != 0xffu) {
      post_input(p, p.mailbox.inputs, row, expert);
    }

    if (Peer && held >> 8 != 0) {
      post_input(p, p.peer.fallback.inputs, row, expert);
    }
  }

  __threadfence_system();
  BARRIER();
  if (expert != MOE_EXPERTS - 1) {
    return;
  }

  const PlanCounts total = PlanCounts::unpack(before + last);
  p.plan->jobs = total.jobs;
  p.plan->misses = total.misses;
  const unsigned window = *p.window;
  if (Peer) {
    // All that a fallback needs, except for the word that asks for it.
    p.peer.fallback.request[1] = p.rows;
    p.peer.fallback.request[2] = total.peer_runs;
    p.peer.fallback.request[3] = p.layer;
    p.peer.times[0] = now_ns();
    const unsigned long long bell =
        window | (static_cast<unsigned long long>(total.peer_runs | total.peer_jobs << 16) << 32);
    asm volatile("st.global.release.sys.b64 [%0], %1;"
                 :
                 : "l"(p.peer.doorbell), "l"(bell)
                 : "memory");
  }

  if (total.misses == 0) {
    return;
  }

  p.mailbox.request[1] = p.rows;
  p.mailbox.request[2] = total.misses;
  p.mailbox.request[3] = p.layer;
  asm volatile("st.global.release.sys.b32 [%0], %1;"
               :
               : "l"(p.mailbox.request), "r"(window)
               : "memory");
}

/// The plan of a card without a peer.
extern "C" __global__ void moe_plan(MoeParams p) { plan_window<false>(p); }

/// The plan of a card with a peer.
extern "C" __global__ void moe_plan_peer(MoeParams p) { plan_window<true>(p); }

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

/// Jobs of the shared expert, which a peer does not run.
__device__ __forceinline__ unsigned shared_job_count(const MoeParams &p) {
  return p.shared_gate_weights == nullptr ? 0 : (p.rows + MOE_JOB_ROWS - 1) / MOE_JOB_ROWS;
}

/// Units of work in the window: the shared expert's jobs come first.
__device__ __forceinline__ unsigned unit_count(const MoeParams &p) {
  return (shared_job_count(p) + p.plan->jobs) * MOE_JOB_UNITS;
}

/// Looks up a unit.
__device__ __forceinline__ Work work_of(const MoeParams &p, unsigned unit) {
  const unsigned shared_jobs = shared_job_count(p);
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

/// k64 steps of the tensor core in a gate+up slice.
#define GATE_UP_FP4_STEPS (GATE_UP_STEPS / 4)
/// k64 steps of a down tile.
#define DOWN_FP4_STEPS (GRAVEL_EXPERT_HIDDEN / 64)
/// Bytes of NVFP4 codes of one run's input.
#define FP4_INPUT_BYTES (GRAVEL_EXPERT_INPUT / 2)
/// Block scales of one run's input.
#define FP4_INPUT_SCALES (GRAVEL_EXPERT_INPUT / 16)
/// Bytes of NVFP4 codes of one run's hidden values.
#define FP4_HIDDEN_BYTES (GRAVEL_EXPERT_HIDDEN / 2)
/// Block scales of one run's hidden values.
#define FP4_HIDDEN_SCALES (GRAVEL_EXPERT_HIDDEN / 16)
/// Every lane of a warp.
#define FULL_WARP 0xffffffffu

/// Loads one k64 step of tile-major NVFP4 weights (`expert::tile_weights`) into the A registers of `mma_fp4`, and
/// returns the scale word this thread supplies. `tile` is the first k16 step of the tile's 16 rows; k64 step `step`
/// is its k16 steps `4 * step` to `4 * step + 3`.
///
/// In a k16 step, thread `4g + x` holds 2 bytes of row 2g and then 2 of row 2g+1, from k = 4x. The k64 form wants 4
/// bytes of a row from k = 8x, so a thread takes the words of two neighbours and joins their halves.
__device__ __forceinline__ unsigned load_fp4_tiled(unsigned a[4], const unsigned char *tile,
                                                   unsigned step, unsigned t) {
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned char *first = tile + (step * 4 + x / 2) * MOE_STEP_BYTES + g * 16 + (x % 2) * 8;
  const uint2 low = *reinterpret_cast<const uint2 *>(first);
  const uint2 high = *reinterpret_cast<const uint2 *>(first + 2 * MOE_STEP_BYTES);
  a[0] = __byte_perm(low.x, low.y, 0x5410);
  a[1] = __byte_perm(low.x, low.y, 0x7632);
  a[2] = __byte_perm(high.x, high.y, 0x5410);
  a[3] = __byte_perm(high.x, high.y, 0x7632);
  // Threads x=0 and x=1 carry rows 2g and 2g+1; byte i scales the k16 step 4 * step + i.
  const unsigned char *scales = tile + step * 4 * MOE_STEP_BYTES + 128 + g * 2 + (x & 1);
  return static_cast<unsigned>(scales[0]) | static_cast<unsigned>(scales[MOE_STEP_BYTES]) << 8 |
         static_cast<unsigned>(scales[2 * MOE_STEP_BYTES]) << 16 |
         static_cast<unsigned>(scales[3 * MOE_STEP_BYTES]) << 24;
}

/// Loads one k64 step of B, a run's NVFP4 values, and its scale word. `codes` is the run's codes from k = 8x and
/// `scales` its block scales from the first.
__device__ __forceinline__ unsigned load_fp4_input(unsigned b[2], const unsigned char *codes,
                                                   const unsigned char *scales, unsigned step,
                                                   bool valid) {
  if (!valid) {
    b[0] = 0;
    b[1] = 0;
    return 0;
  }

  b[0] = *reinterpret_cast<const unsigned *>(codes + step * 32);
  b[1] = *reinterpret_cast<const unsigned *>(codes + step * 32 + 16);
  return *reinterpret_cast<const unsigned *>(scales + step * 4);
}

/// Runs this warp's share of the columns for one tile of both matrices on the FP4 tensor core. `codes` and `scales`
/// are the run's quantized input from this slice's first column.
__device__ __forceinline__ void gate_up_slice_fp4(Tile &gate, Tile &up,
                                                  const unsigned char *gate_base,
                                                  const unsigned char *up_base,
                                                  const unsigned char *codes,
                                                  const unsigned char *scales, bool valid,
                                                  unsigned t) {
#pragma unroll
  for (unsigned step = 0; step < GATE_UP_FP4_STEPS; ++step) {
    unsigned b[2];
    const unsigned scale_b = load_fp4_input(b, codes, scales, step, valid);
    unsigned a[4];
    unsigned scale_a = load_fp4_tiled(a, gate_base, step, t);
    mma_fp4(gate, a, b, scale_a, scale_b);
    scale_a = load_fp4_tiled(a, up_base, step, t);
    mma_fp4(up, a, b, scale_a, scale_b);
  }
}

/// Runs one tile of a routed down projection on the FP4 tensor core.
__device__ __forceinline__ void down_tile_fp4(Tile &out, const unsigned char *base,
                                              const unsigned char *codes,
                                              const unsigned char *scales, bool valid,
                                              unsigned t) {
#pragma unroll
  for (unsigned step = 0; step < DOWN_FP4_STEPS; ++step) {
    unsigned b[2];
    const unsigned scale_b = load_fp4_input(b, codes, scales, step, valid);
    unsigned a[4];
    const unsigned scale_a = load_fp4_tiled(a, base, step, t);
    mma_fp4(out, a, b, scale_a, scale_b);
  }
}

/// Rounds each run's input on this card to NVFP4 with its expert's gate `input_scale`, for the FP4 kernels. One run
/// per block and one block of 16 values per thread, so 128 threads. Gate and up have to share the scale, which the
/// host checks before it runs these kernels.
extern "C" __global__ void moe_quantize_fp4(MoeParams p) {
  const unsigned units = p.plan->jobs * MOE_JOB_ROWS;
  for (unsigned unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const MoeJob job = p.jobs[unit / MOE_JOB_ROWS];
    const unsigned index = unit % MOE_JOB_ROWS;
    if (index >= job.rows) {
      continue;
    }

    const unsigned run = job.first + index;
    const float *scalars =
        reinterpret_cast<const float *>(p.slots + job.slot * MOE_SLOT_STRIDE + 3 * MOE_MATRIX_BYTES);
    const float inverse = 1.0f / scalars[1];
    const unsigned block = threadIdx.x;
    unsigned words[2][4];
    const unsigned short *source = p.x + p.runs[run].row * GRAVEL_EXPERT_INPUT + block * 16;
    load_words(words[0], source);
    load_words(words[1], source + 8);
    float y[16];
    for (unsigned i = 0; i < 16; ++i) {
      const unsigned word = words[i / 8][i % 8 / 2];
      const unsigned short half = static_cast<unsigned short>(i % 2 == 0 ? word : word >> 16);
      y[i] = bf16_to_f32(half) * inverse;
    }

    quantize_block(y, p.fp4_inputs + run * FP4_INPUT_BYTES + block * 8,
                   p.fp4_input_scales + run * FP4_INPUT_SCALES + block);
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

/// Rounds the hidden values of this thread's rows of a gate+up tile to NVFP4 for the FP4 down projection, with the
/// expert's down `input_scale`. A tile's 16 rows are one block, so the warp has every value of a block: the largest
/// is found across the 8 groups. Every lane of the warp has to call this.
__device__ __forceinline__ void quantize_hidden(const MoeParams &p, const Work &work,
                                                const unsigned hidden[2][2], float inverse,
                                                unsigned t) {
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  for (unsigned i = 0; i < 2; ++i) {
    const float low = bf16_to_f32(static_cast<unsigned short>(hidden[i][0])) * inverse;
    const float high = bf16_to_f32(static_cast<unsigned short>(hidden[i][1])) * inverse;
    float largest = fmaxf(fabsf(low), fabsf(high));
    for (unsigned lanes = 4; lanes < GRAVEL_WARP; lanes *= 2) {
      largest = fmaxf(largest, __shfl_xor_sync(FULL_WARP, largest, lanes));
    }

    const unsigned char scale = f32_to_e4m3(largest * (1.0f / 6.0f));
    const float decoded =
        f16_to_f32(static_cast<unsigned short>(e4m3x2_to_f16x2(scale) & 0xffffu));
    const unsigned char codes = f32x2_to_e2m1x2(decoded > 0.0f ? low / decoded : 0.0f,
                                                decoded > 0.0f ? high / decoded : 0.0f);
    const unsigned column = x * 2 + i;
    if (column < work.rows) {
      const unsigned run = work.job.first + column;
      p.fp4_hidden[run * FP4_HIDDEN_BYTES + work.part * 8 + g] = codes;
      if (g == 0) {
        p.fp4_hidden_scales[run * FP4_HIDDEN_SCALES + work.part] = scale;
      }
    }
  }
}

/// Gate, up and the gated unit. One block of 4 warps computes one tile of 16 hidden rows, each warp a
/// quarter of the columns, so a block waits for a quarter as many loads in sequence. With `Fp4`, routed experts run
/// on the FP4 tensor core and their hidden values are also rounded to NVFP4 for the down projection.
template <bool Fp4>
__device__ __forceinline__ void gate_up_units(const MoeParams &p) {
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
    } else if (Fp4) {
      const unsigned offset = (work.part * 128 + slice * GATE_UP_STEPS) * MOE_STEP_BYTES;
      const unsigned run = valid ? work.job.first + g : 0;
      const unsigned first = slice * GATE_UP_FP4_STEPS;
      gate_up_slice_fp4(gate, up, slot + offset, slot + MOE_MATRIX_BYTES + offset,
                        p.fp4_inputs + run * FP4_INPUT_BYTES + first * 32 + x * 4,
                        p.fp4_input_scales + run * FP4_INPUT_SCALES + first * 4, valid, t);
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
          // The FP4 tensor core leaves out the activations' global scale too.
          gate_factor[i] = Fp4 ? scalars[0] * scalars[1] : scalars[0];
          up_factor[i] = Fp4 ? scalars[2] * scalars[3] : scalars[2];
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

      if (Fp4 && !work.shared) {
        unsigned values[2][2];
        for (unsigned i = 0; i < 2; ++i) {
          values[i][0] = hidden_value(sum[i] * gate_factor[0], sum[4 + i] * up_factor[0]);
          values[i][1] = hidden_value(sum[2 + i] * gate_factor[1], sum[6 + i] * up_factor[1]);
        }

        quantize_hidden(p, work, values, 1.0f / scalars[5], t);
      }
    }

    BARRIER();
  }
}

/// Gate+up of the decode path and of prompts by default.
extern "C" __global__ void moe_gate_up(MoeParams p) { gate_up_units<false>(p); }

/// Gate+up with routed experts on the FP4 tensor core (W4A4), after `moe_quantize_fp4`.
extern "C" __global__ void moe_gate_up_fp4(MoeParams p) { gate_up_units<true>(p); }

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
/// multiplied by its weight. With `Fp4`, routed experts take the NVFP4 hidden values of `moe_gate_up_fp4`.
template <bool Fp4>
__device__ __forceinline__ void down_units(const MoeParams &p) {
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
    } else if (Fp4) {
      const unsigned run = valid ? work.job.first + g : 0;
      down_tile_fp4(out, slot + 2 * MOE_MATRIX_BYTES + tile * 32 * MOE_STEP_BYTES,
                    p.fp4_hidden + run * FP4_HIDDEN_BYTES + x * 4,
                    p.fp4_hidden_scales + run * FP4_HIDDEN_SCALES, valid, t);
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
      const float *scalars = reinterpret_cast<const float *>(slot + 3 * MOE_MATRIX_BYTES);
      factor[0] = Fp4 ? scalars[4] * scalars[5] : scalars[4];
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

/// Down of the decode path and of prompts by default.
extern "C" __global__ void moe_down(MoeParams p) { down_units<false>(p); }

/// Down with routed experts on the FP4 tensor core (W4A4), after `moe_gate_up_fp4`.
extern "C" __global__ void moe_down_fp4(MoeParams p) { down_units<true>(p); }

/// Waits until a word of mapped memory holds the window, for at most `limit` nanoseconds. Returns whether it
/// did.
__device__ __forceinline__ bool wait_for_window(const unsigned *word, unsigned window,
                                                unsigned long long limit) {
  const unsigned long long start = now_ns();
  do {
    unsigned seen;
    asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(seen) : "l"(word) : "memory");
    if (seen == window) {
      return true;
    }
  } while (now_ns() - start < limit);

  return false;
}

/// Writes the window to a word of mapped memory, after everything written before it.
__device__ __forceinline__ void post_window(unsigned *word, unsigned window) {
  asm volatile("st.global.release.sys.b32 [%0], %1;" : : "l"(word), "r"(window) : "memory");
}

/// Waits for the host's reply. Returns whether its partial sums can be used, and records a fault if
/// not: a timeout as code 0, a host failure as its status.
__device__ __forceinline__ bool wait_for_host(const MoeParams &p, const MailboxAddresses &mailbox) {
  const unsigned window = *p.window;
  const bool arrived = wait_for_window(mailbox.reply, window, p.timeout_ns);
  const unsigned status = arrived ? *const_cast<const volatile unsigned *>(mailbox.reply + 1) : 0;
  if (arrived && status == 0) {
    return true;
  }

  mailbox.fault[1] = status;
  post_window(mailbox.fault, window);
  return false;
}

/// Who delivered the peer's share of a row.
enum PeerSource : unsigned {
  /// Nobody, or the row has none.
  PEER_NONE,
  /// The peer.
  PEER_REPLY,
  /// The host, because the peer was late.
  PEER_FALLBACK,
};

/// Waits for the peer, and for the host if the peer is late. Rows wait on their own and may end with
/// different sources, which is fine: each source is complete once its reply is there.
__device__ __forceinline__ PeerSource wait_for_peer(const MoeParams &p, unsigned row) {
  const unsigned window = *p.window;
  // The first row with a share measures the wait.
  bool measures = true;
  for (unsigned other = 0; other < row; ++other) {
    measures = measures && p.resident[other] >> 8 == 0;
  }

  if (measures) {
    p.peer.times[1] = now_ns();
  }

  // A peer that was late once in this window is unlikely to be in time for its other layers.
  const bool was_late = *const_cast<const volatile unsigned *>(p.peer.late) == window;
  const unsigned long long limit = was_late ? p.peer.deadline_ns / 16 : p.peer.deadline_ns;
  const bool arrived = wait_for_window(p.peer.reply, window, limit);
  if (measures) {
    p.peer.times[2] = now_ns();
  }

  if (arrived) {
    return PEER_REPLY;
  }

  *const_cast<volatile unsigned *>(p.peer.late) = window;
  post_window(p.peer.fallback.request, window);
  return wait_for_host(p, p.peer.fallback) ? PEER_FALLBACK : PEER_NONE;
}

/// Adds everything up for one row per block and rounds once. Rows without misses never touch the
/// mailbox, and rows without experts on the peer do not wait for it.
template <bool Peer>
__device__ __forceinline__ void combine_row(const MoeParams &p) {
  __shared__ float products[256];
  __shared__ float sums[16];
  __shared__ float gate;
  __shared__ unsigned use_host;
  __shared__ unsigned source;
  const unsigned row = blockIdx.x;
  if (row >= p.rows) {
    return;
  }

  const unsigned t = threadIdx.x;
  const unsigned held = p.resident[row];
  const unsigned here = held & 0xffu;
  const unsigned there = Peer ? held >> 8 : 0;
  const unsigned short *input = p.x + row * GRAVEL_EXPERT_INPUT + t * 8;
  const unsigned short *switch_weights = p.shared_switch + t * 8;
  float product = 0.0f;
  for (unsigned i = 0; i < 8; ++i) {
    product += bf16_to_f32(input[i]) * bf16_to_f32(switch_weights[i]);
  }

  products[t] = product;
  if (t == 0) {
    source = there != 0 ? wait_for_peer(p, row) : PEER_NONE;
    use_host = (here | there) != 0xffu && wait_for_host(p, p.mailbox) ? 1 : 0;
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
  // The peer sent one sum for the row, or with `outputs` each output, which is then added in its place as if it
  // had been computed here. The host always sends one sum.
  const bool replied = Peer && source == PEER_REPLY;
  const unsigned each = replied && p.peer.outputs != 0 ? there : 0;
  const bool fallback = Peer && source == PEER_FALLBACK;
  const bool peer_sum = fallback || (replied && p.peer.outputs == 0);
  // Each thread takes 8 outputs in two runs of 4, so sums cross the bus 16 bytes at a time.
  for (unsigned first = t * 4; first < GRAVEL_EXPERT_INPUT; first += blockDim.x * 4) {
    const unsigned start = row * GRAVEL_EXPERT_INPUT + first;
    unsigned host[4] = {0, 0, 0, 0};
    if (use_host != 0) {
      load_mapped(host, p.mailbox.partial + start);
    }

    unsigned peer[4] = {0, 0, 0, 0};
    if (peer_sum) {
      load_mapped(peer, (fallback ? p.peer.fallback.partial : p.peer.partial) + start);
    }

    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned rank = 0; rank < MOE_PER_ROW; ++rank) {
      const unsigned at = (row * MOE_PER_ROW + rank) * GRAVEL_EXPERT_INPUT + first;
      if ((here >> rank & 1u) != 0) {
        for (unsigned i = 0; i < 4; ++i) {
          total[i] += p.outputs[at + i];
        }
      } else if ((each >> rank & 1u) != 0) {
        unsigned output[4];
        load_mapped(output, p.peer.partial + at);
        for (unsigned i = 0; i < 4; ++i) {
          total[i] += acc_to_f32(output[i]);
        }
      }
    }

    for (unsigned i = 0; i < 4; ++i) {
      if (p.partial != nullptr) {
        p.partial[start + i] = total[i];
      }

      float sum = total[i];
      if (peer_sum) {
        sum += acc_to_f32(peer[i]);
      }

      if (use_host != 0) {
        sum += acc_to_f32(host[i]);
      }

      p.y[start + i] = f32_to_bf16(sum + gate * p.shared_output[start + i]);
    }
  }
}

/// The combine of a card without a peer.
extern "C" __global__ void moe_combine(MoeParams p) { combine_row<false>(p); }

/// The combine of a card with a peer.
extern "C" __global__ void moe_combine_peer(MoeParams p) { combine_row<true>(p); }
