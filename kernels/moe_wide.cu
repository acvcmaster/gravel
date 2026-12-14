// The routed experts of a prompt pass in wide tiles: every expert runs once over all of its rows of the pass,
// 64 rows a task, instead of once per 8 rows of a chunk.
//
// Four launches between the router and the combine of `moe.cu`, which stay as they are:
//
//   moe_wide_count    one block per expert counts its selections; every row gets its resident bits.
//   moe_wide_group    one block per expert lays its runs out in row order and cuts them into tasks of 64.
//   moe_wide_gate_up  gate, up and the gated unit of every task.
//   moe_wide_down     down of every task, weighted, into the run's place in `outputs`.
//
// Nothing is read back: the counts and tasks stay on the card, so a pass still never waits for the host.
//
// The two product kernels stage each task's weights and inputs in shared memory with bulk copies
// (`cp.async.bulk`, completed on an mbarrier), three stages deep, and every staged weight is used for up to 64
// rows. The slots are tile-major, so a 16-row tile's share of 4 k16 steps is 576 contiguous bytes, and the
// fragments in shared memory are already in register order.
//
// The arithmetic is that of `moe_gate_up` and `moe_down`, operation for operation: the same k16 products in the
// same order, gate and up summed in the same four slices of 512 columns and added in the same order, the same
// factors and roundings. A column of a tensor core product depends only on its own inputs, so a row gives the
// same bits whichever rows share its tile, and the block output is the same as with 8-row jobs.
#include "moe.cuh"

/// Rows of a task: the columns of 8 tensor core tiles.
#define WIDE_TOKENS 64u
/// k16 steps a stage holds.
#define WIDE_STEPS 4u
/// Stages of the copy ring.
#define WIDE_STAGES 3u
/// Threads of a product block: 8 warps.
#define WIDE_THREADS 256u
/// Bytes of one 16-row tile's share of a stage.
#define WIDE_TILE_BYTES (WIDE_STEPS * MOE_STEP_BYTES)
/// Bytes of the weights of a stage: 8 tiles.
#define WIDE_WEIGHT_BYTES (8u * WIDE_TILE_BYTES)
/// Bytes of one row's inputs in a stage.
#define WIDE_INPUT_BYTES (WIDE_STEPS * 16u * 2u)
/// Distance between two rows' inputs in a stage. The 32 bytes of padding put the 8 rows that a warp reads at
/// once in different banks.
#define WIDE_ROW_STRIDE (WIDE_INPUT_BYTES + 32u)
/// Bytes of a stage.
#define WIDE_STAGE_BYTES (WIDE_WEIGHT_BYTES + WIDE_TOKENS * WIDE_ROW_STRIDE)
/// Parts of a task in gate+up: 4 tiles of 16 hidden rows each, of both matrices.
#define WIDE_GATE_UP_PARTS (GRAVEL_EXPERT_HIDDEN / 64u)
/// Parts of a task in down: 8 tiles of 16 output rows each.
#define WIDE_DOWN_PARTS (GRAVEL_EXPERT_INPUT / 128u)
/// Stages of a gate+up part: 2048 columns.
#define WIDE_GATE_UP_ITEMS (GRAVEL_EXPERT_INPUT / 16u / WIDE_STEPS)
/// Stages of a down part: 512 columns.
#define WIDE_DOWN_ITEMS (GRAVEL_EXPERT_HIDDEN / 16u / WIDE_STEPS)
/// Stages of one of the four slices of gate+up that `moe_gate_up` sums apart.
#define WIDE_SLICE_ITEMS (WIDE_GATE_UP_ITEMS / 4u)
/// The place of the task count in `counts`.
#define WIDE_TASKS MOE_EXPERTS

/// Counts each expert's selections in the pass, one block of 256 threads per expert, and gives every row its
/// resident bits: bit `r` says that the row's expert of rank `r` has a slot. Rows whose experts do not all have
/// one wait in the combine and fault there, as in `moe_plan`, and a pass never has them. The reported rows' experts
/// are copied to the host.
extern "C" __global__ void moe_wide_count(MoeWideParams w) {
  const MoeParams &p = w.block;
  __shared__ unsigned warps[WIDE_THREADS / GRAVEL_WARP];
  const unsigned expert = blockIdx.x;
  const unsigned lane = threadIdx.x % GRAVEL_WARP;
  unsigned count = 0;
  for (unsigned row = threadIdx.x; row < p.rows; row += blockDim.x) {
    unsigned word[4];
    load_words(word, p.experts + row * MOE_PER_ROW);
    for (unsigned i = 0; i < 4; ++i) {
      count += (word[i] & 0xffffu) == expert;
      count += (word[i] >> 16) == expert;
    }
  }

  for (unsigned lanes = GRAVEL_WARP / 2; lanes > 0; lanes /= 2) {
    count += __shfl_xor_sync(0xffffffffu, count, lanes);
  }

  if (lane == 0) {
    warps[threadIdx.x / GRAVEL_WARP] = count;
  }

  BARRIER();
  if (threadIdx.x == 0) {
    unsigned total = 0;
    for (unsigned i = 0; i < WIDE_THREADS / GRAVEL_WARP; ++i) {
      total += warps[i];
    }

    w.counts[expert] = total;
  }

  const unsigned threads = gridDim.x * blockDim.x;
  for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < p.rows; row += threads) {
    unsigned word[4];
    load_words(word, p.experts + row * MOE_PER_ROW);
    unsigned held = 0;
    for (unsigned rank = 0; rank < MOE_PER_ROW; ++rank) {
      const unsigned chosen = (word[rank / 2] >> (rank % 2 * 16)) & 0xffffu;
      held |= (p.residency[chosen] < p.slot_count ? 1u : 0u) << rank;
    }

    p.resident[row] = held;
    if (w.report != nullptr && row - w.report_first < w.report_rows) {
      store_words(w.report + (row - w.report_first) * MOE_PER_ROW, word);
    }
  }
}

/// Lays out the runs of each resident expert in row order and cuts them into tasks of up to 64, one block of
/// 256 threads per expert. Every block computes the prefix sums over all experts itself, so no block waits for
/// another. The plan's job count is set to 0, so that `moe_gate_up` and `moe_down` run only the shared expert.
extern "C" __global__ void moe_wide_group(MoeWideParams w) {
  const MoeParams &p = w.block;
  __shared__ unsigned long long sums[MOE_EXPERTS];
  __shared__ unsigned long long warp_sums[WIDE_THREADS / GRAVEL_WARP];
  __shared__ unsigned hits[WIDE_THREADS / GRAVEL_WARP];
  const unsigned t = threadIdx.x;
  const unsigned lane = t % GRAVEL_WARP;
  const unsigned warp = t / GRAVEL_WARP;
  const unsigned mine = p.residency[t] < p.slot_count ? w.counts[t] : 0;
  // Runs in the low half, tasks in the high half.
  const unsigned long long own =
      mine | static_cast<unsigned long long>((mine + WIDE_TOKENS - 1) / WIDE_TOKENS) << 32;
  unsigned long long inclusive = own;
  for (unsigned distance = 1; distance < GRAVEL_WARP; distance *= 2) {
    const unsigned long long other = __shfl_up_sync(0xffffffffu, inclusive, distance);
    inclusive += lane >= distance ? other : 0;
  }

  if (lane == GRAVEL_WARP - 1) {
    warp_sums[warp] = inclusive;
  }

  BARRIER();
  for (unsigned before = 0; before < warp; ++before) {
    inclusive += warp_sums[before];
  }

  sums[t] = inclusive;
  BARRIER();
  const unsigned expert = blockIdx.x;
  if (expert == 0 && t == 0) {
    w.counts[WIDE_TASKS] = static_cast<unsigned>(sums[MOE_EXPERTS - 1] >> 32);
    p.plan->jobs = 0;
    p.plan->misses = 0;
  }

  const unsigned slot = p.residency[expert];
  const unsigned count = w.counts[expert];
  if (slot >= p.slot_count || count == 0) {
    return;
  }

  const unsigned long long first = sums[expert] - (count | static_cast<unsigned long long>(
                                                              (count + WIDE_TOKENS - 1) / WIDE_TOKENS)
                                                              << 32);
  const unsigned first_run = static_cast<unsigned>(first);
  const unsigned first_task = static_cast<unsigned>(first >> 32);
  unsigned placed = 0;
  for (unsigned start = 0; start < p.rows && placed < count; start += WIDE_THREADS) {
    const unsigned row = start + t;
    unsigned rank = MOE_PER_ROW;
    if (row < p.rows) {
      unsigned word[4];
      load_words(word, p.experts + row * MOE_PER_ROW);
      for (unsigned r = 0; r < MOE_PER_ROW; ++r) {
        rank = ((word[r / 2] >> (r % 2 * 16)) & 0xffffu) == expert ? r : rank;
      }
    }

    const bool hit = rank < MOE_PER_ROW;
    const unsigned ballot = __ballot_sync(0xffffffffu, hit);
    if (lane == 0) {
      hits[warp] = __popc(ballot);
    }

    BARRIER();
    unsigned index = placed + __popc(ballot & ((1u << lane) - 1u));
    unsigned all = 0;
    for (unsigned other = 0; other < WIDE_THREADS / GRAVEL_WARP; ++other) {
      index += other < warp ? hits[other] : 0;
      all += hits[other];
    }

    if (hit) {
      p.runs[first_run + index] = MoeRun{row, rank, p.weights[row * MOE_PER_ROW + rank], 0};
    }

    placed += all;
    BARRIER();
  }

  const unsigned tasks = (count + WIDE_TOKENS - 1) / WIDE_TOKENS;
  for (unsigned task = t; task < tasks; task += WIDE_THREADS) {
    const unsigned done = task * WIDE_TOKENS;
    const unsigned rows = count - done < WIDE_TOKENS ? count - done : WIDE_TOKENS;
    p.jobs[first_task + task] = MoeJob{slot, first_run + done, rows, expert};
  }
}

/// The shared memory of a product block: the stages, and one mbarrier per stage that completes when its
/// copies have landed.
struct WideShared {
  /// The stages: 8 tiles of weights, then up to 64 rows of inputs.
  unsigned char stages[WIDE_STAGES][WIDE_STAGE_BYTES];
  /// One per stage.
  unsigned long long full[WIDE_STAGES];
};

/// Where a stage's copies come from: a part of a task, and which of its stages.
struct WideItem {
  /// The task.
  MoeJob task;
  /// The part of the task: which tiles.
  unsigned part;
  /// The stage of the part, from its first columns.
  unsigned step;
};

/// The item that a block works on `index`-th. Block `b` takes parts `b`, `b + grid`, ... and each part's
/// stages in order.
template <unsigned Parts, unsigned Items>
__device__ __forceinline__ WideItem wide_item(const MoeParams &p, unsigned index) {
  const unsigned unit = blockIdx.x + index / Items * gridDim.x;
  return WideItem{p.jobs[unit / Parts], unit % Parts, index % Items};
}

/// How many items a block works on.
template <unsigned Parts, unsigned Items>
__device__ __forceinline__ unsigned wide_items(const MoeWideParams &w) {
  const unsigned units = w.counts[WIDE_TASKS] * Parts;
  return blockIdx.x < units ? ((units - 1 - blockIdx.x) / gridDim.x + 1) * Items : 0;
}

/// Starts a bulk copy of `bytes` into shared memory, completing on `bar`.
__device__ __forceinline__ void bulk_copy(void *to, const void *from, unsigned bytes,
                                          unsigned long long *bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      :
      : "r"(static_cast<unsigned>(__cvta_generic_to_shared(to))), "l"(from), "r"(bytes),
        "r"(static_cast<unsigned>(__cvta_generic_to_shared(bar)))
      : "memory");
}

/// Waits until a stage's mbarrier has completed the phase of the given parity.
__device__ __forceinline__ void wait_stage(unsigned long long *bar, unsigned parity) {
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  unsigned done = 0;
  while (done == 0) {
    asm volatile("{ .reg .pred __$ready; mbarrier.try_wait.parity.shared::cta.b64 __$ready, [%1], %2; "
                 "selp.u32 %0, 1, 0, __$ready; }"
                 : "=r"(done)
                 : "r"(address), "r"(parity)
                 : "memory");
  }
}

/// Starts the copies of one item into a stage, from every lane of the first warp. The weights are 8 tiles'
/// shares of 4 k16 steps, which are one k64 step. On the 16-bit path the inputs are each run's 64 values of those
/// steps: in gate+up from the block input, in down from the run's hidden values. The FP4 path reads its rounded
/// inputs from global memory instead, as their 4 scale bytes a step are too few for a bulk copy.
template <bool Down, bool Fp4>
__device__ __forceinline__ void issue_item(const MoeParams &p, WideShared &shared,
                                           const WideItem &item, unsigned stage) {
  const unsigned lane = threadIdx.x % GRAVEL_WARP;
  unsigned char *to = shared.stages[stage];
  unsigned long long *bar = &shared.full[stage];
  if (lane == 0) {
    const unsigned bytes = WIDE_WEIGHT_BYTES + (Fp4 ? 0 : item.task.rows * WIDE_INPUT_BYTES);
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(bar));
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile(
        "{ .reg .b64 __$ignored; mbarrier.arrive.expect_tx.shared::cta.b64 __$ignored, [%0], %1; }"
        :
        : "r"(address), "r"(bytes)
        : "memory");
  }

  __syncwarp();
  const unsigned char *slot = p.slots + item.task.slot * MOE_SLOT_STRIDE;
  if (lane < 8) {
    const unsigned char *from;
    if (Down) {
      const unsigned tile = item.part * 8 + lane;
      from = slot + 2 * MOE_MATRIX_BYTES + (tile * 32 + item.step * WIDE_STEPS) * MOE_STEP_BYTES;
    } else {
      const unsigned tile = item.part * 4 + lane % 4;
      from = slot + (lane / 4) * MOE_MATRIX_BYTES +
             (tile * 128 + item.step * WIDE_STEPS) * MOE_STEP_BYTES;
    }

    bulk_copy(to + lane * WIDE_TILE_BYTES, from, WIDE_TILE_BYTES, bar);
  }

  for (unsigned row = lane; !Fp4 && row < item.task.rows; row += GRAVEL_WARP) {
    const unsigned run = item.task.first + row;
    const unsigned short *from =
        Down ? p.hidden + run * GRAVEL_EXPERT_HIDDEN + item.step * WIDE_STEPS * 16
             : p.x + p.runs[run].row * GRAVEL_EXPERT_INPUT + item.step * WIDE_STEPS * 16;
    bulk_copy(to + WIDE_WEIGHT_BYTES + row * WIDE_ROW_STRIDE, from, WIDE_INPUT_BYTES, bar);
  }
}

/// Reads this thread's B fragment of one k16 step for row `row` of the stage.
__device__ __forceinline__ void stage_input(unsigned b[2], const unsigned char *stage, unsigned row,
                                            unsigned step, unsigned x) {
  const uint2 v = *reinterpret_cast<const uint2 *>(stage + WIDE_WEIGHT_BYTES + row * WIDE_ROW_STRIDE +
                                                    step * 32 + x * 8);
  b[0] = v.x;
  b[1] = v.y;
}

/// Starts the ring: barriers and the first stages.
template <bool Down, bool Fp4, unsigned Parts, unsigned Items>
__device__ __forceinline__ void start_ring(const MoeParams &p, WideShared &shared, unsigned items) {
  if (threadIdx.x == 0) {
    for (unsigned stage = 0; stage < WIDE_STAGES; ++stage) {
      const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(&shared.full[stage]));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(address) : "memory");
    }

    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }

  BARRIER();
  if (threadIdx.x < GRAVEL_WARP) {
    for (unsigned index = 0; index < WIDE_STAGES && index < items; ++index) {
      issue_item<Down, Fp4>(p, shared, wide_item<Parts, Items>(p, index), index);
    }
  }
}

/// Runs a block's items through the ring: waits for each item's stage, hands it to `compute`, and once every
/// warp is done with the stage, refills it from the first warp with the item `WIDE_STAGES` later.
template <bool Down, bool Fp4, unsigned Parts, unsigned Items, typename Compute>
__device__ __forceinline__ void run_ring(const MoeWideParams &w, WideShared &shared,
                                         Compute compute) {
  const MoeParams &p = w.block;
  const unsigned items = wide_items<Parts, Items>(w);
  start_ring<Down, Fp4, Parts, Items>(p, shared, items);
  for (unsigned index = 0; index < items; ++index) {
    const unsigned stage = index % WIDE_STAGES;
    wait_stage(&shared.full[stage], (index / WIDE_STAGES) & 1u);
    compute(wide_item<Parts, Items>(p, index), shared.stages[stage]);
    BARRIER();
    if (threadIdx.x < GRAVEL_WARP && index + WIDE_STAGES < items) {
      issue_item<Down, Fp4>(p, shared, wide_item<Parts, Items>(p, index + WIDE_STAGES), stage);
    }
  }
}

/// Decodes this thread's share of one k16 step of a staged tile into A registers.
__device__ __forceinline__ void stage_weights(unsigned a[4], const unsigned char *stage,
                                              unsigned tile, unsigned step, unsigned t) {
  decode_packed(a, load_packed(stage + tile * WIDE_TILE_BYTES + step * MOE_STEP_BYTES, t));
}

/// Rounds each run's input to NVFP4 with its expert's gate `input_scale`, as `moe_quantize_fp4` does: one run per
/// block and one block of 16 values per thread, so 128 threads.
extern "C" __global__ void moe_wide_quantize(MoeWideParams w) {
  const MoeParams &p = w.block;
  const unsigned units = w.counts[WIDE_TASKS] * WIDE_TOKENS;
  for (unsigned unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const MoeJob task = p.jobs[unit / WIDE_TOKENS];
    const unsigned index = unit % WIDE_TOKENS;
    if (index >= task.rows) {
      continue;
    }

    const unsigned run = task.first + index;
    const float *scalars =
        reinterpret_cast<const float *>(p.slots + task.slot * MOE_SLOT_STRIDE + 3 * MOE_MATRIX_BYTES);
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

/// Rounds one column's two hidden values of this thread to NVFP4 for the FP4 down projection, as `quantize_hidden`
/// of `moe.cu` does: the tile's 16 rows are one block, so the warp finds the largest across its 8 groups. Every lane
/// has to call this.
__device__ __forceinline__ void wide_quantize_hidden(const MoeParams &p,
                                                     const unsigned values[2], float inverse,
                                                     uint2 place) {
  const unsigned g = (threadIdx.x % GRAVEL_WARP) / 4;
  const float low = bf16_to_f32(static_cast<unsigned short>(values[0])) * inverse;
  const float high = bf16_to_f32(static_cast<unsigned short>(values[1])) * inverse;
  float largest = fmaxf(fabsf(low), fabsf(high));
  for (unsigned lanes = 4; lanes < GRAVEL_WARP; lanes *= 2) {
    largest = fmaxf(largest, __shfl_xor_sync(FULL_WARP, largest, lanes));
  }

  const unsigned char scale = f32_to_e4m3(largest * (1.0f / 6.0f));
  const float decoded = f16_to_f32(static_cast<unsigned short>(e4m3x2_to_f16x2(scale) & 0xffffu));
  const unsigned char codes = f32x2_to_e2m1x2(decoded > 0.0f ? low / decoded : 0.0f,
                                              decoded > 0.0f ? high / decoded : 0.0f);
  // `place` is the run and the tile, or a run of all ones for a column without a run.
  if (place.x != 0xffffffffu) {
    p.fp4_hidden[place.x * FP4_HIDDEN_BYTES + place.y * 8 + g] = codes;
    if (g == 0) {
      p.fp4_hidden_scales[place.x * FP4_HIDDEN_SCALES + place.y] = scale;
    }
  }
}

/// Gate, up and the gated unit of every task. A part is 4 tiles of 16 hidden rows of both matrices; warp `w`
/// takes tile `w % 4` of both for rows `32 * (w / 4)` to `32 * (w / 4) + 31` of the task, so each staged weight
/// serves 32 rows and each staged input 4 tiles of each matrix. With `Fp4` the routed experts run on the FP4 tensor
/// core on the rounded inputs of `moe_wide_quantize`, and the hidden values are rounded too, as in `moe_gate_up_fp4`.
template <bool Fp4>
__device__ __forceinline__ void wide_gate_up(const MoeWideParams &w) {
  __shared__ __align__(128) WideShared shared;
  const MoeParams &p = w.block;
  const unsigned t = threadIdx.x % GRAVEL_WARP;
  const unsigned warp = threadIdx.x / GRAVEL_WARP;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned pair = warp % 4;
  const unsigned half = warp / 4;
  Tile gate[4], up[4];
  float gate_sum[4][4], up_sum[4][4];
  for (unsigned n = 0; n < 4; ++n) {
    gate[n] = Tile{0, 0, 0, 0};
    up[n] = Tile{0, 0, 0, 0};
  }

  run_ring<false, Fp4, WIDE_GATE_UP_PARTS, WIDE_GATE_UP_ITEMS>(
      w, shared, [&](const WideItem &item, const unsigned char *stage) {
        const unsigned rows = item.task.rows;
        if (Fp4) {
          unsigned a_gate[4], a_up[4];
          const unsigned scale_gate = load_fp4_tiled(a_gate, stage + pair * WIDE_TILE_BYTES, 0, t);
          const unsigned scale_up =
              load_fp4_tiled(a_up, stage + (4 + pair) * WIDE_TILE_BYTES, 0, t);
#pragma unroll
          for (unsigned n = 0; n < 4; ++n) {
            const unsigned first = half * 32 + n * 8;
            if (first < rows) {
              const bool valid = first + g < rows;
              const unsigned run = valid ? item.task.first + first + g : 0;
              unsigned b[2];
              const unsigned scale_b =
                  load_fp4_input(b, p.fp4_inputs + run * FP4_INPUT_BYTES + x * 4,
                                 p.fp4_input_scales + run * FP4_INPUT_SCALES, item.step, valid);
              mma_fp4(gate[n], a_gate, b, scale_gate, scale_b);
              mma_fp4(up[n], a_up, b, scale_up, scale_b);
            }
          }
        } else {
#pragma unroll
          for (unsigned step = 0; step < WIDE_STEPS; ++step) {
            unsigned a_gate[4], a_up[4];
            stage_weights(a_gate, stage, pair, step, t);
            stage_weights(a_up, stage, 4 + pair, step, t);
#pragma unroll
            for (unsigned n = 0; n < 4; ++n) {
              const unsigned first = half * 32 + n * 8;
              if (first < rows) {
                unsigned b[2];
                stage_input(b, stage, first + g, step, x);
                mma_bf16(gate[n], a_gate, b);
                mma_bf16(up[n], a_up, b);
              }
            }
          }
        }

        if (item.step % WIDE_SLICE_ITEMS != WIDE_SLICE_ITEMS - 1) {
          return;
        }

        // The end of a slice: add it to the slices before, in the order of `moe_gate_up`.
        const bool first_slice = item.step == WIDE_SLICE_ITEMS - 1;
#pragma unroll
        for (unsigned n = 0; n < 4; ++n) {
          const unsigned gate_bits[4] = {gate[n].d0, gate[n].d1, gate[n].d2, gate[n].d3};
          const unsigned up_bits[4] = {up[n].d0, up[n].d1, up[n].d2, up[n].d3};
#pragma unroll
          for (unsigned i = 0; i < 4; ++i) {
            gate_sum[n][i] =
                first_slice ? acc_to_f32(gate_bits[i]) : gate_sum[n][i] + acc_to_f32(gate_bits[i]);
            up_sum[n][i] =
                first_slice ? acc_to_f32(up_bits[i]) : up_sum[n][i] + acc_to_f32(up_bits[i]);
          }

          gate[n] = Tile{0, 0, 0, 0};
          up[n] = Tile{0, 0, 0, 0};
        }

        if (item.step != WIDE_GATE_UP_ITEMS - 1) {
          return;
        }

        const float *scalars = reinterpret_cast<const float *>(
            p.slots + item.task.slot * MOE_SLOT_STRIDE + 3 * MOE_MATRIX_BYTES);
        // The FP4 tensor core leaves out the activations' global scale too.
        const float gate_factor = Fp4 ? scalars[0] * scalars[1] : scalars[0];
        const float up_factor = Fp4 ? scalars[2] * scalars[3] : scalars[2];
        const unsigned tile = item.part * 4 + pair;
        const unsigned r0 = tile * GRAVEL_TILE_ROWS + g * 2;
#pragma unroll
        for (unsigned n = 0; n < 4; ++n) {
          if (half * 32 + n * 8 >= rows) {
            continue;
          }

#pragma unroll
          for (unsigned i = 0; i < 2; ++i) {
            const unsigned column = half * 32 + n * 8 + x * 2 + i;
            const unsigned values[2] = {
                hidden_value(gate_sum[n][i] * gate_factor, up_sum[n][i] * up_factor),
                hidden_value(gate_sum[n][2 + i] * gate_factor, up_sum[n][2 + i] * up_factor)};
            const unsigned run = column < rows ? item.task.first + column : 0xffffffffu;
            if (Fp4) {
              wide_quantize_hidden(p, values, 1.0f / scalars[5], uint2{run, tile});
            }

            if (column < rows) {
              *reinterpret_cast<unsigned *>(p.hidden + run * GRAVEL_EXPERT_HIDDEN + r0) =
                  values[0] | (values[1] << 16);
            }
          }
        }
      });
}

/// Gate+up of passes in wide tiles.
extern "C" __global__ void __launch_bounds__(WIDE_THREADS, 2) moe_wide_gate_up(MoeWideParams w) {
  wide_gate_up<false>(w);
}

/// Gate+up of passes in wide tiles on the FP4 tensor core (W4A4), after `moe_wide_quantize`.
extern "C" __global__ void __launch_bounds__(WIDE_THREADS, 2)
    moe_wide_gate_up_fp4(MoeWideParams w) {
  wide_gate_up<true>(w);
}

/// Down of every task, each output multiplied by its run's weight into the run's place. A part is 8 tiles of
/// 16 output rows; warp `w` takes tiles `2 * (w % 4)` and the one after for 32 rows of the task. With `Fp4`, on the
/// FP4 tensor core with the rounded hidden values of `moe_wide_gate_up_fp4`.
template <bool Fp4>
__device__ __forceinline__ void wide_down(const MoeWideParams &w) {
  __shared__ __align__(128) WideShared shared;
  const MoeParams &p = w.block;
  const unsigned t = threadIdx.x % GRAVEL_WARP;
  const unsigned warp = threadIdx.x / GRAVEL_WARP;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned pair = warp % 4;
  const unsigned half = warp / 4;
  Tile out[2][4];
  for (unsigned q = 0; q < 2; ++q) {
    for (unsigned n = 0; n < 4; ++n) {
      out[q][n] = Tile{0, 0, 0, 0};
    }
  }

  run_ring<true, Fp4, WIDE_DOWN_PARTS, WIDE_DOWN_ITEMS>(
      w, shared, [&](const WideItem &item, const unsigned char *stage) {
        const unsigned rows = item.task.rows;
        if (Fp4) {
          unsigned a0[4], a1[4];
          const unsigned scale0 = load_fp4_tiled(a0, stage + pair * 2 * WIDE_TILE_BYTES, 0, t);
          const unsigned scale1 =
              load_fp4_tiled(a1, stage + (pair * 2 + 1) * WIDE_TILE_BYTES, 0, t);
#pragma unroll
          for (unsigned n = 0; n < 4; ++n) {
            const unsigned first = half * 32 + n * 8;
            if (first < rows) {
              const bool valid = first + g < rows;
              const unsigned run = valid ? item.task.first + first + g : 0;
              unsigned b[2];
              const unsigned scale_b =
                  load_fp4_input(b, p.fp4_hidden + run * FP4_HIDDEN_BYTES + x * 4,
                                 p.fp4_hidden_scales + run * FP4_HIDDEN_SCALES, item.step, valid);
              mma_fp4(out[0][n], a0, b, scale0, scale_b);
              mma_fp4(out[1][n], a1, b, scale1, scale_b);
            }
          }
        } else {
#pragma unroll
          for (unsigned step = 0; step < WIDE_STEPS; ++step) {
            unsigned a0[4], a1[4];
            stage_weights(a0, stage, pair * 2, step, t);
            stage_weights(a1, stage, pair * 2 + 1, step, t);
#pragma unroll
            for (unsigned n = 0; n < 4; ++n) {
              const unsigned first = half * 32 + n * 8;
              if (first < rows) {
                unsigned b[2];
                stage_input(b, stage, first + g, step, x);
                mma_bf16(out[0][n], a0, b);
                mma_bf16(out[1][n], a1, b);
              }
            }
          }
        }

        if (item.step != WIDE_DOWN_ITEMS - 1) {
          return;
        }

        const float *scalars = reinterpret_cast<const float *>(
            p.slots + item.task.slot * MOE_SLOT_STRIDE + 3 * MOE_MATRIX_BYTES);
        const float factor = Fp4 ? scalars[4] * scalars[5] : scalars[4];
#pragma unroll
        for (unsigned q = 0; q < 2; ++q) {
          const unsigned r0 = (item.part * 8 + pair * 2 + q) * GRAVEL_TILE_ROWS + g * 2;
#pragma unroll
          for (unsigned n = 0; n < 4; ++n) {
            const float low[2] = {acc_to_f32(out[q][n].d0), acc_to_f32(out[q][n].d1)};
            const float high[2] = {acc_to_f32(out[q][n].d2), acc_to_f32(out[q][n].d3)};
            out[q][n] = Tile{0, 0, 0, 0};
#pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
              const unsigned column = half * 32 + n * 8 + x * 2 + i;
              if (column >= rows) {
                continue;
              }

              const MoeRun run = p.runs[item.task.first + column];
              float *to = p.outputs + (run.row * MOE_PER_ROW + run.rank) * GRAVEL_EXPERT_INPUT;
              to[r0] = low[i] * (factor * run.weight);
              to[r0 + 1] = high[i] * (factor * run.weight);
            }
          }
        }
      });
}

/// Down of passes in wide tiles.
extern "C" __global__ void __launch_bounds__(WIDE_THREADS, 2) moe_wide_down(MoeWideParams w) {
  wide_down<false>(w);
}

/// Down of passes in wide tiles on the FP4 tensor core (W4A4), after `moe_wide_gate_up_fp4`.
extern "C" __global__ void __launch_bounds__(WIDE_THREADS, 2) moe_wide_down_fp4(MoeWideParams w) {
  wide_down<true>(w);
}
