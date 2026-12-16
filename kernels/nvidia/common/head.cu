// The two ends of the model: embedding rows to the four streams, and token selection from the logits.
// The output head itself is the linear layer of `dense.cu`, with BF16 output.
//
// Selection keeps the 64 best logits of a row and samples from those, which is exact because top-k is
// at most 64. `head_shortlist` finds the best 64 of every chunk of 4096 ids, and `head_sample` the best
// of those. Equal logits rank by id, lowest first.
#include "dense_tile.cuh"
#include "gravel_params.h"

/// Vocabulary size.
#define HEAD_VOCAB 248320
/// Values of a hidden vector.
#define HEAD_HIDDEN 2048
/// Streams of X.
#define HEAD_STREAMS 4
/// Threads of every block here.
#define HEAD_THREADS 256
#define HEAD_WARPS (HEAD_THREADS / GRAVEL_WARP)
/// Keys each thread holds during a selection.
#define HEAD_KEYS 16
/// Ids of a chunk: one selection.
#define HEAD_CHUNK (HEAD_THREADS * HEAD_KEYS)
/// Chunks of a row.
#define HEAD_CHUNKS ((HEAD_VOCAB + HEAD_CHUNK - 1) / HEAD_CHUNK)
/// Logits a selection keeps.
#define HEAD_TOP 64
/// Words of a row's support: how many ranks are kept, three of padding, the ids, the probabilities and the logits.
#define HEAD_SUPPORT_WORDS (4 + 3 * HEAD_TOP)
/// The token returned for a row with no usable logits or a bad random number.
#define HEAD_INVALID 0xffffffffu

/// Copies one embedding row to the four streams, one block per token. An id outside the vocabulary
/// gives NaN, which reaches the logits and makes `head_sample` refuse the row.
extern "C" __global__ void head_embed(HeadEmbedParams p) {
  const unsigned id = p.ids[blockIdx.x];
  uint4 values{0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u, 0x7fc07fc0u};
  if (id < HEAD_VOCAB) {
    values = reinterpret_cast<const uint4 *>(
        p.table + static_cast<unsigned long long>(id) * HEAD_HIDDEN)[threadIdx.x];
  }

  uint4 *streams = reinterpret_cast<uint4 *>(
      p.streams + static_cast<unsigned long long>(blockIdx.x) * HEAD_STREAMS * HEAD_HIDDEN);
#pragma unroll
  for (unsigned stream = 0; stream < HEAD_STREAMS; ++stream) {
    streams[stream * HEAD_THREADS + threadIdx.x] = values;
  }
}

/// Maps BF16 bits to integers in the order of the values. Both zeros are equal, every NaN is the
/// largest, and 0 stands for no value.
__device__ __forceinline__ unsigned order_key(unsigned bits) {
  const unsigned magnitude = bits & 0x7fffu;
  if (magnitude > 0x7f80u) {
    return 0xffffu;
  }

  if (magnitude == 0) {
    return 0x8000u;
  }

  return (bits & 0x8000u) != 0 ? 0xffffu - bits : bits | 0x8000u;
}

/// The value of a key, NaN for a NaN's.
__device__ __forceinline__ float key_value(unsigned key) {
  const unsigned bits = key >= 0x8000u ? key & 0x7fffu : 0xffffu - key;
  return bf16_to_f32(static_cast<unsigned short>(bits));
}

/// Shared memory of one selection.
struct SelectMemory {
  /// Keys at or above each trial threshold, per warp.
  unsigned counts[16][HEAD_WARPS];
  /// Kept keys of each warp: above the threshold in the low half, equal to it in the high half.
  unsigned totals[HEAD_WARPS];
};

/// Sums a value over the warp.
__device__ __forceinline__ unsigned warp_sum(unsigned value) {
#pragma unroll
  for (unsigned distance = GRAVEL_WARP / 2; distance > 0; distance /= 2) {
    value += __shfl_xor_sync(0xffffffffu, value, distance);
  }

  return value;
}

/// Finds the 64 largest keys of a block and calls `emit(slot, i)` in the thread that holds key `i`.
/// Where equal keys do not all fit, the ones of lower threads and lower `i` win. Slots of equal keys
/// ascend in that order too. The block must hold at least 64 nonzero keys.
template <class Emit>
__device__ __forceinline__ void select_top(const unsigned (&keys)[HEAD_KEYS], SelectMemory &memory,
                                           const Emit &emit) {
  const unsigned warp = threadIdx.x / GRAVEL_WARP;
  const unsigned lane = threadIdx.x % GRAVEL_WARP;

  // The largest threshold with at least 64 keys at or above it, bit by bit.
  unsigned threshold = 0;
#pragma unroll 1
  for (int bit = 15; bit >= 0; --bit) {
    const unsigned trial = threshold | (1u << bit);
    unsigned count = 0;
#pragma unroll
    for (unsigned i = 0; i < HEAD_KEYS; ++i) {
      count += keys[i] >= trial ? 1u : 0u;
    }

    count = warp_sum(count);
    if (lane == 0) {
      memory.counts[bit][warp] = count;
    }

    __syncthreads();
    unsigned total = 0;
#pragma unroll
    for (unsigned other = 0; other < HEAD_WARPS; ++other) {
      total += memory.counts[bit][other];
    }

    threshold = total >= HEAD_TOP ? trial : threshold;
  }

  // At most 63 keys are above it and at most 4096 equal to it, so two halves never carry.
  unsigned own = 0;
#pragma unroll
  for (unsigned i = 0; i < HEAD_KEYS; ++i) {
    own += (keys[i] > threshold ? 1u : 0u) + (keys[i] == threshold ? 0x10000u : 0u);
  }

  unsigned before = own;
#pragma unroll
  for (unsigned distance = 1; distance < GRAVEL_WARP; distance *= 2) {
    const unsigned lower = __shfl_up_sync(0xffffffffu, before, distance);
    before += lane >= distance ? lower : 0u;
  }

  if (lane == GRAVEL_WARP - 1) {
    memory.totals[warp] = before;
  }

  before -= own;
  __syncthreads();
  unsigned all = 0;
#pragma unroll
  for (unsigned other = 0; other < HEAD_WARPS; ++other) {
    const unsigned total = memory.totals[other];
    before += other < warp ? total : 0u;
    all += total;
  }

  unsigned above = before & 0xffffu;
  unsigned equal = (all & 0xffffu) + (before >> 16);
#pragma unroll
  for (unsigned i = 0; i < HEAD_KEYS; ++i) {
    if (keys[i] > threshold) {
      emit(above++, i);
    } else if (keys[i] == threshold) {
      if (equal < HEAD_TOP) {
        emit(equal, i);
      }

      ++equal;
    }
  }
}

/// Stores a chunk's entries: the key in the high half, the place in the chunk in the low half.
struct StoreShortlist {
  /// The chunk's 64 entries.
  unsigned *entries;
  /// The keys.
  const unsigned (&keys)[HEAD_KEYS];

  /// Stores key `i`.
  __device__ __forceinline__ void operator()(unsigned slot, unsigned i) const {
    entries[slot] = (keys[i] << 16) | (threadIdx.x * HEAD_KEYS + i);
  }
};

/// Keeps the best 64 logits of one chunk of one row.
extern "C" __global__ void head_shortlist(HeadSampleParams p) {
  __shared__ SelectMemory memory;
  const unsigned row = blockIdx.x / HEAD_CHUNKS;
  const unsigned chunk = blockIdx.x % HEAD_CHUNKS;
  const unsigned first = chunk * HEAD_CHUNK + threadIdx.x * HEAD_KEYS;
  const unsigned short *logits = p.logits + static_cast<unsigned long long>(row) * HEAD_VOCAB + first;
  unsigned keys[HEAD_KEYS];
  if (first < HEAD_VOCAB) {
    const uint4 pair[2] = {reinterpret_cast<const uint4 *>(logits)[0],
                           reinterpret_cast<const uint4 *>(logits)[1]};
    const unsigned words[8] = {pair[0].x, pair[0].y, pair[0].z, pair[0].w,
                               pair[1].x, pair[1].y, pair[1].z, pair[1].w};
#pragma unroll
    for (unsigned i = 0; i < HEAD_KEYS; ++i) {
      keys[i] = order_key((words[i / 2] >> (i % 2 * 16)) & 0xffffu);
    }
  } else {
#pragma unroll
    for (unsigned i = 0; i < HEAD_KEYS; ++i) {
      keys[i] = 0;
    }
  }

  select_top(keys, memory, StoreShortlist{p.shortlist + blockIdx.x * HEAD_TOP, keys});
}

/// Shared memory of one row's sampling.
struct SampleMemory {
  /// The selection's.
  SelectMemory select;
  /// The best keys, then in rank order.
  unsigned keys[2][HEAD_TOP];
  /// Their ids, the same way.
  unsigned ids[2][HEAD_TOP];
  /// Their unnormalized probabilities, in rank order.
  double weights[HEAD_TOP];
  /// How many ranks top-k and top-p keep.
  unsigned kept;
  /// The sum of the kept weights.
  double total;
};

/// Stores a row's entries, unranked.
struct StoreTop {
  /// The block's memory.
  SampleMemory &memory;
  /// The keys.
  const unsigned (&keys)[HEAD_KEYS];
  /// The ids.
  const unsigned (&ids)[HEAD_KEYS];

  /// Stores key `i`.
  __device__ __forceinline__ void operator()(unsigned slot, unsigned i) const {
    memory.keys[0][slot] = keys[i];
    memory.ids[0][slot] = ids[i];
  }
};

/// Applies top-p to the ranked weights and picks the token. Runs in one thread.
__device__ __forceinline__ unsigned pick(const HeadSampleParams &p, SampleMemory &memory, unsigned row) {
  const float best = key_value(memory.keys[1][0]);
  memory.kept = 0;
  memory.total = 1.0;
  if (!isfinite(best)) {
    return HEAD_INVALID;
  }

  if (p.temperature == 0.0f) {
    memory.kept = 1;
    memory.weights[0] = 1.0;
    return memory.ids[1][0];
  }

  double all = 0.0;
  for (unsigned i = 0; i < p.top_k; ++i) {
    all += memory.weights[i];
  }

  // A rank stays if the ranks before it hold less than top_p. The first always does.
  const double limit = static_cast<double>(p.top_p) * all;
  double total = 0.0;
  unsigned kept = 0;
  while (kept < p.top_k && (kept == 0 || total < limit)) {
    total += memory.weights[kept];
    ++kept;
  }

  memory.kept = kept;
  memory.total = total;
  const float uniform = p.uniforms[row];
  if (!(uniform >= 0.0f && uniform < 1.0f)) {
    return HEAD_INVALID;
  }

  const double target = static_cast<double>(uniform) * total;
  double reached = 0.0;
  for (unsigned i = 0; i < kept; ++i) {
    reached += memory.weights[i];
    if (target < reached) {
      return memory.ids[1][i];
    }
  }

  return memory.ids[1][kept - 1];
}

/// Reports one rank of a row and, in the first thread, how many the row keeps.
__device__ __forceinline__ void report_rank(unsigned *support, const SampleMemory &memory, unsigned rank) {
  const float probability =
      rank < memory.kept ? static_cast<float>(memory.weights[rank] / memory.total) : 0.0f;
  support[4 + rank] = memory.ids[1][rank];
  support[4 + HEAD_TOP + rank] = __float_as_uint(probability);
  support[4 + 2 * HEAD_TOP + rank] = __float_as_uint(key_value(memory.keys[1][rank]));
  if (rank == 0) {
    support[0] = memory.kept;
  }
}

/// Ranks one row's best 64 logits, samples a token and reports the probabilities of its candidates.
__device__ __forceinline__ void sample_row(const HeadSampleParams &p) {
  __shared__ SampleMemory memory;
  const unsigned row = blockIdx.x;
  const unsigned t = threadIdx.x;
  const unsigned *shortlist = p.shortlist + static_cast<unsigned long long>(row) * HEAD_CHUNKS * HEAD_TOP;
  unsigned keys[HEAD_KEYS];
  unsigned ids[HEAD_KEYS];
#pragma unroll
  for (unsigned i = 0; i < HEAD_KEYS; ++i) {
    // In the order of the ids among equal keys, as `select_top` needs.
    const unsigned at = t * HEAD_KEYS + i;
    const bool valid = at < HEAD_CHUNKS * HEAD_TOP;
    const unsigned entry = valid ? shortlist[at] : 0u;
    keys[i] = entry >> 16;
    ids[i] = at / HEAD_TOP * HEAD_CHUNK + (entry & 0xffffu);
  }

  select_top(keys, memory.select, StoreTop{memory, keys, ids});
  __syncthreads();
  if (t < HEAD_TOP) {
    const unsigned key = memory.keys[0][t];
    const unsigned id = memory.ids[0][t];
    unsigned rank = 0;
    for (unsigned other = 0; other < HEAD_TOP; ++other) {
      const unsigned rival = memory.keys[0][other];
      rank += rival > key || (rival == key && memory.ids[0][other] < id) ? 1u : 0u;
    }

    memory.keys[1][rank] = key;
    memory.ids[1][rank] = id;
  }

  __syncthreads();
  if (t < HEAD_TOP && p.temperature != 0.0f) {
    const double distance = static_cast<double>(key_value(memory.keys[1][t])) -
                            static_cast<double>(key_value(memory.keys[1][0]));
    memory.weights[t] = exp(distance / static_cast<double>(p.temperature));
  }

  __syncthreads();
  if (t == 0) {
    p.tokens[row] = pick(p, memory, row);
  }

  __syncthreads();
  if (p.support != nullptr && t < HEAD_TOP) {
    report_rank(p.support + static_cast<unsigned long long>(row) * HEAD_SUPPORT_WORDS, memory, t);
  }

  if (t >= p.candidates_per_row) {
    return;
  }

  const unsigned long long at = static_cast<unsigned long long>(row) * p.candidates_per_row + t;
  const unsigned candidate = p.candidates[at];
  double probability = 0.0;
  for (unsigned i = 0; i < memory.kept; ++i) {
    if (memory.ids[1][i] == candidate) {
      probability = memory.weights[i] / memory.total;
    }
  }

  p.probabilities[at] = static_cast<float>(probability);
}

/// Rows that share their settings.
extern "C" __global__ void head_sample(HeadSampleParams p) { sample_row(p); }

/// Rows with settings of their own.
extern "C" __global__ void head_sample_batch(HeadBatchSampleParams p) {
  const HeadChoice choice = p.choices[blockIdx.x];
  HeadSampleParams selection = p.selection;
  selection.top_k = choice.top_k;
  selection.temperature = choice.temperature;
  selection.top_p = choice.top_p;
  sample_row(selection);
}

/// Copies one chosen row of hidden values, one block per row.
extern "C" __global__ void head_gather(HeadGatherParams p) {
  const unsigned row = p.choices[blockIdx.x].row;
  const uint4 *from =
      reinterpret_cast<const uint4 *>(p.hidden + static_cast<unsigned long long>(row) * HEAD_HIDDEN);
  uint4 *to = reinterpret_cast<uint4 *>(p.gathered +
                                        static_cast<unsigned long long>(blockIdx.x) * HEAD_HIDDEN);
  to[threadIdx.x] = from[threadIdx.x];
}
