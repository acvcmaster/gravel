// Sparse attention: scoring every visible group, and keeping the best 512 of each row.
#include "qsa.cuh"

/// Tiles of 16 groups one warp scores.
#define SCORE_TILES 4u
/// Threads of a selection block.
#define SELECT_THREADS 512u
/// Bits of one histogram pass.
#define SELECT_BITS 11
/// The most candidates kept in shared memory. With the bitmap of 2^18 groups they still fit the 48 KB
/// that a block gets without asking for more.
#define SELECT_LIST 1984u
/// Groups from which collecting candidates pays off. With 8 rows it took the 5070 from 16 to 12.5 us at
/// 16,384 groups and from 31 to 21 us at 65,536. At 2,048 it would only add a pass.
#define SELECT_LONG 8192u
/// One in this many words is sampled to find them. Odd, so that a text that repeats every power of 2
/// tokens is not sampled at the same places each time.
#define SELECT_SAMPLE 17u
/// Bins of one histogram pass.
#define SELECT_BINS (1u << SELECT_BITS)

/// Scores up to 64 groups against the 4 heads of 2 * PAIRS rows. One B operand holds 2 rows.
template <unsigned PAIRS>
__device__ __forceinline__ void score_groups(const QsaParams &p, unsigned chunk, unsigned first,
                                             unsigned row_count, unsigned limit) {
  const unsigned t = threadIdx.x;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  uint2 queries[PAIRS][8];
#pragma unroll
  for (unsigned pair = 0; pair < PAIRS; ++pair) {
    const unsigned row = first + pair * 2 + g / 4;
#pragma unroll
    for (unsigned step = 0; step < 8; ++step) {
      queries[pair][step] = make_uint2(0, 0);
      if (pair * 2 + g / 4 < row_count) {
        queries[pair][step] = *reinterpret_cast<const uint2 *>(
            p.index_queries + (row * QSA_INDEX_HEADS + g % 4) * QSA_INDEX_DIM + step * 16 + x * 4);
      }
    }
  }

  for (unsigned tile = 0; tile < SCORE_TILES; ++tile) {
    const unsigned group = (chunk * SCORE_TILES + tile) * GRAVEL_TILE_ROWS;
    if (group >= limit) {
      return;
    }

    const unsigned short *keys =
        p.compressed + static_cast<unsigned long long>(group) * QSA_INDEX_DIM + t * 8;
    uint4 shares[8];
#pragma unroll
    for (unsigned step = 0; step < 8; ++step) {
      shares[step] = load_share(keys + step * 256);
    }

#pragma unroll
    for (unsigned pair = 0; pair < PAIRS; ++pair) {
      Tile dots{0, 0, 0, 0};
#pragma unroll
      for (unsigned step = 0; step < 8; ++step) {
        mma_share(dots, shares[step], queries[pair][step].x, queries[pair][step].y);
      }

      // The sum of 4 heads spans two threads. Even ones finish group 2g and odd ones 2g+1.
      const float low = fmaxf(acc_to_f32(dots.d0), 0.0f) + fmaxf(acc_to_f32(dots.d1), 0.0f);
      const float high = fmaxf(acc_to_f32(dots.d2), 0.0f) + fmaxf(acc_to_f32(dots.d3), 0.0f);
      const bool odd = x % 2 == 1;
      const float other = __shfl_xor_sync(0xffffffffu, odd ? low : high, 1);
      const unsigned row = pair * 2 + x / 2;
      const unsigned scored = group + g * 2 + x % 2;
      if (row < row_count) {
        p.scores[static_cast<unsigned long long>(first - p.first_row + row) * p.score_stride +
                 scored] = ((odd ? high : low) + other) + 0.0f;
      }
    }
  }
}

/// Scores one chunk of groups for up to 8 rows. The spec's division by sqrt(128) is left out, because
/// it cannot change the order.
__device__ __forceinline__ void score_chunk(const QsaParams &p, unsigned block) {
  const unsigned row_tiles = (p.batch_rows + 7) / 8;
  const unsigned chunk = block / row_tiles;
  const unsigned offset = (block % row_tiles) * 8;
  const unsigned count = min(p.batch_rows - offset, 8u);
  const unsigned limit = (*p.position + p.first_row + p.batch_rows) / QSA_GROUP;
  if (limit <= QSA_BUDGET) {
    return;
  }

  if (count <= 2) {
    score_groups<1>(p, chunk, p.first_row + offset, count, limit);
  } else if (count <= 4) {
    score_groups<2>(p, chunk, p.first_row + offset, count, limit);
  } else {
    score_groups<4>(p, chunk, p.first_row + offset, count, limit);
  }
}

/// One sequence's window.
extern "C" __global__ void qsa_score(QsaParams p) { score_chunk(p, blockIdx.x); }

/// A mixed window: block `chunk * segments + segment`. A segment has at most 8 rows, so one block scores a
/// chunk for all of them.
extern "C" __global__ void qsa_score_batch(QsaBatchParams p) {
  const unsigned index = blockIdx.x % p.segments;
  if (index < p.batch->count) {
    score_chunk(segment_window(p, index), blockIdx.x / p.segments);
  }
}

/// Loads the keys of 32 consecutive groups.
__device__ __forceinline__ void load_word(unsigned key[32], const unsigned *from) {
  uint4 loaded[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    loaded[i] = *reinterpret_cast<const uint4 *>(from + i * 4);
  }

#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    key[i * 4] = loaded[i].x;
    key[i * 4 + 1] = loaded[i].y;
    key[i * 4 + 2] = loaded[i].z;
    key[i * 4 + 3] = loaded[i].w;
  }
}

/// Finds where a count runs out in a histogram held in shared memory.
///
/// Walking bins in order (from the top when `descending`), it returns the first bin whose running
/// total reaches `needed`, the total before it and the total including it.
__device__ uint3 find_bin(const unsigned *bins, unsigned *sums, unsigned needed, bool descending) {
  const unsigned t = threadIdx.x;
  const unsigned warp = t / 32;
  const unsigned lane = t % 32;
  constexpr unsigned per_warp = SELECT_BINS / (SELECT_THREADS / 32);
  constexpr unsigned per_lane = per_warp / 32;
  unsigned mine = 0;
  unsigned values[per_lane];
#pragma unroll
  for (unsigned i = 0; i < per_lane; ++i) {
    const unsigned at = t * per_lane + i;
    values[i] = bins[descending ? SELECT_BINS - 1 - at : at];
    mine += values[i];
  }

  // Running total inside the warp, then across warps.
  unsigned running = mine;
#pragma unroll
  for (unsigned offset = 1; offset < 32; offset *= 2) {
    const unsigned below = __shfl_up_sync(0xffffffffu, running, offset);
    running += lane >= offset ? below : 0;
  }

  if (lane == 31) {
    sums[warp] = running;
  }

  __syncthreads();
  unsigned before_warp = 0;
  if (lane < warp) {
    before_warp = sums[lane];
  }

  before_warp = __reduce_add_sync(0xffffffffu, before_warp);
  __syncthreads();
  unsigned before = before_warp + running - mine;
#pragma unroll
  for (unsigned i = 0; i < per_lane; ++i) {
    const unsigned including = before + values[i];
    if (before < needed && including >= needed) {
      const unsigned at = t * per_lane + i;
      sums[0] = descending ? SELECT_BINS - 1 - at : at;
      sums[1] = before;
      sums[2] = including;
    }

    before = including;
  }

  __syncthreads();
  const uint3 found = make_uint3(sums[0], sums[1], sums[2]);
  __syncthreads();
  return found;
}

/// One row's scores, and the few of them that can win, once those are known.
struct Candidates {
  /// The scores as bits. They are never negative, so their bits order like the values.
  const unsigned *keys;
  /// Groups the row can see.
  unsigned visible;
  /// Words of 32 groups they fill.
  unsigned words;
  /// The collected keys and groups, in no particular order.
  unsigned *list;
  /// How many there are.
  unsigned count;
  /// Whether the list holds every group that can win.
  bool complete;

  /// Calls `body(key, group)` on every remaining candidate, shared among the block's threads.
  template <class Body> __device__ __forceinline__ void visit(Body body) const {
    if (complete) {
      for (unsigned i = threadIdx.x; i < count; i += SELECT_THREADS) {
        body(list[i], list[SELECT_LIST + i]);
      }

      return;
    }

    visit_words(1, body);
  }

  /// Calls `body(key, group)` on the groups of every `stride`-th word.
  template <class Body>
  __device__ __forceinline__ void visit_words(unsigned stride, Body body) const {
    for (unsigned word = threadIdx.x * stride; word < words; word += SELECT_THREADS * stride) {
      unsigned key[32];
      load_word(key, keys + word * 32);
#pragma unroll
      for (unsigned i = 0; i < 32; ++i) {
        if (word * 32 + i < visible) {
          body(key[i], word * 32 + i);
        }
      }
    }
  }
};

/// Clears shared words, in parallel.
__device__ __forceinline__ void clear(unsigned *words, unsigned count) {
  for (unsigned i = threadIdx.x; i < count; i += SELECT_THREADS) {
    words[i] = 0;
  }
}

/// Collects the groups that can win from a long row, so that only one pass reads all its scores.
///
/// A sample of the words gives a score that about twice the budget exceeds. The groups at or above it
/// are the candidates. If the sample misled and they are fewer than the budget or more than fit, the list is
/// not used, so the result never depends on the sample.
__device__ __forceinline__ void collect(Candidates &from, unsigned *bins, unsigned *sums) {
  if (from.visible < SELECT_LONG) {
    return;
  }

  // Two passes over the sample find the score to 22 bits. One would leave a bin an eighth of an octave
  // wide, which can hold thousands of groups.
  unsigned floor = 0;
  unsigned wanted = 2 * QSA_BUDGET / SELECT_SAMPLE;
  int shift = 31 - SELECT_BITS;
  unsigned end = 0x80000000u;
#pragma unroll
  for (unsigned pass = 0; pass < 2; ++pass) {
    clear(bins, SELECT_BINS);
    __syncthreads();
    from.visit_words(SELECT_SAMPLE, [=](unsigned key, unsigned) {
      if (key >= floor && key < end) {
        atomicAdd(&bins[(key - floor) >> shift], 1);
      }
    });
    __syncthreads();
    const uint3 found = find_bin(bins, sums, wanted, true);
    floor += found.x << shift;
    end = floor + (1u << shift);
    wanted -= found.y;
    shift -= SELECT_BITS;
  }

  if (threadIdx.x == 0) {
    sums[0] = 0;
  }

  __syncthreads();
  from.visit_words(1, [=](unsigned key, unsigned group) {
    if (key >= floor) {
      const unsigned at = atomicAdd(&sums[0], 1);
      if (at < SELECT_LIST) {
        from.list[at] = key;
        from.list[SELECT_LIST + at] = group;
      }
    }
  });
  __syncthreads();
  from.count = sums[0];
  from.complete = from.count >= QSA_BUDGET && from.count <= SELECT_LIST;
  __syncthreads();
}

/// Picks one row's groups: the 512 highest scores, the lowest group winning ties.
///
/// Each pass narrows the interval that holds the 512th score by 11 bits. If the interval becomes a
/// single value held by more groups than fit, the same search runs over those groups' indices. The
/// winners then go through a bitmap, so the list is in ascending order and does not depend on timing.
__device__ __forceinline__ void select_row(const QsaParams &p, unsigned block) {
  // The sums of a histogram, the candidates, then the histogram. The bitmap, one word per 32 groups, takes
  // the histogram's place at the end.
  extern __shared__ unsigned shared[];
  unsigned *sums = shared;
  unsigned *list = sums + 32;
  unsigned *bins = list + 2 * SELECT_LIST;
  unsigned *bitmap = bins;
  const unsigned t = threadIdx.x;
  const unsigned row = p.first_row + block;
  const unsigned visible = (*p.position + row + 1) / QSA_GROUP;
  unsigned *selected = p.selected + row * QSA_BUDGET;
  if (visible <= QSA_BUDGET) {
    if (t < visible) {
      selected[t] = t;
    }

    if (t == 0) {
      p.selected_count[row] = visible;
    }

    return;
  }

  const unsigned words = (visible + 31) / 32;
  Candidates candidates{reinterpret_cast<const unsigned *>(p.scores) +
                            static_cast<unsigned long long>(block) * p.score_stride,
                        visible, words, list, 0, false};
  collect(candidates, bins, sums);

  // The interval that holds the last kept score: of keys, then of indices if ties decide. A key wins at
  // or above `low`, or if it equals `tied_key` and its group is below `tied_limit`.
  unsigned low = 0;
  unsigned tied_key = 0xffffffffu;
  unsigned tied_limit = 0;
  unsigned start = 0;
  unsigned end = 0x80000000u;
  unsigned needed = QSA_BUDGET;
  bool by_index = false;
  int shift = 31 - SELECT_BITS;
  // At most 3 passes over keys and 2 over indices.
  for (unsigned pass = 0; pass < 5; ++pass) {
    clear(bins, SELECT_BINS);
    __syncthreads();
    candidates.visit([=](unsigned key, unsigned group) {
      const unsigned value = by_index ? group : key;
      if ((!by_index || key == tied_key) && value >= start && value < end) {
        atomicAdd(&bins[(value - start) >> shift], 1);
      }
    });
    __syncthreads();
    const uint3 found = find_bin(bins, sums, needed, !by_index);
    start += found.x << shift;
    end = start + (1u << shift);
    if (by_index) {
      tied_limit = end;
    } else {
      low = start;
    }

    if (found.z == needed) {
      break;
    }

    needed -= found.y;
    if (shift > 0) {
      shift = shift > SELECT_BITS ? shift - SELECT_BITS : 0;
      continue;
    }

    // One key value is held by more groups than fit: the lowest indices win.
    by_index = true;
    tied_key = low;
    low += 1;
    start = 0;
    end = 1u << (2 * SELECT_BITS);
    shift = SELECT_BITS;
  }

  const auto wins = [=](unsigned key, unsigned group) {
    return key >= low || (key == tied_key && group < tied_limit);
  };
  if (candidates.complete) {
    clear(bitmap, words);
    __syncthreads();
    candidates.visit([=](unsigned key, unsigned group) {
      if (wins(key, group)) {
        atomicOr(&bitmap[group / 32], 1u << (group % 32));
      }
    });
  } else {
    for (unsigned word = t; word < words; word += SELECT_THREADS) {
      unsigned key[32];
      load_word(key, candidates.keys + word * 32);
      unsigned kept = 0;
#pragma unroll
      for (unsigned i = 0; i < 32; ++i) {
        const unsigned group = word * 32 + i;
        kept |= group < visible && wins(key[i], group) ? 1u << i : 0;
      }

      bitmap[word] = kept;
    }
  }

  __syncthreads();
  // Each thread owns a contiguous run of words and writes after the groups of the runs before it.
  const unsigned run = (words + SELECT_THREADS - 1) / SELECT_THREADS;
  unsigned mine = 0;
  for (unsigned word = t * run; word < min((t + 1) * run, words); ++word) {
    mine += __popc(bitmap[word]);
  }

  unsigned running = mine;
#pragma unroll
  for (unsigned offset = 1; offset < 32; offset *= 2) {
    const unsigned below = __shfl_up_sync(0xffffffffu, running, offset);
    running += t % 32 >= offset ? below : 0;
  }

  if (t % 32 == 31) {
    sums[t / 32] = running;
  }

  __syncthreads();
  unsigned before = t % 32 < t / 32 ? sums[t % 32] : 0;
  before = __reduce_add_sync(0xffffffffu, before) + running - mine;
  for (unsigned word = t * run; word < min((t + 1) * run, words); ++word) {
    for (unsigned kept = bitmap[word]; kept != 0; kept &= kept - 1) {
      if (before < QSA_BUDGET) {
        selected[before] = word * 32 + __ffs(kept) - 1;
      }

      ++before;
    }
  }

  if (t == 0) {
    p.selected_count[row] = QSA_BUDGET;
  }
}

/// One sequence's window.
extern "C" __global__ void qsa_select(QsaParams p) { select_row(p, blockIdx.x); }

/// A mixed window, each segment as a window of its own.
extern "C" __global__ void qsa_select_batch(QsaBatchParams p) {
  const unsigned index = p.batch->segment_of[blockIdx.x];
  select_row(segment_window(p, index), blockIdx.x - p.batch->segments[index].first);
}
