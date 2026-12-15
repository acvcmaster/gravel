// Wide-tile linear layers for prompt passes: one block computes BM rows for BN tokens, with the weights and the
// activations staged in shared memory through a ring of asynchronous copies, so that a tile of weights is read once
// for BN tokens instead of once for 8.
//
// The products are those of `dense.cu`, of `hyper_down` and `hyper_up` in `hyper.cu`, and of the shared expert in
// `moe.cu`, and they keep their bits: each output is summed in chains of `share` columns, each chain from zero in rising
// columns one tensor core step of 16 columns at a time, and the chains are added in order, which is what the warps
// of those kernels do with their shares of the columns. The finishes repeat those kernels' arithmetic step by step.
//
// A block's 16-row tiles come from `PARTS` parts of the weight that its finish combines, interleaved: tile i is part
// i % PARTS. Each warp holds 64 rows, so it holds the same rows of every part.
#include "dense_tile.cuh"
#include "gravel_params.h"

/// Columns of one stage of the ring.
#define WIDE_STEP 32
/// Bytes of one token's activations in a stage.
#define WIDE_TOKEN_BYTES (WIDE_STEP * 2)
/// Rows of a warp's share of a block.
#define WIDE_WARP_ROWS 64
/// Tokens of a warp's share of a block.
#define WIDE_WARP_TOKENS 32
/// Stages of the ring.
#define WIDE_STAGES 4
/// Values of one token's streams.
#define WIDE_STREAM_WIDTH 8192
/// Values of one stream.
#define WIDE_HIDDEN 2048
/// Outputs of a hyper-connection's `down` that are not injection weights.
#define WIDE_RANK 256
/// Streams.
#define WIDE_STREAMS 4

/// Rounds to BF16 and widens again.
__device__ __forceinline__ float round_bf16(float value) { return bf16_to_f32(f32_to_bf16(value)); }

/// The logistic function.
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

/// The shared memory address of a pointer into shared memory.
__device__ __forceinline__ unsigned shared_address(const void *pointer) {
  return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}

/// Starts copying 16 bytes into shared memory, or writing 16 zeros there if `valid` is false.
__device__ __forceinline__ void copy_async(unsigned to, const void *from, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(to), "l"(from), "r"(valid ? 16u : 0u)
               : "memory");
}

/// Closes the group of copies started since the last one.
__device__ __forceinline__ void commit_copies() { asm volatile("cp.async.commit_group;" ::: "memory"); }

/// Waits until at most `N` groups of copies are still running.
template <unsigned N> __device__ __forceinline__ void wait_copies() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

/// Where 16-byte unit `unit` (0 to 3) of a token's activations lies in a stage. A token has 64 bytes, and the units
/// are swizzled by pairs of tokens, so that the 8 tokens of a fragment load fall on different banks.
__device__ __forceinline__ unsigned token_offset(unsigned token, unsigned unit) {
  return token * WIDE_TOKEN_BYTES + ((unit ^ ((token >> 1) & 3u)) << 4);
}

/// The BF16 A operand of tensor core step `index` of a loaded chunk, decoded exactly as `dense_tile.cuh` does.
template <class Weight> __device__ __forceinline__ void operand(unsigned a[4], const uint4 chunk, unsigned index);

/// BF16 weights: the stored words.
template <> __device__ __forceinline__ void operand<WeightBf16>(unsigned a[4], const uint4 chunk, unsigned) {
  a[0] = chunk.x;
  a[1] = chunk.y;
  a[2] = chunk.z;
  a[3] = chunk.w;
}

/// Int8 weights: two steps per chunk.
template <> __device__ __forceinline__ void operand<WeightInt8>(unsigned a[4], const uint4 chunk, unsigned index) {
  const unsigned first = index == 0 ? chunk.x : chunk.z;
  const unsigned second = index == 0 ? chunk.y : chunk.w;
  a[0] = int8x2_to_bf16x2(first);
  a[1] = int8x2_to_bf16x2(first >> 8);
  a[2] = int8x2_to_bf16x2(second);
  a[3] = int8x2_to_bf16x2(second >> 8);
}

/// The scale of a row of part `part`, 1 for BF16.
__device__ __forceinline__ float row_scale(const DenseWideParams &p, unsigned part, unsigned row) {
  return p.scales == nullptr ? 1.0f : p.scales[part * p.part_scales + row];
}

/// Two BF16 values in one word, `low` first, each rounded as `f32_to_bf16` rounds it.
__device__ __forceinline__ unsigned bf16_pair(float low, float high) { return f32x2_to_bf16x2(low, high); }

/// The two BF16 values of a word, widened.
__device__ __forceinline__ float2 widen_pair(unsigned pair) {
  return float2{bf16_to_f32(static_cast<unsigned short>(pair)), bf16_to_f32(static_cast<unsigned short>(pair >> 16))};
}

// A finish takes the sums of two neighbouring rows, `row` (even) and `row + 1`, for one token, `value[r][part]`, and
// stores what they become. Neighbouring rows are neighbours in memory, so it loads and stores them in pairs. Each
// value goes through the same arithmetic as in the narrow kernel.

/// A plain product, as `dense_product`.
struct Plain {
  static constexpr unsigned PARTS = 1;

  /// Stores the outputs of two rows.
  static __device__ __forceinline__ void store(const DenseWideParams &p, unsigned row, unsigned token,
                                               const float value[2][PARTS]) {
    const unsigned long long at = static_cast<unsigned long long>(token) * p.rows + row;
    const bool pair = row + 1 < p.rows && p.rows % 2 == 0;
    const float first = value[0][0] * row_scale(p, 0, row);
    const float second = row + 1 < p.rows ? value[1][0] * row_scale(p, 0, row + 1) : 0.0f;
    if (p.output_f32 != nullptr) {
      if (pair) {
        *reinterpret_cast<float2 *>(p.output_f32 + at) = float2{first, second};
        return;
      }

      p.output_f32[at] = first;
      if (row + 1 < p.rows) {
        p.output_f32[at + 1] = second;
      }

      return;
    }

    if (pair) {
      *reinterpret_cast<unsigned *>(p.output_bf16 + at) = bf16_pair(first, second);
      return;
    }

    p.output_bf16[at] = f32_to_bf16(first);
    if (row + 1 < p.rows) {
      p.output_bf16[at + 1] = f32_to_bf16(second);
    }
  }
};

/// A hyper-connection's `down` and `inject`, as `store_down` in `hyper.cu`. Its rows are 256 or 260, so both rows of a
/// pair exist and are either values of `a` or injection weights.
struct HyperDown {
  static constexpr unsigned PARTS = 1;

  /// Stores two values of `a`, or two injection weights.
  static __device__ __forceinline__ void store(const DenseWideParams &p, unsigned row, unsigned token,
                                               const float value[2][PARTS]) {
    float raw[2];
#pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
      raw[r] = round_bf16(round_bf16(value[r][0] * row_scale(p, 0, row + r)) * 0.25f);
    }

    if (row < WIDE_RANK) {
      *reinterpret_cast<unsigned *>(p.output_bf16 + static_cast<unsigned long long>(token) * WIDE_RANK + row) =
          bf16_pair(silu(raw[0]), silu(raw[1]));
    } else {
      *reinterpret_cast<unsigned *>(p.extra + token * WIDE_STREAMS + row - WIDE_RANK) =
          bf16_pair(2.0f * round_bf16(sigmoid(raw[0])), 2.0f * round_bf16(sigmoid(raw[1])));
    }
  }
};

/// A hyper-connection's `up`, gate and mean over the streams, as `hyper_up` in `hyper.cu`. The parts are the
/// streams.
struct HyperUp {
  static constexpr unsigned PARTS = WIDE_STREAMS;

  /// Stores two values of the block input.
  static __device__ __forceinline__ void store(const DenseWideParams &p, unsigned row, unsigned token,
                                               const float value[2][PARTS]) {
    const unsigned short *normed = p.extra + static_cast<unsigned long long>(token) * WIDE_STREAM_WIDTH + row;
    float total[2] = {0.0f, 0.0f};
#pragma unroll
    for (unsigned stream = 0; stream < PARTS; ++stream) {
      const float2 pair = widen_pair(*reinterpret_cast<const unsigned *>(normed + stream * WIDE_HIDDEN));
      const float inputs[2] = {pair.x, pair.y};
#pragma unroll
      for (unsigned r = 0; r < 2; ++r) {
        const float gate = round_bf16(sigmoid(round_bf16(value[r][stream] * row_scale(p, stream, row + r))));
        const float gated = round_bf16(gate * inputs[r]);
        total[r] = stream == 0 ? gated : total[r] + gated;
      }
    }

    *reinterpret_cast<unsigned *>(p.output_bf16 + static_cast<unsigned long long>(token) * WIDE_HIDDEN + row) =
        bf16_pair(total[0] * 0.25f, total[1] * 0.25f);
  }
};

/// The shared expert's gate and up and the gated unit, as `gate_up_units` in `moe.cu`. Part 0 is the gate, part 1
/// the up projection; both have 512 rows.
struct Gated {
  static constexpr unsigned PARTS = 2;

  /// Stores two hidden values.
  static __device__ __forceinline__ void store(const DenseWideParams &p, unsigned row, unsigned token,
                                               const float value[2][PARTS]) {
    float hidden[2];
#pragma unroll
    for (unsigned r = 0; r < 2; ++r) {
      const float gate = value[r][0] * row_scale(p, 0, row + r);
      const float up = value[r][1] * row_scale(p, 1, row + r);
      hidden[r] = round_bf16(silu(round_bf16(gate))) * round_bf16(up);
    }

    *reinterpret_cast<unsigned *>(p.output_bf16 + static_cast<unsigned long long>(token) * p.rows + row) =
        bf16_pair(hidden[0], hidden[1]);
  }
};

/// The product. `BM` rows of the block's parts together for `BN` tokens, with warps of 64 rows by 32 tokens.
template <class Weight, class Finish, unsigned BM, unsigned BN>
__device__ __forceinline__ void wide_product(const DenseWideParams &p) {
  constexpr unsigned WARPS_N = BN / WIDE_WARP_TOKENS;
  constexpr unsigned THREADS = BM / WIDE_WARP_ROWS * WARPS_N * GRAVEL_WARP;
  constexpr unsigned MT = WIDE_WARP_ROWS / GRAVEL_TILE_ROWS;
  constexpr unsigned NT = WIDE_WARP_TOKENS / GRAVEL_TILE_COLS;
  constexpr unsigned TILES = BM / GRAVEL_TILE_ROWS;
  constexpr unsigned PARTS = Finish::PARTS;
  constexpr unsigned PART_TILES = TILES / PARTS;
  constexpr unsigned CHUNKS = WIDE_STEP / Weight::COLUMNS;
  constexpr unsigned TILE_BYTES = CHUNKS * DENSE_CHUNK_BYTES;
  constexpr unsigned WEIGHT_BYTES = TILES * TILE_BYTES;
  constexpr unsigned STAGE_BYTES = WEIGHT_BYTES + BN * WIDE_TOKEN_BYTES;
  constexpr unsigned WEIGHT_UNITS = WEIGHT_BYTES / 16;
  constexpr unsigned TOKEN_UNITS = WIDE_TOKEN_BYTES / 16;
  static_assert(MT % PARTS == 0, "a warp holds the same rows of every part");
  static_assert(BN * TOKEN_UNITS % THREADS == 0, "the copies of activations divide evenly");
  extern __shared__ __align__(16) unsigned char staged[];

  const unsigned warp = threadIdx.x / GRAVEL_WARP;
  const unsigned lane = threadIdx.x % GRAVEL_WARP;
  const unsigned g = lane / 4;
  const unsigned x = lane % 4;
  const unsigned warp_m = warp / WARPS_N;
  const unsigned warp_n = warp % WARPS_N;
  const unsigned token_blocks = (p.tokens + BN - 1) / BN;
  const unsigned row_block = blockIdx.x / token_blocks;
  const unsigned first_token = (blockIdx.x % token_blocks) * BN;
  const unsigned weight_tiles = (p.rows + GRAVEL_TILE_ROWS - 1) / GRAVEL_TILE_ROWS;
  const unsigned long long tile_stride =
      static_cast<unsigned long long>(p.cols / Weight::COLUMNS) * DENSE_CHUNK_BYTES;
  const unsigned steps = p.cols / WIDE_STEP;
  const unsigned share_steps = p.share / WIDE_STEP;

  // Starts the copies of one stage into one slot of the ring.
  const auto load = [&](unsigned step, unsigned slot) {
    const unsigned base = shared_address(staged + slot * STAGE_BYTES);
#pragma unroll
    for (unsigned round = 0; round < (WEIGHT_UNITS + THREADS - 1) / THREADS; ++round) {
      const unsigned unit = round * THREADS + threadIdx.x;
      if (WEIGHT_UNITS % THREADS != 0 && unit >= WEIGHT_UNITS) {
        break;
      }

      const unsigned index = unit / (TILE_BYTES / 16);
      const unsigned tile = row_block * PART_TILES + index / PARTS;
      const bool valid = tile < weight_tiles;
      const unsigned char *from = p.weights + (index % PARTS) * p.part_bytes + tile * tile_stride +
                                  step * TILE_BYTES + (unit % (TILE_BYTES / 16)) * 16;
      copy_async(base + unit * 16, valid ? from : p.weights, valid);
    }

#pragma unroll
    for (unsigned round = 0; round < BN * TOKEN_UNITS / THREADS; ++round) {
      const unsigned unit = round * THREADS + threadIdx.x;
      const unsigned token = unit / TOKEN_UNITS;
      const bool valid = first_token + token < p.tokens;
      const unsigned short *from = p.inputs + static_cast<unsigned long long>(first_token + token) * p.cols +
                                   step * WIDE_STEP + (unit % TOKEN_UNITS) * 8;
      copy_async(base + WEIGHT_BYTES + token_offset(token, unit % TOKEN_UNITS), valid ? from : p.inputs, valid);
    }
  };

  Tile part[MT][NT];
  float total[MT][NT][4];
#pragma unroll
  for (unsigned mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (unsigned nt = 0; nt < NT; ++nt) {
      part[mt][nt] = Tile{0, 0, 0, 0};
    }
  }

#pragma unroll
  for (unsigned stage = 0; stage + 1 < WIDE_STAGES; ++stage) {
    if (stage < steps) {
      load(stage, stage);
    }

    commit_copies();
  }

  for (unsigned step = 0; step < steps; ++step) {
    wait_copies<WIDE_STAGES - 2>();
    __syncthreads();
    const unsigned ahead = step + WIDE_STAGES - 1;
    if (ahead < steps) {
      load(ahead, ahead % WIDE_STAGES);
    }

    commit_copies();
    const unsigned char *stage = staged + (step % WIDE_STAGES) * STAGE_BYTES;
#pragma unroll
    for (unsigned k = 0; k < WIDE_STEP / 16; ++k) {
      unsigned a[MT][4];
#pragma unroll
      for (unsigned mt = 0; mt < MT; ++mt) {
        const unsigned index = warp_m * MT + mt;
        const uint4 chunk = *reinterpret_cast<const uint4 *>(stage + index * TILE_BYTES +
                                                             k / Weight::STEPS * DENSE_CHUNK_BYTES + lane * 16);
        operand<Weight>(a[mt], chunk, k % Weight::STEPS);
      }

      unsigned b[NT][2];
#pragma unroll
      for (unsigned nt = 0; nt < NT; ++nt) {
        const unsigned token = warp_n * WIDE_WARP_TOKENS + nt * GRAVEL_TILE_COLS + g;
        const uint2 pair = *reinterpret_cast<const uint2 *>(stage + WEIGHT_BYTES +
                                                            token_offset(token, k * 2 + x / 2) + (x % 2) * 8);
        b[nt][0] = pair.x;
        b[nt][1] = pair.y;
      }

#pragma unroll
      for (unsigned mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (unsigned nt = 0; nt < NT; ++nt) {
          mma_bf16(part[mt][nt], a[mt], b[nt]);
        }
      }
    }

    if ((step + 1) % share_steps == 0) {
      const bool first = step + 1 == share_steps;
#pragma unroll
      for (unsigned mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (unsigned nt = 0; nt < NT; ++nt) {
          const float sums[4] = {acc_to_f32(part[mt][nt].d0), acc_to_f32(part[mt][nt].d1),
                                 acc_to_f32(part[mt][nt].d2), acc_to_f32(part[mt][nt].d3)};
#pragma unroll
          for (unsigned i = 0; i < 4; ++i) {
            total[mt][nt][i] = first ? sums[i] : total[mt][nt][i] + sums[i];
          }

          part[mt][nt] = Tile{0, 0, 0, 0};
        }
      }
    }
  }

  wait_copies<0>();
#pragma unroll
  for (unsigned mt = 0; mt < MT; mt += PARTS) {
    const unsigned tile = row_block * PART_TILES + (warp_m * MT + mt) / PARTS;
#pragma unroll
    for (unsigned nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (unsigned column = 0; column < 2; ++column) {
        // Accumulators 0 and 1 are row 2g, 2 and 3 row 2g + 1, each for tokens 2x and 2x + 1.
        const unsigned row = tile * GRAVEL_TILE_ROWS + g * 2;
        const unsigned token = first_token + warp_n * WIDE_WARP_TOKENS + nt * GRAVEL_TILE_COLS + x * 2 + column;
        if (row >= p.rows || token >= p.tokens) {
          continue;
        }

        float value[2][PARTS];
#pragma unroll
        for (unsigned q = 0; q < PARTS; ++q) {
          value[0][q] = total[mt + q][nt][column];
          value[1][q] = total[mt + q][nt][2 + column];
        }

        Finish::store(p, row, token, value);
      }
    }
  }
}

/// Warps of a split block, each summing another chain of columns.
#define SPLIT_WARPS 8
/// Tensor core steps whose loads a split warp issues together.
#define SPLIT_AHEAD 4

/// The product for weights with few rows and many columns, one part only: a block computes 64 rows for 32 tokens,
/// and each of its warps sums a different chain of `share` columns, loading straight from memory. After each round
/// of chains the block adds them to its totals in chain order, through shared memory, so the bits are those of
/// `wide_product`.
template <class Weight, class Finish>
__device__ __forceinline__ void split_product(const DenseWideParams &p) {
  constexpr unsigned MT = WIDE_WARP_ROWS / GRAVEL_TILE_ROWS;
  constexpr unsigned NT = WIDE_WARP_TOKENS / GRAVEL_TILE_COLS;
  constexpr unsigned VALUES = MT * NT * 4 * GRAVEL_WARP;
  constexpr unsigned THREADS = SPLIT_WARPS * GRAVEL_WARP;
  constexpr unsigned OWN = VALUES / THREADS;
  static_assert(Finish::PARTS == 1, "a split block holds one part");
  static_assert(SPLIT_AHEAD % Weight::STEPS == 0, "whole chunks are loaded together");
  // [SPLIT_WARPS][MT][NT][4][32]: each warp's chain sums, by accumulator and lane.
  extern __shared__ float chains[];

  const unsigned warp = threadIdx.x / GRAVEL_WARP;
  const unsigned lane = threadIdx.x % GRAVEL_WARP;
  const unsigned g = lane / 4;
  const unsigned x = lane % 4;
  const unsigned token_blocks = (p.tokens + WIDE_WARP_TOKENS - 1) / WIDE_WARP_TOKENS;
  const unsigned row_block = blockIdx.x / token_blocks;
  const unsigned first_token = (blockIdx.x % token_blocks) * WIDE_WARP_TOKENS;
  const unsigned weight_tiles = (p.rows + GRAVEL_TILE_ROWS - 1) / GRAVEL_TILE_ROWS;
  const unsigned long long tile_stride =
      static_cast<unsigned long long>(p.cols / Weight::COLUMNS) * DENSE_CHUNK_BYTES;
  const unsigned shares = p.cols / p.share;
  float own[OWN];

  for (unsigned round = 0; round * SPLIT_WARPS < shares; ++round) {
    const unsigned share = round * SPLIT_WARPS + warp;
    Tile part[MT][NT];
#pragma unroll
    for (unsigned mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (unsigned nt = 0; nt < NT; ++nt) {
        part[mt][nt] = Tile{0, 0, 0, 0};
      }
    }

    for (unsigned step = 0; share < shares && step < p.share / 16; step += SPLIT_AHEAD) {
      const unsigned column = share * p.share + step * 16;
      uint4 chunk[MT][SPLIT_AHEAD / Weight::STEPS];
      uint2 b[NT][SPLIT_AHEAD];
#pragma unroll
      for (unsigned mt = 0; mt < MT; ++mt) {
        const unsigned tile = row_block * MT + mt;
        const unsigned char *from =
            p.weights + tile * tile_stride + column / Weight::COLUMNS * DENSE_CHUNK_BYTES + lane * 16;
#pragma unroll
        for (unsigned c = 0; c < SPLIT_AHEAD / Weight::STEPS; ++c) {
          chunk[mt][c] = tile < weight_tiles ? *reinterpret_cast<const uint4 *>(from + c * DENSE_CHUNK_BYTES)
                                             : uint4{0, 0, 0, 0};
        }
      }

#pragma unroll
      for (unsigned nt = 0; nt < NT; ++nt) {
        const unsigned token = first_token + nt * GRAVEL_TILE_COLS + g;
        const unsigned short *from = p.inputs + static_cast<unsigned long long>(token) * p.cols + column + x * 4;
#pragma unroll
        for (unsigned k = 0; k < SPLIT_AHEAD; ++k) {
          b[nt][k] = token < p.tokens ? *reinterpret_cast<const uint2 *>(from + k * 16) : uint2{0, 0};
        }
      }

#pragma unroll
      for (unsigned k = 0; k < SPLIT_AHEAD; ++k) {
#pragma unroll
        for (unsigned mt = 0; mt < MT; ++mt) {
          if (row_block * MT + mt >= weight_tiles) {
            continue;
          }

          unsigned a[4];
          operand<Weight>(a, chunk[mt][k / Weight::STEPS], k % Weight::STEPS);
#pragma unroll
          for (unsigned nt = 0; nt < NT; ++nt) {
            const unsigned lanes[2] = {b[nt][k].x, b[nt][k].y};
            mma_bf16(part[mt][nt], a, lanes);
          }
        }
      }
    }

#pragma unroll
    for (unsigned mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (unsigned nt = 0; nt < NT; ++nt) {
        float *to = chains + (((warp * MT + mt) * NT + nt) * 4) * GRAVEL_WARP + lane;
        to[0 * GRAVEL_WARP] = acc_to_f32(part[mt][nt].d0);
        to[1 * GRAVEL_WARP] = acc_to_f32(part[mt][nt].d1);
        to[2 * GRAVEL_WARP] = acc_to_f32(part[mt][nt].d2);
        to[3 * GRAVEL_WARP] = acc_to_f32(part[mt][nt].d3);
      }
    }

    __syncthreads();
#pragma unroll
    for (unsigned j = 0; j < OWN; ++j) {
      const unsigned at = j * THREADS + threadIdx.x;
      for (unsigned k = 0; k < SPLIT_WARPS && round * SPLIT_WARPS + k < shares; ++k) {
        const float sum = chains[k * VALUES + at];
        own[j] = round == 0 && k == 0 ? sum : own[j] + sum;
      }
    }

    __syncthreads();
  }

#pragma unroll
  for (unsigned j = 0; j < OWN; ++j) {
    chains[j * THREADS + threadIdx.x] = own[j];
  }

  __syncthreads();
  // Each warp finishes MT * NT / SPLIT_WARPS of the 16 tiles of 16 rows by 8 tokens.
#pragma unroll
  for (unsigned index = warp; index < MT * NT; index += SPLIT_WARPS) {
    const unsigned mt = index / NT;
    const unsigned nt = index % NT;
    const unsigned row = (row_block * MT + mt) * GRAVEL_TILE_ROWS + g * 2;
    const float *from = chains + (index * 4) * GRAVEL_WARP + lane;
#pragma unroll
    for (unsigned column = 0; column < 2; ++column) {
      const unsigned token = first_token + nt * GRAVEL_TILE_COLS + x * 2 + column;
      if (row >= p.rows || token >= p.tokens) {
        continue;
      }

      const float value[2][1] = {{from[column * GRAVEL_WARP]}, {from[(2 + column) * GRAVEL_WARP]}};
      Finish::store(p, row, token, value);
    }
  }
}

/// `down` and `inject` of a hyper-connection read on split blocks.
extern "C" __global__ void __launch_bounds__(SPLIT_WARPS * GRAVEL_WARP, 1)
    dense_wide_bf16_hyper_down_split(DenseWideParams p) {
  split_product<WeightBf16, HyperDown>(p);
}

/// The same in int8.
extern "C" __global__ void __launch_bounds__(SPLIT_WARPS * GRAVEL_WARP, 1)
    dense_wide_int8_hyper_down_split(DenseWideParams p) {
  split_product<WeightInt8, HyperDown>(p);
}

/// Defines the kernel of one weight format, finish and block shape.
#define WIDE_KERNEL(FORMAT, WEIGHT, NAME, FINISH, BM, BN)                                                            \
  extern "C" __global__ void __launch_bounds__(BM / WIDE_WARP_ROWS * BN / WIDE_WARP_TOKENS * GRAVEL_WARP, 1)        \
      dense_wide_##FORMAT##_##NAME##_##BM##x##BN(DenseWideParams p) {                                               \
    wide_product<WEIGHT, FINISH, BM, BN>(p);                                                                       \
  }

/// The block shapes of one weight format and finish.
#define WIDE_SHAPES(FORMAT, WEIGHT, NAME, FINISH)                                                                    \
  WIDE_KERNEL(FORMAT, WEIGHT, NAME, FINISH, 64, 64)                                                                \
  WIDE_KERNEL(FORMAT, WEIGHT, NAME, FINISH, 64, 128)                                                               \
  WIDE_KERNEL(FORMAT, WEIGHT, NAME, FINISH, 128, 64)                                                               \
  WIDE_KERNEL(FORMAT, WEIGHT, NAME, FINISH, 128, 128)                                                              \
  WIDE_KERNEL(FORMAT, WEIGHT, NAME, FINISH, 64, 256)                                                               \
  WIDE_KERNEL(FORMAT, WEIGHT, NAME, FINISH, 256, 64)

WIDE_SHAPES(bf16, WeightBf16, plain, Plain)
WIDE_SHAPES(int8, WeightInt8, plain, Plain)
WIDE_SHAPES(bf16, WeightBf16, hyper_down, HyperDown)
WIDE_SHAPES(int8, WeightInt8, hyper_down, HyperDown)
WIDE_SHAPES(bf16, WeightBf16, hyper_up, HyperUp)
WIDE_SHAPES(int8, WeightInt8, hyper_up, HyperUp)
WIDE_SHAPES(bf16, WeightBf16, gated, Gated)
WIDE_SHAPES(int8, WeightInt8, gated, Gated)
