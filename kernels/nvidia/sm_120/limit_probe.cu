// Measurement kernels for finding what limits the rate of cold experts. Not used by the engine.
#include "gravel_params.h"
#include "expert_loaders.cuh"

/// Full computation.
#define MODE_FULL 0
/// All loads (and decoding on the E2M1 path), no mma.
#define MODE_LOAD 1
/// Registers loaded once, then mma every step.
#define MODE_MMA 2
/// E2M1 only: all loads, no decoding, no mma.
#define MODE_RAW 3

/// Folds registers into an accumulator so loads cannot be removed.
__device__ __forceinline__ void fold(Tile &c, const unsigned a[4], const unsigned b[2]) {
  c.d0 ^= a[0] ^ b[0];
  c.d1 ^= a[1] ^ b[1];
  c.d2 ^= a[2];
  c.d3 ^= a[3];
}

/// Stores a tile where the result cannot be discarded.
__device__ __forceinline__ void keep(unsigned *sink, const Tile &c) {
  sink[0] = c.d0 ^ c.d1 ^ c.d2 ^ c.d3;
}

/// Gate and up of one tile on the decode path, in one measurement mode.
template <int Mode> __device__ __forceinline__ void e2m1_variant(const ProbeParams &p) {
  const unsigned t = threadIdx.x;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned r0 = blockIdx.x * GRAVEL_TILE_ROWS + g * 2;
  const unsigned short *input =
      reinterpret_cast<const unsigned short *>(p.inputs) + g * GRAVEL_EXPERT_INPUT + x * 4;
  Tile gate{0, 0, 0, 0};
  Tile up{0, 0, 0, 0};
  unsigned a_gate[4], a_up[4], b[2];
  for (unsigned step = 0; step < GRAVEL_EXPERT_INPUT / 16; ++step) {
    if (Mode != MODE_MMA || step == 0) {
      const unsigned long long pair =
          *reinterpret_cast<const unsigned long long *>(input + step * 16);
      b[0] = static_cast<unsigned>(pair);
      b[1] = static_cast<unsigned>(pair >> 32);
      if constexpr (Mode == MODE_RAW) {
        const unsigned offset = step * 8 + x * 2;
        const unsigned s = (r0 * GRAVEL_GATE_SCALE_BYTES + step);
        a_gate[0] = *reinterpret_cast<const unsigned short *>(p.gate_codes + r0 * GRAVEL_GATE_ROW_BYTES + offset);
        a_gate[1] = *reinterpret_cast<const unsigned short *>(p.gate_codes + (r0 + 1) * GRAVEL_GATE_ROW_BYTES + offset);
        a_gate[2] = p.gate_scales[s];
        a_gate[3] = p.gate_scales[s + GRAVEL_GATE_SCALE_BYTES];
        a_up[0] = *reinterpret_cast<const unsigned short *>(p.up_codes + r0 * GRAVEL_GATE_ROW_BYTES + offset);
        a_up[1] = *reinterpret_cast<const unsigned short *>(p.up_codes + (r0 + 1) * GRAVEL_GATE_ROW_BYTES + offset);
        a_up[2] = p.up_scales[s];
        a_up[3] = p.up_scales[s + GRAVEL_GATE_SCALE_BYTES];
      } else {
        load_decoded(a_gate, p.gate_codes, p.gate_scales, GRAVEL_GATE_ROW_BYTES,
                     GRAVEL_GATE_SCALE_BYTES, r0, step, x);
        load_decoded(a_up, p.up_codes, p.up_scales, GRAVEL_GATE_ROW_BYTES, GRAVEL_GATE_SCALE_BYTES,
                     r0, step, x);
      }
    }

    if constexpr (Mode == MODE_FULL || Mode == MODE_MMA) {
      mma_f16(gate, a_gate, b);
      mma_f16(up, a_up, b);
    } else {
      fold(gate, a_gate, b);
      fold(up, a_up, b);
    }
  }

  keep(p.sink + blockIdx.x * GRAVEL_TILE_ROWS * 4 + t, gate);
  keep(p.sink + blockIdx.x * GRAVEL_TILE_ROWS * 4 + t + 32, up);
}

/// Gate and up of one tile on the FP4 path, in one measurement mode.
template <int Mode> __device__ __forceinline__ void fp4_variant(const ProbeParams &p) {
  const unsigned t = threadIdx.x;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned r0 = blockIdx.x * GRAVEL_TILE_ROWS + g * 2;
  const unsigned stride = GRAVEL_EXPERT_INPUT / 2;
  const unsigned scale_stride = GRAVEL_EXPERT_INPUT / 16;
  const unsigned char *input = reinterpret_cast<const unsigned char *>(p.inputs) + g * stride + x * 4;
  const unsigned char *input_scale = p.input_scales + g * scale_stride;
  Tile gate{0, 0, 0, 0};
  Tile up{0, 0, 0, 0};
  unsigned a_gate[4], a_up[4], b[2], s_gate = 0, s_up = 0, s_b = 0;
  for (unsigned step = 0; step < GRAVEL_EXPERT_INPUT / 64; ++step) {
    if (Mode != MODE_MMA || step == 0) {
      b[0] = *reinterpret_cast<const unsigned *>(input + step * 32);
      b[1] = *reinterpret_cast<const unsigned *>(input + step * 32 + 16);
      s_b = *reinterpret_cast<const unsigned *>(input_scale + step * 4);
      s_gate = load_fp4(a_gate, p.gate_codes, p.gate_scales, GRAVEL_GATE_ROW_BYTES,
                        GRAVEL_GATE_SCALE_BYTES, r0, step, x);
      s_up = load_fp4(a_up, p.up_codes, p.up_scales, GRAVEL_GATE_ROW_BYTES, GRAVEL_GATE_SCALE_BYTES,
                      r0, step, x);
    }

    if constexpr (Mode == MODE_FULL || Mode == MODE_MMA) {
      mma_fp4(gate, a_gate, b, s_gate, s_b);
      mma_fp4(up, a_up, b, s_up, s_b);
    } else {
      fold(gate, a_gate, b);
      fold(up, a_up, b);
      gate.d0 ^= s_gate ^ s_b;
      up.d0 ^= s_up;
    }
  }

  keep(p.sink + blockIdx.x * GRAVEL_TILE_ROWS * 4 + t, gate);
  keep(p.sink + blockIdx.x * GRAVEL_TILE_ROWS * 4 + t + 32, up);
}

/// Decode path, complete.
extern "C" __global__ void probe_e2m1_full(ProbeParams p) { e2m1_variant<MODE_FULL>(p); }
/// Decode path, loads and decoding only.
extern "C" __global__ void probe_e2m1_load(ProbeParams p) { e2m1_variant<MODE_LOAD>(p); }
/// Decode path, mma on fixed registers.
extern "C" __global__ void probe_e2m1_mma(ProbeParams p) { e2m1_variant<MODE_MMA>(p); }
/// Decode path, raw loads only.
extern "C" __global__ void probe_e2m1_raw(ProbeParams p) { e2m1_variant<MODE_RAW>(p); }
/// FP4 path, complete.
extern "C" __global__ void probe_fp4_full(ProbeParams p) { fp4_variant<MODE_FULL>(p); }
/// FP4 path, loads only.
extern "C" __global__ void probe_fp4_load(ProbeParams p) { fp4_variant<MODE_LOAD>(p); }
/// FP4 path, mma on fixed registers.
extern "C" __global__ void probe_fp4_mma(ProbeParams p) { fp4_variant<MODE_MMA>(p); }

/// Reads device memory: thread t of block b reads at b * span + (i * threads + t) * stride, wrapping
/// inside the block's span, a power of two. The access width is 4, 8 or 16 bytes.
extern "C" __global__ void dram_read(DramReadParams p) {
  const unsigned long long start = static_cast<unsigned long long>(blockIdx.x) * p.span;
  const unsigned long long threads = blockDim.x;
  unsigned sum = 0;
  for (unsigned i = 0; i < p.iterations; ++i) {
    const unsigned long long offset = ((i * threads + threadIdx.x) * p.stride) & (p.span - 1);
    const unsigned char *at = reinterpret_cast<const unsigned char *>(p.base) + start + offset;
    switch (p.access_bytes) {
    case 4:
      sum ^= *reinterpret_cast<const unsigned *>(at);
      break;
    case 8: {
      const unsigned long long value = *reinterpret_cast<const unsigned long long *>(at);
      sum ^= static_cast<unsigned>(value) ^ static_cast<unsigned>(value >> 32);
      break;
    }
    default: {
      unsigned a, b, c, d;
      asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                   : "l"(at));
      sum ^= a ^ b ^ c ^ d;
      break;
    }
    }
  }

  p.sink[blockIdx.x * threads + threadIdx.x] = sum;
}

/// Follows a chain of 64-bit offsets from offset 0, one thread, one load at a time.
extern "C" __global__ void pointer_chase(ChaseParams p) {
  unsigned long long at = 0;
  const unsigned char *base = reinterpret_cast<const unsigned char *>(p.base);
  for (unsigned i = 0; i < p.hops; ++i) {
    at = *reinterpret_cast<const volatile unsigned long long *>(base + at);
  }

  *p.sink = at;
}

/// Touches one word of each 128-byte line of a range, to pull it into the L2. Each block covers
/// blockDim * 128 bytes.
extern "C" __global__ void touch_lines(TouchParams p) {
  const unsigned long long line =
      static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const unsigned value = *reinterpret_cast<const unsigned *>(
      reinterpret_cast<const unsigned char *>(p.base) + line * p.stride);
  if (value == 0x12345678u) {
    *p.sink = value;
  }
}

// ---------------------------------------------------------------------------------------------
// Group kernels over a table of experts, gate and up only, by weight layout and load mechanism.
// In the tiled layouts one thread's whole share of a step is contiguous, so it takes one load.
//
// E2M1 tiled: [32 tiles][128 steps]{ u32 codes[32 threads]; u8 scales[16 rows]; } = 144 B a step.
// FP4 tiled:  [32 tiles][32 steps]{ u32 codes[32 threads][4]; u32 scales[16 rows]; } = 576 B a step.

/// Bytes of one step of the E2M1 tiled layout.
#define E2M1_STEP_BYTES 144
/// Bytes of one step of the FP4 tiled layout.
#define FP4_STEP_BYTES 576
/// Steps in flight in the prefetching kernels.
#define RING 4

/// Which tile of which expert this block computes.
struct Slot {
  /// The expert.
  LayoutEntry entry;
  /// The row tile.
  unsigned tile;
};

/// Reads this block's table entry once.
__device__ __forceinline__ Slot slot_of(const LayoutParams &p) {
  return Slot{p.table[blockIdx.x / 32], blockIdx.x % 32};
}

/// Loads a 64-bit activation pair for the E2M1 path.
__device__ __forceinline__ void load_b_e2m1(unsigned b[2], const void *inputs, unsigned step) {
  const unsigned t = threadIdx.x;
  const unsigned short *input =
      reinterpret_cast<const unsigned short *>(inputs) + (t / 4) * GRAVEL_EXPERT_INPUT + (t % 4) * 4;
  const unsigned long long pair = *reinterpret_cast<const unsigned long long *>(input + step * 16);
  b[0] = static_cast<unsigned>(pair);
  b[1] = static_cast<unsigned>(pair >> 32);
}

/// Row-major weights, today's loads, E2M1.
extern "C" __global__ void group_e2m1_rows(LayoutParams p) {
  const Slot slot = slot_of(p);
  const unsigned t = threadIdx.x;
  const unsigned r0 = slot.tile * GRAVEL_TILE_ROWS + (t / 4) * 2;
  Tile gate{0, 0, 0, 0}, up{0, 0, 0, 0};
  for (unsigned step = 0; step < 128; ++step) {
    unsigned a[4], b[2];
    load_b_e2m1(b, p.inputs, step);
    load_decoded(a, slot.entry.gate, slot.entry.gate_scales, GRAVEL_GATE_ROW_BYTES,
                 GRAVEL_GATE_SCALE_BYTES, r0, step, t % 4);
    mma_f16(gate, a, b);
    load_decoded(a, slot.entry.up, slot.entry.up_scales, GRAVEL_GATE_ROW_BYTES,
                 GRAVEL_GATE_SCALE_BYTES, r0, step, t % 4);
    mma_f16(up, a, b);
  }

  keep(p.sink + t, gate);
  keep(p.sink + t + 32, up);
}

/// Tiled weights with one global load per matrix per thread, E2M1.
extern "C" __global__ void group_e2m1_tiled(LayoutParams p) {
  const Slot slot = slot_of(p);
  const unsigned t = threadIdx.x;
  const unsigned tile_bytes = slot.tile * 128 * E2M1_STEP_BYTES;
  const unsigned char *gate_base = slot.entry.gate + tile_bytes;
  const unsigned char *up_base = slot.entry.up + tile_bytes;
  Tile gate{0, 0, 0, 0}, up{0, 0, 0, 0};
  for (unsigned step = 0; step < 128; ++step) {
    unsigned a[4], b[2];
    load_b_e2m1(b, p.inputs, step);
    const unsigned char *g = gate_base + step * E2M1_STEP_BYTES;
    const unsigned char *u = up_base + step * E2M1_STEP_BYTES;
    decode_tiled(a, *reinterpret_cast<const unsigned *>(g + t * 4),
                 *reinterpret_cast<const unsigned short *>(g + 128 + (t / 4) * 2));
    mma_f16(gate, a, b);
    decode_tiled(a, *reinterpret_cast<const unsigned *>(u + t * 4),
                 *reinterpret_cast<const unsigned short *>(u + 128 + (t / 4) * 2));
    mma_f16(up, a, b);
  }

  keep(p.sink + t, gate);
  keep(p.sink + t + 32, up);
}

/// Dynamic shared memory of the prefetching kernels.
extern __shared__ __align__(16) unsigned char shared_bytes[];

/// Starts an asynchronous copy of `bytes` from global to shared memory.
template <int Bytes>
__device__ __forceinline__ void copy_async(void *to, const void *from) {
  const unsigned shared_address = __cvta_generic_to_shared(to);
  if constexpr (Bytes == 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], %2;"
                 :
                 : "r"(shared_address), "l"(from), "n"(Bytes)
                 : "memory");
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;"
                 :
                 : "r"(shared_address), "l"(from), "n"(Bytes)
                 : "memory");
  }
}

/// Closes a group of asynchronous copies.
__device__ __forceinline__ void copy_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

/// Waits until at most `Pending` committed groups remain in flight.
template <int Pending> __device__ __forceinline__ void copy_wait() {
  asm volatile("cp.async.wait_group %0;" : : "n"(Pending) : "memory");
}

/// Tiled weights copied ahead into shared memory by each thread, E2M1. Up to RING - 1 steps of loads
/// are outstanding while the tensor core works, so a miss stalls the warp only when it runs dry.
extern "C" __global__ void group_e2m1_ring(LayoutParams p) {
  const Slot slot = slot_of(p);
  const unsigned t = threadIdx.x;
  const unsigned tile_bytes = slot.tile * 128 * E2M1_STEP_BYTES;
  const unsigned char *gate_base = slot.entry.gate + tile_bytes;
  const unsigned char *up_base = slot.entry.up + tile_bytes;
  const unsigned slot_bytes = 2 * E2M1_STEP_BYTES + 64 + 16;
  const auto issue = [&](unsigned step) {
    unsigned char *shared_slot = shared_bytes + (step % RING) * slot_bytes;
    const unsigned char *g = gate_base + step * E2M1_STEP_BYTES;
    const unsigned char *u = up_base + step * E2M1_STEP_BYTES;
    copy_async<4>(shared_slot + t * 4, g + t * 4);
    copy_async<4>(shared_slot + E2M1_STEP_BYTES + t * 4, u + t * 4);
    if (t < 4) {
      copy_async<4>(shared_slot + 128 + t * 4, g + 128 + t * 4);
      copy_async<4>(shared_slot + E2M1_STEP_BYTES + 128 + t * 4, u + 128 + t * 4);
    }

    copy_commit();
  };
  for (unsigned step = 0; step < RING - 1; ++step) {
    issue(step);
  }

  Tile gate{0, 0, 0, 0}, up{0, 0, 0, 0};
  for (unsigned step = 0; step < 128; ++step) {
    copy_wait<RING - 2>();
    unsigned char *shared_slot = shared_bytes + (step % RING) * slot_bytes;
    unsigned a[4], b[2];
    load_b_e2m1(b, p.inputs, step);
    decode_tiled(a, *reinterpret_cast<const unsigned *>(shared_slot + t * 4),
                 *reinterpret_cast<const unsigned short *>(shared_slot + 128 + (t / 4) * 2));
    mma_f16(gate, a, b);
    decode_tiled(a, *reinterpret_cast<const unsigned *>(shared_slot + E2M1_STEP_BYTES + t * 4),
                 *reinterpret_cast<const unsigned short *>(shared_slot + E2M1_STEP_BYTES + 128 + (t / 4) * 2));
    mma_f16(up, a, b);
    if (step + RING - 1 < 128) {
      issue(step + RING - 1);
    }
  }

  keep(p.sink + t, gate);
  keep(p.sink + t + 32, up);
}

/// Loads activations for the FP4 path.
__device__ __forceinline__ unsigned load_b_fp4(unsigned b[2], const LayoutParams &p, unsigned step) {
  const unsigned t = threadIdx.x;
  const unsigned char *input =
      reinterpret_cast<const unsigned char *>(p.inputs) + (t / 4) * 1024 + (t % 4) * 4 + step * 32;
  b[0] = *reinterpret_cast<const unsigned *>(input);
  b[1] = *reinterpret_cast<const unsigned *>(input + 16);
  return *reinterpret_cast<const unsigned *>(p.input_scales + (t / 4) * 128 + step * 4);
}

/// Loads 16 contiguous bytes in one instruction.
__device__ __forceinline__ void load_v4(unsigned a[4], const void *from) {
  asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "l"(from));
}

/// Row-major weights, today's loads, FP4.
extern "C" __global__ void group_fp4_rows(LayoutParams p) {
  const Slot slot = slot_of(p);
  const unsigned t = threadIdx.x;
  const unsigned r0 = slot.tile * GRAVEL_TILE_ROWS + (t / 4) * 2;
  Tile gate{0, 0, 0, 0}, up{0, 0, 0, 0};
  for (unsigned step = 0; step < 32; ++step) {
    unsigned a[4], b[2];
    const unsigned s_b = load_b_fp4(b, p, step);
    unsigned scale = load_fp4(a, slot.entry.gate, slot.entry.gate_scales, GRAVEL_GATE_ROW_BYTES,
                              GRAVEL_GATE_SCALE_BYTES, r0, step, t % 4);
    mma_fp4(gate, a, b, scale, s_b);
    scale = load_fp4(a, slot.entry.up, slot.entry.up_scales, GRAVEL_GATE_ROW_BYTES,
                     GRAVEL_GATE_SCALE_BYTES, r0, step, t % 4);
    mma_fp4(up, a, b, scale, s_b);
  }

  keep(p.sink + t, gate);
  keep(p.sink + t + 32, up);
}

/// Tiled weights with one 16-byte global load per matrix per thread, FP4.
extern "C" __global__ void group_fp4_tiled(LayoutParams p) {
  const Slot slot = slot_of(p);
  const unsigned t = threadIdx.x;
  const unsigned tile_bytes = slot.tile * 32 * FP4_STEP_BYTES;
  const unsigned char *gate_base = slot.entry.gate + tile_bytes;
  const unsigned char *up_base = slot.entry.up + tile_bytes;
  const unsigned row = (t / 4) * 2 + (t % 4 & 1);
  Tile gate{0, 0, 0, 0}, up{0, 0, 0, 0};
  for (unsigned step = 0; step < 32; ++step) {
    unsigned a[4], b[2];
    const unsigned s_b = load_b_fp4(b, p, step);
    const unsigned char *g = gate_base + step * FP4_STEP_BYTES;
    const unsigned char *u = up_base + step * FP4_STEP_BYTES;
    load_v4(a, g + t * 16);
    mma_fp4(gate, a, b, *reinterpret_cast<const unsigned *>(g + 512 + row * 4), s_b);
    load_v4(a, u + t * 16);
    mma_fp4(up, a, b, *reinterpret_cast<const unsigned *>(u + 512 + row * 4), s_b);
  }

  keep(p.sink + t, gate);
  keep(p.sink + t + 32, up);
}

/// Tiled weights copied ahead into shared memory by each thread, FP4.
extern "C" __global__ void group_fp4_ring(LayoutParams p) {
  const Slot slot = slot_of(p);
  const unsigned t = threadIdx.x;
  const unsigned tile_bytes = slot.tile * 32 * FP4_STEP_BYTES;
  const unsigned char *gate_base = slot.entry.gate + tile_bytes;
  const unsigned char *up_base = slot.entry.up + tile_bytes;
  const unsigned row = (t / 4) * 2 + (t % 4 & 1);
  const unsigned slot_bytes = 2 * FP4_STEP_BYTES;
  const auto issue = [&](unsigned step) {
    unsigned char *shared_slot = shared_bytes + (step % RING) * slot_bytes;
    const unsigned char *g = gate_base + step * FP4_STEP_BYTES;
    const unsigned char *u = up_base + step * FP4_STEP_BYTES;
    copy_async<16>(shared_slot + t * 16, g + t * 16);
    copy_async<16>(shared_slot + FP4_STEP_BYTES + t * 16, u + t * 16);
    if (t % 4 < 2) {
      copy_async<4>(shared_slot + 512 + row * 4, g + 512 + row * 4);
      copy_async<4>(shared_slot + FP4_STEP_BYTES + 512 + row * 4, u + 512 + row * 4);
    }

    copy_commit();
  };
  for (unsigned step = 0; step < RING - 1; ++step) {
    issue(step);
  }

  Tile gate{0, 0, 0, 0}, up{0, 0, 0, 0};
  for (unsigned step = 0; step < 32; ++step) {
    copy_wait<RING - 2>();
    unsigned char *shared_slot = shared_bytes + (step % RING) * slot_bytes;
    unsigned a[4], b[2];
    const unsigned s_b = load_b_fp4(b, p, step);
    const unsigned *g = reinterpret_cast<const unsigned *>(shared_slot + t * 16);
    a[0] = g[0];
    a[1] = g[1];
    a[2] = g[2];
    a[3] = g[3];
    mma_fp4(gate, a, b, *reinterpret_cast<const unsigned *>(shared_slot + 512 + row * 4), s_b);
    const unsigned *u = reinterpret_cast<const unsigned *>(shared_slot + FP4_STEP_BYTES + t * 16);
    a[0] = u[0];
    a[1] = u[1];
    a[2] = u[2];
    a[3] = u[3];
    mma_fp4(up, a, b,
            *reinterpret_cast<const unsigned *>(shared_slot + FP4_STEP_BYTES + 512 + row * 4), s_b);
    if (step + RING - 1 < 32) {
      issue(step + RING - 1);
    }
  }

  keep(p.sink + t, gate);
  keep(p.sink + t + 32, up);
}

/// The mbarriers at the end of the shared block of the TMA kernel, one per ring slot.
#define TMA_BARRIERS(slot_bytes) (shared_bytes + RING * (slot_bytes))

/// Tiled weights fetched by TMA: thread 0 starts one bulk copy of each matrix's 576-byte step into
/// shared memory and every thread waits on the slot's mbarrier.
extern "C" __global__ void group_fp4_tma(LayoutParams p) {
  const Slot slot = slot_of(p);
  const unsigned t = threadIdx.x;
  const unsigned tile_bytes = slot.tile * 32 * FP4_STEP_BYTES;
  const unsigned char *gate_base = slot.entry.gate + tile_bytes;
  const unsigned char *up_base = slot.entry.up + tile_bytes;
  const unsigned row = (t / 4) * 2 + (t % 4 & 1);
  const unsigned slot_bytes = 2 * FP4_STEP_BYTES;
  unsigned long long *barriers =
      reinterpret_cast<unsigned long long *>(TMA_BARRIERS(slot_bytes));
  if (t == 0) {
    for (unsigned i = 0; i < RING; ++i) {
      const unsigned bar = __cvta_generic_to_shared(barriers + i);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(bar) : "memory");
    }
  }

  asm volatile("bar.sync 0;" ::: "memory");
  const auto issue = [&](unsigned step) {
    if (t != 0) {
      return;
    }

    unsigned char *shared_slot = shared_bytes + (step % RING) * slot_bytes;
    const unsigned bar = __cvta_generic_to_shared(barriers + step % RING);
    const unsigned to_gate = __cvta_generic_to_shared(shared_slot);
    const unsigned to_up = __cvta_generic_to_shared(shared_slot + FP4_STEP_BYTES);
    const unsigned char *g = gate_base + step * FP4_STEP_BYTES;
    const unsigned char *u = up_base + step * FP4_STEP_BYTES;
    asm volatile("{ .reg .b64 __$ignored; mbarrier.arrive.expect_tx.shared::cta.b64 __$ignored, [%0], %1; }"
                 :
                 : "r"(bar), "n"(2 * FP4_STEP_BYTES)
                 : "memory");
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :
                 : "r"(to_gate), "l"(g), "n"(FP4_STEP_BYTES), "r"(bar)
                 : "memory");
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :
                 : "r"(to_up), "l"(u), "n"(FP4_STEP_BYTES), "r"(bar)
                 : "memory");
  };
  const auto wait = [&](unsigned step) {
    const unsigned bar = __cvta_generic_to_shared(barriers + step % RING);
    const unsigned parity = (step / RING) & 1;
    unsigned done = 0;
    while (done == 0) {
      asm volatile("{ .reg .pred __$ready; mbarrier.try_wait.parity.shared::cta.b64 __$ready, [%1], %2; "
                   "selp.u32 %0, 1, 0, __$ready; }"
                   : "=r"(done)
                   : "r"(bar), "r"(parity)
                   : "memory");
    }
  };
  for (unsigned step = 0; step < RING - 1; ++step) {
    issue(step);
  }

  Tile gate{0, 0, 0, 0}, up{0, 0, 0, 0};
  for (unsigned step = 0; step < 32; ++step) {
    wait(step);
    unsigned char *shared_slot = shared_bytes + (step % RING) * slot_bytes;
    unsigned a[4], b[2];
    const unsigned s_b = load_b_fp4(b, p, step);
    const unsigned *g = reinterpret_cast<const unsigned *>(shared_slot + t * 16);
    a[0] = g[0];
    a[1] = g[1];
    a[2] = g[2];
    a[3] = g[3];
    mma_fp4(gate, a, b, *reinterpret_cast<const unsigned *>(shared_slot + 512 + row * 4), s_b);
    const unsigned *u = reinterpret_cast<const unsigned *>(shared_slot + FP4_STEP_BYTES + t * 16);
    a[0] = u[0];
    a[1] = u[1];
    a[2] = u[2];
    a[3] = u[3];
    mma_fp4(up, a, b,
            *reinterpret_cast<const unsigned *>(shared_slot + FP4_STEP_BYTES + 512 + row * 4), s_b);
    asm volatile("bar.sync 0;" ::: "memory");
    if (step + RING - 1 < 32) {
      issue(step + RING - 1);
    }
  }

  keep(p.sink + t, gate);
  keep(p.sink + t + 32, up);
}

/// One side of a row exchange through host memory: copies rows with 16-byte accesses from all 256
/// threads, then rings the other side and waits for its answer. See `RowEchoParams`.
extern "C" __global__ void row_echo(RowEchoParams p) {
  const unsigned t = threadIdx.x;
  const auto move_row = [&](const unsigned char *from, unsigned char *to, unsigned bytes) {
    for (unsigned at = t * 16; at < bytes; at += 256 * 16) {
      unsigned a[4];
      load_v4(a, from + at);
      asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(to + at), "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3])
                   : "memory");
    }
  };
  volatile unsigned *in_signal = p.in_signal;
  volatile unsigned *out_signal = p.out_signal;
  for (unsigned i = 1; i <= p.iterations; ++i) {
    if (p.initiator != 0) {
      move_row(p.device_out, p.host_out, p.out_bytes);
      asm volatile("bar.sync 0;" ::: "memory");
      __threadfence_system();
      if (t == 0) {
        *out_signal = i;
        __threadfence_system();
      }
    }

    if (t == 0) {
      unsigned spins = 0;
      while (*in_signal != i) {
        spins += 1;
        if (spins >= p.spin_limit) {
          *p.status = i;
          __threadfence_system();
          break;
        }
      }
    }

    asm volatile("bar.sync 0;" ::: "memory");
    move_row(p.host_in, p.device_in, p.in_bytes);
    asm volatile("bar.sync 0;" ::: "memory");
    if (p.initiator == 0) {
      move_row(p.device_out, p.host_out, p.out_bytes);
      asm volatile("bar.sync 0;" ::: "memory");
      __threadfence_system();
      if (t == 0) {
        *out_signal = i;
        __threadfence_system();
      }
    }
  }

  if (t == 0) {
    *p.status = 0xffffffffu;
    __threadfence_system();
  }
}
