// Group kernels of the decode path over tile-major weights.
//
// One launch computes many experts: block b is tile b % n of table entry b / n. In this layout one
// thread's share of a step is contiguous, so a matrix takes one code load and one scale load per
// thread per step:
//
//   weights: [tiles][steps]{ u32 codes[32 threads]; u8 scales[16 rows]; }, 144 bytes a step.
//
// A thread's code word holds its 2 bytes of row 2g in the low half and of row 2g+1 in the high half.
// `expert::tile_weights` builds this from the checkpoint's bytes.
#include "gravel_params.h"
#include "expert_loaders.cuh"

/// Bytes of one step of weights.
#define STEP_BYTES 144

/// Loads and decodes this thread's share of one step of one matrix.
__device__ __forceinline__ void load_step(unsigned a[4], const unsigned char *step_base, unsigned t) {
  decode_tiled(a, *reinterpret_cast<const unsigned *>(step_base + t * 4),
               *reinterpret_cast<const unsigned short *>(step_base + 128 + (t / 4) * 2));
}

/// Gate, up and the gated unit for one tile of one expert, for up to 8 of a window's tokens.
extern "C" __global__ void tiled_gate_up(TiledGroupParams p) {
  const TiledEntry entry = p.table[blockIdx.x / 32];
  const unsigned tile = blockIdx.x % 32;
  const unsigned t = threadIdx.x;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned r0 = tile * GRAVEL_TILE_ROWS + g * 2;
  const bool input_valid = g < entry.tokens;
  const unsigned short *input = p.activations + entry.rows[g & 7] * GRAVEL_EXPERT_INPUT + x * 4;
  const unsigned char *gate_base = entry.gate + tile * 128 * STEP_BYTES;
  const unsigned char *up_base = entry.up + tile * 128 * STEP_BYTES;
  Tile gate{0, 0, 0, 0};
  Tile up{0, 0, 0, 0};
  for (unsigned step = 0; step < 128; ++step) {
    unsigned b[2] = {0, 0};
    if (input_valid) {
      const unsigned long long pair =
          *reinterpret_cast<const unsigned long long *>(input + step * 16);
      b[0] = static_cast<unsigned>(pair);
      b[1] = static_cast<unsigned>(pair >> 32);
    }

    unsigned a[4];
    load_step(a, gate_base + step * STEP_BYTES, t);
    mma_f16(gate, a, b);
    load_step(a, up_base + step * STEP_BYTES, t);
    mma_f16(up, a, b);
  }

  const unsigned column = x * 2;
  if (column < entry.tokens) {
    const unsigned low = f32_to_f16(
        gated(acc_to_f32(gate.d0) * entry.gate_global, acc_to_f32(up.d0) * entry.up_global));
    const unsigned high = f32_to_f16(
        gated(acc_to_f32(gate.d2) * entry.gate_global, acc_to_f32(up.d2) * entry.up_global));
    *reinterpret_cast<unsigned *>(entry.hidden + column * GRAVEL_EXPERT_HIDDEN + r0) =
        low | (high << 16);
  }

  if (column + 1 < entry.tokens) {
    const unsigned low = f32_to_f16(
        gated(acc_to_f32(gate.d1) * entry.gate_global, acc_to_f32(up.d1) * entry.up_global));
    const unsigned high = f32_to_f16(
        gated(acc_to_f32(gate.d3) * entry.gate_global, acc_to_f32(up.d3) * entry.up_global));
    *reinterpret_cast<unsigned *>(entry.hidden + (column + 1) * GRAVEL_EXPERT_HIDDEN + r0) =
        low | (high << 16);
  }
}

/// Down for one tile of one expert.
extern "C" __global__ void tiled_down(TiledGroupParams p) {
  const TiledEntry entry = p.table[blockIdx.x / 128];
  const unsigned tile = blockIdx.x % 128;
  const unsigned t = threadIdx.x;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned r0 = tile * GRAVEL_TILE_ROWS + g * 2;
  const bool input_valid = g < entry.tokens;
  const unsigned short *input = entry.hidden + g * GRAVEL_EXPERT_HIDDEN + x * 4;
  const unsigned char *base = entry.down + tile * 32 * STEP_BYTES;
  Tile out{0, 0, 0, 0};
  for (unsigned step = 0; step < 32; ++step) {
    unsigned b[2] = {0, 0};
    if (input_valid) {
      const unsigned long long pair =
          *reinterpret_cast<const unsigned long long *>(input + step * 16);
      b[0] = static_cast<unsigned>(pair);
      b[1] = static_cast<unsigned>(pair >> 32);
    }

    unsigned a[4];
    load_step(a, base + step * STEP_BYTES, t);
    mma_f16(out, a, b);
  }

  const unsigned column = x * 2;
  if (column < entry.tokens) {
    entry.output[column * GRAVEL_EXPERT_INPUT + r0] = acc_to_f32(out.d0) * entry.down_global;
    entry.output[column * GRAVEL_EXPERT_INPUT + r0 + 1] = acc_to_f32(out.d2) * entry.down_global;
  }

  if (column + 1 < entry.tokens) {
    entry.output[(column + 1) * GRAVEL_EXPERT_INPUT + r0] = acc_to_f32(out.d1) * entry.down_global;
    entry.output[(column + 1) * GRAVEL_EXPERT_INPUT + r0 + 1] = acc_to_f32(out.d3) * entry.down_global;
  }
}
