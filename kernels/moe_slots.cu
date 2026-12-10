// Filling expert slots.
#include "moe.cuh"

/// Words of one step: 32 of codes, 4 of block scales.
#define STEP_WORDS 36u
/// Steps of each matrix in a slot.
#define MATRIX_STEPS 4096u

/// Rearranges one expert from the pack's row-major payload into a tile-major slot. Each thread writes
/// one word; the layout is `expert::tile_weights`.
extern "C" __global__ void moe_tile_expert(MoeTileParams p) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned step_index = index / STEP_WORDS;
  const unsigned word = index % STEP_WORDS;
  const unsigned matrix = step_index / MATRIX_STEPS;
  if (matrix >= 3) {
    // The six scalars keep their place, which is the same in both layouts.
    if (word < 6 && step_index == 3 * MATRIX_STEPS) {
      reinterpret_cast<unsigned *>(p.slot + 3 * MOE_MATRIX_BYTES)[word] =
          reinterpret_cast<const unsigned *>(p.payload + 3 * MOE_MATRIX_BYTES)[word];
    }

    return;
  }

  const bool down = matrix == 2;
  const unsigned steps = down ? 32 : 128;
  const unsigned row_bytes = down ? GRAVEL_DOWN_ROW_BYTES : GRAVEL_GATE_ROW_BYTES;
  const unsigned tile = step_index % MATRIX_STEPS / steps;
  const unsigned step = step_index % MATRIX_STEPS % steps;
  unsigned value = 0;
  if (word < 32) {
    const unsigned row = tile * 16 + word / 4 * 2;
    const unsigned char *from =
        p.payload + matrix * 524288u + row * row_bytes + step * 8 + word % 4 * 2;
    value = *reinterpret_cast<const unsigned short *>(from) |
            static_cast<unsigned>(*reinterpret_cast<const unsigned short *>(from + row_bytes)) << 16;
  } else {
    const unsigned char *scales =
        p.payload + 3 * 524288u + matrix * 65536u + (tile * 16 + (word - 32) * 4) * steps + step;
    value = scales[0] | static_cast<unsigned>(scales[steps]) << 8 |
            static_cast<unsigned>(scales[2 * steps]) << 16 |
            static_cast<unsigned>(scales[3 * steps]) << 24;
  }

  reinterpret_cast<unsigned *>(p.slot + matrix * MOE_MATRIX_BYTES)[(step_index % MATRIX_STEPS) * STEP_WORDS + word] = value;
}
