// Dense BF16 matrix product: output[t][r] = sum_k weights[r][k] * inputs[t][k].
#include "gravel_params.h"
#include "tensor_core.cuh"

/// Loads 8 bytes, or zero if the row or token does not exist.
__device__ __forceinline__ unsigned long long load_or_zero(const unsigned short *from, bool valid) {
  return valid ? *reinterpret_cast<const unsigned long long *>(from) : 0ull;
}

/// Computes one tile of 16 rows and 8 tokens. Rows and tokens may be any count; columns are a
/// multiple of 16, checked by the host.
extern "C" __global__ void gemm_bf16(GemmBf16Params p) {
  const unsigned t = threadIdx.x;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned row_tiles = (p.rows + GRAVEL_TILE_ROWS - 1) / GRAVEL_TILE_ROWS;
  const unsigned first_token = (blockIdx.x / row_tiles) * GRAVEL_TILE_COLS;
  const unsigned r0 = (blockIdx.x % row_tiles) * GRAVEL_TILE_ROWS + g * 2;
  const unsigned r1 = r0 + 1;
  const unsigned input_token = first_token + g;
  const bool input_valid = input_token < p.tokens;
  const bool row0_valid = r0 < p.rows;
  const bool row1_valid = r1 < p.rows;
  const unsigned short *input =
      p.inputs + static_cast<unsigned long long>(input_token) * p.cols + x * 4;
  const unsigned short *row0 = p.weights + static_cast<unsigned long long>(r0) * p.cols + x * 4;
  const unsigned short *row1 = p.weights + static_cast<unsigned long long>(r1) * p.cols + x * 4;

  Tile out{0, 0, 0, 0};
  for (unsigned step = 0; step < p.cols / 16; ++step) {
    const unsigned long long w0 = load_or_zero(row0 + step * 16, row0_valid);
    const unsigned long long w1 = load_or_zero(row1 + step * 16, row1_valid);
    const unsigned long long v = load_or_zero(input + step * 16, input_valid);
    const unsigned a[4] = {static_cast<unsigned>(w0), static_cast<unsigned>(w1),
                           static_cast<unsigned>(w0 >> 32), static_cast<unsigned>(w1 >> 32)};
    const unsigned b[2] = {static_cast<unsigned>(v), static_cast<unsigned>(v >> 32)};
    mma_bf16(out, a, b);
  }

  const unsigned token = first_token + x * 2;
  float *column = p.output + static_cast<unsigned long long>(token) * p.rows;
  float *next = p.output + static_cast<unsigned long long>(token + 1) * p.rows;
  if (token < p.tokens && row0_valid) {
    column[r0] = acc_to_f32(out.d0);
  }

  if (token < p.tokens && row1_valid) {
    column[r1] = acc_to_f32(out.d2);
  }

  if (token + 1 < p.tokens && row0_valid) {
    next[r0] = acc_to_f32(out.d1);
  }

  if (token + 1 < p.tokens && row1_valid) {
    next[r1] = acc_to_f32(out.d3);
  }
}
