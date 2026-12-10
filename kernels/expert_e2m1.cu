// Decode-shape expert kernels: E2M1 codes decoded in registers, FP16 activations, FP16 tensor core.
//
// Weights are A (16 weight rows), activations are B (8 token columns), so one tile produces 16
// outputs for up to 8 tokens and a lone token still fills all of A. One warp per block.
#include "gravel_params.h"
#include "tensor_core.cuh"

/// Loads one tile step of A for one weight matrix: this thread's 8 codes of rows r0 and r0+1, each
/// multiplied by its row's block scale.
__device__ __forceinline__ void load_decoded(unsigned a[4], const unsigned char *codes,
                                             const unsigned char *scales, unsigned stride,
                                             unsigned scale_stride, unsigned r0, unsigned step,
                                             unsigned x) {
  const unsigned offset = step * 8 + x * 2;
  const unsigned short row0 = *reinterpret_cast<const unsigned short *>(codes + r0 * stride + offset);
  const unsigned short row1 =
      *reinterpret_cast<const unsigned short *>(codes + (r0 + 1) * stride + offset);
  const unsigned short pair = static_cast<unsigned short>(
      scales[r0 * scale_stride + step] | (scales[(r0 + 1) * scale_stride + step] << 8));
  const unsigned both = e4m3x2_to_f16x2(pair);
  const unsigned scale0 = (both & 0xffffu) | (both << 16);
  const unsigned scale1 = (both >> 16) | (both & 0xffff0000u);
  a[0] = mul_f16x2(e2m1x2_to_f16x2(row0 & 0xffu), scale0);
  a[1] = mul_f16x2(e2m1x2_to_f16x2(row1 & 0xffu), scale1);
  a[2] = mul_f16x2(e2m1x2_to_f16x2(row0 >> 8), scale0);
  a[3] = mul_f16x2(e2m1x2_to_f16x2(row1 >> 8), scale1);
}

/// Computes gate and up for one tile of 16 hidden rows and 8 tokens, then writes
/// silu(gate) * up as FP16.
extern "C" __global__ void expert_gate_up_e2m1(GateUpE2m1Params p) {
  const unsigned t = threadIdx.x;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned row_tiles = GRAVEL_EXPERT_HIDDEN / GRAVEL_TILE_ROWS;
  const unsigned first_token = (blockIdx.x / row_tiles) * GRAVEL_TILE_COLS;
  const unsigned r0 = (blockIdx.x % row_tiles) * GRAVEL_TILE_ROWS + g * 2;
  const unsigned input_token = first_token + g;
  const bool input_valid = input_token < p.tokens;
  const unsigned short *input = p.activations + input_token * GRAVEL_EXPERT_INPUT + x * 4;

  Tile gate{0, 0, 0, 0};
  Tile up{0, 0, 0, 0};
  for (unsigned step = 0; step < GRAVEL_EXPERT_INPUT / 16; ++step) {
    unsigned b[2] = {0, 0};
    if (input_valid) {
      const unsigned long long pair =
          *reinterpret_cast<const unsigned long long *>(input + step * 16);
      b[0] = static_cast<unsigned>(pair);
      b[1] = static_cast<unsigned>(pair >> 32);
    }

    unsigned a[4];
    load_decoded(a, p.gate_codes, p.gate_scales, GRAVEL_GATE_ROW_BYTES, GRAVEL_GATE_SCALE_BYTES, r0,
                 step, x);
    mma_f16(gate, a, b);
    load_decoded(a, p.up_codes, p.up_scales, GRAVEL_GATE_ROW_BYTES, GRAVEL_GATE_SCALE_BYTES, r0,
                 step, x);
    mma_f16(up, a, b);
  }

  const float g00 = acc_to_f32(gate.d0) * p.gate_global;
  const float g01 = acc_to_f32(gate.d1) * p.gate_global;
  const float g10 = acc_to_f32(gate.d2) * p.gate_global;
  const float g11 = acc_to_f32(gate.d3) * p.gate_global;
  const float u00 = acc_to_f32(up.d0) * p.up_global;
  const float u01 = acc_to_f32(up.d1) * p.up_global;
  const float u10 = acc_to_f32(up.d2) * p.up_global;
  const float u11 = acc_to_f32(up.d3) * p.up_global;
  const unsigned token = first_token + x * 2;
  if (token < p.tokens) {
    const unsigned low = f32_to_f16(gated(g00, u00));
    const unsigned high = f32_to_f16(gated(g10, u10));
    *reinterpret_cast<unsigned *>(p.hidden + token * GRAVEL_EXPERT_HIDDEN + r0) = low | (high << 16);
    if (p.trace_gate != nullptr) {
      p.trace_gate[token * GRAVEL_EXPERT_HIDDEN + r0] = g00;
      p.trace_gate[token * GRAVEL_EXPERT_HIDDEN + r0 + 1] = g10;
      p.trace_up[token * GRAVEL_EXPERT_HIDDEN + r0] = u00;
      p.trace_up[token * GRAVEL_EXPERT_HIDDEN + r0 + 1] = u10;
    }
  }

  if (token + 1 < p.tokens) {
    const unsigned low = f32_to_f16(gated(g01, u01));
    const unsigned high = f32_to_f16(gated(g11, u11));
    *reinterpret_cast<unsigned *>(p.hidden + (token + 1) * GRAVEL_EXPERT_HIDDEN + r0) =
        low | (high << 16);
    if (p.trace_gate != nullptr) {
      p.trace_gate[(token + 1) * GRAVEL_EXPERT_HIDDEN + r0] = g01;
      p.trace_gate[(token + 1) * GRAVEL_EXPERT_HIDDEN + r0 + 1] = g11;
      p.trace_up[(token + 1) * GRAVEL_EXPERT_HIDDEN + r0] = u01;
      p.trace_up[(token + 1) * GRAVEL_EXPERT_HIDDEN + r0 + 1] = u11;
    }
  }
}

/// Computes the down projection of FP16 hidden rows for one tile of 16 outputs and 8 tokens.
extern "C" __global__ void expert_down_e2m1(DownE2m1Params p) {
  const unsigned t = threadIdx.x;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned row_tiles = GRAVEL_EXPERT_INPUT / GRAVEL_TILE_ROWS;
  const unsigned first_token = (blockIdx.x / row_tiles) * GRAVEL_TILE_COLS;
  const unsigned r0 = (blockIdx.x % row_tiles) * GRAVEL_TILE_ROWS + g * 2;
  const unsigned input_token = first_token + g;
  const bool input_valid = input_token < p.tokens;
  const unsigned short *input = p.hidden + input_token * GRAVEL_EXPERT_HIDDEN + x * 4;

  Tile out{0, 0, 0, 0};
  for (unsigned step = 0; step < GRAVEL_EXPERT_HIDDEN / 16; ++step) {
    unsigned b[2] = {0, 0};
    if (input_valid) {
      const unsigned long long pair =
          *reinterpret_cast<const unsigned long long *>(input + step * 16);
      b[0] = static_cast<unsigned>(pair);
      b[1] = static_cast<unsigned>(pair >> 32);
    }

    unsigned a[4];
    load_decoded(a, p.codes, p.scales, GRAVEL_DOWN_ROW_BYTES, GRAVEL_DOWN_SCALE_BYTES, r0, step, x);
    mma_f16(out, a, b);
  }

  const unsigned token = first_token + x * 2;
  if (token < p.tokens) {
    p.output[token * GRAVEL_EXPERT_INPUT + r0] = acc_to_f32(out.d0) * p.global;
    p.output[token * GRAVEL_EXPERT_INPUT + r0 + 1] = acc_to_f32(out.d2) * p.global;
  }

  if (token + 1 < p.tokens) {
    p.output[(token + 1) * GRAVEL_EXPERT_INPUT + r0] = acc_to_f32(out.d1) * p.global;
    p.output[(token + 1) * GRAVEL_EXPERT_INPUT + r0 + 1] = acc_to_f32(out.d3) * p.global;
  }
}
