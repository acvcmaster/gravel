// W4A4 expert kernels: native FP4 tensor core with E2M1 weights and E2M1 activations.
//
// Activations are quantized as x / input_scale, then each block of 16
// values gets an E4M3 scale of max|block| / 6 and E2M1 codes relative to it. So a value is
// e2m1 * e4m3 * input_scale, and the product accumulates in FP32 with the two global factors applied
// once at the end. This quantization rule is inferred, not specified; see tests/parity.rs.
#include "gravel_params.h"
#include "expert_loaders.cuh"

/// Quantizes this thread's block of 16 activations, already divided by input_scale.
__device__ __forceinline__ void quantize_block(const float y[16], unsigned char *codes,
                                               unsigned char *scale) {
  float largest = 0.0f;
  for (unsigned i = 0; i < 16; ++i) {
    largest = fmaxf(largest, fabsf(y[i]));
  }

  const unsigned char byte = f32_to_e4m3(largest * (1.0f / 6.0f));
  const float decoded = f16_to_f32(static_cast<unsigned short>(e4m3x2_to_f16x2(byte) & 0xffffu));
  *scale = byte;
  for (unsigned i = 0; i < 8; ++i) {
    const float low = decoded > 0.0f ? y[i * 2] / decoded : 0.0f;
    const float high = decoded > 0.0f ? y[i * 2 + 1] / decoded : 0.0f;
    codes[i] = f32x2_to_e2m1x2(low, high);
  }
}

/// Quantizes FP16 activations. One warp covers 512 values of one token.
extern "C" __global__ void fp4_quantize_f16(QuantizeF16Params p) {
  const unsigned chunks = p.values / 512;
  const unsigned token = blockIdx.x / chunks;
  const unsigned block = (blockIdx.x % chunks) * GRAVEL_WARP + threadIdx.x;
  const unsigned short *source = p.input + token * p.values + block * 16;
  float x[16];
  for (unsigned i = 0; i < 16; ++i) {
    x[i] = f16_to_f32(source[i]);
  }

  float y[16];
  for (unsigned i = 0; i < 16; ++i) {
    y[i] = x[i] * p.inverse_scale;
  }

  quantize_block(y, p.codes + token * (p.values / 2) + block * 8,
                 p.scales + token * (p.values / 16) + block);
  if (p.second_codes != nullptr) {
    for (unsigned i = 0; i < 16; ++i) {
      y[i] = x[i] * p.second_inverse_scale;
    }

    quantize_block(y, p.second_codes + token * (p.values / 2) + block * 8,
                   p.second_scales + token * (p.values / 16) + block);
  }
}

/// Quantizes FP32 activations. One warp covers 512 values of one token.
extern "C" __global__ void fp4_quantize_f32(QuantizeF32Params p) {
  const unsigned chunks = p.values / 512;
  const unsigned token = blockIdx.x / chunks;
  const unsigned block = (blockIdx.x % chunks) * GRAVEL_WARP + threadIdx.x;
  const float *source = p.input + token * p.values + block * 16;
  float y[16];
  for (unsigned i = 0; i < 16; ++i) {
    y[i] = source[i] * p.inverse_scale;
  }

  quantize_block(y, p.codes + token * (p.values / 2) + block * 8,
                 p.scales + token * (p.values / 16) + block);
}

/// Computes W4A4 gate and up for one tile of 16 hidden rows and 8 tokens, writing
/// silu(gate) * up as FP32 for the next quantization.
__device__ __forceinline__ void gate_up_fp4(const GateUpFp4Params p, unsigned tile) {
  const unsigned t = threadIdx.x;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned row_tiles = GRAVEL_EXPERT_HIDDEN / GRAVEL_TILE_ROWS;
  const unsigned first_token = (tile / row_tiles) * GRAVEL_TILE_COLS;
  const unsigned r0 = (tile % row_tiles) * GRAVEL_TILE_ROWS + g * 2;
  const unsigned input_token = first_token + g;
  const bool input_valid = input_token < p.tokens;
  const unsigned stride = GRAVEL_EXPERT_INPUT / 2;
  const unsigned scale_stride = GRAVEL_EXPERT_INPUT / 16;
  const unsigned char *gate_input = p.gate_inputs + input_token * stride + x * 4;
  const unsigned char *up_input = p.up_inputs + input_token * stride + x * 4;
  const unsigned char *gate_scale = p.gate_input_scales + input_token * scale_stride;
  const unsigned char *up_scale = p.up_input_scales + input_token * scale_stride;

  Tile gate{0, 0, 0, 0};
  Tile up{0, 0, 0, 0};
  for (unsigned step = 0; step < GRAVEL_EXPERT_INPUT / 64; ++step) {
    unsigned b_gate[2] = {0, 0};
    unsigned b_up[2] = {0, 0};
    unsigned s_gate = 0;
    unsigned s_up = 0;
    if (input_valid) {
      b_gate[0] = *reinterpret_cast<const unsigned *>(gate_input + step * 32);
      b_gate[1] = *reinterpret_cast<const unsigned *>(gate_input + step * 32 + 16);
      b_up[0] = *reinterpret_cast<const unsigned *>(up_input + step * 32);
      b_up[1] = *reinterpret_cast<const unsigned *>(up_input + step * 32 + 16);
      s_gate = *reinterpret_cast<const unsigned *>(gate_scale + step * 4);
      s_up = *reinterpret_cast<const unsigned *>(up_scale + step * 4);
    }

    unsigned a[4];
    unsigned scale = load_fp4(a, p.gate_codes, p.gate_scales, GRAVEL_GATE_ROW_BYTES,
                              GRAVEL_GATE_SCALE_BYTES, r0, step, x);
    mma_fp4(gate, a, b_gate, scale, s_gate);
    scale = load_fp4(a, p.up_codes, p.up_scales, GRAVEL_GATE_ROW_BYTES, GRAVEL_GATE_SCALE_BYTES, r0,
                     step, x);
    mma_fp4(up, a, b_up, scale, s_up);
  }

  const float g00 = acc_to_f32(gate.d0) * p.gate_factor;
  const float g01 = acc_to_f32(gate.d1) * p.gate_factor;
  const float g10 = acc_to_f32(gate.d2) * p.gate_factor;
  const float g11 = acc_to_f32(gate.d3) * p.gate_factor;
  const float u00 = acc_to_f32(up.d0) * p.up_factor;
  const float u01 = acc_to_f32(up.d1) * p.up_factor;
  const float u10 = acc_to_f32(up.d2) * p.up_factor;
  const float u11 = acc_to_f32(up.d3) * p.up_factor;
  const unsigned token = first_token + x * 2;
  if (token < p.tokens) {
    p.hidden[token * GRAVEL_EXPERT_HIDDEN + r0] = gated(g00, u00);
    p.hidden[token * GRAVEL_EXPERT_HIDDEN + r0 + 1] = gated(g10, u10);
    if (p.trace_gate != nullptr) {
      p.trace_gate[token * GRAVEL_EXPERT_HIDDEN + r0] = g00;
      p.trace_gate[token * GRAVEL_EXPERT_HIDDEN + r0 + 1] = g10;
      p.trace_up[token * GRAVEL_EXPERT_HIDDEN + r0] = u00;
      p.trace_up[token * GRAVEL_EXPERT_HIDDEN + r0 + 1] = u10;
    }
  }

  if (token + 1 < p.tokens) {
    p.hidden[(token + 1) * GRAVEL_EXPERT_HIDDEN + r0] = gated(g01, u01);
    p.hidden[(token + 1) * GRAVEL_EXPERT_HIDDEN + r0 + 1] = gated(g11, u11);
    if (p.trace_gate != nullptr) {
      p.trace_gate[(token + 1) * GRAVEL_EXPERT_HIDDEN + r0] = g01;
      p.trace_gate[(token + 1) * GRAVEL_EXPERT_HIDDEN + r0 + 1] = g11;
      p.trace_up[(token + 1) * GRAVEL_EXPERT_HIDDEN + r0] = u01;
      p.trace_up[(token + 1) * GRAVEL_EXPERT_HIDDEN + r0 + 1] = u11;
    }
  }
}

/// Computes the W4A4 down projection for one tile of 16 outputs and 8 tokens.
__device__ __forceinline__ void down_fp4(const DownFp4Params p, unsigned tile) {
  const unsigned t = threadIdx.x;
  const unsigned g = t / 4;
  const unsigned x = t % 4;
  const unsigned row_tiles = GRAVEL_EXPERT_INPUT / GRAVEL_TILE_ROWS;
  const unsigned first_token = (tile / row_tiles) * GRAVEL_TILE_COLS;
  const unsigned r0 = (tile % row_tiles) * GRAVEL_TILE_ROWS + g * 2;
  const unsigned input_token = first_token + g;
  const bool input_valid = input_token < p.tokens;
  const unsigned char *input = p.inputs + input_token * (GRAVEL_EXPERT_HIDDEN / 2) + x * 4;
  const unsigned char *input_scale = p.input_scales + input_token * (GRAVEL_EXPERT_HIDDEN / 16);

  Tile out{0, 0, 0, 0};
  for (unsigned step = 0; step < GRAVEL_EXPERT_HIDDEN / 64; ++step) {
    unsigned b[2] = {0, 0};
    unsigned s_b = 0;
    if (input_valid) {
      b[0] = *reinterpret_cast<const unsigned *>(input + step * 32);
      b[1] = *reinterpret_cast<const unsigned *>(input + step * 32 + 16);
      s_b = *reinterpret_cast<const unsigned *>(input_scale + step * 4);
    }

    unsigned a[4];
    const unsigned scale = load_fp4(a, p.codes, p.scales, GRAVEL_DOWN_ROW_BYTES,
                                    GRAVEL_DOWN_SCALE_BYTES, r0, step, x);
    mma_fp4(out, a, b, scale, s_b);
  }

  const unsigned token = first_token + x * 2;
  if (token < p.tokens) {
    p.output[token * GRAVEL_EXPERT_INPUT + r0] = acc_to_f32(out.d0) * p.factor;
    p.output[token * GRAVEL_EXPERT_INPUT + r0 + 1] = acc_to_f32(out.d2) * p.factor;
  }

  if (token + 1 < p.tokens) {
    p.output[(token + 1) * GRAVEL_EXPERT_INPUT + r0] = acc_to_f32(out.d1) * p.factor;
    p.output[(token + 1) * GRAVEL_EXPERT_INPUT + r0 + 1] = acc_to_f32(out.d3) * p.factor;
  }
}

/// One launch of W4A4 gate, up and the gated unit: each block is one tile.
extern "C" __global__ void expert_gate_up_fp4(GateUpFp4Params p) { gate_up_fp4(p, blockIdx.x); }

/// One launch of W4A4 down: each block is one tile.
extern "C" __global__ void expert_down_fp4(DownFp4Params p) { down_fp4(p, blockIdx.x); }

/// One launch over many experts with the same tile count: block b is tile b % n of expert b / n.
extern "C" __global__ void expert_gate_up_fp4_group(GroupParams g) {
  const GateUpFp4Params *table = reinterpret_cast<const GateUpFp4Params *>(g.table);
  gate_up_fp4(table[blockIdx.x / g.tiles_per_expert], blockIdx.x % g.tiles_per_expert);
}

/// One launch over many experts with the same tile count: block b is tile b % n of expert b / n.
extern "C" __global__ void expert_down_fp4_group(GroupParams g) {
  const DownFp4Params *table = reinterpret_cast<const DownFp4Params *>(g.table);
  down_fp4(table[blockIdx.x / g.tiles_per_expert], blockIdx.x % g.tiles_per_expert);
}
