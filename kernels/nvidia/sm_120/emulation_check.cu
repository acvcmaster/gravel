// Compares the emulated primitives of the older variants (`common/emulated_*.cuh`, and the BF16 rounding and arithmetic
// of `common/portable_*.cuh`) with the instructions of sm_120a, over every input: the emulated code must give the same
// bits. The engine does not use these kernels.
#include "gravel_params.h"
#include "tensor_core.cuh"

#define GRAVEL_EMULATION_CHECK
#include "emulated_fp8.cuh"
#include "emulated_fp4.cuh"
#include "emulated_bf16x2.cuh"
#include "portable_base.cuh"
#include "portable_bf16x2.cuh"

/// Whether two BF16 pairs are the same, a NaN lane matching any NaN lane: the NaN bits of the two forms are not
/// specified, and no kernel reads them.
__device__ __forceinline__ bool same_bf16x2(unsigned a, unsigned b) {
  const auto nan = [](unsigned lane) { return (lane & 0x7f80u) == 0x7f80u && (lane & 0x7fu) != 0; };
  const auto same = [&](unsigned x, unsigned y) { return x == y || (nan(x) && nan(y)); };
  return same(a & 0xffffu, b & 0xffffu) && same(a >> 16, b >> 16);
}

/// Whether the emulated form gives the native bits for one input. Checks, in `arch::EmulationCheck::ALL` order:
/// E2M1 pairs to FP16 and to BF16 (all 256 bytes), E4M3 pairs to FP16 and to BF16 (all 65,536 pairs, so every byte in
/// both lanes), BF16 pair add and multiply (every pair of BF16 values, both lane orders); then the forms below sm_80:
/// rounding FP32 to BF16 (every FP32 value), BF16 pair add and multiply through FP32.
__device__ __forceinline__ bool agrees(unsigned check, unsigned long long input) {
  const unsigned word = static_cast<unsigned>(input);
  const unsigned a = (word >> 16) | (word << 16);
  switch (check) {
  case 0:
    return e2m1x2_to_f16x2(static_cast<unsigned short>(word)) ==
           emulated_e2m1x2_to_f16x2(static_cast<unsigned short>(word));
  case 1:
    return e2m1x2_to_bf16x2(static_cast<unsigned short>(word)) ==
           emulated_e2m1x2_to_bf16x2(static_cast<unsigned short>(word));
  case 2:
    return e4m3x2_to_f16x2(static_cast<unsigned short>(word)) ==
           emulated_e4m3x2_to_f16x2(static_cast<unsigned short>(word));
  case 3:
    return e4m3x2_to_bf16x2(static_cast<unsigned short>(word)) ==
           emulated_e4m3x2_to_bf16x2(static_cast<unsigned short>(word));
  case 4:
    return same_bf16x2(add_bf16x2(word, a), emulated_add_bf16x2(word, a));
  case 5:
    return same_bf16x2(mul_bf16x2(word, a), emulated_mul_bf16x2(word, a));
  case 6:
    return same_bf16x2(f32_to_bf16(__uint_as_float(word)), portable_f32_to_bf16(__uint_as_float(word)));
  case 7:
    return same_bf16x2(add_bf16x2(word, a), portable_add_bf16x2(word, a));
  default:
    return same_bf16x2(mul_bf16x2(word, a), portable_mul_bf16x2(word, a));
  }
}

/// Runs one check over its inputs, grid-stride, and counts the inputs that differ.
extern "C" __global__ void emulation_check(EmulationCheckParams p) {
  unsigned long long differ = 0;
  unsigned long long first = ~0ull;
  const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
  for (unsigned long long input = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       input < p.inputs; input += stride) {
    if (!agrees(p.check, input)) {
      ++differ;
      first = first < input ? first : input;
    }
  }

  if (differ != 0) {
    atomicAdd(p.counts + p.check, differ);
    atomicMin(p.firsts + p.check, first);
  }
}
