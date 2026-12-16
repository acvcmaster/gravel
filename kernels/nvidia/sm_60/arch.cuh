// Pascal, Volta and Turing: compute capability 6.0 to 7.5, built as the sm_60, sm_70 and sm_75 variants. These cards
// have no BF16 arithmetic, `cp.async` or mbarrier, and no tensor core that takes BF16 operands, so every primitive
// newer than sm_60 is written in sm_60 instructions and the matrix products are FP32 fused multiply-adds
// (`portable_base.cuh`). The same sources built as sm_120 make the `sm_120_fp32` variant, which runs on the cards here
// and so gives this code real coverage (`GRAVEL_KERNELS=sm_120_fp32`). The bits differ from the variants from sm_80
// on, by the order of summation.
#pragma once

#include "portable_base.cuh"
#include "emulated_fp8.cuh"
#include "emulated_fp4.cuh"
#include "portable_bf16x2.cuh"
#include "portable_bulk.cuh"
