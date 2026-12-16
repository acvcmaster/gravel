// The floor: Ampere, compute capability 8.0, whose cubin also runs on 8.6, 8.7 and 8.8. Everything newer than
// sm_80 is emulated. The same sources built as sm_120 make the `sm_120` variant, which runs on the cards here and so
// gives this emulated code real coverage (`GRAVEL_KERNELS=sm_120`).
#pragma once

#include "native_base.cuh"
#include "emulated_fp8.cuh"
#include "emulated_fp4.cuh"
#include "emulated_bf16x2.cuh"
#include "emulated_bulk.cuh"
