// Blackwell data-centre cards, compute capability 10.x, built as plain sm_100 so that one binary also runs on 10.3.
// The E2M1 forms need sm_100a, and the FP4 tensor core of these cards is `tcgen05`, not `mma.sync`: E2M1 is
// emulated, and the W4A4 paths are off. Compiled only, never run here.
#pragma once

#include "native_base.cuh"
#include "native_fp8.cuh"
#include "emulated_fp4.cuh"
#include "native_bf16x2.cuh"
#include "native_bulk.cuh"
