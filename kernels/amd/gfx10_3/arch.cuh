// RDNA 2, gfx10.3 (Radeon RX 6000), built for the generic target gfx10-3-generic, which runs on gfx1030 to gfx1036.
// No matrix cores: the 16-bit products are FP32 fused multiply-adds (`amd_mma_fma.cuh`). See `docs/spec/amd.md`.
#pragma once

#include "amd_base.cuh"
#include "amd_mma_fma.cuh"
#include "amd_fp.cuh"
#include "amd_bulk.cuh"
