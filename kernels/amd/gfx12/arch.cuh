// RDNA 4, gfx12 (Radeon RX 9000), built for the generic target gfx12-generic. The 16-bit products run on the matrix
// cores through WMMA (`amd_mma_wmma.cuh`). See `docs/spec/amd.md`.
#pragma once

/// The WMMA register layout of this family.
#define GRAVEL_WMMA 12

#include "amd_base.cuh"
#include "amd_mma_wmma.cuh"
#include "amd_fp.cuh"
#include "amd_bulk.cuh"
