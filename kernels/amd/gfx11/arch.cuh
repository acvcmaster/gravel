// RDNA 3 and 3.5, gfx11 (Radeon RX 7000 and the gfx115x APUs), built for the generic target gfx11-generic. The 16-bit
// products run on the matrix cores through WMMA (`amd_mma_wmma.cuh`). See `docs/spec/amd.md`.
#pragma once

/// The WMMA register layout of this family.
#define GRAVEL_WMMA 11

#include "amd_base.cuh"
#include "amd_mma_wmma.cuh"
#include "amd_fp.cuh"
#include "amd_bulk.cuh"
