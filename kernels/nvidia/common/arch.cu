// What the variant was compiled with, for the host to check against its own table (`gravel_kernels::arch`).
#include "gravel_params.h"
#include "tensor_core.cuh"

/// Writes the features of this variant: bit 0 is the FP4 tensor core.
extern "C" __global__ void arch_features(ArchFeaturesParams p) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *p.features = GRAVEL_FP4_MMA ? 1u : 0u;
  }
}
