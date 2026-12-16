// The FP16 helpers that `tensor_core.cuh` and `dense_tile.cuh` write as PTX for NVIDIA, for AMD's RDNA. Both round to
// nearest with ties to even and keep FP16 subnormals, as the PTX does: RDNA's packed FP16 arithmetic is IEEE, and the
// AMD variants are built without flushing FP16 denormals (HIP's default).
//
// `tensor_core.cuh` includes this instead of its PTX when `GRAVEL_AMD` is set.
#pragma once

/// Two FP16 lanes in one word, as the packed FP16 instructions take them.
typedef _Float16 gravel_half2 __attribute__((ext_vector_type(2)));

/// The word of two FP16 lanes, as a vector.
__device__ __forceinline__ gravel_half2 gravel_as_half2(unsigned lanes) {
  return __builtin_bit_cast(gravel_half2, lanes);
}

/// Multiplies two FP16 pairs lane by lane.
__device__ __forceinline__ unsigned mul_f16x2(unsigned a, unsigned b) {
  return __builtin_bit_cast(unsigned, gravel_as_half2(a) * gravel_as_half2(b));
}

/// Adds two FP16 pairs lane by lane.
__device__ __forceinline__ unsigned add_f16x2(unsigned a, unsigned b) {
  return __builtin_bit_cast(unsigned, gravel_as_half2(a) + gravel_as_half2(b));
}

/// Rounds to FP16, to nearest with ties to even.
__device__ __forceinline__ unsigned short f32_to_f16(float value) {
  return __builtin_bit_cast(unsigned short, static_cast<_Float16>(value));
}

/// Widens FP16 to FP32.
__device__ __forceinline__ float f16_to_f32(unsigned short half) {
  return static_cast<float>(__builtin_bit_cast(_Float16, half));
}
