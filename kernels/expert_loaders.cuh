// The two ways the expert kernels load one tile step of weights, shared with the measurement kernels.
#pragma once

#include "tensor_core.cuh"

/// Loads one tile step of A for one weight matrix: this thread's 8 codes of rows r0 and r0+1, each
/// multiplied by its row's block scale.
__device__ __forceinline__ void load_decoded(unsigned a[4], const unsigned char *codes,
                                             const unsigned char *scales, unsigned stride,
                                             unsigned scale_stride, unsigned r0, unsigned step,
                                             unsigned x) {
  const unsigned offset = step * 8 + x * 2;
  const unsigned short row0 =
      *reinterpret_cast<const unsigned short *>(codes + r0 * stride + offset);
  const unsigned short row1 =
      *reinterpret_cast<const unsigned short *>(codes + (r0 + 1) * stride + offset);
  const unsigned short pair = static_cast<unsigned short>(
      scales[r0 * scale_stride + step] | (scales[(r0 + 1) * scale_stride + step] << 8));
  const unsigned both = e4m3x2_to_f16x2(pair);
  const unsigned scale0 = (both & 0xffffu) | (both << 16);
  const unsigned scale1 = (both >> 16) | (both & 0xffff0000u);
  a[0] = mul_f16x2(e2m1x2_to_f16x2(row0 & 0xffu), scale0);
  a[1] = mul_f16x2(e2m1x2_to_f16x2(row1 & 0xffu), scale1);
  a[2] = mul_f16x2(e2m1x2_to_f16x2(row0 >> 8), scale0);
  a[3] = mul_f16x2(e2m1x2_to_f16x2(row1 >> 8), scale1);
}

/// Loads one k64 step of A: this thread's block of rows r0 and r0+1, and the scale word its position
/// supplies (threads x=0 and x=1 carry rows r0 and r0+1; the others' word is ignored).
__device__ __forceinline__ unsigned load_fp4(unsigned a[4], const unsigned char *codes,
                                             const unsigned char *scales, unsigned stride,
                                             unsigned scale_stride, unsigned r0, unsigned step,
                                             unsigned x) {
  const unsigned char *row0 = codes + r0 * stride + step * 32 + x * 4;
  const unsigned char *row1 = row0 + stride;
  a[0] = *reinterpret_cast<const unsigned *>(row0);
  a[1] = *reinterpret_cast<const unsigned *>(row1);
  a[2] = *reinterpret_cast<const unsigned *>(row0 + 16);
  a[3] = *reinterpret_cast<const unsigned *>(row1 + 16);
  return *reinterpret_cast<const unsigned *>(scales + (r0 + (x & 1)) * scale_stride + step * 4);
}

/// Decodes one thread's step of the E2M1 tiled layout into A.
__device__ __forceinline__ void decode_tiled(unsigned a[4], unsigned codes, unsigned short scale_pair) {
  const unsigned both = e4m3x2_to_f16x2(scale_pair);
  const unsigned scale0 = (both & 0xffffu) | (both << 16);
  const unsigned scale1 = (both >> 16) | (both & 0xffff0000u);
  a[0] = mul_f16x2(e2m1x2_to_f16x2(codes & 0xffu), scale0);
  a[1] = mul_f16x2(e2m1x2_to_f16x2((codes >> 16) & 0xffu), scale1);
  a[2] = mul_f16x2(e2m1x2_to_f16x2((codes >> 8) & 0xffu), scale0);
  a[3] = mul_f16x2(e2m1x2_to_f16x2(codes >> 24), scale1);
}

