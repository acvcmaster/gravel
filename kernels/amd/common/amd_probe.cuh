// The 16-byte accesses of `probe.cu`'s measurement kernels for AMD's RDNA. `probe.cu` includes this instead of its PTX
// when `GRAVEL_AMD` is set.
#pragma once

/// Reads 16 bytes in one access.
__device__ __forceinline__ unsigned load16(const unsigned *from) {
  unsigned words[4];
  gravel_load_volatile16(words, from);
  return words[0] ^ words[1] ^ words[2] ^ words[3];
}

/// Writes 16 bytes in one access.
__device__ __forceinline__ void store16(unsigned *to, unsigned value) {
  typedef unsigned word4 __attribute__((ext_vector_type(4)));
  const word4 words = {value, value, value, value};
  *reinterpret_cast<volatile word4 *>(to) = words;
}
