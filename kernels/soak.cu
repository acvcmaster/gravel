// Plain data in device memory for finding damaged memory. The engine does not use these kernels.
#include "gravel_params.h"

/// Threads of a block.
#define SOAK_THREADS 256
/// Words each thread covers, so a block covers 1 MiB.
#define SOAK_WORDS 1024
/// Differences that are reported with their place. The others are only counted.
#define SOAK_ENTRIES 63

/// What the word at an index holds. It depends on every bit of the index, so that a word read from or written to the
/// wrong place is noticed too.
__device__ __forceinline__ unsigned soak_word(unsigned long long index, unsigned seed) {
  unsigned x = static_cast<unsigned>(index) * 0x9e3779b1u ^ static_cast<unsigned>(index >> 32) * 0x85ebca77u ^ seed;
  x ^= x >> 16;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  return x ^ (x >> 16);
}

/// The index of a thread's word.
__device__ __forceinline__ unsigned long long soak_index(unsigned step) {
  return (static_cast<unsigned long long>(blockIdx.x) * SOAK_WORDS + step) * SOAK_THREADS + threadIdx.x;
}

/// Writes the pattern.
extern "C" __global__ void soak_fill(SoakParams p) {
  for (unsigned step = 0; step < SOAK_WORDS; ++step) {
    const unsigned long long index = soak_index(step);
    if (index < p.words) {
      p.data[index] = soak_word(index, p.seed);
    }
  }
}

/// Reads the pattern back, counts the words that differ and reports the first ones.
extern "C" __global__ void soak_check(SoakParams p) {
  for (unsigned step = 0; step < SOAK_WORDS; ++step) {
    const unsigned long long index = soak_index(step);
    if (index >= p.words) {
      continue;
    }

    const unsigned found = p.data[index];
    const unsigned expected = soak_word(index, p.seed);
    if (found == expected) {
      continue;
    }

    const unsigned place = atomicAdd(p.report, 1u);
    if (place < SOAK_ENTRIES) {
      unsigned *entry = p.report + 4 * (place + 1);
      entry[0] = static_cast<unsigned>(index);
      entry[1] = static_cast<unsigned>(index >> 32);
      entry[2] = found;
      entry[3] = expected;
    }
  }
}
