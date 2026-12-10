// Measurement kernels: launch cost, host memory bandwidth and doorbell latency.
#include "gravel_params.h"

/// Does nothing, to price a launch.
extern "C" __global__ void noop(NoopParams p) { (void)p; }

/// Reads 16 bytes in one access.
__device__ __forceinline__ unsigned load16(const unsigned *from) {
  unsigned a, b, c, d;
  asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
               : "l"(from));
  return a ^ b ^ c ^ d;
}

/// Writes 16 bytes in one access.
__device__ __forceinline__ void store16(unsigned *to, unsigned value) {
  asm volatile("st.global.v4.b32 [%0], {%1,%1,%1,%1};" : : "l"(to), "r"(value) : "memory");
}

/// Reads or writes 64 bytes per thread of host-mapped memory, walking it in address order, in
/// accesses of 4, 8 or 16 bytes.
extern "C" __global__ void host_traffic(HostTrafficParams p) {
  const unsigned long long index =
      static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  unsigned *line = reinterpret_cast<unsigned *>(p.region + index * 8);
  const unsigned count = 64 / p.access_bytes;
  const unsigned stride = p.access_bytes / 4;
  unsigned sum = 0;
  for (unsigned i = 0; i < count; ++i) {
    unsigned *at = line + i * stride;
    switch (p.access_bytes) {
    case 4:
      if (p.write != 0) {
        *at = i;
      } else {
        sum ^= *const_cast<const volatile unsigned *>(at);
      }
      break;
    case 8:
      if (p.write != 0) {
        *reinterpret_cast<unsigned long long *>(at) = i;
      } else {
        sum ^= static_cast<unsigned>(*const_cast<const volatile unsigned long long *>(
            reinterpret_cast<unsigned long long *>(at)));
      }
      break;
    default:
      if (p.write != 0) {
        store16(at, i);
      } else {
        sum ^= load16(at);
      }
      break;
    }
  }

  if (p.write == 0) {
    p.sink[index % p.sink_words] = sum;
  }
}

/// Plays one side of a word-sized ping-pong through memory, one thread in one block. The initiator
/// writes first. A side that waits longer than `spin_limit` reads gives up and records where.
extern "C" __global__ void doorbell(DoorbellParams p) {
  volatile unsigned *request = p.request;
  volatile unsigned *reply = p.reply;
  for (unsigned i = 1; i <= p.iterations; ++i) {
    if (p.initiator != 0) {
      *reply = i;
      __threadfence_system();
    }

    unsigned spins = 0;
    while (*request != i) {
      spins += 1;
      if (spins >= p.spin_limit) {
        *p.status = i;
        __threadfence_system();
        return;
      }
    }

    if (p.initiator == 0) {
      *reply = i;
      __threadfence_system();
    }
  }

  *p.status = 0xffffffffu;
  __threadfence_system();
}
