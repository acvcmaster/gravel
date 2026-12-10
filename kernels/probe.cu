// Measurement kernels: launch cost, host memory bandwidth and doorbell latency.
#include "gravel_params.h"

/// Does nothing, to price a launch.
extern "C" __global__ void noop(NoopParams p) { (void)p; }

/// Reads or writes 64 bytes per thread of host-mapped memory, walking it in address order.
extern "C" __global__ void host_traffic(HostTrafficParams p) {
  const unsigned long long index =
      static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  unsigned long long *line = p.region + index * 8;
  if (p.write != 0) {
    for (unsigned i = 0; i < 8; ++i) {
      line[i] = index + i;
    }

    return;
  }

  unsigned long long sum = 0;
  for (unsigned i = 0; i < 8; ++i) {
    sum += *const_cast<const volatile unsigned long long *>(line + i);
  }

  p.sink[index % p.sink_words] = sum;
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
