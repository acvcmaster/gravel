// The peer card's side of the exchange: taking a layer's work, and sending back what it computed.
//
// Between the two run `moe_gate_up` and `moe_down`, the main card's kernels. How the exchange works and why is in
// `docs/spec/peer-mode.md`, and its memory is laid out in `moe::peer`.
#include "moe.cuh"

/// Rows whose inputs are loaded ahead, so that their trips over the bus overlap.
#define FETCH_BATCH 8u
/// Blocks that answer for one row. Same as in `moe::peer`.
#define REPLY_PARTS 4u

/// Waits for this window's doorbell. Returns its counts, or 0 if it did not ring in time. After that, the other
/// layers of the window do not wait at all.
__device__ __forceinline__ unsigned wait_for_doorbell(const MoeParams &p) {
  const unsigned window = *p.window;
  const unsigned long long limit = *p.peer.late == window ? 0 : p.timeout_ns;
  const unsigned long long start = now_ns();
  do {
    unsigned long long bell;
    asm volatile("ld.global.acquire.sys.b64 %0, [%1];"
                 : "=l"(bell)
                 : "l"(p.peer.doorbell)
                 : "memory");
    if (static_cast<unsigned>(bell) == window) {
      p.peer.times[3] = now_ns();
      return static_cast<unsigned>(bell >> 32);
    }
  } while (now_ns() - start < limit);

  *p.peer.late = window;
  return 0;
}

/// Waits for the main card and copies a layer's jobs, runs and inputs into this card's memory. One block of 256
/// threads, 16 bytes each.
extern "C" __global__ void peer_fetch(MoeParams p) {
  __shared__ unsigned counts;
  const unsigned t = threadIdx.x;
  if (t == 0) {
    counts = wait_for_doorbell(p);
    p.plan->jobs = counts >> 16;
    p.plan->replied = 0;
  }

  BARRIER();
  const unsigned runs = counts & 0xffffu;
  const unsigned jobs = counts >> 16;
  if (jobs == 0) {
    return;
  }

  for (unsigned row = t; row < p.rows; row += blockDim.x) {
    p.resident[row] = 0;
  }

  BARRIER();
  for (unsigned i = t; i < runs; i += blockDim.x) {
    unsigned run[4];
    load_mapped(run, p.peer.runs + i);
    store_words(p.runs + i, run);
    atomicOr(&p.resident[run[0]], 1u << run[1]);
  }

  for (unsigned i = t; i < jobs; i += blockDim.x) {
    unsigned job[4];
    load_mapped(job, p.peer.jobs + i);
    store_words(p.jobs + i, job);
  }

  // Rows without work here hold what an earlier window left, and nobody reads them.
  unsigned short *inputs = const_cast<unsigned short *>(p.x);
  for (unsigned row = 0; row < p.rows; row += FETCH_BATCH) {
    unsigned words[FETCH_BATCH][4];
#pragma unroll
    for (unsigned i = 0; i < FETCH_BATCH; ++i) {
      if (row + i < p.rows) {
        load_mapped(words[i], p.peer.fallback.inputs + (row + i) * GRAVEL_EXPERT_INPUT + t * 8);
      }
    }

#pragma unroll
    for (unsigned i = 0; i < FETCH_BATCH; ++i) {
      if (row + i < p.rows) {
        store_words(inputs + (row + i) * GRAVEL_EXPERT_INPUT + t * 8, words[i]);
      }
    }
  }
}

/// Sends back each row's outputs, summed in ascending expert order or one by one, and then the reply word. Every
/// block takes a quarter of a row, and the last one to finish replies.
extern "C" __global__ void peer_reply(MoeParams p) {
  if (p.plan->jobs == 0) {
    return;
  }

  const unsigned row = blockIdx.x / REPLY_PARTS;
  const unsigned first = blockIdx.x % REPLY_PARTS * blockDim.x * 4 + threadIdx.x * 4;
  const unsigned ranks = p.resident[row];
  float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (unsigned rank = 0; rank < MOE_PER_ROW; ++rank) {
    if ((ranks >> rank & 1u) == 0) {
      continue;
    }

    const unsigned at = (row * MOE_PER_ROW + rank) * GRAVEL_EXPERT_INPUT + first;
    unsigned words[4];
    load_words(words, p.outputs + at);
    if (p.peer.outputs != 0) {
      store_words(p.peer.partial + at, words);
    }

    for (unsigned i = 0; i < 4; ++i) {
      total[i] += acc_to_f32(words[i]);
    }
  }

  if (ranks != 0 && p.peer.outputs == 0) {
    const unsigned words[4] = {__float_as_uint(total[0]), __float_as_uint(total[1]),
                               __float_as_uint(total[2]), __float_as_uint(total[3])};
    store_words(p.peer.partial + row * GRAVEL_EXPERT_INPUT + first, words);
  }

  __threadfence_system();
  BARRIER();
  if (threadIdx.x != 0 || atomicAdd(&p.plan->replied, 1u) + 1 != gridDim.x) {
    return;
  }

  __threadfence_system();
  p.peer.times[4] = now_ns();
  p.peer.reply[1] = 0;
  asm volatile("st.global.release.sys.b32 [%0], %1;"
               :
               : "l"(p.peer.reply), "r"(*p.window)
               : "memory");
}
