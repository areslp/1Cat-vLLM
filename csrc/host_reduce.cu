// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Two-rank and four-rank FP16 all-reduce + two-rank DCP=2 Q-exchange and
// LSE-combine+gate through pinned host memory, for GPU groups without peer
// access (PCIe boxes with P2P disabled, KVM guests, mismatched boards).
//
// Supported modes:
//   - world_size == 2: direct 1-shot FP16 exchange (bit-exact):
//     out = mine + peer in FP16, commutative -> identical bits on both ranks.
//   - world_size == 4:
//       * Direct 1-shot (small payloads < striped_min_bytes): deterministic
//         FP32-accumulated ((r0+r1)+(r2+r3)) -> FP16.
//       * 2-phase NUMA-local Striped Reduce-Scatter + All-Gather: each rank
//         writes its reduced 1/4 slice to its OWN NUMA-local output slot,
//         cutting peer H2D reads from 3x to 1.5x and avoiding remote writes.
//       * 3-phase PHB-first Hierarchical 2x2 (optional, VLLM_HOST_REDUCE_HIER_MIN_BYTES):
//         intra-NUMA pair reduce (0<->1 on NUMA0, 2<->3 on NUMA1) -> single
//         cross-NUMA exchange (0<->2, 1<->3) -> intra-NUMA gather.
//   - Fused sum2 (host_reduce4_sum2_out): folds (input_a + input_b) directly
//     into the write phase without an intermediate buffer or kernel.
//   - 2-rank Host-SHM DCP=2 (dcp2_host_q_prep, dcp2_host_combine_gate):
//     NUMA-local pinned host SHM replacement for NCCL AllGather + SendRecv
//     in QSA DCP=2 decode/verify, supporting M <= 256, 100% CUDA-graph safe.
//
// The exchange kernel is adapted from kernels/skinny_ar.cu of
// mzen17/v100-skinny-unify (https://github.com/mzen17/v100-skinny-unify),
// which carries this notice:
//
//   MIT License. Copyright (c) 2026 v100-skinny contributors
//
//   Permission is hereby granted, free of charge, to any person obtaining a
//   copy of this software and associated documentation files (the
//   "Software"), to deal in the Software without restriction, including
//   without limitation the rights to use, copy, modify, merge, publish,
//   distribute, sublicense, and/or sell copies of the Software, and to permit
//   persons to whom the Software is furnished to do so, subject to the
//   following conditions:
//
//   The above copyright notice and this permission notice shall be included
//   in all copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
//   OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
//   MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
//   NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
//   DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
//   OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
//   USE OR OTHER DEALINGS IN THE SOFTWARE.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <torch/all.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr int kMaxRanks = 4;
constexpr int kMaxBlocks2 = 16;
constexpr int kMaxBlocks4 = 64;
constexpr int kMaxChunks = 64;
constexpr int kThreads = 256;
constexpr int kFlagStride = 32;  // one 128-byte cache line per flag

// Flags layout (3 flag banks for up to 3-phase hierarchical reduction):
//   f1, f2, f3: each [parity 2][rank 4][kMaxChunks] * kFlagStride uints (64 KiB)
constexpr size_t kHalfFlagsUints =
    2ull * kMaxRanks * kMaxChunks * kFlagStride;
constexpr size_t kFlagsBytes = 3ull * kHalfFlagsUints * sizeof(unsigned);

struct Channel {
  void* host = nullptr;
  void* dev = nullptr;
  size_t map_bytes = 0;
  size_t slot_bytes = 0;
  unsigned* counters = nullptr;  // [0] call sequence, [1] finished blocks
  int rank = -1;
  int world_size = 2;
  int device = -1;
  size_t striped_min_bytes = 98304;      // 96 KiB default
  size_t hier_min_bytes = (1ull << 30);  // disabled unless explicitly enabled
  int max_blocks = kMaxBlocks4;
};

std::mutex channels_mutex;
std::vector<std::unique_ptr<Channel>> channels;

Channel& channel(int64_t handle) {
  std::lock_guard<std::mutex> lock(channels_mutex);
  TORCH_CHECK(handle >= 0 && handle < static_cast<int64_t>(channels.size()) &&
                  channels[handle],
              "host_reduce: unknown handle ", handle);
  return *channels[handle];
}

__device__ __forceinline__ int4 load_volatile(const int4* p) {
  int4 v;
  asm volatile("ld.volatile.global.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ float load_float_volatile(const float* p) {
  float v;
  asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned load_flag_volatile(const unsigned* p) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void store_flag_volatile(unsigned* p, unsigned v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"(p), "r"(v));
}

__device__ __forceinline__ int4 add_half8(int4 a, int4 b) {
  const half2* pa = reinterpret_cast<const half2*>(&a);
  const half2* pb = reinterpret_cast<const half2*>(&b);
  int4 o;
  half2* po = reinterpret_cast<half2*>(&o);
#pragma unroll
  for (int i = 0; i < 4; i++) po[i] = __hadd2(pa[i], pb[i]);
  return o;
}

// Deterministic FP32-accumulated 4-way FP16 sum: ((r0 + r1) + (r2 + r3)).
// Identical bit output on all 4 ranks regardless of local rank id.
__device__ __forceinline__ int4 add4_fp32_to_half8(int4 r0, int4 r1, int4 r2,
                                                   int4 r3) {
  const half2* p0 = reinterpret_cast<const half2*>(&r0);
  const half2* p1 = reinterpret_cast<const half2*>(&r1);
  const half2* p2 = reinterpret_cast<const half2*>(&r2);
  const half2* p3 = reinterpret_cast<const half2*>(&r3);
  int4 o;
  half2* po = reinterpret_cast<half2*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f0 = __half22float2(p0[i]);
    float2 f1 = __half22float2(p1[i]);
    float2 f2 = __half22float2(p2[i]);
    float2 f3 = __half22float2(p3[i]);
    float s0 = (f0.x + f1.x) + (f2.x + f3.x);
    float s1 = (f0.y + f1.y) + (f2.y + f3.y);
    po[i] = __floats2half2_rn(s0, s1);
  }
  return o;
}

__host__ __device__ __forceinline__ unsigned* flag_ptr(unsigned* base, int parity,
                                              int r, int chunk) {
  return base +
         (static_cast<size_t>(parity * kMaxRanks + r) * kMaxChunks + chunk) *
             kFlagStride;
}

__device__ __forceinline__ void advance_counters(unsigned* counters,
                                                 unsigned seq) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned finished = atomicAdd(counters + 1, 1u);
    if (finished == gridDim.x - 1) {
      counters[1] = 0;
      __threadfence();
      *reinterpret_cast<volatile unsigned*>(counters) = seq;
    }
  }
}

// ---------------- 2-rank kernel (original bit-exact path) ----------------
template <bool kSum2>
__global__ void __launch_bounds__(kThreads)
    host_reduce_kernel_2(const int4* __restrict__ x,
                         const int4* __restrict__ x2, int4* __restrict__ out,
                         int n8, unsigned* flags, int4* data, int rank,
                         int slot_int4, unsigned* counters) {
  __shared__ unsigned s_seq;
  if (threadIdx.x == 0) {
    s_seq = *reinterpret_cast<volatile unsigned*>(counters) + 1u;
  }
  __syncthreads();
  const unsigned seq = s_seq;
  const int parity = seq & 1u;
  const int peer = rank ^ 1;
  int4* my_slot = data + static_cast<size_t>(parity * 2 + rank) * slot_int4;
  const int4* peer_slot =
      data + static_cast<size_t>(parity * 2 + peer) * slot_int4;
  unsigned* my_flag = flag_ptr(flags, parity, rank, blockIdx.x);
  const unsigned* peer_flag = flag_ptr(flags, parity, peer, blockIdx.x);

  const int per_block = (n8 + gridDim.x - 1) / gridDim.x;
  const int begin = blockIdx.x * per_block;
  const int end = min(n8, begin + per_block);

  for (int i = begin + threadIdx.x; i < end; i += kThreads) {
    int4 v = kSum2 ? add_half8(x[i], x2[i]) : x[i];
    my_slot[i] = v;
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    store_flag_volatile(my_flag, seq);
    while (load_flag_volatile(peer_flag) != seq) {
    }
  }
  __syncthreads();
  for (int i = begin + threadIdx.x; i < end; i += kThreads) {
    int4 v = kSum2 ? add_half8(x[i], x2[i]) : x[i];
    out[i] = add_half8(v, load_volatile(peer_slot + i));
  }
  advance_counters(counters, seq);
}

// ---------------- 4-rank Direct 1-Shot kernel (small payloads) ----------------
template <bool kSum2>
__global__ void __launch_bounds__(kThreads)
    host_reduce_kernel_4_direct(const int4* __restrict__ x,
                                const int4* __restrict__ x2,
                                int4* __restrict__ out, int n8,
                                unsigned* flags1, int4* in_data, int rank,
                                int slot_int4, unsigned* counters) {
  __shared__ unsigned s_seq;
  if (threadIdx.x == 0) {
    s_seq = *reinterpret_cast<volatile unsigned*>(counters) + 1u;
  }
  __syncthreads();
  const unsigned seq = s_seq;
  const int parity = seq & 1u;

  const int4* s0 = in_data + static_cast<size_t>(parity * 4 + 0) * slot_int4;
  const int4* s1 = in_data + static_cast<size_t>(parity * 4 + 1) * slot_int4;
  const int4* s2 = in_data + static_cast<size_t>(parity * 4 + 2) * slot_int4;
  const int4* s3 = in_data + static_cast<size_t>(parity * 4 + 3) * slot_int4;
  int4* my_slot = in_data + static_cast<size_t>(parity * 4 + rank) * slot_int4;

  const int per_block = (n8 + gridDim.x - 1) / gridDim.x;
  const int begin = blockIdx.x * per_block;
  const int end = min(n8, begin + per_block);

  const bool single_iter = (end - begin) <= kThreads;
  int4 cached_mine = make_int4(0, 0, 0, 0);
  if (single_iter) {
    const int i = begin + threadIdx.x;
    if (i < end) {
      cached_mine = kSum2 ? add_half8(x[i], x2[i]) : x[i];
      my_slot[i] = cached_mine;
    }
  } else {
    for (int i = begin + threadIdx.x; i < end; i += kThreads) {
      my_slot[i] = kSum2 ? add_half8(x[i], x2[i]) : x[i];
    }
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    store_flag_volatile(flag_ptr(flags1, parity, rank, blockIdx.x), seq);
    const unsigned* pf0 = flag_ptr(flags1, parity, (rank + 1) & 3, blockIdx.x);
    const unsigned* pf1 = flag_ptr(flags1, parity, (rank + 2) & 3, blockIdx.x);
    const unsigned* pf2 = flag_ptr(flags1, parity, (rank + 3) & 3, blockIdx.x);
    while (load_flag_volatile(pf0) != seq || load_flag_volatile(pf1) != seq ||
           load_flag_volatile(pf2) != seq) {
    }
  }
  __syncthreads();

  if (single_iter) {
    const int i = begin + threadIdx.x;
    if (i < end) {
      int4 r0 = (rank == 0) ? cached_mine : load_volatile(s0 + i);
      int4 r1 = (rank == 1) ? cached_mine : load_volatile(s1 + i);
      int4 r2 = (rank == 2) ? cached_mine : load_volatile(s2 + i);
      int4 r3 = (rank == 3) ? cached_mine : load_volatile(s3 + i);
      out[i] = add4_fp32_to_half8(r0, r1, r2, r3);
    }
  } else {
    for (int i = begin + threadIdx.x; i < end; i += kThreads) {
      int4 mine = kSum2 ? add_half8(x[i], x2[i]) : x[i];
      int4 r0 = (rank == 0) ? mine : load_volatile(s0 + i);
      int4 r1 = (rank == 1) ? mine : load_volatile(s1 + i);
      int4 r2 = (rank == 2) ? mine : load_volatile(s2 + i);
      int4 r3 = (rank == 3) ? mine : load_volatile(s3 + i);
      out[i] = add4_fp32_to_half8(r0, r1, r2, r3);
    }
  }
  advance_counters(counters, seq);
}

__device__ __forceinline__ void signal_and_wait_4(unsigned* flags, int parity,
                                                  int rank, unsigned seq) {
  if (threadIdx.x == 0) {
    store_flag_volatile(flag_ptr(flags, parity, rank, blockIdx.x), seq);
  }
  if (threadIdx.x < 32) {
    __syncwarp();
    if (threadIdx.x < 3) {
      const int peer = (rank + 1 + threadIdx.x) & 3;
      const unsigned* ready = flag_ptr(flags, parity, peer, blockIdx.x);
      while (load_flag_volatile(ready) != seq) {
      }
    }
  }
}

// ---------------- 4-rank NUMA-Local 2-Phase Striped kernel ----------------
// Each rank owns its own NUMA-local input slot AND NUMA-local output slot
// (no remote QPI writes in Phase 2!).
template <bool kSum2>
__global__ void __launch_bounds__(kThreads)
    host_reduce_kernel_4_striped(const int4* __restrict__ x,
                                 const int4* __restrict__ x2,
                                 int4* __restrict__ out, int n8,
                                 unsigned* flags1, unsigned* flags2,
                                 int4* in_data, int4* out_data, int rank,
                                 int slot_int4, unsigned* counters) {
  __shared__ unsigned s_seq;
  if (threadIdx.x == 0) {
    s_seq = *reinterpret_cast<volatile unsigned*>(counters) + 1u;
  }
  __syncthreads();
  const unsigned seq = s_seq;
  const int parity = seq & 1u;

  const int4* s0 = in_data + static_cast<size_t>(parity * 4 + 0) * slot_int4;
  const int4* s1 = in_data + static_cast<size_t>(parity * 4 + 1) * slot_int4;
  const int4* s2 = in_data + static_cast<size_t>(parity * 4 + 2) * slot_int4;
  const int4* s3 = in_data + static_cast<size_t>(parity * 4 + 3) * slot_int4;
  int4* my_slot = in_data + static_cast<size_t>(parity * 4 + rank) * slot_int4;
  int4* my_out_slot =
      out_data + static_cast<size_t>(parity * 4 + rank) * slot_int4;

  const int span = (n8 + gridDim.x - 1) / gridDim.x;
  const int per_block = (span + 31) & ~31;
  const int begin = blockIdx.x * per_block;
  const int end = min(n8, begin + per_block);
  const int len = max(0, end - begin);
  const int sub = ((len + 31) >> 5) * 8;

  const int peers[3] = {(rank + 1) & 3, (rank + 2) & 3, (rank + 3) & 3};
  int starts[3];
#pragma unroll
  for (int peer = 0; peer < 3; ++peer) {
    starts[peer] = min(end, begin + peers[peer] * sub);
    const int limit = min(end, starts[peer] + sub);
    for (int index = starts[peer] + threadIdx.x; index < limit;
         index += kThreads) {
      my_slot[index] = kSum2 ? add_half8(x[index], x2[index]) : x[index];
    }
  }
  __threadfence_system();
  __syncthreads();
  signal_and_wait_4(flags1, parity, rank, seq);
  __syncthreads();

  // Phase 2: reduce THIS rank's 1/4 sub-slice and write to own NUMA-local out slot
  const int my_beg = min(end, begin + rank * sub);
  const int my_end = min(end, my_beg + sub);
  for (int i = my_beg + threadIdx.x; i < my_end; i += kThreads) {
    int4 mine = kSum2 ? add_half8(x[i], x2[i]) : x[i];
    int4 r0 = (rank == 0) ? mine : load_volatile(s0 + i);
    int4 r1 = (rank == 1) ? mine : load_volatile(s1 + i);
    int4 r2 = (rank == 2) ? mine : load_volatile(s2 + i);
    int4 r3 = (rank == 3) ? mine : load_volatile(s3 + i);
    int4 sum = add4_fp32_to_half8(r0, r1, r2, r3);
    out[i] = sum;
    my_out_slot[i] = sum;
  }
  __threadfence_system();
  __syncthreads();
  signal_and_wait_4(flags2, parity, rank, seq);
  __syncthreads();

  // Phase 3: gather the 3 peers' reduced sub-slices from their NUMA-local out slots
  for (int offset = threadIdx.x; offset < sub; offset += kThreads) {
    int4 values[3];
#pragma unroll
    for (int peer = 0; peer < 3; ++peer) {
      const int index = starts[peer] + offset;
      if (index < end) {
        const size_t slot = static_cast<size_t>(parity * 4 + peers[peer]);
        values[peer] = load_volatile(out_data + slot * slot_int4 + index);
      }
    }
#pragma unroll
    for (int peer = 0; peer < 3; ++peer) {
      const int index = starts[peer] + offset;
      if (index < end) out[index] = values[peer];
    }
  }
  advance_counters(counters, seq);
}

// ---------------- 4-rank PHB-First Hierarchical 2x2 kernel ----------------
// Exploits dual-socket (0,1) on NUMA0 and (2,3) on NUMA1:
//   Phase 1 (intra-NUMA): write OTHER half (0.5x D2H local) -> wait pair_peer
//   Phase 2 (cross-NUMA): sum own half (r0+r1 or r2+r3), write 0.5x local ->
//                         wait cross_peer (0<->2, 1<->3), read 0.5x cross-NUMA,
//                         add -> final out[own_half] + write 0.5x local
//   Phase 3 (intra-NUMA): wait pair_peer, read 0.5x local -> out[other_half]
// Cross-socket QPI traffic drops from 1.5x -> 0.5x (3x reduction)!
// Bit-identical across all 4 ranks: ((r0 +_16 r1) +_16 (r2 +_16 r3)).
template <bool kSum2>
__global__ void __launch_bounds__(kThreads)
    host_reduce_kernel_4_hier(const int4* __restrict__ x,
                              const int4* __restrict__ x2,
                              int4* __restrict__ out, int n8,
                              unsigned* flags1, unsigned* flags2,
                              unsigned* flags3, int4* in_data, int4* out_data,
                              int rank, int slot_int4, unsigned* counters) {
  __shared__ unsigned s_seq;
  if (threadIdx.x == 0) {
    s_seq = *reinterpret_cast<volatile unsigned*>(counters) + 1u;
  }
  __syncthreads();
  const unsigned seq = s_seq;
  const int parity = seq & 1u;

  const int pair_peer = rank ^ 1;   // same NUMA / PHB
  const int cross_peer = rank ^ 2;  // opposite NUMA, same half
  const int my_half = rank & 1;

  int4* my_in = in_data + static_cast<size_t>(parity * 4 + rank) * slot_int4;
  const int4* pair_in =
      in_data + static_cast<size_t>(parity * 4 + pair_peer) * slot_int4;
  int4* my_out = out_data + static_cast<size_t>(parity * 4 + rank) * slot_int4;
  const int4* cross_out =
      out_data + static_cast<size_t>(parity * 4 + cross_peer) * slot_int4;

  const int per_block = (n8 + gridDim.x - 1) / gridDim.x;
  const int begin = blockIdx.x * per_block;
  const int end = min(n8, begin + per_block);
  const int mid = min(end, begin + ((end - begin + 1) >> 1));

  const int my_beg = (my_half == 0) ? begin : mid;
  const int my_end = (my_half == 0) ? mid : end;
  const int oth_beg = (my_half == 0) ? mid : begin;
  const int oth_end = (my_half == 0) ? end : mid;

  // Phase 1: publish OTHER half to own NUMA-local in_slot (0.5x D2H)
  for (int i = oth_beg + threadIdx.x; i < oth_end; i += kThreads) {
    my_in[i] = kSum2 ? add_half8(x[i], x2[i]) : x[i];
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    store_flag_volatile(flag_ptr(flags1, parity, rank, blockIdx.x), seq);
    const unsigned* pf = flag_ptr(flags1, parity, pair_peer, blockIdx.x);
    while (load_flag_volatile(pf) != seq) {
    }
  }
  __syncthreads();

  // Phase 2: reduce own half intra-NUMA -> cache in HBM out[i] & publish my_out[i]
  for (int i = my_beg + threadIdx.x; i < my_end; i += kThreads) {
    int4 mine = kSum2 ? add_half8(x[i], x2[i]) : x[i];
    int4 psum = add_half8(mine, load_volatile(pair_in + i));
    out[i] = psum;
    my_out[i] = psum;
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    store_flag_volatile(flag_ptr(flags2, parity, rank, blockIdx.x), seq);
    const unsigned* cf = flag_ptr(flags2, parity, cross_peer, blockIdx.x);
    while (load_flag_volatile(cf) != seq) {
    }
  }
  __syncthreads();

  // Phase 3: cross-NUMA add using cached HBM out[i] -> write final to out & my_in
  for (int i = my_beg + threadIdx.x; i < my_end; i += kThreads) {
    int4 p_mine = out[i];
    int4 p_cross = load_volatile(cross_out + i);
    int4 fin = add_half8(p_mine, p_cross);
    out[i] = fin;
    my_in[i] = fin;
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    store_flag_volatile(flag_ptr(flags3, parity, rank, blockIdx.x), seq);
    const unsigned* pf = flag_ptr(flags3, parity, pair_peer, blockIdx.x);
    while (load_flag_volatile(pf) != seq) {
    }
  }
  __syncthreads();

  // Phase 4: intra-NUMA gather of other half from pair_in[oth_half]
  for (int i = oth_beg + threadIdx.x; i < oth_end; i += kThreads) {
    out[i] = load_volatile(pair_in + i);
  }
  advance_counters(counters, seq);
}

int64_t open_channel_n(const std::string& path, int64_t rank,
                       int64_t world_size, int64_t max_bytes) {
  TORCH_CHECK(world_size == 2 || world_size == 4,
              "host_reduce supports world_size 2 or 4, got ", world_size);
  TORCH_CHECK(rank >= 0 && rank < world_size, "host_reduce: invalid rank ",
              rank);
  TORCH_CHECK(max_bytes > 0 && max_bytes % 16 == 0 && max_bytes <= (1LL << 25),
              "host_reduce: invalid max_bytes ", max_bytes);

  auto ch = std::make_unique<Channel>();
  ch->rank = static_cast<int>(rank);
  ch->world_size = static_cast<int>(world_size);
  ch->slot_bytes = static_cast<size_t>(max_bytes);
  if (const char* env = std::getenv("VLLM_HOST_REDUCE_STRIPED_MIN_BYTES")) {
    long long v = std::atoll(env);
    if (v >= 0) ch->striped_min_bytes = static_cast<size_t>(v);
  }
  if (const char* env = std::getenv("VLLM_HOST_REDUCE_HIER_MIN_BYTES")) {
    long long v = std::atoll(env);
    if (v >= 0) ch->hier_min_bytes = static_cast<size_t>(v);
  }
  if (const char* env = std::getenv("VLLM_HOST_REDUCE_MAX_BLOCKS")) {
    int v = std::atoi(env);
    if (v >= 1 && v <= kMaxBlocks4) ch->max_blocks = v;
  }
  // world_size == 2: 4 slots (2 parity * 2 ranks)
  // world_size == 4: 16 slots (2 parity * 4 in_ranks + 2 parity * 4 out_ranks)
  const size_t data_slots = (world_size == 2) ? 4ull : 16ull;
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  ch->map_bytes =
      (kFlagsBytes + data_slots * ch->slot_bytes + page - 1) / page * page;

  const int fd = open(path.c_str(), O_RDWR | O_CREAT, 0600);
  TORCH_CHECK(fd >= 0, "host_reduce: cannot open ", path, ": ",
              std::strerror(errno));
  const bool sized = ftruncate(fd, static_cast<off_t>(ch->map_bytes)) == 0;
  void* host = sized ? mmap(nullptr, ch->map_bytes, PROT_READ | PROT_WRITE,
                            MAP_SHARED, fd, 0)
                     : MAP_FAILED;
  const int error = errno;
  close(fd);
  TORCH_CHECK(sized, "host_reduce: ftruncate failed: ", std::strerror(error));
  TORCH_CHECK(host != MAP_FAILED,
              "host_reduce: mmap failed: ", std::strerror(error));
  ch->host = host;

  // First-touch OWN flags, OWN in_slots, and OWN out_slots on THIS worker's
  // NUMA node before pinning.
  unsigned* flags1 = static_cast<unsigned*>(host);
  unsigned* flags2 = flags1 + kHalfFlagsUints;
  unsigned* flags3 = flags2 + kHalfFlagsUints;
  char* data_base = static_cast<char*>(host) + kFlagsBytes;
  for (int parity = 0; parity < 2; parity++) {
    std::memset(flag_ptr(flags1, parity, ch->rank, 0), 0,
                static_cast<size_t>(kMaxChunks) * kFlagStride * sizeof(unsigned));
    std::memset(flag_ptr(flags2, parity, ch->rank, 0), 0,
                static_cast<size_t>(kMaxChunks) * kFlagStride * sizeof(unsigned));
    std::memset(flag_ptr(flags3, parity, ch->rank, 0), 0,
                static_cast<size_t>(kMaxChunks) * kFlagStride * sizeof(unsigned));
    std::memset(
        data_base + static_cast<size_t>(parity * ch->world_size + ch->rank) *
                        ch->slot_bytes,
        0, ch->slot_bytes);
    if (ch->world_size == 4) {
      std::memset(
          data_base + static_cast<size_t>(8 + parity * 4 + ch->rank) *
                          ch->slot_bytes,
          0, ch->slot_bytes);
    }
  }

  C10_CUDA_CHECK(cudaGetDevice(&ch->device));
  cudaError_t err =
      cudaHostRegister(host, ch->map_bytes, cudaHostRegisterMapped);
  if (err == cudaSuccess) err = cudaHostGetDevicePointer(&ch->dev, host, 0);
  if (err == cudaSuccess) err = cudaMalloc(&ch->counters, 2 * sizeof(unsigned));
  if (err == cudaSuccess) {
    err = cudaMemset(ch->counters, 0, 2 * sizeof(unsigned));
  }
  if (err != cudaSuccess) {
    if (ch->counters) cudaFree(ch->counters);
    if (ch->dev) cudaHostUnregister(host);
    munmap(host, ch->map_bytes);
    C10_CUDA_CHECK(err);
  }

  std::lock_guard<std::mutex> lock(channels_mutex);
  for (size_t i = 0; i < channels.size(); i++) {
    if (!channels[i]) {
      channels[i] = std::move(ch);
      return static_cast<int64_t>(i);
    }
  }
  channels.push_back(std::move(ch));
  return static_cast<int64_t>(channels.size() - 1);
}

#ifndef VLLM_HOST_REDUCE_SHIM_ONLY
int64_t open_channel(const std::string& path, int64_t rank, int64_t max_bytes) {
  return open_channel_n(path, rank, 2, max_bytes);
}
#endif

void close_channel(int64_t handle) {
  std::unique_ptr<Channel> ch;
  {
    std::lock_guard<std::mutex> lock(channels_mutex);
    TORCH_CHECK(handle >= 0 && handle < static_cast<int64_t>(channels.size()) &&
                    channels[handle],
                "host_reduce: unknown handle ", handle);
    ch = std::move(channels[handle]);
  }
  const c10::cuda::CUDAGuard guard(ch->device);
  cudaDeviceSynchronize();
  cudaFree(ch->counters);
  cudaHostUnregister(ch->host);
  munmap(ch->host, ch->map_bytes);
}

template <bool kSum2>
void launch_host_reduce(torch::Tensor output, torch::Tensor input,
                        const torch::Tensor* input_b, int64_t handle,
                        int forced_mode = -1) {
  Channel& ch = channel(handle);
  TORCH_CHECK(input.is_cuda() && input.is_contiguous() &&
                  input.scalar_type() == at::kHalf,
              "host_reduce: input must be contiguous CUDA float16");
  TORCH_CHECK(output.is_cuda() && output.is_contiguous() &&
                  output.sizes() == input.sizes() &&
                  output.scalar_type() == at::kHalf &&
                  output.device() == input.device(),
              "host_reduce: output must match input");
  if constexpr (kSum2) {
    TORCH_CHECK(input_b != nullptr && input_b->is_cuda() &&
                    input_b->is_contiguous() &&
                    input_b->sizes() == input.sizes() &&
                    input_b->scalar_type() == at::kHalf &&
                    input_b->device() == input.device(),
                "host_reduce_sum2: input_b must match input");
  }
  const int64_t bytes = input.numel() * 2;
  TORCH_CHECK(bytes > 0 && bytes % 16 == 0 &&
                  bytes <= static_cast<int64_t>(ch.slot_bytes),
              "host_reduce: payload of ", bytes, " bytes outside the channel");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(input.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(output.data_ptr()) & 15) == 0,
              "host_reduce: 16-byte alignment required");
  if constexpr (kSum2) {
    TORCH_CHECK((reinterpret_cast<uintptr_t>(input_b->data_ptr()) & 15) == 0,
                "host_reduce_sum2: 16-byte alignment required");
  }

  const c10::cuda::CUDAGuard guard(input.device());
  const int n8 = static_cast<int>(bytes / 16);
  unsigned* flags1 = static_cast<unsigned*>(ch.dev);
  unsigned* flags2 = flags1 + kHalfFlagsUints;
  unsigned* flags3 = flags2 + kHalfFlagsUints;
  int4* in_data =
      reinterpret_cast<int4*>(static_cast<char*>(ch.dev) + kFlagsBytes);
  const int slot_int4 = static_cast<int>(ch.slot_bytes / 16);
  const int4* x_ptr = reinterpret_cast<const int4*>(input.data_ptr());
  const int4* x2_ptr =
      kSum2 ? reinterpret_cast<const int4*>(input_b->data_ptr()) : nullptr;
  int4* out_ptr = reinterpret_cast<int4*>(output.data_ptr());
  auto stream = at::cuda::getCurrentCUDAStream();

  if (ch.world_size == 2) {
    const int blocks =
        std::max(1, std::min(kMaxBlocks2, (n8 + kThreads - 1) / kThreads));
    host_reduce_kernel_2<kSum2><<<blocks, kThreads, 0, stream>>>(
        x_ptr, x2_ptr, out_ptr, n8, flags1, in_data, ch.rank, slot_int4,
        ch.counters);
  } else {
    int mode = forced_mode;
    if (mode < 0) {
      if (static_cast<size_t>(bytes) >= ch.hier_min_bytes) {
        mode = 2;
      } else if (static_cast<size_t>(bytes) >= ch.striped_min_bytes) {
        mode = 1;
      } else {
        mode = 0;
      }
    }
    int4* out_data = in_data + static_cast<size_t>(8) * slot_int4;
    if (mode == 0) {
      const int blocks =
          std::max(1, std::min(ch.max_blocks, (n8 + kThreads - 1) / kThreads));
      host_reduce_kernel_4_direct<kSum2><<<blocks, kThreads, 0, stream>>>(
          x_ptr, x2_ptr, out_ptr, n8, flags1, in_data, ch.rank, slot_int4,
          ch.counters);
    } else if (mode == 1) {
      const int blocks = std::max(
          1,
          std::min(ch.max_blocks, (n8 + (kThreads * 8) - 1) / (kThreads * 8)));
      host_reduce_kernel_4_striped<kSum2><<<blocks, kThreads, 0, stream>>>(
          x_ptr, x2_ptr, out_ptr, n8, flags1, flags2, in_data, out_data,
          ch.rank, slot_int4, ch.counters);
    } else {
      const int blocks = std::max(
          1, std::min(ch.max_blocks, (n8 + (kThreads * 2) - 1) / (kThreads * 2)));
      host_reduce_kernel_4_hier<kSum2><<<blocks, kThreads, 0, stream>>>(
          x_ptr, x2_ptr, out_ptr, n8, flags1, flags2, flags3, in_data, out_data,
          ch.rank, slot_int4, ch.counters);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void host_reduce_out(torch::Tensor output, torch::Tensor input,
                     int64_t handle) {
  launch_host_reduce<false>(output, input, nullptr, handle, -1);
}

void host_reduce_sum2_out(torch::Tensor output, torch::Tensor input_a,
                          torch::Tensor input_b, int64_t handle) {
  launch_host_reduce<true>(output, input_a, &input_b, handle, -1);
}

void host_reduce_mode_out(torch::Tensor output, torch::Tensor input,
                          int64_t handle, int64_t mode) {
  launch_host_reduce<false>(output, input, nullptr, handle,
                            static_cast<int>(mode));
}

// ---------------- 4-rank Direct Host-SHM AllGather kernel ----------------
// Gathers rank-local input [n8 int4s] from all 4 ranks into output [4, n8 int4s].
// Reuses the existing NUMA-local in_data slots and flags1 bank (zero extra SHM).
// Bit-exact for any 16-byte-aligned dtype (fp16/fp32/int32/int64), 100% graph-safe.
__global__ void __launch_bounds__(kThreads)
    host_reduce_kernel_4_allgather(const int4* __restrict__ x,
                                   int4* __restrict__ out, int n8,
                                   unsigned* flags1, int4* in_data, int rank,
                                   int slot_int4, unsigned* counters) {
  __shared__ unsigned s_seq;
  if (threadIdx.x == 0) {
    s_seq = *reinterpret_cast<volatile unsigned*>(counters) + 1u;
  }
  __syncthreads();
  const unsigned seq = s_seq;
  const int parity = seq & 1u;
  int4* my_in = in_data + static_cast<size_t>(parity * 4 + rank) * slot_int4;
  int4* my_out = out + static_cast<size_t>(rank) * n8;

  const int per_block = (n8 + gridDim.x - 1) / gridDim.x;
  const int begin = blockIdx.x * per_block;
  const int end = min(n8, begin + per_block);

  for (int i = begin + threadIdx.x; i < end; i += kThreads) {
    int4 v = x[i];
    my_in[i] = v;
    my_out[i] = v;
  }
  __threadfence_system();
  __syncthreads();

  if (threadIdx.x == 0) {
    store_flag_volatile(flag_ptr(flags1, parity, rank, blockIdx.x), seq);
#pragma unroll
    for (int step = 1; step < 4; ++step) {
      const int p = (rank + step) & 3;
      const unsigned* pf = flag_ptr(flags1, parity, p, blockIdx.x);
      while (load_flag_volatile(pf) != seq) {
      }
    }
  }
  __syncthreads();

#pragma unroll
  for (int step = 1; step < 4; ++step) {
    const int p = (rank + step) & 3;
    const int4* peer_in =
        in_data + static_cast<size_t>(parity * 4 + p) * slot_int4;
    int4* peer_out = out + static_cast<size_t>(p) * n8;
    for (int i = begin + threadIdx.x; i < end; i += kThreads) {
      peer_out[i] = load_volatile(peer_in + i);
    }
  }
  advance_counters(counters, seq);
}

void host_reduce4_allgather_out(torch::Tensor output, torch::Tensor input,
                                int64_t handle) {
  Channel& ch = channel(handle);
  TORCH_CHECK(ch.world_size == 4, "host_reduce4_allgather: requires world_size=4");
  TORCH_CHECK(input.is_cuda() && input.is_contiguous(),
              "host_reduce4_allgather: input must be contiguous CUDA tensor");
  TORCH_CHECK(output.is_cuda() && output.is_contiguous() &&
                  output.dtype() == input.dtype() &&
                  output.device() == input.device() &&
                  output.numel() == input.numel() * 4,
              "host_reduce4_allgather: output must be 4x input");
  const size_t bytes =
      static_cast<size_t>(input.numel()) * static_cast<size_t>(input.element_size());
  TORCH_CHECK(bytes > 0 && bytes <= ch.slot_bytes,
              "host_reduce4_allgather: payload ", bytes, " outside channel ", ch.slot_bytes);
  TORCH_CHECK(bytes % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0,
              "host_reduce4_allgather: 16-byte alignment required");
  const c10::cuda::CUDAGuard guard(input.device());
  const int n8 = static_cast<int>(bytes / 16);
  unsigned* flags1 = static_cast<unsigned*>(ch.dev);
  int4* in_data =
      reinterpret_cast<int4*>(static_cast<char*>(ch.dev) + kFlagsBytes);
  const int slot_int4 = static_cast<int>(ch.slot_bytes / 16);
  const int blocks =
      std::max(1, std::min(ch.max_blocks, (n8 + kThreads - 1) / kThreads));
  auto stream = at::cuda::getCurrentCUDAStream();
  host_reduce_kernel_4_allgather<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const int4*>(input.data_ptr()),
      reinterpret_cast<int4*>(output.data_ptr()), n8, flags1, in_data,
      ch.rank, slot_int4, ch.counters);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// ============================================================================
// 2-Rank Host-SHM Fused DCP=2 Q-Exchange & LSE-Combine+Gate
// ============================================================================
// For PCIe dual-socket hosts where (GPU0,GPU1) share NUMA0 and (GPU2,GPU3)
// share NUMA1, each DCP=2 pair exchanges Q [M, 6, 256] fp16 and (partial_out
// [M, 6, 256] fp32 + partial_lse [M, 6] fp32) through a NUMA-local pinned
// /dev/shm channel using 128-bit int4 bursts and 1 flag per CTA.
// Supports M <= max_m (default 256). 100% CUDA-graph safe.

constexpr int kDcp2HLocal = 6;
constexpr int kDcp2Dim = 256;
constexpr int kDcp2MaxBlocks = 64;
constexpr size_t kDcp2FlagUints =
    2ull * 2ull * kDcp2MaxBlocks * kFlagStride;  // [parity 2][rank 2][blocks]
constexpr size_t kDcp2FlagsBytes =
    2ull * kDcp2FlagUints * sizeof(unsigned);  // q_flags + o_flags

struct Dcp2Channel {
  void* host = nullptr;
  void* dev = nullptr;
  size_t map_bytes = 0;
  int max_m = 256;
  size_t q_slot_bytes = 0;   // per parity per rank (16B aligned)
  size_t o_slot_bytes = 0;   // per parity per rank (16B aligned)
  size_t lse_slot_bytes = 0; // per parity per rank (16B aligned)
  unsigned* q_counters = nullptr;
  unsigned* o_counters = nullptr;
  int rank = -1;
  int device = -1;
};

std::mutex dcp2_mutex;
std::vector<std::unique_ptr<Dcp2Channel>> dcp2_channels;

Dcp2Channel& dcp2_channel(int64_t handle) {
  std::lock_guard<std::mutex> lock(dcp2_mutex);
  TORCH_CHECK(handle >= 0 &&
                  handle < static_cast<int64_t>(dcp2_channels.size()) &&
                  dcp2_channels[handle],
              "dcp2_host: unknown handle ", handle);
  return *dcp2_channels[handle];
}

__host__ __device__ __forceinline__ unsigned* dcp2_flag_ptr(unsigned* base,
                                                            int parity, int r,
                                                            int blk) {
  return base +
         (static_cast<size_t>(parity * 2 + r) * kDcp2MaxBlocks + blk) *
             kFlagStride;
}

__global__ void __launch_bounds__(256) dcp2_host_q_prep_kernel(
    const half* __restrict__ query, int64_t qs0, int64_t qs1,
    half* __restrict__ gathered_q, const int64_t* __restrict__ positions,
    const int32_t* __restrict__ lengths, int64_t* __restrict__ local_positions,
    int32_t* __restrict__ local_lengths, unsigned* q_flags, int4* q_data,
    int q_slot_int4, unsigned* counters, int M, int num_reqs, int dcp_rank,
    int interleave) {
  __shared__ unsigned s_seq;
  if (threadIdx.x == 0) {
    s_seq = *reinterpret_cast<volatile unsigned*>(counters) + 1u;
  }
  __syncthreads();
  const unsigned seq = s_seq;
  const int parity = seq & 1u;
  const int peer = dcp_rank ^ 1;
  const int tx = threadIdx.x;

  // CTA 0 computes local_positions and local_lengths (supports M <= 256)
  if (blockIdx.x == 0) {
    const int cycle = 2 * interleave;
    const int rank_off = dcp_rank * interleave;
    if (tx < M) {
      int64_t p1 = positions[tx] + 1;
      if (p1 < 0) p1 = 0;
      const int64_t rem = p1 % cycle;
      int64_t extra = rem - rank_off;
      if (extra < 0) extra = 0;
      if (extra > interleave) extra = interleave;
      local_positions[tx] = (p1 / cycle) * interleave + extra - 1;
    }
    if (tx < num_reqs) {
      int32_t len = lengths[tx];
      if (len < 0) len = 0;
      const int32_t rem = len % cycle;
      int32_t extra = rem - rank_off;
      if (extra < 0) extra = 0;
      if (extra > interleave) extra = interleave;
      local_lengths[tx] = (len / cycle) * interleave + extra;
    }
  }

  int4* my_slot = q_data + static_cast<size_t>(parity * 2 + dcp_rank) * q_slot_int4;
  const int4* peer_slot =
      q_data + static_cast<size_t>(parity * 2 + peer) * q_slot_int4;

  // Each (m, h) head has 256 halfs = 32 int4s.
  // Total int4s = M * 6 * 32. Partition contiguous (m, h) pairs across CTAs.
  const int total_pairs = M * kDcp2HLocal;
  const int my_h0 = dcp_rank * kDcp2HLocal;
  const int peer_h0 = peer * kDcp2HLocal;
  const int pairs_per_blk = (total_pairs + gridDim.x - 1) / gridDim.x;
  const int p_beg = blockIdx.x * pairs_per_blk;
  const int p_end = min(total_pairs, p_beg + pairs_per_blk);
  const int n_int4 = (p_end - p_beg) * 32;

  // Phase 1: write local Q to own host slot + copy to gathered_q[:, my_h0:]
  for (int k = tx; k < n_int4; k += 256) {
    const int idx = p_beg + (k >> 5);
    const int lane32 = k & 31;
    const int m = idx / kDcp2HLocal;
    const int h = idx % kDcp2HLocal;
    const int4 v = *reinterpret_cast<const int4*>(
        query + static_cast<int64_t>(m) * qs0 + static_cast<int64_t>(h) * qs1 +
        lane32 * 8);
    my_slot[idx * 32 + lane32] = v;
    *reinterpret_cast<int4*>(
        gathered_q +
        (static_cast<int64_t>(m) * (2 * kDcp2HLocal) + my_h0 + h) * kDcp2Dim +
        lane32 * 8) = v;
  }

  __threadfence_system();
  __syncthreads();
  if (tx == 0) {
    store_flag_volatile(dcp2_flag_ptr(q_flags, parity, dcp_rank, blockIdx.x),
                        seq);
    const unsigned* pf = dcp2_flag_ptr(q_flags, parity, peer, blockIdx.x);
    while (load_flag_volatile(pf) != seq) {
    }
  }
  __syncthreads();

  // Phase 2: read peer Q from peer host slot into gathered_q[:, peer_h0:]
  for (int k = tx; k < n_int4; k += 256) {
    const int idx = p_beg + (k >> 5);
    const int lane32 = k & 31;
    const int m = idx / kDcp2HLocal;
    const int h = idx % kDcp2HLocal;
    const int4 v = load_volatile(peer_slot + idx * 32 + lane32);
    *reinterpret_cast<int4*>(
        gathered_q +
        (static_cast<int64_t>(m) * (2 * kDcp2HLocal) + peer_h0 + h) * kDcp2Dim +
        lane32 * 8) = v;
  }

  advance_counters(counters, seq);
}

__global__ void __launch_bounds__(256) dcp2_host_combine_gate_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse, const half* __restrict__ gate,
    int64_t gs0, int64_t gs1, half* __restrict__ out, int64_t os0, int64_t os1,
    unsigned* o_flags, int4* o_data, int o_slot_int4, float* lse_data,
    int lse_slot_floats, unsigned* counters, int M, int dcp_rank) {
  __shared__ unsigned s_seq;
  if (threadIdx.x == 0) {
    s_seq = *reinterpret_cast<volatile unsigned*>(counters) + 1u;
  }
  __syncthreads();
  const unsigned seq = s_seq;
  const int parity = seq & 1u;
  const int peer = dcp_rank ^ 1;
  const int tx = threadIdx.x;

  int4* my_o_slot =
      o_data + static_cast<size_t>(parity * 2 + dcp_rank) * o_slot_int4;
  const int4* peer_o_slot =
      o_data + static_cast<size_t>(parity * 2 + peer) * o_slot_int4;
  float* my_lse_slot =
      lse_data + static_cast<size_t>(parity * 2 + dcp_rank) * lse_slot_floats;
  const float* peer_lse_slot =
      lse_data + static_cast<size_t>(parity * 2 + peer) * lse_slot_floats;

  const int total_pairs = M * kDcp2HLocal;
  const int my_h0 = dcp_rank * kDcp2HLocal;
  const int peer_h0 = peer * kDcp2HLocal;
  const int pairs_per_blk = (total_pairs + gridDim.x - 1) / gridDim.x;
  const int p_beg = blockIdx.x * pairs_per_blk;
  const int p_end = min(total_pairs, p_beg + pairs_per_blk);

  // Phase 1: publish peer's 6 heads (partial_out as 64 int4s/head + partial_lse)
  const int n_int4 = (p_end - p_beg) * 64;
  for (int k = tx; k < n_int4; k += 256) {
    const int idx = p_beg + (k >> 6);
    const int lane64 = k & 63;
    const int m = idx / kDcp2HLocal;
    const int h = idx % kDcp2HLocal;
    const int ph = peer_h0 + h;
    const int4 v = *reinterpret_cast<const int4*>(
        partial_out + (static_cast<int64_t>(m) * (2 * kDcp2HLocal) + ph) * kDcp2Dim +
        lane64 * 4);
    my_o_slot[idx * 64 + lane64] = v;
  }
  for (int idx = p_beg + tx; idx < p_end; idx += 256) {
    const int m = idx / kDcp2HLocal;
    const int h = idx % kDcp2HLocal;
    const int ph = peer_h0 + h;
    my_lse_slot[idx] = partial_lse[static_cast<int64_t>(m) * (2 * kDcp2HLocal) + ph];
  }

  __threadfence_system();
  __syncthreads();
  if (tx == 0) {
    store_flag_volatile(dcp2_flag_ptr(o_flags, parity, dcp_rank, blockIdx.x),
                        seq);
    const unsigned* pf = dcp2_flag_ptr(o_flags, parity, peer, blockIdx.x);
    while (load_flag_volatile(pf) != seq) {
    }
  }
  __syncthreads();

  // Phase 2: 4 groups of 64 threads process 4 heads in parallel with 128-bit
  // coalesced int4 reads, base-2 LSE merge, FP16 round, and sigmoid(gate).
  __shared__ float s_lse_peer[4];
  const int g4 = tx >> 6;
  const int t64 = tx & 63;
  for (int base_idx = p_beg; base_idx < p_end; base_idx += 4) {
    const int idx = base_idx + g4;
    if (t64 == 0 && idx < p_end) {
      s_lse_peer[g4] = load_float_volatile(peer_lse_slot + idx);
    }
    __syncthreads();
    if (idx < p_end) {
      const int m = idx / kDcp2HLocal;
      const int h = idx % kDcp2HLocal;
      const int mh = my_h0 + h;
      const float lse_local =
          partial_lse[static_cast<int64_t>(m) * (2 * kDcp2HLocal) + mh];
      const float lse_peer = s_lse_peer[g4];
      const bool v0 = (lse_local > -1.0e30f);
      const bool v1 = (lse_peer > -1.0e30f);
      float w0 = 0.0f, w1 = 0.0f, inv_w = 0.0f;
      if (v0 && v1) {
        const float mx = fmaxf(lse_local, lse_peer);
        w0 = exp2f(lse_local - mx);
        w1 = exp2f(lse_peer - mx);
        inv_w = __fdiv_rn(1.0f, w0 + w1);
      }
    const int4 pv = load_volatile(peer_o_slot + idx * 64 + t64);
    const float4 pf = *reinterpret_cast<const float4*>(&pv);
    const float4 lf = *reinterpret_cast<const float4*>(
        partial_out +
        (static_cast<int64_t>(m) * (2 * kDcp2HLocal) + mh) * kDcp2Dim +
        t64 * 4);
    const half* gptr =
        gate + static_cast<int64_t>(m) * gs0 + static_cast<int64_t>(h) * gs1 +
        t64 * 4;
    half* optr =
        out + static_cast<int64_t>(m) * os0 + static_cast<int64_t>(h) * os1 +
        t64 * 4;
    const float p_arr[4] = {pf.x, pf.y, pf.z, pf.w};
    const float l_arr[4] = {lf.x, lf.y, lf.z, lf.w};
    half o_arr[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float val = 0.0f;
      if (v0 && v1) {
        val = (l_arr[j] * w0 + p_arr[j] * w1) * inv_w;
      } else if (v0) {
        val = l_arr[j];
      } else if (v1) {
        val = p_arr[j];
      }
      val = __half2float(__float2half_rn(val));
      const float g = __half2float(gptr[j]);
      val *= __fdiv_rn(1.0f, 1.0f + expf(-g));
      o_arr[j] = __float2half_rn(val);
    }
    *reinterpret_cast<uint2*>(optr) = *reinterpret_cast<const uint2*>(o_arr);
    }
    __syncthreads();
  }

  advance_counters(counters, seq);
}

int64_t dcp2_host_open(const std::string& path, int64_t rank, int64_t max_m) {
  TORCH_CHECK(rank == 0 || rank == 1, "dcp2_host: rank must be 0 or 1");
  TORCH_CHECK(max_m > 0 && max_m <= 256, "dcp2_host: max_m must be in 1..256");

  auto ch = std::make_unique<Dcp2Channel>();
  ch->rank = static_cast<int>(rank);
  ch->max_m = static_cast<int>(max_m);
  const size_t align256 = 256;
  ch->q_slot_bytes =
      ((static_cast<size_t>(max_m) * kDcp2HLocal * kDcp2Dim * 2) + align256 - 1) /
      align256 * align256;
  ch->o_slot_bytes =
      ((static_cast<size_t>(max_m) * kDcp2HLocal * kDcp2Dim * 4) + align256 - 1) /
      align256 * align256;
  ch->lse_slot_bytes =
      ((static_cast<size_t>(max_m) * kDcp2HLocal * 4) + align256 - 1) /
      align256 * align256;
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  const size_t raw = kDcp2FlagsBytes + 4ull * ch->q_slot_bytes +
                     4ull * ch->o_slot_bytes + 4ull * ch->lse_slot_bytes;
  ch->map_bytes = (raw + page - 1) / page * page;

  const int fd = open(path.c_str(), O_RDWR | O_CREAT, 0600);
  TORCH_CHECK(fd >= 0, "dcp2_host: cannot open ", path, ": ",
              std::strerror(errno));
  const bool sized = ftruncate(fd, static_cast<off_t>(ch->map_bytes)) == 0;
  void* host = sized ? mmap(nullptr, ch->map_bytes, PROT_READ | PROT_WRITE,
                            MAP_SHARED, fd, 0)
                     : MAP_FAILED;
  const int error = errno;
  close(fd);
  TORCH_CHECK(sized, "dcp2_host: ftruncate failed: ", std::strerror(error));
  TORCH_CHECK(host != MAP_FAILED,
              "dcp2_host: mmap failed: ", std::strerror(error));
  ch->host = host;

  // First-touch own flags and slots on this DCP pair's shared NUMA node.
  unsigned* q_flags = static_cast<unsigned*>(host);
  unsigned* o_flags = q_flags + kDcp2FlagUints;
  char* q_base = static_cast<char*>(host) + kDcp2FlagsBytes;
  char* o_base = q_base + 4ull * ch->q_slot_bytes;
  char* lse_base = o_base + 4ull * ch->o_slot_bytes;
  for (int parity = 0; parity < 2; ++parity) {
    std::memset(dcp2_flag_ptr(q_flags, parity, ch->rank, 0), 0,
                static_cast<size_t>(kDcp2MaxBlocks) * kFlagStride *
                    sizeof(unsigned));
    std::memset(dcp2_flag_ptr(o_flags, parity, ch->rank, 0), 0,
                static_cast<size_t>(kDcp2MaxBlocks) * kFlagStride *
                    sizeof(unsigned));
    std::memset(q_base + (parity * 2 + ch->rank) * ch->q_slot_bytes, 0,
                ch->q_slot_bytes);
    std::memset(o_base + (parity * 2 + ch->rank) * ch->o_slot_bytes, 0,
                ch->o_slot_bytes);
    std::memset(lse_base + (parity * 2 + ch->rank) * ch->lse_slot_bytes, 0,
                ch->lse_slot_bytes);
  }

  C10_CUDA_CHECK(cudaGetDevice(&ch->device));
  cudaError_t err =
      cudaHostRegister(host, ch->map_bytes, cudaHostRegisterMapped);
  if (err == cudaSuccess) err = cudaHostGetDevicePointer(&ch->dev, host, 0);
  if (err == cudaSuccess) err = cudaMalloc(&ch->q_counters, 2 * sizeof(unsigned));
  if (err == cudaSuccess) err = cudaMalloc(&ch->o_counters, 2 * sizeof(unsigned));
  if (err == cudaSuccess) {
    err = cudaMemset(ch->q_counters, 0, 2 * sizeof(unsigned));
  }
  if (err == cudaSuccess) {
    err = cudaMemset(ch->o_counters, 0, 2 * sizeof(unsigned));
  }
  if (err != cudaSuccess) {
    if (ch->o_counters) cudaFree(ch->o_counters);
    if (ch->q_counters) cudaFree(ch->q_counters);
    if (ch->dev) cudaHostUnregister(host);
    munmap(host, ch->map_bytes);
    C10_CUDA_CHECK(err);
  }

  std::lock_guard<std::mutex> lock(dcp2_mutex);
  for (size_t i = 0; i < dcp2_channels.size(); ++i) {
    if (!dcp2_channels[i]) {
      dcp2_channels[i] = std::move(ch);
      return static_cast<int64_t>(i);
    }
  }
  dcp2_channels.push_back(std::move(ch));
  return static_cast<int64_t>(dcp2_channels.size() - 1);
}

void dcp2_host_close(int64_t handle) {
  std::unique_ptr<Dcp2Channel> ch;
  {
    std::lock_guard<std::mutex> lock(dcp2_mutex);
    TORCH_CHECK(handle >= 0 &&
                    handle < static_cast<int64_t>(dcp2_channels.size()) &&
                    dcp2_channels[handle],
                "dcp2_host: unknown handle ", handle);
    ch = std::move(dcp2_channels[handle]);
  }
  const c10::cuda::CUDAGuard guard(ch->device);
  cudaDeviceSynchronize();
  cudaFree(ch->o_counters);
  cudaFree(ch->q_counters);
  cudaHostUnregister(ch->host);
  munmap(ch->host, ch->map_bytes);
}

void dcp2_host_q_prep(torch::Tensor query, torch::Tensor gathered_q,
                      torch::Tensor positions, torch::Tensor lengths,
                      torch::Tensor local_positions,
                      torch::Tensor local_lengths, int64_t handle,
                      int64_t interleave) {
  Dcp2Channel& ch = dcp2_channel(handle);
  const int M = static_cast<int>(query.size(0));
  const int num_reqs = static_cast<int>(lengths.size(0));
  TORCH_CHECK(M > 0 && M <= ch.max_m && query.size(1) == kDcp2HLocal &&
                  query.size(2) == kDcp2Dim && query.stride(2) == 1 &&
                  query.scalar_type() == at::kHalf,
              "dcp2_host_q_prep: invalid query shape/dtype");
  TORCH_CHECK(num_reqs > 0 && num_reqs <= 256 && interleave >= 1,
              "dcp2_host_q_prep: invalid lengths/interleave");
  const c10::cuda::CUDAGuard guard(query.device());
  unsigned* q_flags = static_cast<unsigned*>(ch.dev);
  int4* q_data =
      reinterpret_cast<int4*>(static_cast<char*>(ch.dev) + kDcp2FlagsBytes);
  const int q_slot_int4 = static_cast<int>(ch.q_slot_bytes / 16);
  const int total_pairs = M * kDcp2HLocal;
  const int blocks = std::max(1, std::min(16, (total_pairs + 7) / 8));
  auto stream = at::cuda::getCurrentCUDAStream();
  dcp2_host_q_prep_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const half*>(query.data_ptr()), query.stride(0),
      query.stride(1), reinterpret_cast<half*>(gathered_q.data_ptr()),
      positions.data_ptr<int64_t>(), lengths.data_ptr<int32_t>(),
      local_positions.data_ptr<int64_t>(), local_lengths.data_ptr<int32_t>(),
      q_flags, q_data, q_slot_int4, ch.q_counters, M, num_reqs, ch.rank,
      static_cast<int>(interleave));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dcp2_host_combine_gate(torch::Tensor partial_out,
                            torch::Tensor partial_lse, torch::Tensor gate,
                            torch::Tensor out, int64_t handle) {
  Dcp2Channel& ch = dcp2_channel(handle);
  const int M = static_cast<int>(partial_out.size(0));
  TORCH_CHECK(M > 0 && M <= ch.max_m &&
                  partial_out.size(1) == 2 * kDcp2HLocal &&
                  partial_out.size(2) == kDcp2Dim &&
                  partial_out.is_contiguous() &&
                  partial_out.scalar_type() == at::kFloat,
              "dcp2_host_combine_gate: invalid partial_out");
  TORCH_CHECK(partial_lse.is_contiguous() &&
                  partial_lse.scalar_type() == at::kFloat &&
                  gate.scalar_type() == at::kHalf && gate.stride(2) == 1 &&
                  out.scalar_type() == at::kHalf && out.stride(2) == 1,
              "dcp2_host_combine_gate: invalid lse/gate/out");
  const c10::cuda::CUDAGuard guard(partial_out.device());
  unsigned* q_flags = static_cast<unsigned*>(ch.dev);
  unsigned* o_flags = q_flags + kDcp2FlagUints;
  char* q_base = static_cast<char*>(ch.dev) + kDcp2FlagsBytes;
  int4* o_data = reinterpret_cast<int4*>(q_base + 4ull * ch.q_slot_bytes);
  float* lse_data =
      reinterpret_cast<float*>(q_base + 4ull * ch.q_slot_bytes +
                               4ull * ch.o_slot_bytes);
  const int o_slot_int4 = static_cast<int>(ch.o_slot_bytes / 16);
  const int lse_slot_floats = static_cast<int>(ch.lse_slot_bytes / 4);
  const int total_pairs = M * kDcp2HLocal;
  const int blocks = std::max(1, std::min(16, (total_pairs + 3) / 4));
  auto stream = at::cuda::getCurrentCUDAStream();
  dcp2_host_combine_gate_kernel<<<blocks, 256, 0, stream>>>(
      partial_out.data_ptr<float>(), partial_lse.data_ptr<float>(),
      reinterpret_cast<const half*>(gate.data_ptr()), gate.stride(0),
      gate.stride(1), reinterpret_cast<half*>(out.data_ptr()), out.stride(0),
      out.stride(1), o_flags, o_data, o_slot_int4, lse_data, lse_slot_floats,
      ch.o_counters, M, ch.rank);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
#ifndef VLLM_HOST_REDUCE_SHIM_ONLY
  m.def("host_reduce_open(str path, int rank, int max_bytes) -> int",
        &open_channel);
  m.def("host_reduce_close(int handle) -> ()", &close_channel);
  m.def(
      "host_reduce_out(Tensor(a!) output, Tensor input, int handle) -> "
      "()");
#endif
  m.def(
      "host_reduce4_open(str path, int rank, int world_size, int max_bytes) "
      "-> int",
      &open_channel_n);
  m.def("host_reduce4_close(int handle) -> ()", &close_channel);
  m.def(
      "host_reduce4_out(Tensor(a!) output, Tensor input, int handle) -> "
      "()");
  m.def(
      "host_reduce4_sum2_out(Tensor(a!) output, Tensor input_a, Tensor input_b, "
      "int handle) -> ()");
  m.def(
      "host_reduce4_mode_out(Tensor(a!) output, Tensor input, int handle, "
      "int mode) -> ()");
  m.def(
      "host_reduce4_allgather_out(Tensor(a!) output, Tensor input, int handle) "
      "-> ()");
  m.def("dcp2_host_open(str path, int rank, int max_m) -> int",
        &dcp2_host_open);
  m.def("dcp2_host_close(int handle) -> ()", &dcp2_host_close);
  m.def(
      "dcp2_host_q_prep(Tensor query, Tensor(a!) gathered_q, Tensor positions, "
      "Tensor lengths, Tensor(b!) local_positions, Tensor(c!) local_lengths, "
      "int handle, int interleave) -> ()");
  m.def(
      "dcp2_host_combine_gate(Tensor partial_out, Tensor partial_lse, "
      "Tensor gate, Tensor(a!) out, int handle) -> ()");
}
TORCH_LIBRARY_IMPL(_C, CUDA, m) {
#ifndef VLLM_HOST_REDUCE_SHIM_ONLY
  m.impl("host_reduce_out", &host_reduce_out);
#endif
  m.impl("host_reduce4_out", &host_reduce_out);
  m.impl("host_reduce4_sum2_out", &host_reduce_sum2_out);
  m.impl("host_reduce4_mode_out", &host_reduce_mode_out);
  m.impl("host_reduce4_allgather_out", &host_reduce4_allgather_out);
  m.impl("dcp2_host_q_prep", &dcp2_host_q_prep);
  m.impl("dcp2_host_combine_gate", &dcp2_host_combine_gate);
}
