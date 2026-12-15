#include <cstdlib>
// SPDX-License-Identifier: Apache-2.0
// Zero-VRAM In-Place Packed Volta MMA884 Replicated HyperConnection Kernels
// for SM70 (V100) supporting M = 1..192 (C1, C8, C12, C16) + fast unpack for prefill.
//
// Exact bit-compatible arithmetic with csrc/sm70_qwen38_hc_batch.cuh:
//   - packed_down: [11, 640, 2, 32, 8] fp16 (7.21 MB/layer; +0.03 GiB across 96 layers vs row-major)
//   - packed_up:   [320, 20, 2, 4, 8, 8] fp16 (6.55 MB/layer; +0.00 GiB vs row-major)
//   - kM8 = 1 (M<=8), kM8 = 2 (M<=16 or M%16==0), kM8 = 3 (M=24,48,72,96 -> 3x weight reuse!)

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/all.h>
#include <torch/library.h>

namespace {

__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1,
                                       uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0,%1,%2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float sigmoid_exact(float x) {
  float e, d;
  asm("mul.f32 %0,%1,0fBFB8AA3B;" : "=f"(e) : "f"(x));
  asm("ex2.approx.f32 %0,%1;" : "=f"(e) : "f"(e));
  asm("add.f32 %0,%1,0f3F800000;" : "=f"(d) : "f"(e));
  return div_full(1.0f, d);
}

// Down projection: [M, 10240] x packed_down[11, 640, 2, 32, 8] -> partials[20, M, 352]
// Grid: (11, ceil(M / (8*kM8)), 20), Block: 32 threads (1 warp)
template <int kM8>
__global__ __launch_bounds__(32, 8) void pp1444_hc_down_mma_kernel(
    const half* __restrict__ x, const half* __restrict__ packed,
    float* __restrict__ partials, int rows) {
  const int lane = threadIdx.x;
  const int tile = blockIdx.x;
  const int group_base = blockIdx.y * kM8;
  const int split = blockIdx.z;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const half* w = packed + static_cast<size_t>(tile) * 10240 * 32;

  float accum[kM8][8];
#pragma unroll
  for (int p = 0; p < kM8; ++p)
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[p][i] = 0.0f;

#pragma unroll 4
  for (int g = 0; g < 32; ++g) {
    const int kg = split * 32 + g;
    const uint4 lo = *reinterpret_cast<const uint4*>(w + (kg * 64 + col) * 8);
    const uint4 hi = *reinterpret_cast<const uint4*>(w + (kg * 64 + 32 + col) * 8);
#pragma unroll
    for (int p = 0; p < kM8; ++p) {
      const int row = (group_base + p) * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < rows) {
        const half* input = x + static_cast<size_t>(row) * 10240 + kg * 16;
        a = *reinterpret_cast<const uint4*>(input);
        b = *reinterpret_cast<const uint4*>(input + 8);
      }
      mma884(accum[p], a.x, a.y, lo.x, lo.y);
      mma884(accum[p], a.z, a.w, lo.z, lo.w);
      mma884(accum[p], b.x, b.y, hi.x, hi.y);
      mma884(accum[p], b.z, b.w, hi.z, hi.w);
    }
  }

#pragma unroll
  for (int p = 0; p < kM8; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row =
          (group_base + p) * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int n = tile * 32 + quad * 8 +
                    ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      if (row < rows) {
        partials[(static_cast<size_t>(split) * rows + row) * 352 + n] =
            accum[p][i];
      }
    }
  }
}

__global__ void pp1444_hc_down_reduce_kernel(const float* __restrict__ partials,
                                             half* __restrict__ lora,
                                             half* __restrict__ injection,
                                             int rows) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= rows * 324) return;
  const int row = index / 324;
  const int col = index - row * 324;
  float acc = 0.0f;
#pragma unroll
  for (int s = 0; s < 20; ++s) {
    acc += partials[(static_cast<size_t>(s) * rows + row) * 352 + col];
  }
  const float value = __half2float(__float2half_rn(acc));
  if (col < 320) {
    const float scaled = div_full(value, 4.0f);
    lora[static_cast<size_t>(row) * 320 + col] =
        __float2half_rn(scaled * sigmoid_exact(scaled));
  } else {
    injection[static_cast<size_t>(row) * 4 + (col - 320)] =
        __float2half_rn(value);
  }
}

// Up + sigmoid + gate_mix: lora[M, 320] x packed_up[320, 20, 2, 4, 8, 8] -> out[M, 2560]
// Grid: (320, ceil(M / (8*kM8))), Block: 32 threads (1 warp)
template <int kM8>
__global__ __launch_bounds__(32, 8) void pp1444_hc_up_mma_kernel(
    const half* __restrict__ lora, const half* __restrict__ packed,
    const half* __restrict__ branches, half* __restrict__ out, int rows) {
  const int lane = threadIdx.x;
  const int tile = blockIdx.x;
  const int group_base = blockIdx.y * kM8;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int branch = (lane >> 2) & 3;
  const int col = branch * 8 + r;
  const half* w = packed + static_cast<size_t>(tile) * 320 * 32;

  float accum[kM8][8];
#pragma unroll
  for (int p = 0; p < kM8; ++p)
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[p][i] = 0.0f;

#pragma unroll 4
  for (int g = 0; g < 20; ++g) {
    const uint4 lo = *reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8);
    const uint4 hi = *reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8);
#pragma unroll
    for (int p = 0; p < kM8; ++p) {
      const int row = (group_base + p) * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < rows) {
        const half* x = lora + static_cast<size_t>(row) * 320 + g * 16;
        a = *reinterpret_cast<const uint4*>(x);
        b = *reinterpret_cast<const uint4*>(x + 8);
      }
      mma884(accum[p], a.x, a.y, lo.x, lo.y);
      mma884(accum[p], a.z, a.w, lo.z, lo.w);
      mma884(accum[p], b.x, b.y, hi.x, hi.y);
      mma884(accum[p], b.z, b.w, hi.z, hi.w);
    }
  }

#pragma unroll
  for (int p = 0; p < kM8; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row =
          (group_base + p) * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int h =
          tile * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      const half gate = __float2half_rn(accum[p][i]);
      const float gate_f = __half2float(gate);
      float v = 0.0f;
      if (row < rows) {
        v = __half2float(
            branches[static_cast<size_t>(row) * 10240 + branch * 2560 + h]);
      }
      const float s = sigmoid_exact(gate_f);
      float mixed = 0.0f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int src = (lane & ~12) | (b << 2);
        const float gs = __shfl_sync(0xffffffffu, s, src);
        const float xv = __shfl_sync(0xffffffffu, v, src);
        mixed = fmaf(gs, xv, mixed);
      }
      if (branch == 0 && row < rows) {
        out[static_cast<size_t>(row) * 2560 + h] =
            __float2half_rn(div_full(mixed, 4.0f));
      }
    }
  }
}

// Fast vectorized unpack kernels for prefill (M > 96): ~15us/layer at 840 GB/s!
// packed_down: [11, 640, 2, 32, 8] -> w_down: [336, 10240]
// pack formula was: padded[352, 10240].reshape(11, 32, 640, 2, 8).permute(0, 2, 3, 1, 4)
__global__ void pp1444_hc_unpack_down_kernel(const uint4* __restrict__ packed,
                                             uint4* __restrict__ w_down) {
  // 336 rows * 1280 uint4/row = 430,080 uint4s
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr int kTotal = 336 * 1280;
  if (idx >= kTotal) return;
  const int row = idx / 1280;
  const int k8 = idx - row * 1280;  // 0..1279 -> kg=k8/2 (0..639), p=k8&1 (0..1)
  const int t = row >> 5;           // 0..10
  const int r = row & 31;           // 0..31
  const int kg = k8 >> 1;           // 0..639
  const int p = k8 & 1;             // 0..1
  const int src = (((t * 640 + kg) * 2 + p) * 32 + r);
  w_down[idx] = __ldg(packed + src);
}

// packed_up: [320, 20, 2, 4, 8, 8] -> w_up: [10240, 320]
// pack formula was: w_up.reshape(4, 320, 8, 20, 2, 8).permute(1, 3, 4, 0, 2, 5)
__global__ void pp1444_hc_unpack_up_kernel(const uint4* __restrict__ packed,
                                           uint4* __restrict__ w_up) {
  // 10240 rows * 40 uint4/row = 409,600 uint4s
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr int kTotal = 10240 * 40;
  if (idx >= kTotal) return;
  const int row = idx / 40;
  const int k8 = idx - row * 40;    // 0..39 -> kg=k8/2 (0..19), p=k8&1 (0..1)
  const int b = row / 2560;         // 0..3
  const int h = row - b * 2560;     // 0..2559
  const int t = h >> 3;             // 0..319
  const int r = h & 7;              // 0..7
  const int kg = k8 >> 1;           // 0..19
  const int p = k8 & 1;             // 0..1
  const int src = ((((t * 20 + kg) * 2 + p) * 4 + b) * 8 + r);
  w_up[idx] = __ldg(packed + src);
}


// Fused Down MMA + deterministic last-CTA split-K reduction (eliminates the
// separate pp1444_hc_down_reduce_kernel launch: 98-106 fewer launches/step!).
// Uses a zeroed int32 arrival counter[11 * gy]; the 20th arriving split CTA
// resets its counter to 0 (CUDA-graph safe!) and sums partials[0..19] in exact
// ascending split order (bitwise identical to the 2-kernel path!).
template <int kM8>
__global__ __launch_bounds__(32, 8) void pp1444_hc_down_mma_fused_kernel(
    const half* __restrict__ x, const half* __restrict__ packed,
    float* __restrict__ partials, int* __restrict__ counters,
    half* __restrict__ lora, half* __restrict__ injection, int rows) {
  const int lane = threadIdx.x;
  const int tile = blockIdx.x;
  const int group_base = blockIdx.y * kM8;
  const int split = blockIdx.z;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const half* w = packed + static_cast<size_t>(tile) * 10240 * 32;

  float accum[kM8][8];
#pragma unroll
  for (int p = 0; p < kM8; ++p)
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[p][i] = 0.0f;

#pragma unroll 4
  for (int g = 0; g < 32; ++g) {
    const int kg = split * 32 + g;
    const uint4 lo = *reinterpret_cast<const uint4*>(w + (kg * 64 + col) * 8);
    const uint4 hi = *reinterpret_cast<const uint4*>(w + (kg * 64 + 32 + col) * 8);
#pragma unroll
    for (int p = 0; p < kM8; ++p) {
      const int row = (group_base + p) * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < rows) {
        const half* input = x + static_cast<size_t>(row) * 10240 + kg * 16;
        a = *reinterpret_cast<const uint4*>(input);
        b = *reinterpret_cast<const uint4*>(input + 8);
      }
      mma884(accum[p], a.x, a.y, lo.x, lo.y);
      mma884(accum[p], a.z, a.w, lo.z, lo.w);
      mma884(accum[p], b.x, b.y, hi.x, hi.y);
      mma884(accum[p], b.z, b.w, hi.z, hi.w);
    }
  }

#pragma unroll
  for (int p = 0; p < kM8; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row =
          (group_base + p) * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int n = tile * 32 + quad * 8 +
                    ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      if (row < rows) {
        partials[(static_cast<size_t>(split) * rows + row) * 352 + n] =
            accum[p][i];
      }
    }
  }
  __threadfence();
  __syncwarp();
  int is_last = 0;
  if (lane == 0) {
    int slot = blockIdx.y * 11 + tile;
    int prev = atomicAdd(&counters[slot], 1);
    if (prev == 19) {
      counters[slot] = 0;
      is_last = 1;
    }
  }
  is_last = __shfl_sync(0xffffffffu, is_last, 0);
  if (!is_last) return;

  // 32 lanes handle 32 columns of this tile (tile * 32 + lane) for all rows in this group!
  const int n = tile * 32 + lane;
  if (n >= 324) return;
#pragma unroll
  for (int p = 0; p < kM8; ++p) {
#pragma unroll
    for (int mr = 0; mr < 8; ++mr) {
      const int row = (group_base + p) * 8 + mr;
      if (row >= rows) continue;
      float acc = 0.0f;
#pragma unroll
      for (int s = 0; s < 20; ++s) {
        acc += partials[(static_cast<size_t>(s) * rows + row) * 352 + n];
      }
      const float value = __half2float(__float2half_rn(acc));
      if (n < 320) {
        const float scaled = div_full(value, 4.0f);
        lora[static_cast<size_t>(row) * 320 + n] =
            __float2half_rn(scaled * sigmoid_exact(scaled));
      } else {
        injection[static_cast<size_t>(row) * 4 + (n - 320)] =
            __float2half_rn(value);
      }
    }
  }
}

static int* get_hc_down_counters(int device, int need) {
  static int* ptrs[8] = {nullptr};
  static int caps[8] = {0};
  if (device < 0 || device >= 8) return nullptr;
  if (ptrs[device] == nullptr || caps[device] < need) {
    if (ptrs[device]) cudaFree(ptrs[device]);
    int alloc = need < 256 ? 256 : need;
    cudaMalloc(&ptrs[device], static_cast<size_t>(alloc) * sizeof(int));
    cudaMemset(ptrs[device], 0, static_cast<size_t>(alloc) * sizeof(int));
    ptrs[device] = ptrs[device];
    caps[device] = alloc;
  }
  return ptrs[device];
}


// Multi-warp single-pass SMEM-shared HC Down MMA:
// kWarps warps share ONE HBM weight load via 2KB double-buffered SMEM.
// Each warp computes kM8*8 rows (kM8=3 => 24 rows/warp: 2w=48 rows, 4w=96 rows in 1 pass!).
template <int kWarps, int kM8>
__global__ __launch_bounds__(kWarps * 32, 4) void pp1444_hc_down_mma_mw_kernel(
    const half* __restrict__ x, const half* __restrict__ packed,
    float* __restrict__ partials, int rows) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int group_base = (blockIdx.y * kWarps + warp) * kM8;
  const int split = blockIdx.z;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const half* w = packed + static_cast<size_t>(tile) * 10240 * 32;

  __shared__ uint4 s_w[2][kWarps][64];  // [buf][k_sub 0..kWarps-1][0..31 lo, 32..63 hi]

  float accum[kM8][8];
#pragma unroll
  for (int p = 0; p < kM8; ++p)
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[p][i] = 0.0f;

  const int kg_start = split * 32;
  // Preload first kWarps k-groups cooperatively (each warp loads 1 k-group)
  {
    const int kg = kg_start + warp;
    s_w[0][warp][col] = __ldcs(reinterpret_cast<const uint4*>(w + (kg * 64 + col) * 8));
    s_w[0][warp][32 + col] = __ldcs(reinterpret_cast<const uint4*>(w + (kg * 64 + 32 + col) * 8));
  }
  __syncthreads();

  int buf = 0;
  for (int g = 0; g < 32; g += kWarps) {
    const int next_g = g + kWarps;
    const int next_buf = buf ^ 1;
    if (next_g < 32) {
      const int kg = kg_start + next_g + warp;
      s_w[next_buf][warp][col] = __ldcs(reinterpret_cast<const uint4*>(w + (kg * 64 + col) * 8));
      s_w[next_buf][warp][32 + col] = __ldcs(reinterpret_cast<const uint4*>(w + (kg * 64 + 32 + col) * 8));
    }
#pragma unroll
    for (int ks = 0; ks < kWarps; ++ks) {
      const int kg = kg_start + g + ks;
      const uint4 lo = s_w[buf][ks][col];
      const uint4 hi = s_w[buf][ks][32 + col];
#pragma unroll
      for (int p = 0; p < kM8; ++p) {
        const int row = (group_base + p) * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < rows) {
          const half* input = x + static_cast<size_t>(row) * 10240 + kg * 16;
          a = __ldg(reinterpret_cast<const uint4*>(input));
          b = __ldg(reinterpret_cast<const uint4*>(input + 8));
        }
        mma884(accum[p], a.x, a.y, lo.x, lo.y);
        mma884(accum[p], a.z, a.w, lo.z, lo.w);
        mma884(accum[p], b.x, b.y, hi.x, hi.y);
        mma884(accum[p], b.z, b.w, hi.z, hi.w);
      }
    }
    __syncthreads();
    buf = next_buf;
  }

#pragma unroll
  for (int p = 0; p < kM8; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row =
          (group_base + p) * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int n = tile * 32 + quad * 8 +
                    ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      if (row < rows) {
        partials[(static_cast<size_t>(split) * rows + row) * 352 + n] =
            accum[p][i];
      }
    }
  }
}

// Multi-warp single-pass SMEM-shared HC Up + Sigmoid + GateMix MMA:
// kWarps=2 (48 rows) or kWarps=4 (96 rows) in ONE pass over packed_up weights!
// Note: 20 k-groups is divisible by both 2 and 4.
template <int kWarps, int kM8>
__global__ __launch_bounds__(kWarps * 32, 4) void pp1444_hc_up_mma_mw_kernel(
    const half* __restrict__ lora, const half* __restrict__ packed,
    const half* __restrict__ branches, half* __restrict__ out, int rows) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int group_base = (blockIdx.y * kWarps + warp) * kM8;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int branch = (lane >> 2) & 3;
  const int col = branch * 8 + r;
  const half* w = packed + static_cast<size_t>(tile) * 320 * 32;

  __shared__ uint4 s_w[2][kWarps][64];

  float accum[kM8][8];
#pragma unroll
  for (int p = 0; p < kM8; ++p)
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[p][i] = 0.0f;

  {
    const int g = warp;
    s_w[0][warp][col] = __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
    s_w[0][warp][32 + col] = __ldcs(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
  }
  __syncthreads();

  int buf = 0;
  for (int g = 0; g < 20; g += kWarps) {
    const int next_g = g + kWarps;
    const int next_buf = buf ^ 1;
    if (next_g < 20) {
      const int gn = next_g + warp;
      s_w[next_buf][warp][col] = __ldcs(reinterpret_cast<const uint4*>(w + (gn * 64 + col) * 8));
      s_w[next_buf][warp][32 + col] = __ldcs(reinterpret_cast<const uint4*>(w + (gn * 64 + 32 + col) * 8));
    }
#pragma unroll
    for (int ks = 0; ks < kWarps; ++ks) {
      const int gk = g + ks;
      const uint4 lo = s_w[buf][ks][col];
      const uint4 hi = s_w[buf][ks][32 + col];
#pragma unroll
      for (int p = 0; p < kM8; ++p) {
        const int row = (group_base + p) * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (row < rows) {
          const half* x = lora + static_cast<size_t>(row) * 320 + gk * 16;
          a = __ldg(reinterpret_cast<const uint4*>(x));
          b = __ldg(reinterpret_cast<const uint4*>(x + 8));
        }
        mma884(accum[p], a.x, a.y, lo.x, lo.y);
        mma884(accum[p], a.z, a.w, lo.z, lo.w);
        mma884(accum[p], b.x, b.y, hi.x, hi.y);
        mma884(accum[p], b.z, b.w, hi.z, hi.w);
      }
    }
    __syncthreads();
    buf = next_buf;
  }

#pragma unroll
  for (int p = 0; p < kM8; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row =
          (group_base + p) * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int h =
          tile * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      const half gate = __float2half_rn(accum[p][i]);
      const float gate_f = __half2float(gate);
      float v = 0.0f;
      if (row < rows) {
        v = __half2float(
            branches[static_cast<size_t>(row) * 10240 + branch * 2560 + h]);
      }
      const float s = sigmoid_exact(gate_f);
      float mixed = 0.0f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int src = (lane & ~12) | (b << 2);
        const float gs = __shfl_sync(0xffffffffu, s, src);
        const float xv = __shfl_sync(0xffffffffu, v, src);
        mixed = fmaf(gs, xv, mixed);
      }
      if (branch == 0 && row < rows) {
        out[static_cast<size_t>(row) * 2560 + h] =
            __float2half_rn(div_full(mixed, 4.0f));
      }
    }
  }
}


// Low-register single-pass multi-warp HC Down MMA (kM8=2 => 16 rows/warp, <=56 regs/thread!):
// kWarps=3 (48 rows), kWarps=5 (80 rows), kWarps=6 (96 rows) in ONE pass over W_down!
// Only 2 KB double-buffered SMEM (1 k-group per buffer: warp 0 loads lo, warp 1 loads hi).
// 100% bit-exact to pp1444_hc_down_mma_kernel (identical mma884 k-order 0..31 per split).
template <int kWarps>
__global__ __launch_bounds__(kWarps * 32, 4) void pp1444_hc_down_mma_mw2_kernel(
    const half* __restrict__ x, const half* __restrict__ packed,
    float* __restrict__ partials, int rows) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int group_base = (blockIdx.y * kWarps + warp) * 2;
  const int split = blockIdx.z;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const half* w = packed + static_cast<size_t>(tile) * 10240 * 32;

  __shared__ uint4 s_w[2][64];  // 2048 B total: [buf 0..1][0..31 lo, 32..63 hi]

  float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int row0 = group_base * 8 + r;
  const int row1 = (group_base + 1) * 8 + r;
  const bool ok0 = (row0 < rows);
  const bool ok1 = (row1 < rows);
  const half* x0 = x + static_cast<size_t>(ok0 ? row0 : 0) * 10240;
  const half* x1 = x + static_cast<size_t>(ok1 ? row1 : 0) * 10240;

  const int kg0 = split * 32;
  if (warp == 0) {
    s_w[0][col] = __ldcs(reinterpret_cast<const uint4*>(w + (kg0 * 64 + col) * 8));
  } else if (warp == 1) {
    s_w[0][32 + col] = __ldcs(reinterpret_cast<const uint4*>(w + (kg0 * 64 + 32 + col) * 8));
  }
  __syncthreads();

  int buf = 0;
  for (int g = 0; g < 32; ++g) {
    const int next_buf = buf ^ 1;
    if (g + 1 < 32) {
      const int kgn = kg0 + g + 1;
      if (warp == 0) {
        s_w[next_buf][col] = __ldcs(reinterpret_cast<const uint4*>(w + (kgn * 64 + col) * 8));
      } else if (warp == 1) {
        s_w[next_buf][32 + col] = __ldcs(reinterpret_cast<const uint4*>(w + (kgn * 64 + 32 + col) * 8));
      }
    }
    const int kg = kg0 + g;
    const uint4 lo = s_w[buf][col];
    const uint4 hi = s_w[buf][32 + col];
    {
      const uint4 a0 = ok0 ? __ldg(reinterpret_cast<const uint4*>(x0 + kg * 16)) : make_uint4(0, 0, 0, 0);
      const uint4 b0 = ok0 ? __ldg(reinterpret_cast<const uint4*>(x0 + kg * 16 + 8)) : make_uint4(0, 0, 0, 0);
      mma884(acc0, a0.x, a0.y, lo.x, lo.y);
      mma884(acc0, a0.z, a0.w, lo.z, lo.w);
      mma884(acc0, b0.x, b0.y, hi.x, hi.y);
      mma884(acc0, b0.z, b0.w, hi.z, hi.w);
    }
    {
      const uint4 a1 = ok1 ? __ldg(reinterpret_cast<const uint4*>(x1 + kg * 16)) : make_uint4(0, 0, 0, 0);
      const uint4 b1 = ok1 ? __ldg(reinterpret_cast<const uint4*>(x1 + kg * 16 + 8)) : make_uint4(0, 0, 0, 0);
      mma884(acc1, a1.x, a1.y, lo.x, lo.y);
      mma884(acc1, a1.z, a1.w, lo.z, lo.w);
      mma884(acc1, b1.x, b1.y, hi.x, hi.y);
      mma884(acc1, b1.z, b1.w, hi.z, hi.w);
    }
    __syncthreads();
    buf = next_buf;
  }

  auto store_grp = [&](float (&acc)[8], int g_off) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = (group_base + g_off) * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int n = tile * 32 + quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      if (row < rows) {
        partials[(static_cast<size_t>(split) * rows + row) * 352 + n] = acc[i];
      }
    }
  };
  store_grp(acc0, 0);
  store_grp(acc1, 1);
}

// Low-register single-pass multi-warp HC Up + Sigmoid + GateMix MMA (kM8=2 => 16 rows/warp):
// 100% bit-exact to pp1444_hc_up_mma_kernel.
template <int kWarps>
__global__ __launch_bounds__(kWarps * 32, 4) void pp1444_hc_up_mma_mw2_kernel(
    const half* __restrict__ lora, const half* __restrict__ packed,
    const half* __restrict__ branches, half* __restrict__ out, int rows) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int group_base = (blockIdx.y * kWarps + warp) * 2;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int branch = (lane >> 2) & 3;
  const int col = branch * 8 + r;
  const half* w = packed + static_cast<size_t>(tile) * 320 * 32;

  __shared__ uint4 s_w[2][64];

  float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int row0 = group_base * 8 + r;
  const int row1 = (group_base + 1) * 8 + r;
  const bool ok0 = (row0 < rows);
  const bool ok1 = (row1 < rows);
  const half* l0 = lora + static_cast<size_t>(ok0 ? row0 : 0) * 320;
  const half* l1 = lora + static_cast<size_t>(ok1 ? row1 : 0) * 320;

  if (warp == 0) {
    s_w[0][col] = __ldcs(reinterpret_cast<const uint4*>(w + (0 * 64 + col) * 8));
  } else if (warp == 1) {
    s_w[0][32 + col] = __ldcs(reinterpret_cast<const uint4*>(w + (0 * 64 + 32 + col) * 8));
  }
  __syncthreads();

  int buf = 0;
  for (int g = 0; g < 20; ++g) {
    const int next_buf = buf ^ 1;
    if (g + 1 < 20) {
      const int gn = g + 1;
      if (warp == 0) {
        s_w[next_buf][col] = __ldcs(reinterpret_cast<const uint4*>(w + (gn * 64 + col) * 8));
      } else if (warp == 1) {
        s_w[next_buf][32 + col] = __ldcs(reinterpret_cast<const uint4*>(w + (gn * 64 + 32 + col) * 8));
      }
    }
    const uint4 lo = s_w[buf][col];
    const uint4 hi = s_w[buf][32 + col];
    {
      const uint4 a0 = ok0 ? __ldg(reinterpret_cast<const uint4*>(l0 + g * 16)) : make_uint4(0, 0, 0, 0);
      const uint4 b0 = ok0 ? __ldg(reinterpret_cast<const uint4*>(l0 + g * 16 + 8)) : make_uint4(0, 0, 0, 0);
      mma884(acc0, a0.x, a0.y, lo.x, lo.y);
      mma884(acc0, a0.z, a0.w, lo.z, lo.w);
      mma884(acc0, b0.x, b0.y, hi.x, hi.y);
      mma884(acc0, b0.z, b0.w, hi.z, hi.w);
    }
    {
      const uint4 a1 = ok1 ? __ldg(reinterpret_cast<const uint4*>(l1 + g * 16)) : make_uint4(0, 0, 0, 0);
      const uint4 b1 = ok1 ? __ldg(reinterpret_cast<const uint4*>(l1 + g * 16 + 8)) : make_uint4(0, 0, 0, 0);
      mma884(acc1, a1.x, a1.y, lo.x, lo.y);
      mma884(acc1, a1.z, a1.w, lo.z, lo.w);
      mma884(acc1, b1.x, b1.y, hi.x, hi.y);
      mma884(acc1, b1.z, b1.w, hi.z, hi.w);
    }
    __syncthreads();
    buf = next_buf;
  }

  auto finish_grp = [&](float (&acc)[8], int g_off) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = (group_base + g_off) * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int h = tile * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      const half gate = __float2half_rn(acc[i]);
      const float gate_f = __half2float(gate);
      float v = 0.0f;
      if (row < rows) {
        v = __half2float(branches[static_cast<size_t>(row) * 10240 + branch * 2560 + h]);
      }
      const float s = sigmoid_exact(gate_f);
      float mixed = 0.0f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int src = (lane & ~12) | (b << 2);
        const float gs = __shfl_sync(0xffffffffu, s, src);
        const float xv = __shfl_sync(0xffffffffu, v, src);
        mixed = fmaf(gs, xv, mixed);
      }
      if (branch == 0 && row < rows) {
        out[static_cast<size_t>(row) * 2560 + h] = __float2half_rn(div_full(mixed, 4.0f));
      }
    }
  };
  finish_grp(acc0, 0);
  finish_grp(acc1, 1);
}

// Vectorized 320-thread uint4 (8 FP16/thread = 2560 exact!) HC Combine + RMSNorm:
// Replaces Triton _hc_combine_norm_kernel (84.65 ms in 8K prefill + 0.89 ms/st C8).
// Exact FP16 combine rounding boundary before RMSNorm.
template <bool kWShared>
__global__ __launch_bounds__(320, 4) void pp1444_hc_combine_norm_2560_kernel(
    const half* __restrict__ res, int64_t stride_res,
    const half* __restrict__ blk, int64_t stride_blk,
    const half* __restrict__ inj, int64_t stride_inj,
    const half* __restrict__ w,
    half* __restrict__ out, int64_t stride_out,
    half* __restrict__ y, int64_t stride_y,
    float eps) {
  const int row = blockIdx.x;
  const int stream = blockIdx.y;
  const int tid = threadIdx.x;  // 0..319, each handles 8 halfs -> 2560 exact!
  const int warp = tid >> 5;    // 0..9
  const int lane = tid & 31;

  const size_t stream_off = static_cast<size_t>(stream) * 2560;
  const uint4 r_vec = *reinterpret_cast<const uint4*>(
      res + static_cast<size_t>(row) * stride_res + stream_off + tid * 8);
  const uint4 b_vec = __ldg(reinterpret_cast<const uint4*>(
      blk + static_cast<size_t>(row) * stride_blk + tid * 8));
  const uint4 w_vec = __ldg(reinterpret_cast<const uint4*>(
      w + (kWShared ? 0 : stream_off) + tid * 8));
  const float inj_raw = __half2float(inj[static_cast<size_t>(row) * stride_inj + stream]);
  const float inj_scale = 2.0f * sigmoid_exact(inj_raw * 0.25f);

  const half2* rh = reinterpret_cast<const half2*>(&r_vec);
  const half2* bh = reinterpret_cast<const half2*>(&b_vec);
  const half2* wh = reinterpret_cast<const half2*>(&w_vec);
  uint4 out_vec;
  half2* oh = reinterpret_cast<half2*>(&out_vec);
  float of[8];
  float local_sq = 0.0f;

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 rf = __half22float2(rh[i]);
    float2 bf = __half22float2(bh[i]);
    half h0 = __float2half_rn(fmaf(bf.x, inj_scale, rf.x));
    half h1 = __float2half_rn(fmaf(bf.y, inj_scale, rf.y));
    oh[i] = __halves2half2(h0, h1);
    float f0 = __half2float(h0);
    float f1 = __half2float(h1);
    of[2 * i] = f0;
    of[2 * i + 1] = f1;
    local_sq = fmaf(f0, f0, local_sq);
    local_sq = fmaf(f1, f1, local_sq);
  }
  *reinterpret_cast<uint4*>(
      out + static_cast<size_t>(row) * stride_out + stream_off + tid * 8) = out_vec;

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sq += __shfl_xor_sync(0xffffffffu, local_sq, off);
  }
  __shared__ float s_warp[10];
  if (lane == 0) s_warp[warp] = local_sq;
  __syncthreads();
  float sum_sq = 0.0f;
  if (warp == 0) {
    sum_sq = (lane < 10) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    if (lane == 0) s_warp[0] = rsqrtf(sum_sq * (1.0f / 2560.0f) + eps);
  }
  __syncthreads();
  const float rrms = s_warp[0];

  uint4 y_vec;
  half2* yh = reinterpret_cast<half2*>(&y_vec);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 wf = __half22float2(wh[i]);
    float y0 = of[2 * i] * rrms;
    y0 = fmaf(y0, wf.x, y0);
    float y1 = of[2 * i + 1] * rrms;
    y1 = fmaf(y1, wf.y, y1);
    yh[i] = __floats2half2_rn(y0, y1);
  }
  *reinterpret_cast<uint4*>(
      y + static_cast<size_t>(row) * stride_y + stream_off + tid * 8) = y_vec;
}

// Vectorized 320-thread uint4 (8 FP16/thread = 2560 exact!) HC GateMix (HC=4):
// Replaces Triton _hc_gate_mix_kernel (52.45 ms in 8K prefill).
__global__ __launch_bounds__(320, 4) void pp1444_hc_gate_mix_2560_kernel(
    const half* __restrict__ x, int64_t stride_x,
    const half* __restrict__ g, int64_t stride_g,
    half* __restrict__ y, int64_t stride_y) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;  // 0..319
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const half* xr = x + static_cast<size_t>(row) * stride_x + tid * 8;
  const half* gr = g + static_cast<size_t>(row) * stride_g + tid * 8;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint4 xv = *reinterpret_cast<const uint4*>(xr + s * 2560);
    const uint4 gv = *reinterpret_cast<const uint4*>(gr + s * 2560);
    const half2* xh = reinterpret_cast<const half2*>(&xv);
    const half2* gh = reinterpret_cast<const half2*>(&gv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 xf = __half22float2(xh[i]);
      float2 gf = __half22float2(gh[i]);
      acc[2 * i] = fmaf(sigmoid_exact(gf.x), xf.x, acc[2 * i]);
      acc[2 * i + 1] = fmaf(sigmoid_exact(gf.y), xf.y, acc[2 * i + 1]);
    }
  }
  uint4 yv;
  half2* yh = reinterpret_cast<half2*>(&yv);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    yh[i] = __floats2half2_rn(acc[2 * i] * 0.25f, acc[2 * i + 1] * 0.25f);
  }
  *reinterpret_cast<uint4*>(y + static_cast<size_t>(row) * stride_y + tid * 8) = yv;
}

static int g_hc_mw = -1;
static inline int hc_mw_mode() {
  if (g_hc_mw < 0) {
    const char* env = std::getenv("VLLM_PP1444_HC_MW");
    g_hc_mw = env ? std::atoi(env) : 0;
  }
  return g_hc_mw;
}

static inline bool use_hc_down_fused() {
  static int flag = -1;
  if (flag < 0) {
    const char* env = std::getenv("VLLM_PP1444_HC_DOWN_FUSED");
    flag = (env && env[0] == '1') ? 1 : 0;
  }
  return flag != 0;
}


// Zero-SMEM, zero-__syncthreads() L1-shared multi-warp HC Down/Up MMA kernels:
// All kWarps warps in a CTA process the same (tile, split) across consecutive row
// groups so they hit the same 128 KB Volta SM L1 cache lines for packed_down / packed_up
// with ZERO shared-memory overhead and ZERO barrier stalls! 100% bit-exact to 1-warp!
template <int kWarps, int kM8>
__global__ __launch_bounds__(kWarps * 32, 4) void pp1444_hc_down_mma_l1_kernel(
    const half* __restrict__ x, const half* __restrict__ packed,
    float* __restrict__ partials, int rows) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int group_base = (blockIdx.y * kWarps + warp) * kM8;
  const int split = blockIdx.z;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const half* w = packed + static_cast<size_t>(tile) * 10240 * 32;

  float accum[kM8][8];
#pragma unroll
  for (int p = 0; p < kM8; ++p)
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[p][i] = 0.0f;

#pragma unroll 4
  for (int g = 0; g < 32; ++g) {
    const int kg = split * 32 + g;
    const uint4 lo = __ldg(reinterpret_cast<const uint4*>(w + (kg * 64 + col) * 8));
    const uint4 hi = __ldg(reinterpret_cast<const uint4*>(w + (kg * 64 + 32 + col) * 8));
#pragma unroll
    for (int p = 0; p < kM8; ++p) {
      const int row = (group_base + p) * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < rows) {
        const half* input = x + static_cast<size_t>(row) * 10240 + kg * 16;
        a = __ldg(reinterpret_cast<const uint4*>(input));
        b = __ldg(reinterpret_cast<const uint4*>(input + 8));
      }
      mma884(accum[p], a.x, a.y, lo.x, lo.y);
      mma884(accum[p], a.z, a.w, lo.z, lo.w);
      mma884(accum[p], b.x, b.y, hi.x, hi.y);
      mma884(accum[p], b.z, b.w, hi.z, hi.w);
    }
  }

#pragma unroll
  for (int p = 0; p < kM8; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row =
          (group_base + p) * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int n = tile * 32 + quad * 8 +
                    ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      if (row < rows) {
        partials[(static_cast<size_t>(split) * rows + row) * 352 + n] =
            accum[p][i];
      }
    }
  }
}

template <int kWarps, int kM8>
__global__ __launch_bounds__(kWarps * 32, 4) void pp1444_hc_up_mma_l1_kernel(
    const half* __restrict__ lora, const half* __restrict__ packed,
    const half* __restrict__ branches, half* __restrict__ out, int rows) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int group_base = (blockIdx.y * kWarps + warp) * kM8;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int branch = (lane >> 2) & 3;
  const int col = branch * 8 + r;
  const half* w = packed + static_cast<size_t>(tile) * 320 * 32;

  float accum[kM8][8];
#pragma unroll
  for (int p = 0; p < kM8; ++p)
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[p][i] = 0.0f;

#pragma unroll 4
  for (int g = 0; g < 20; ++g) {
    const uint4 lo = __ldg(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
    const uint4 hi = __ldg(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
#pragma unroll
    for (int p = 0; p < kM8; ++p) {
      const int row = (group_base + p) * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < rows) {
        const half* x = lora + static_cast<size_t>(row) * 320 + g * 16;
        a = __ldg(reinterpret_cast<const uint4*>(x));
        b = __ldg(reinterpret_cast<const uint4*>(x + 8));
      }
      mma884(accum[p], a.x, a.y, lo.x, lo.y);
      mma884(accum[p], a.z, a.w, lo.z, lo.w);
      mma884(accum[p], b.x, b.y, hi.x, hi.y);
      mma884(accum[p], b.z, b.w, hi.z, hi.w);
    }
  }

#pragma unroll
  for (int p = 0; p < kM8; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row =
          (group_base + p) * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int h =
          tile * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      const half gate = __float2half_rn(accum[p][i]);
      const float gate_f = __half2float(gate);
      float v = 0.0f;
      if (row < rows) {
        v = __half2float(
            branches[static_cast<size_t>(row) * 10240 + branch * 2560 + h]);
      }
      const float s = sigmoid_exact(gate_f);
      float mixed = 0.0f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int src = (lane & ~12) | (b << 2);
        const float gs = __shfl_sync(0xffffffffu, s, src);
        const float xv = __shfl_sync(0xffffffffu, v, src);
        mixed = fmaf(gs, xv, mixed);
      }
      if (branch == 0 && row < rows) {
        out[static_cast<size_t>(row) * 2560 + h] =
            __float2half_rn(div_full(mixed, 4.0f));
      }
    }
  }
}


// Software-pipelined __ldcs 1-warp Down MMA + deterministic fused reduce for M<=8
// (bit-exact vs pp1444_hc_down_mma_kernel + pp1444_hc_down_reduce_kernel; -5.3% at M6).
template <int kM8>
__global__ __launch_bounds__(32, 8) void pp1444_hc_down_mma_pipe_fused_kernel(
    const half* __restrict__ x, const half* __restrict__ packed,
    float* __restrict__ partials, int* __restrict__ counters,
    half* __restrict__ lora, half* __restrict__ injection, int rows) {
  const int lane = threadIdx.x;
  const int tile = blockIdx.x;
  const int group_base = blockIdx.y * kM8;
  const int split = blockIdx.z;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const half* w = packed + static_cast<size_t>(tile) * 10240 * 32;

  float accum[kM8][8];
#pragma unroll
  for (int p = 0; p < kM8; ++p)
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[p][i] = 0.0f;

  const int kg0 = split * 32;
  uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w + (kg0 * 64 + col) * 8));
  uint4 hi = __ldcs(reinterpret_cast<const uint4*>(w + (kg0 * 64 + 32 + col) * 8));

#pragma unroll 4
  for (int g = 0; g < 32; ++g) {
    const int kg = kg0 + g;
    uint4 lo_n = lo, hi_n = hi;
    if (g + 1 < 32) {
      lo_n = __ldcs(reinterpret_cast<const uint4*>(w + ((kg + 1) * 64 + col) * 8));
      hi_n = __ldcs(reinterpret_cast<const uint4*>(w + ((kg + 1) * 64 + 32 + col) * 8));
    }
#pragma unroll
    for (int p = 0; p < kM8; ++p) {
      const int row = (group_base + p) * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < rows) {
        const half* input = x + static_cast<size_t>(row) * 10240 + kg * 16;
        a = __ldg(reinterpret_cast<const uint4*>(input));
        b = __ldg(reinterpret_cast<const uint4*>(input + 8));
      }
      mma884(accum[p], a.x, a.y, lo.x, lo.y);
      mma884(accum[p], a.z, a.w, lo.z, lo.w);
      mma884(accum[p], b.x, b.y, hi.x, hi.y);
      mma884(accum[p], b.z, b.w, hi.z, hi.w);
    }
    lo = lo_n;
    hi = hi_n;
  }

#pragma unroll
  for (int p = 0; p < kM8; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row =
          (group_base + p) * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int n = tile * 32 + quad * 8 +
                    ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      if (row < rows) {
        partials[(static_cast<size_t>(split) * rows + row) * 352 + n] =
            accum[p][i];
      }
    }
  }

  __threadfence();
  __syncwarp();
  int is_last = 0;
  if (lane == 0) {
    const int idx = blockIdx.y * 11 + tile;
    const int prev = atomicAdd(&counters[idx], 1);
    if (prev == 19) {
      counters[idx] = 0;
      is_last = 1;
    }
  }
  is_last = __shfl_sync(0xffffffffu, is_last, 0);
  if (!is_last) return;
  const int n = tile * 32 + lane;
  if (n >= 324) return;
  const int r_beg = group_base * 8;
  const int r_end = min(rows, r_beg + kM8 * 8);
  for (int row = r_beg; row < r_end; ++row) {
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < 20; ++s) {
      acc += partials[(static_cast<size_t>(s) * rows + row) * 352 + n];
    }
    const float value = __half2float(__float2half_rn(acc));
    if (n < 320) {
      const float scaled = div_full(value, 4.0f);
      lora[static_cast<size_t>(row) * 320 + n] =
          __float2half_rn(scaled * sigmoid_exact(scaled));
    } else {
      injection[static_cast<size_t>(row) * 4 + (n - 320)] =
          __float2half_rn(value);
    }
  }
}

static int g_hc_m8_unfused = -1;
static inline bool use_hc_m8_unfused() {
  if (g_hc_m8_unfused < 0) {
    const char* e = std::getenv("VLLM_PP1444_HC_M8_UNFUSED");
    g_hc_m8_unfused = (e && std::atoi(e) != 0) ? 1 : 0;
  }
  return g_hc_m8_unfused != 0;
}

// Software-pipelined __ldcs 1-warp unfused Down MMA for M<=8 (avoids __threadfence + atomicAdd
// serial 11-warp reduction tail on 11/80 SMs while preserving __ldcs weight pipelining).
template <int kM8>
__global__ __launch_bounds__(32, 12) void pp1444_hc_down_mma_pipe_unfused_kernel(
    const half* __restrict__ x, const half* __restrict__ packed,
    float* __restrict__ partials, int rows) {
  const int lane = threadIdx.x;
  const int tile = blockIdx.x;
  const int group_base = blockIdx.y * kM8;
  const int split = blockIdx.z;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const half* w = packed + static_cast<size_t>(tile) * 10240 * 32;

  float accum[kM8][8];
#pragma unroll
  for (int p = 0; p < kM8; ++p)
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[p][i] = 0.0f;

  const int kg0 = split * 32;
  uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w + (kg0 * 64 + col) * 8));
  uint4 hi = __ldcs(reinterpret_cast<const uint4*>(w + (kg0 * 64 + 32 + col) * 8));

#pragma unroll 4
  for (int g = 0; g < 32; ++g) {
    const int kg = kg0 + g;
    uint4 lo_n = lo, hi_n = hi;
    if (g + 1 < 32) {
      lo_n = __ldcs(reinterpret_cast<const uint4*>(w + ((kg + 1) * 64 + col) * 8));
      hi_n = __ldcs(reinterpret_cast<const uint4*>(w + ((kg + 1) * 64 + 32 + col) * 8));
    }
#pragma unroll
    for (int p = 0; p < kM8; ++p) {
      const int row = (group_base + p) * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < rows) {
        const half* input = x + static_cast<size_t>(row) * 10240 + kg * 16;
        a = __ldg(reinterpret_cast<const uint4*>(input));
        b = __ldg(reinterpret_cast<const uint4*>(input + 8));
      }
      mma884(accum[p], a.x, a.y, lo.x, lo.y);
      mma884(accum[p], a.z, a.w, lo.z, lo.w);
      mma884(accum[p], b.x, b.y, hi.x, hi.y);
      mma884(accum[p], b.z, b.w, hi.z, hi.w);
    }
    lo = lo_n;
    hi = hi_n;
  }

#pragma unroll
  for (int p = 0; p < kM8; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row =
          (group_base + p) * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int n = tile * 32 + quad * 8 +
                    ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      if (row < rows) {
        partials[(static_cast<size_t>(split) * rows + row) * 352 + n] =
            accum[p][i];
      }
    }
  }
}

// Software-pipelined __ldcs 1-warp Up MMA for M<=8 (bit-exact vs pp1444_hc_up_mma_kernel).
template <int kM8>
__global__ __launch_bounds__(32, 8) void pp1444_hc_up_mma_pipe_kernel(
    const half* __restrict__ lora, const half* __restrict__ packed,
    const half* __restrict__ branches, half* __restrict__ out, int rows) {
  const int lane = threadIdx.x;
  const int tile = blockIdx.x;
  const int group_base = blockIdx.y * kM8;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int branch = (lane >> 2) & 3;
  const int col = branch * 8 + r;
  const half* w = packed + static_cast<size_t>(tile) * 320 * 32;

  float accum[kM8][8];
#pragma unroll
  for (int p = 0; p < kM8; ++p)
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[p][i] = 0.0f;

  uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w + col * 8));
  uint4 hi = __ldcs(reinterpret_cast<const uint4*>(w + (32 + col) * 8));

#pragma unroll 4
  for (int g = 0; g < 20; ++g) {
    uint4 lo_n = lo, hi_n = hi;
    if (g + 1 < 20) {
      lo_n = __ldcs(reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + col) * 8));
      hi_n = __ldcs(reinterpret_cast<const uint4*>(w + ((g + 1) * 64 + 32 + col) * 8));
    }
#pragma unroll
    for (int p = 0; p < kM8; ++p) {
      const int row = (group_base + p) * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < rows) {
        const half* x = lora + static_cast<size_t>(row) * 320 + g * 16;
        a = __ldg(reinterpret_cast<const uint4*>(x));
        b = __ldg(reinterpret_cast<const uint4*>(x + 8));
      }
      mma884(accum[p], a.x, a.y, lo.x, lo.y);
      mma884(accum[p], a.z, a.w, lo.z, lo.w);
      mma884(accum[p], b.x, b.y, hi.x, hi.y);
      mma884(accum[p], b.z, b.w, hi.z, hi.w);
    }
    lo = lo_n;
    hi = hi_n;
  }

#pragma unroll
  for (int p = 0; p < kM8; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row =
          (group_base + p) * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
      const int h =
          tile * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      const half gate = __float2half_rn(accum[p][i]);
      const float gate_f = __half2float(gate);
      float v = 0.0f;
      if (row < rows) {
        v = __half2float(
            branches[static_cast<size_t>(row) * 10240 + branch * 2560 + h]);
      }
      const float s = sigmoid_exact(gate_f);
      float mixed = 0.0f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int src = (lane & ~12) | (b << 2);
        const float gs = __shfl_sync(0xffffffffu, s, src);
        const float xv = __shfl_sync(0xffffffffu, v, src);
        mixed = fmaf(gs, xv, mixed);
      }
      if (branch == 0 && row < rows) {
        out[static_cast<size_t>(row) * 2560 + h] =
            __float2half_rn(div_full(mixed, 4.0f));
      }
    }
  }
}

void pp1444_hc_replicated_mma_out(torch::Tensor input, torch::Tensor packed_down,
                                  torch::Tensor packed_up, torch::Tensor partials,
                                  torch::Tensor lora, torch::Tensor output,
                                  torch::Tensor injection) {
  const c10::cuda::CUDAGuard guard(input.device());
  const int m = static_cast<int>(input.size(0));
  if (m == 0) return;
  TORCH_CHECK(input.dim() == 2 && input.size(1) == 10240 && m <= 256 &&
              input.dtype() == torch::kHalf && input.is_contiguous());
  TORCH_CHECK(packed_down.sizes() == torch::IntArrayRef({11, 640, 2, 32, 8}) &&
              packed_up.sizes() == torch::IntArrayRef({320, 20, 2, 4, 8, 8}) &&
              partials.sizes() == torch::IntArrayRef({20, m, 352}) &&
              partials.dtype() == torch::kFloat32 && partials.is_contiguous() &&
              lora.sizes() == torch::IntArrayRef({m, 320}) &&
              output.sizes() == torch::IntArrayRef({m, 2560}) &&
              injection.sizes() == torch::IntArrayRef({m, 4}));
  const auto stream = at::cuda::getCurrentCUDAStream();
  const half* xp = reinterpret_cast<const half*>(input.data_ptr());
  const half* dp = reinterpret_cast<const half*>(packed_down.data_ptr());
  const half* up = reinterpret_cast<const half*>(packed_up.data_ptr());
  float* pp = partials.data_ptr<float>();
  half* lp = reinterpret_cast<half*>(lora.data_ptr());
  half* op = reinterpret_cast<half*>(output.data_ptr());
  half* ip = reinterpret_cast<half*>(injection.data_ptr());

  const bool fused_down = use_hc_down_fused();
  const bool m8_unfused = use_hc_m8_unfused();
  int* cnt_ptr = (fused_down || (m <= 8 && !m8_unfused)) ? get_hc_down_counters(input.get_device(), 256) : nullptr;
  if (m <= 8) {
    if (m8_unfused) {
      pp1444_hc_down_mma_pipe_unfused_kernel<1><<<dim3(11, 1, 20), 32, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
    } else if (cnt_ptr) {
      pp1444_hc_down_mma_pipe_fused_kernel<1><<<dim3(11, 1, 20), 32, 0, stream>>>(xp, dp, pp, cnt_ptr, lp, ip, m);
    } else {
      pp1444_hc_down_mma_kernel<1><<<dim3(11, 1, 20), 32, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
    }
    pp1444_hc_up_mma_pipe_kernel<1><<<dim3(320, 1), 32, 0, stream>>>(lp, up, xp, op, m);
  } else if (m <= 16) {
    if (fused_down && cnt_ptr) {
      pp1444_hc_down_mma_fused_kernel<2><<<dim3(11, 1, 20), 32, 0, stream>>>(xp, dp, pp, cnt_ptr, lp, ip, m);
    } else {
      pp1444_hc_down_mma_kernel<2><<<dim3(11, 1, 20), 32, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
    }
    pp1444_hc_up_mma_kernel<2><<<dim3(320, 1), 32, 0, stream>>>(lp, up, xp, op, m);
  } else if (m > 48 && (hc_mw_mode() == 5 || hc_mw_mode() == 6)) {
    if (m <= 72) {
      pp1444_hc_down_mma_l1_kernel<3, 3><<<dim3(11, 1, 20), 96, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_l1_kernel<3, 3><<<dim3(320, 1), 96, 0, stream>>>(lp, up, xp, op, m);
    } else if (m <= 80) {
      pp1444_hc_down_mma_l1_kernel<5, 2><<<dim3(11, 1, 20), 160, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_l1_kernel<5, 2><<<dim3(320, 1), 160, 0, stream>>>(lp, up, xp, op, m);
    } else if (hc_mw_mode() == 5) {
      const int gy = (m + 47) / 48;
      pp1444_hc_down_mma_l1_kernel<2, 3><<<dim3(11, gy, 20), 64, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_l1_kernel<2, 3><<<dim3(320, gy), 64, 0, stream>>>(lp, up, xp, op, m);
    } else {
      const int gy = (m + 23) / 24;
      pp1444_hc_down_mma_kernel<3><<<dim3(11, gy, 20), 32, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_kernel<3><<<dim3(320, gy), 32, 0, stream>>>(lp, up, xp, op, m);
    }
  } else if (m > 24 && hc_mw_mode() == 3) {
    if (m <= 48) {
      pp1444_hc_down_mma_l1_kernel<2, 3><<<dim3(11, 1, 20), 64, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_l1_kernel<2, 3><<<dim3(320, 1), 64, 0, stream>>>(lp, up, xp, op, m);
    } else if (m <= 72) {
      pp1444_hc_down_mma_l1_kernel<3, 3><<<dim3(11, 1, 20), 96, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_l1_kernel<3, 3><<<dim3(320, 1), 96, 0, stream>>>(lp, up, xp, op, m);
    } else {
      const int gy = (m + 95) / 96;
      pp1444_hc_down_mma_l1_kernel<4, 3><<<dim3(11, gy, 20), 128, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_l1_kernel<4, 3><<<dim3(320, gy), 128, 0, stream>>>(lp, up, xp, op, m);
    }
  } else if (m > 16 && hc_mw_mode() == 4) {
    if (m <= 32) {
      pp1444_hc_down_mma_l1_kernel<2, 2><<<dim3(11, 1, 20), 64, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_l1_kernel<2, 2><<<dim3(320, 1), 64, 0, stream>>>(lp, up, xp, op, m);
    } else if (m <= 48) {
      pp1444_hc_down_mma_l1_kernel<3, 2><<<dim3(11, 1, 20), 96, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_l1_kernel<3, 2><<<dim3(320, 1), 96, 0, stream>>>(lp, up, xp, op, m);
    } else if (m <= 64) {
      pp1444_hc_down_mma_l1_kernel<4, 2><<<dim3(11, 1, 20), 128, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_l1_kernel<4, 2><<<dim3(320, 1), 128, 0, stream>>>(lp, up, xp, op, m);
    } else if (m <= 80) {
      pp1444_hc_down_mma_l1_kernel<5, 2><<<dim3(11, 1, 20), 160, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_l1_kernel<5, 2><<<dim3(320, 1), 160, 0, stream>>>(lp, up, xp, op, m);
    } else {
      const int gy = (m + 95) / 96;
      pp1444_hc_down_mma_l1_kernel<6, 2><<<dim3(11, gy, 20), 192, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_l1_kernel<6, 2><<<dim3(320, gy), 192, 0, stream>>>(lp, up, xp, op, m);
    }
  } else if (m > 16 && hc_mw_mode() == 2) {
    if (m <= 32) {
      pp1444_hc_down_mma_mw2_kernel<2><<<dim3(11, 1, 20), 64, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_mw2_kernel<2><<<dim3(320, 1), 64, 0, stream>>>(lp, up, xp, op, m);
    } else if (m <= 48) {
      pp1444_hc_down_mma_mw2_kernel<3><<<dim3(11, 1, 20), 96, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_mw2_kernel<3><<<dim3(320, 1), 96, 0, stream>>>(lp, up, xp, op, m);
    } else if (m <= 64) {
      pp1444_hc_down_mma_mw2_kernel<4><<<dim3(11, 1, 20), 128, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_mw2_kernel<4><<<dim3(320, 1), 128, 0, stream>>>(lp, up, xp, op, m);
    } else if (m <= 80) {
      pp1444_hc_down_mma_mw2_kernel<5><<<dim3(11, 1, 20), 160, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_mw2_kernel<5><<<dim3(320, 1), 160, 0, stream>>>(lp, up, xp, op, m);
    } else {
      const int gy = (m + 95) / 96;
      pp1444_hc_down_mma_mw2_kernel<6><<<dim3(11, gy, 20), 192, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_mw2_kernel<6><<<dim3(320, gy), 192, 0, stream>>>(lp, up, xp, op, m);
    }
  } else if (m > 24 && hc_mw_mode() == 1) {
    if (m <= 48) {
      pp1444_hc_down_mma_mw_kernel<2, 3><<<dim3(11, 1, 20), 64, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_mw_kernel<2, 3><<<dim3(320, 1), 64, 0, stream>>>(lp, up, xp, op, m);
    } else {
      const int gy = (m + 95) / 96;
      pp1444_hc_down_mma_mw_kernel<4, 3><<<dim3(11, gy, 20), 128, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
      pp1444_hc_up_mma_mw_kernel<4, 3><<<dim3(320, gy), 128, 0, stream>>>(lp, up, xp, op, m);
    }
  } else if (m % 24 == 0 || m > 32) {
    const int gy = (m + 23) / 24;
    if (fused_down && cnt_ptr) {
      pp1444_hc_down_mma_fused_kernel<3><<<dim3(11, gy, 20), 32, 0, stream>>>(xp, dp, pp, cnt_ptr, lp, ip, m);
    } else {
      pp1444_hc_down_mma_kernel<3><<<dim3(11, gy, 20), 32, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
    }
    pp1444_hc_up_mma_kernel<3><<<dim3(320, gy), 32, 0, stream>>>(lp, up, xp, op, m);
  } else {
    const int gy = (m + 15) / 16;
    if (fused_down && cnt_ptr) {
      pp1444_hc_down_mma_fused_kernel<2><<<dim3(11, gy, 20), 32, 0, stream>>>(xp, dp, pp, cnt_ptr, lp, ip, m);
    } else {
      pp1444_hc_down_mma_kernel<2><<<dim3(11, gy, 20), 32, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
    }
    pp1444_hc_up_mma_kernel<2><<<dim3(320, gy), 32, 0, stream>>>(lp, up, xp, op, m);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pp1444_hc_unpack_down_out(torch::Tensor packed_down, torch::Tensor w_down) {
  const c10::cuda::CUDAGuard guard(packed_down.device());
  TORCH_CHECK(packed_down.sizes() == torch::IntArrayRef({11, 640, 2, 32, 8}) &&
              w_down.sizes() == torch::IntArrayRef({336, 10240}) &&
              packed_down.is_contiguous() && w_down.is_contiguous());
  const auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int kTotal = 336 * 1280;
  pp1444_hc_unpack_down_kernel<<<(kTotal + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(packed_down.data_ptr()),
      reinterpret_cast<uint4*>(w_down.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pp1444_hc_unpack_up_out(torch::Tensor packed_up, torch::Tensor w_up) {
  const c10::cuda::CUDAGuard guard(packed_up.device());
  TORCH_CHECK(packed_up.sizes() == torch::IntArrayRef({320, 20, 2, 4, 8, 8}) &&
              w_up.sizes() == torch::IntArrayRef({10240, 320}) &&
              packed_up.is_contiguous() && w_up.is_contiguous());
  const auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int kTotal = 10240 * 40;
  pp1444_hc_unpack_up_kernel<<<(kTotal + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(packed_up.data_ptr()),
      reinterpret_cast<uint4*>(w_up.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pp1444_hc_combine_norm_out(torch::Tensor residual,
                                torch::Tensor block_output,
                                torch::Tensor injection_logits,
                                torch::Tensor norm_weight,
                                torch::Tensor out, torch::Tensor y,
                                double eps) {
  const c10::cuda::CUDAGuard guard(residual.device());
  const int rows = static_cast<int>(residual.size(0));
  if (rows == 0) return;
  TORCH_CHECK(residual.dim() == 2 && residual.size(1) == 10240 &&
              block_output.sizes() == at::IntArrayRef({rows, 2560}) &&
              injection_logits.sizes() == at::IntArrayRef({rows, 4}) &&
              out.sizes() == residual.sizes() && y.sizes() == residual.sizes() &&
              residual.dtype() == torch::kHalf && block_output.dtype() == torch::kHalf &&
              injection_logits.dtype() == torch::kHalf && norm_weight.dtype() == torch::kHalf &&
              out.dtype() == torch::kHalf && y.dtype() == torch::kHalf &&
              residual.stride(1) == 1 && block_output.stride(1) == 1 &&
              injection_logits.stride(1) == 1 && out.stride(1) == 1 &&
              y.stride(1) == 1 && norm_weight.is_contiguous());
  const bool w_shared = (norm_weight.numel() == 2560);
  TORCH_CHECK(w_shared || norm_weight.numel() == 10240);
  const auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(rows, 4);
  if (w_shared) {
    pp1444_hc_combine_norm_2560_kernel<true><<<grid, 320, 0, stream>>>(
        reinterpret_cast<const half*>(residual.data_ptr()), residual.stride(0),
        reinterpret_cast<const half*>(block_output.data_ptr()), block_output.stride(0),
        reinterpret_cast<const half*>(injection_logits.data_ptr()), injection_logits.stride(0),
        reinterpret_cast<const half*>(norm_weight.data_ptr()),
        reinterpret_cast<half*>(out.data_ptr()), out.stride(0),
        reinterpret_cast<half*>(y.data_ptr()), y.stride(0),
        static_cast<float>(eps));
  } else {
    pp1444_hc_combine_norm_2560_kernel<false><<<grid, 320, 0, stream>>>(
        reinterpret_cast<const half*>(residual.data_ptr()), residual.stride(0),
        reinterpret_cast<const half*>(block_output.data_ptr()), block_output.stride(0),
        reinterpret_cast<const half*>(injection_logits.data_ptr()), injection_logits.stride(0),
        reinterpret_cast<const half*>(norm_weight.data_ptr()),
        reinterpret_cast<half*>(out.data_ptr()), out.stride(0),
        reinterpret_cast<half*>(y.data_ptr()), y.stride(0),
        static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Round-6 1-CTA 4-stream vectorized hc_combine_norm (reads block_output ONCE per row -> -19% HBM traffic;
// 1.355x-1.505x faster than Triton on prefill M=2048/4096, 47-48 regs, 40B smem, zero spill).
template <bool kWShared>
__global__ __launch_bounds__(320, 4) void pp1444_hc_combine_norm_1cta_2560_kernel(
    const half* __restrict__ res, int64_t stride_res,
    const half* __restrict__ blk, int64_t stride_blk,
    const half* __restrict__ inj, int64_t stride_inj,
    const half* __restrict__ w,
    half* __restrict__ out, int64_t stride_out,
    half* __restrict__ y, int64_t stride_y,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4 b_vec = __ldg(reinterpret_cast<const uint4*>(
      blk + static_cast<size_t>(row) * stride_blk + tid * 8));
  const half2* bh = reinterpret_cast<const half2*>(&b_vec);
  float bf[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 t = __half22float2(bh[i]);
    bf[2 * i] = t.x;
    bf[2 * i + 1] = t.y;
  }

  uint4 w_vec_shared;
  if constexpr (kWShared) {
    w_vec_shared = __ldg(reinterpret_cast<const uint4*>(w + tid * 8));
  }

  const half* inj_row = inj + static_cast<size_t>(row) * stride_inj;
  __shared__ float s_warp[10];

  const half* res_row = res + static_cast<size_t>(row) * stride_res + tid * 8;
  half* out_row = out + static_cast<size_t>(row) * stride_out + tid * 8;
  half* y_row = y + static_cast<size_t>(row) * stride_y + tid * 8;

  for (int s = 0; s < 4; ++s) {
    const size_t soff = static_cast<size_t>(s) * 2560;
    const uint4 r_vec = *reinterpret_cast<const uint4*>(res_row + soff);
    const half2* rh = reinterpret_cast<const half2*>(&r_vec);
    const float inj_scale = 2.0f * sigmoid_exact(__half2float(inj_row[s]) * 0.25f);

    uint4 out_vec;
    half2* oh = reinterpret_cast<half2*>(&out_vec);
    float of[8];
    float local_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 rf = __half22float2(rh[i]);
      half h0 = __float2half_rn(fmaf(bf[2 * i], inj_scale, rf.x));
      half h1 = __float2half_rn(fmaf(bf[2 * i + 1], inj_scale, rf.y));
      oh[i] = __halves2half2(h0, h1);
      float f0 = __half2float(h0);
      float f1 = __half2float(h1);
      of[2 * i] = f0;
      of[2 * i + 1] = f1;
      local_sq = fmaf(f0, f0, local_sq);
      local_sq = fmaf(f1, f1, local_sq);
    }
    *reinterpret_cast<uint4*>(out_row + soff) = out_vec;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_sq += __shfl_xor_sync(0xffffffffu, local_sq, off);
    }
    if (lane == 0) s_warp[warp] = local_sq;
    __syncthreads();
    if (warp == 0) {
      float sum_sq = (lane < 10) ? s_warp[lane] : 0.0f;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
      }
      if (lane == 0) s_warp[0] = rsqrtf(div_full(sum_sq, 2560.0f) + eps);
    }
    __syncthreads();
    const float rrms = s_warp[0];

    uint4 w_vec = kWShared ? w_vec_shared
                           : __ldg(reinterpret_cast<const uint4*>(w + soff + tid * 8));
    const half2* wh = reinterpret_cast<const half2*>(&w_vec);
    uint4 y_vec;
    half2* yh = reinterpret_cast<half2*>(&y_vec);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 wf = __half22float2(wh[i]);
      float y0 = of[2 * i] * rrms;
      y0 = fmaf(y0, wf.x, y0);
      float y1 = of[2 * i + 1] * rrms;
      y1 = fmaf(y1, wf.y, y1);
      yh[i] = __floats2half2_rn(y0, y1);
    }
    *reinterpret_cast<uint4*>(y_row + soff) = y_vec;
    __syncthreads();
  }
}

void pp1444_hc_combine_norm_1cta_out(torch::Tensor residual,
                                     torch::Tensor block_output,
                                     torch::Tensor injection_logits,
                                     torch::Tensor norm_weight,
                                     torch::Tensor out, torch::Tensor y,
                                     double eps) {
  const c10::cuda::CUDAGuard guard(residual.device());
  const int rows = static_cast<int>(residual.size(0));
  if (rows == 0) return;
  TORCH_CHECK(residual.dim() == 2 && residual.size(1) == 10240 &&
              block_output.sizes() == at::IntArrayRef({rows, 2560}) &&
              injection_logits.sizes() == at::IntArrayRef({rows, 4}) &&
              out.sizes() == residual.sizes() && y.sizes() == residual.sizes() &&
              residual.dtype() == torch::kHalf && block_output.dtype() == torch::kHalf &&
              injection_logits.dtype() == torch::kHalf && norm_weight.dtype() == torch::kHalf &&
              out.dtype() == torch::kHalf && y.dtype() == torch::kHalf &&
              residual.stride(1) == 1 && block_output.stride(1) == 1 &&
              injection_logits.stride(1) == 1 && out.stride(1) == 1 &&
              y.stride(1) == 1 && norm_weight.is_contiguous());
  const bool w_shared = (norm_weight.numel() == 2560);
  TORCH_CHECK(w_shared || norm_weight.numel() == 10240);
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (w_shared) {
    pp1444_hc_combine_norm_1cta_2560_kernel<true><<<rows, 320, 0, stream>>>(
        reinterpret_cast<const half*>(residual.data_ptr()), residual.stride(0),
        reinterpret_cast<const half*>(block_output.data_ptr()), block_output.stride(0),
        reinterpret_cast<const half*>(injection_logits.data_ptr()), injection_logits.stride(0),
        reinterpret_cast<const half*>(norm_weight.data_ptr()),
        reinterpret_cast<half*>(out.data_ptr()), out.stride(0),
        reinterpret_cast<half*>(y.data_ptr()), y.stride(0),
        static_cast<float>(eps));
  } else {
    pp1444_hc_combine_norm_1cta_2560_kernel<false><<<rows, 320, 0, stream>>>(
        reinterpret_cast<const half*>(residual.data_ptr()), residual.stride(0),
        reinterpret_cast<const half*>(block_output.data_ptr()), block_output.stride(0),
        reinterpret_cast<const half*>(injection_logits.data_ptr()), injection_logits.stride(0),
        reinterpret_cast<const half*>(norm_weight.data_ptr()),
        reinterpret_cast<half*>(out.data_ptr()), out.stride(0),
        reinterpret_cast<half*>(y.data_ptr()), y.stride(0),
        static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pp1444_hc_gate_mix_out(torch::Tensor x, torch::Tensor gate,
                            torch::Tensor out) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int rows = static_cast<int>(x.size(0));
  if (rows == 0) return;
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 10240 &&
              gate.sizes() == x.sizes() &&
              out.sizes() == at::IntArrayRef({rows, 2560}) &&
              x.dtype() == torch::kHalf && gate.dtype() == torch::kHalf &&
              out.dtype() == torch::kHalf &&
              x.stride(1) == 1 && gate.stride(1) == 1 && out.stride(1) == 1);
  const auto stream = at::cuda::getCurrentCUDAStream();
  pp1444_hc_gate_mix_2560_kernel<<<rows, 320, 0, stream>>>(
      reinterpret_cast<const half*>(x.data_ptr()), x.stride(0),
      reinterpret_cast<const half*>(gate.data_ptr()), gate.stride(0),
      reinterpret_cast<half*>(out.data_ptr()), out.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pp1444_hc_set_mw(int64_t enabled) {
  // Helper for microbench toggling multi-warp mode at runtime (0=1w, 1=mw3, 2=mw2 low-reg)
  g_hc_mw = static_cast<int>(enabled);
}

}  // namespace

void pp1444_hc_replicated_mma_out_entry(torch::Tensor input, torch::Tensor packed_down,
                                        torch::Tensor packed_up, torch::Tensor partials,
                                        torch::Tensor lora, torch::Tensor output,
                                        torch::Tensor injection) {
  pp1444_hc_replicated_mma_out(input, packed_down, packed_up, partials, lora, output, injection);
}

TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "pp1444_hc_replicated_mma_out(Tensor input, Tensor packed_down, "
      "Tensor packed_up, Tensor(a!) partials, Tensor(b!) lora, "
      "Tensor(c!) output, Tensor(d!) injection) -> ()");
  ops.impl("pp1444_hc_replicated_mma_out", torch::kCUDA,
           &pp1444_hc_replicated_mma_out);
  ops.def("pp1444_hc_unpack_down_out(Tensor packed_down, Tensor(a!) w_down) -> ()");
  ops.impl("pp1444_hc_unpack_down_out", torch::kCUDA, &pp1444_hc_unpack_down_out);
  ops.def("pp1444_hc_unpack_up_out(Tensor packed_up, Tensor(a!) w_up) -> ()");
  ops.impl("pp1444_hc_unpack_up_out", torch::kCUDA, &pp1444_hc_unpack_up_out);
  ops.def(
      "pp1444_hc_combine_norm_out(Tensor residual, Tensor block_output, "
      "Tensor injection_logits, Tensor norm_weight, Tensor(a!) out, "
      "Tensor(b!) y, float eps) -> ()");
  ops.impl("pp1444_hc_combine_norm_out", torch::kCUDA, &pp1444_hc_combine_norm_out);
  ops.def(
      "pp1444_hc_combine_norm_1cta_out(Tensor residual, Tensor block_output, "
      "Tensor injection_logits, Tensor norm_weight, Tensor(a!) out, "
      "Tensor(b!) y, float eps) -> ()");
  ops.impl("pp1444_hc_combine_norm_1cta_out", torch::kCUDA,
           &pp1444_hc_combine_norm_1cta_out);
  ops.def("pp1444_hc_gate_mix_out(Tensor x, Tensor gate, Tensor(a!) out) -> ()");
  ops.impl("pp1444_hc_gate_mix_out", torch::kCUDA, &pp1444_hc_gate_mix_out);
  ops.def("pp1444_hc_set_mw(int enabled) -> ()", &pp1444_hc_set_mw);
}

