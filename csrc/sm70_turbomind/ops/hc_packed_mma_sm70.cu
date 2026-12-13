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

static inline bool use_hc_down_fused() {
  static int flag = -1;
  if (flag < 0) {
    const char* env = std::getenv("VLLM_PP1444_HC_DOWN_FUSED");
    flag = (env && env[0] == '1') ? 1 : 0;
  }
  return flag != 0;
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
  int* cnt_ptr = fused_down ? get_hc_down_counters(input.get_device(), 256) : nullptr;
  if (m <= 8) {
    if (fused_down && cnt_ptr) {
      pp1444_hc_down_mma_fused_kernel<1><<<dim3(11, 1, 20), 32, 0, stream>>>(xp, dp, pp, cnt_ptr, lp, ip, m);
    } else {
      pp1444_hc_down_mma_kernel<1><<<dim3(11, 1, 20), 32, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
    }
    pp1444_hc_up_mma_kernel<1><<<dim3(320, 1), 32, 0, stream>>>(lp, up, xp, op, m);
  } else if (m <= 16) {
    if (fused_down && cnt_ptr) {
      pp1444_hc_down_mma_fused_kernel<2><<<dim3(11, 1, 20), 32, 0, stream>>>(xp, dp, pp, cnt_ptr, lp, ip, m);
    } else {
      pp1444_hc_down_mma_kernel<2><<<dim3(11, 1, 20), 32, 0, stream>>>(xp, dp, pp, m);
      pp1444_hc_down_reduce_kernel<<<(m * 324 + 127) / 128, 128, 0, stream>>>(pp, lp, ip, m);
    }
    pp1444_hc_up_mma_kernel<2><<<dim3(320, 1), 32, 0, stream>>>(lp, up, xp, op, m);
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

}  // namespace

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
}
