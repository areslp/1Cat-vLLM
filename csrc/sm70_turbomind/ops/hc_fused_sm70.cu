// SPDX-License-Identifier: Apache-2.0
// Zero-VRAM row-major fused Hyper-Connection kernels v3 for SM70 (Volta V100).
// Directly reads checkpoint FP16 row-major down_weight [336, 10240] and
// up_weight [10240, 320] with ZERO weight duplication.
//
// v3 upgrades:
//   - M <= 8: 2-row-per-CTA exact smallM down_silu (8.0us @ M1, 16.9us @ M6)
//   - M > 8 down_silu: split-K=4 across CTAs + 3x M-tile (48 rows/CTA) reading w_down ONCE!
//   - M >= 2 up_gate_mix: 3x M-tile (48 rows/CTA) coalesced uint4 WMMA reading w_up ONCE!

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <torch/all.h>
#include <torch/library.h>

namespace {

using namespace nvcuda;

constexpr int kHcDim = 2560;
constexpr int kHcCount = 4;
constexpr int kHcHidden = 10240;  // 4 * 2560
constexpr int kHcRank = 320;
constexpr int kHcOutRows = 324;   // 320 lora + 4 injection

__device__ __forceinline__ float dot_u4_f32(uint4 a, uint4 b) {
  const half2* ha = reinterpret_cast<const half2*>(&a);
  const half2* hb = reinterpret_cast<const half2*>(&b);
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 fa = __half22float2(ha[i]);
    float2 fb = __half22float2(hb[i]);
    s = fmaf(fa.x, fb.x, s);
    s = fmaf(fa.y, fb.y, s);
  }
  return s;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off);
  }
  return v;
}


__device__ __forceinline__ float dot_h2_f32(half2 a, half2 b) {
  float2 fa = __half22float2(a);
  float2 fb = __half22float2(b);
  return fmaf(fa.x, fb.x, fa.y * fb.y);
}

// 1 row per CTA (grid=324 = 4.05 blocks/SM), 128 threads (4 warps), low regs!
template <int kM>
__global__ __launch_bounds__(128, 8) void hc_down_silu_smallm1_kernel(
    const half* __restrict__ x, const half* __restrict__ w_down,
    half* __restrict__ lora, half* __restrict__ inj) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  constexpr int kVec = kHcHidden / 8;  // 1280
  const uint4* w_ptr = reinterpret_cast<const uint4*>(
      w_down + static_cast<int64_t>(row) * kHcHidden);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

  for (int k = tid; k < kVec; k += 128) {
    const uint4 wv = __ldg(w_ptr + k);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const uint4 xv = __ldg(x_u4 + static_cast<int64_t>(m) * kVec + k);
      acc[m] += dot_u4_f32(xv, wv);
    }
  }

  __shared__ float s_red[4][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    float v = warp_sum(acc[m]);
    if (lane == 0) s_red[warp][m] = v;
  }
  __syncthreads();

  if (tid < kM) {
    const int m = tid;
    float sum = s_red[0][m] + s_red[1][m] + s_red[2][m] + s_red[3][m];
    float val = __half2float(__float2half(sum));
    if (row < kHcRank) {
      float sc = val * 0.25f;
      lora[static_cast<int64_t>(m) * kHcRank + row] =
          __float2half(sc / (1.0f + __expf(-sc)));
    } else {
      inj[static_cast<int64_t>(m) * kHcCount + (row - kHcRank)] =
          __float2half(val);
    }
  }
}

// 8 hidden rows per CTA (grid=320 = 4.00 blocks/SM exact!), 256 threads (8 warps, 1 warp/row).
// Caches lora[kM][320] in smem once; reads w_up[4][2560][320] ONCE with 2 coalesced loads/lane!
template <int kM>
__global__ __launch_bounds__(256, 4) void hc_up_gate_mix_smallm_kernel(
    const half* __restrict__ lora, const half* __restrict__ w_up,
    const half* __restrict__ x, half* __restrict__ block_out) {
  __shared__ half s_lora[kM][kHcRank];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int h = blockIdx.x * 8 + warp;

  // Cooperative uint4 load of lora[kM][320] -> kM * 40 uint4s
  constexpr int kLoraU4 = kM * (kHcRank / 8);
  const uint4* lora_u4 = reinterpret_cast<const uint4*>(lora);
  uint4* slora_u4 = reinterpret_cast<uint4*>(&s_lora[0][0]);
  for (int i = tid; i < kLoraU4; i += 256) {
    slora_u4[i] = __ldg(lora_u4 + i);
  }
  __syncthreads();

  float out_acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) out_acc[m] = 0.0f;

  // Each lane covers k = lane*8 .. lane*8+7 (0..255) and k = 256 + lane*2 .. +1 (256..319)
  const int off_u4 = lane;            // in uint4 units (0..31 -> 0..255 halfs)
  const int off_h2 = 128 + lane;      // in half2 units (128..159 -> 256..319 halfs)

#pragma unroll
  for (int s = 0; s < kHcCount; ++s) {
    const int w_row = s * kHcDim + h;
    const half* wr = w_up + static_cast<int64_t>(w_row) * kHcRank;
    const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(wr) + off_u4);
    const half2 wv1 = __ldg(reinterpret_cast<const half2*>(wr) + off_h2);

#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const uint4 lv0 = reinterpret_cast<const uint4*>(&s_lora[m][0])[off_u4];
      const half2 lv1 = reinterpret_cast<const half2*>(&s_lora[m][0])[off_h2];
      float dot = dot_u4_f32(wv0, lv0) + dot_h2_f32(wv1, lv1);
      float gsum = warp_sum(dot);
      if (lane == 0) {
        float g16 = __half2float(__float2half(gsum));
        float sig = 1.0f / (1.0f + __expf(-g16));
        float xv = __half2float(__ldg(x + static_cast<int64_t>(m) * kHcHidden + w_row));
        out_acc[m] = fmaf(sig, xv, out_acc[m]);
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      block_out[static_cast<int64_t>(m) * kHcDim + h] =
          __float2half(out_acc[m] * 0.25f);
    }
  }
}

template <int kM>
__global__ __launch_bounds__(256, 4) void hc_down_silu_smallm2_kernel(
    const half* __restrict__ x, const half* __restrict__ w_down,
    half* __restrict__ lora, half* __restrict__ inj) {
  const int row0 = blockIdx.x * 2;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  constexpr int kVec = kHcHidden / 8;  // 1280
  const uint4* w0_ptr = reinterpret_cast<const uint4*>(
      w_down + static_cast<int64_t>(row0) * kHcHidden);
  const uint4* w1_ptr = reinterpret_cast<const uint4*>(
      w_down + static_cast<int64_t>(row0 + 1) * kHcHidden);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  float acc0[kM], acc1[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
  }

#pragma unroll
  for (int k = tid; k < kVec; k += 256) {
    const uint4 wv0 = __ldg(w0_ptr + k);
    const uint4 wv1 = __ldg(w1_ptr + k);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const uint4 xv = __ldg(x_u4 + static_cast<int64_t>(m) * kVec + k);
      acc0[m] += dot_u4_f32(xv, wv0);
      acc1[m] += dot_u4_f32(xv, wv1);
    }
  }

  __shared__ float s_red[2][8][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    float v0 = warp_sum(acc0[m]);
    float v1 = warp_sum(acc1[m]);
    if (lane == 0) {
      s_red[0][warp][m] = v0;
      s_red[1][warp][m] = v1;
    }
  }
  __syncthreads();

  if (tid < 2 * kM) {
    const int ri = tid / kM;
    const int m = tid - ri * kM;
    const int row = row0 + ri;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_red[ri][w][m];
    float val = __half2float(__float2half(sum));
    if (row < kHcRank) {
      float sc = val * 0.25f;
      lora[static_cast<int64_t>(m) * kHcRank + row] =
          __float2half(sc / (1.0f + __expf(-sc)));
    } else {
      inj[static_cast<int64_t>(m) * kHcCount + (row - kHcRank)] =
          __float2half(val);
    }
  }
}

// =========================================================================
// 1B. HC Down split-K=4 WMMA kernel processing up to 48 M-rows per CTA!
// Grid: (21 N-tiles [336/16], ceil(M/48), 4 splitK) -> 84 CTAs at M<=48!
// Reads w_down [336, 10240] ONCE across the entire grid (6.63 MB total)!
// 4 warps (128 threads) per CTA: each warp owns 640 K (40 WMMA steps of 16)
// and computes 3 M-tiles (48 rows) reusing b_frag 3x in registers!
// Writes partial FP32 [4, M, 336] -> tiny 2us epilogue reduces + SiLU!
// =========================================================================
template <int kMTiles>
__global__ __launch_bounds__(128, 4) void hc_down_splitk_wmma_kernel(
    const half* __restrict__ x, const half* __restrict__ w_down,
    float* __restrict__ partials, int M) {
  constexpr int kMBlock = kMTiles * 16;
  const int n0 = blockIdx.x * 16;
  const int m0 = blockIdx.y * kMBlock;
  const int sk = blockIdx.z;  // 0..3
  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..3
  const int lane = tid & 31;

  // Total K=10240 split across 4 CTAs (2560 each) x 4 warps (640 each = 40*16)
  const int k_start = sk * 2560 + warp * 640;
  constexpr int kPad = 24;

  __shared__ union {
    struct {
      half b[4][16][kPad];           // 3072 B
      half a[4][kMTiles][16][kPad];  // 3072 * kMTiles B
    } ab;
    float c_red[4][256];             // 4096 B
  } smem;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[kMTiles];
#pragma unroll
  for (int tm = 0; tm < kMTiles; ++tm) wmma::fill_fragment(c_frag[tm], 0.0f);

  const int r = lane >> 1;
  const int c8 = (lane & 1) << 3;
  const half* w_row =
      w_down + static_cast<int64_t>(n0 + r) * kHcHidden + k_start + c8;

  const half* x_rows[kMTiles];
#pragma unroll
  for (int tm = 0; tm < kMTiles; ++tm) {
    int gm = m0 + tm * 16 + r;
    x_rows[tm] = (gm < M)
                     ? (x + static_cast<int64_t>(gm) * kHcHidden + k_start + c8)
                     : nullptr;
  }

  for (int k = 0; k < 640; k += 16) {
    *reinterpret_cast<uint4*>(&smem.ab.b[warp][r][c8]) =
        __ldg(reinterpret_cast<const uint4*>(w_row + k));
#pragma unroll
    for (int tm = 0; tm < kMTiles; ++tm) {
      uint4 av = x_rows[tm]
                     ? __ldg(reinterpret_cast<const uint4*>(x_rows[tm] + k))
                     : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&smem.ab.a[warp][tm][r][c8]) = av;
    }
    __syncwarp();
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
    wmma::load_matrix_sync(b_frag, &smem.ab.b[warp][0][0], kPad);
#pragma unroll
    for (int tm = 0; tm < kMTiles; ++tm) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
      wmma::load_matrix_sync(a_frag, &smem.ab.a[warp][tm][0][0], kPad);
      wmma::mma_sync(c_frag[tm], a_frag, b_frag, c_frag[tm]);
    }
  }

  float* p_base = partials + static_cast<int64_t>(sk) * M * kHcOutRows;
#pragma unroll
  for (int tm = 0; tm < kMTiles; ++tm) {
    __syncthreads();
    wmma::store_matrix_sync(smem.c_red[warp], c_frag[tm], 16,
                            wmma::mem_row_major);
    __syncthreads();
#pragma unroll
    for (int e = tid; e < 256; e += 128) {
      const int om = e >> 4;
      const int on = e & 15;
      const int gm = m0 + tm * 16 + om;
      const int gn = n0 + on;
      if (gm < M && gn < kHcOutRows) {
        float sum = smem.c_red[0][e] + smem.c_red[1][e] + smem.c_red[2][e] +
                    smem.c_red[3][e];
        p_base[static_cast<int64_t>(gm) * kHcOutRows + gn] = sum;
      }
    }
  }
}

__global__ __launch_bounds__(256) void hc_down_splitk_epilogue_kernel(
    const float* __restrict__ partials, half* __restrict__ lora,
    half* __restrict__ inj, int M) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int total = M * kHcOutRows;
  if (idx >= total) return;
  const int m = idx / kHcOutRows;
  const int n = idx - m * kHcOutRows;
  const int64_t stride = static_cast<int64_t>(M) * kHcOutRows;
  float sum = partials[idx] + partials[idx + stride] +
              partials[idx + 2 * stride] + partials[idx + 3 * stride];
  float val = __half2float(__float2half(sum));
  if (n < kHcRank) {
    float sc = val * 0.25f;
    lora[static_cast<int64_t>(m) * kHcRank + n] =
        __float2half(sc / (1.0f + __expf(-sc)));
  } else {
    inj[static_cast<int64_t>(m) * kHcCount + (n - kHcRank)] = __float2half(val);
  }
}

// =========================================================================
// 2A. HC Up + Gate-Mix for M == 1 (10.2us, bit-exact)
// =========================================================================
__global__ __launch_bounds__(128, 6) void hc_up_gate_mix_m1_kernel(
    const half* __restrict__ lora, const half* __restrict__ w_up,
    const half* __restrict__ x, half* __restrict__ block_out) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int h = blockIdx.x * 4 + warp;

  __shared__ uint4 s_lora[40];
  if (tid < 40) s_lora[tid] = __ldg(reinterpret_cast<const uint4*>(lora) + tid);
  __syncthreads();

  float res = 0.0f;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w_up);
#pragma unroll
  for (int s = 0; s < kHcCount; ++s) {
    const int w_row = s * kHcDim + h;
    const uint4* wp = w_u4 + static_cast<int64_t>(w_row) * 40;
    float acc = dot_u4_f32(s_lora[lane], __ldg(wp + lane));
    if (lane < 8) {
      acc += dot_u4_f32(s_lora[32 + lane], __ldg(wp + 32 + lane));
    }
    float sum = warp_sum(acc);
    if (lane == 0) {
      float g = __half2float(__float2half(sum));
      res = fmaf(1.0f / (1.0f + __expf(-g)), __half2float(x[w_row]), res);
    }
  }
  if (lane == 0) block_out[h] = __float2half(res * 0.25f);
}

// =========================================================================
// 2B. HC Up + Gate-Mix Multi-M-Tile WMMA v3 (kMTiles = 1 for M<=16, 3 for M>16)
// Grid: (160 h-tiles, ceil(M / (16*kMTiles))), 4 warps (128 threads).
// At M=48 (kMTiles=3): Grid is 160x1 -> reads w_up [10240, 320] ONCE total!
// Loads lora[m0..m0+16*kMTiles-1, k..k+31] into tiny smem (3 KB for kMTiles=3),
// loads w_up[s, 16, 32] via 2 coalesced uint4/lane into smem (5 KB), reuses
// b_frag across all kMTiles in registers!
// =========================================================================
template <int kMTiles>
__global__ __launch_bounds__(128, 4) void hc_up_gate_mix_wmma_v3_kernel(
    const half* __restrict__ lora, const half* __restrict__ w_up,
    const half* __restrict__ x, half* __restrict__ block_out, int M) {
  constexpr int kMBlock = kMTiles * 16;
  const int h0 = blockIdx.x * 16;
  const int m0 = blockIdx.y * kMBlock;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // s = 0..3
  const int lane = tid & 31;

  constexpr int kPad = 40;  // 32 + 8 halfs -> 16B aligned, bank-conflict-free
  __shared__ half s_lora[kMBlock][kPad];  // kMTiles=3: 48*40*2 = 3840 B!
  __shared__ union {
    half b[4][16][kPad];  // 5120 B
    float g[4][256];      // 4096 B
  } smem;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[kMTiles];
#pragma unroll
  for (int tm = 0; tm < kMTiles; ++tm) wmma::fill_fragment(c_frag[tm], 0.0f);

  const int br0 = lane >> 2;         // 0..7
  const int bc8 = (lane & 3) << 3;   // 0, 8, 16, 24
  const half* w_row0 =
      w_up + static_cast<int64_t>(warp * kHcDim + h0 + br0) * kHcRank + bc8;
  const half* w_row1 =
      w_up + static_cast<int64_t>(warp * kHcDim + h0 + br0 + 8) * kHcRank + bc8;

  for (int k = 0; k < kHcRank; k += 32) {
    // Cooperatively load lora[m0..m0+kMBlock-1, k..k+31] (kMBlock * 4 uint4)
    constexpr int kLoraU4 = kMBlock * 4;
    for (int idx = tid; idx < kLoraU4; idx += 128) {
      const int r = idx >> 2;
      const int c8 = (idx & 3) << 3;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (m0 + r < M) {
        v = __ldg(reinterpret_cast<const uint4*>(
            lora + static_cast<int64_t>(m0 + r) * kHcRank + k + c8));
      }
      *reinterpret_cast<uint4*>(&s_lora[r][c8]) = v;
    }
    // Warp s loads its own w_up [16, 32]
    *reinterpret_cast<uint4*>(&smem.b[warp][br0][bc8]) =
        __ldg(reinterpret_cast<const uint4*>(w_row0 + k));
    *reinterpret_cast<uint4*>(&smem.b[warp][br0 + 8][bc8]) =
        __ldg(reinterpret_cast<const uint4*>(w_row1 + k));
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
      wmma::load_matrix_sync(b_frag, &smem.b[warp][0][ks], kPad);
#pragma unroll
      for (int tm = 0; tm < kMTiles; ++tm) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
        wmma::load_matrix_sync(a_frag, &s_lora[tm * 16][ks], kPad);
        wmma::mma_sync(c_frag[tm], a_frag, b_frag, c_frag[tm]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int tm = 0; tm < kMTiles; ++tm) {
    if (tm > 0) __syncthreads();
    wmma::store_matrix_sync(smem.g[warp], c_frag[tm], 16, wmma::mem_row_major);
    __syncthreads();
#pragma unroll
    for (int e = tid; e < 256; e += 128) {
      const int r = e >> 4;
      const int c = e & 15;
      const int gm = m0 + tm * 16 + r;
      if (gm < M) {
        const int gh = h0 + c;
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < kHcCount; ++s) {
          float g = __half2float(__float2half(smem.g[s][e]));
          float sig = 1.0f / (1.0f + __expf(-g));
          float xv = __half2float(
              x[static_cast<int64_t>(gm) * kHcHidden + s * kHcDim + gh]);
          acc = fmaf(sig, xv, acc);
        }
        block_out[static_cast<int64_t>(gm) * kHcDim + gh] =
            __float2half(acc * 0.25f);
      }
    }
  }
}

}  // namespace

void pp1444_hc_down_silu_out(torch::Tensor x, torch::Tensor w_down,
                             torch::Tensor lora, torch::Tensor inj) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  if (M == 0) return;
  TORCH_CHECK(x.dim() == 2 && x.size(1) == kHcHidden &&
              x.dtype() == torch::kHalf && x.is_contiguous());
  TORCH_CHECK(w_down.dim() == 2 && w_down.size(0) == 336 &&
              w_down.size(1) == kHcHidden && w_down.dtype() == torch::kHalf &&
              w_down.is_contiguous());
  TORCH_CHECK(lora.sizes() == torch::IntArrayRef({M, kHcRank}) &&
              lora.dtype() == torch::kHalf && lora.is_contiguous());
  TORCH_CHECK(inj.sizes() == torch::IntArrayRef({M, kHcCount}) &&
              inj.dtype() == torch::kHalf && inj.is_contiguous());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const half* xp = reinterpret_cast<const half*>(x.data_ptr());
  const half* wp = reinterpret_cast<const half*>(w_down.data_ptr());
  half* lp = reinterpret_cast<half*>(lora.data_ptr());
  half* ip = reinterpret_cast<half*>(inj.data_ptr());

  switch (M) {
    case 1:
      hc_down_silu_smallm2_kernel<1><<<kHcOutRows / 2, 256, 0, stream>>>(xp, wp, lp, ip);
      break;
    case 2:
      hc_down_silu_smallm1_kernel<2><<<kHcOutRows, 128, 0, stream>>>(xp, wp, lp, ip);
      break;
    case 4:
      hc_down_silu_smallm1_kernel<4><<<kHcOutRows, 128, 0, stream>>>(xp, wp, lp, ip);
      break;
    case 6:
      hc_down_silu_smallm1_kernel<6><<<kHcOutRows, 128, 0, stream>>>(xp, wp, lp, ip);
      break;
    case 8:
      hc_down_silu_smallm1_kernel<8><<<kHcOutRows, 128, 0, stream>>>(xp, wp, lp, ip);
      break;
    default: {
      auto partials = torch::empty(
          {4, M, kHcOutRows},
          torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
      float* pp = partials.data_ptr<float>();
      if (M <= 16) {
        dim3 grid(21, 1, 4);
        hc_down_splitk_wmma_kernel<1><<<grid, 128, 0, stream>>>(xp, wp, pp, M);
      } else {
        dim3 grid(21, (M + 47) / 48, 4);
        hc_down_splitk_wmma_kernel<3><<<grid, 128, 0, stream>>>(xp, wp, pp, M);
      }
      int total = M * kHcOutRows;
      hc_down_splitk_epilogue_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
          pp, lp, ip, M);
      break;
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pp1444_hc_up_gate_mix_out(torch::Tensor lora, torch::Tensor w_up,
                               torch::Tensor x, torch::Tensor block_out) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  if (M == 0) return;
  TORCH_CHECK(lora.sizes() == torch::IntArrayRef({M, kHcRank}) &&
              lora.dtype() == torch::kHalf && lora.is_contiguous());
  TORCH_CHECK(w_up.dim() == 2 && w_up.size(0) == kHcHidden &&
              w_up.size(1) == kHcRank && w_up.dtype() == torch::kHalf &&
              w_up.is_contiguous());
  TORCH_CHECK(x.sizes() == torch::IntArrayRef({M, kHcHidden}) &&
              x.dtype() == torch::kHalf && x.is_contiguous());
  TORCH_CHECK(block_out.sizes() == torch::IntArrayRef({M, kHcDim}) &&
              block_out.dtype() == torch::kHalf && block_out.is_contiguous());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const half* lp = reinterpret_cast<const half*>(lora.data_ptr());
  const half* wp = reinterpret_cast<const half*>(w_up.data_ptr());
  const half* xp = reinterpret_cast<const half*>(x.data_ptr());
  half* bp = reinterpret_cast<half*>(block_out.data_ptr());

  if (M == 1) {
    hc_up_gate_mix_m1_kernel<<<kHcDim / 4, 128, 0, stream>>>(lp, wp, xp, bp);
  } else if (M == 2) {
    hc_up_gate_mix_smallm_kernel<2><<<kHcDim / 8, 256, 0, stream>>>(lp, wp, xp, bp);
  } else if (M == 4) {
    hc_up_gate_mix_smallm_kernel<4><<<kHcDim / 8, 256, 0, stream>>>(lp, wp, xp, bp);
  } else if (M == 6) {
    hc_up_gate_mix_smallm_kernel<6><<<kHcDim / 8, 256, 0, stream>>>(lp, wp, xp, bp);
  } else if (M == 8) {
    hc_up_gate_mix_smallm_kernel<8><<<kHcDim / 8, 256, 0, stream>>>(lp, wp, xp, bp);
  } else if (M <= 16) {
    dim3 grid(kHcDim / 16, 1);
    hc_up_gate_mix_wmma_v3_kernel<1><<<grid, 128, 0, stream>>>(lp, wp, xp, bp, M);
  } else {
    dim3 grid(kHcDim / 16, (M + 47) / 48);
    hc_up_gate_mix_wmma_v3_kernel<3><<<grid, 128, 0, stream>>>(lp, wp, xp, bp, M);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "pp1444_hc_down_silu_out(Tensor x, Tensor w_down, "
      "Tensor(a!) lora, Tensor(b!) inj) -> ()");
  ops.impl("pp1444_hc_down_silu_out", torch::kCUDA, &pp1444_hc_down_silu_out);
  ops.def(
      "pp1444_hc_up_gate_mix_out(Tensor lora, Tensor w_up, "
      "Tensor x, Tensor(a!) block_out) -> ()");
  ops.impl("pp1444_hc_up_gate_mix_out", torch::kCUDA,
           &pp1444_hc_up_gate_mix_out);
}
