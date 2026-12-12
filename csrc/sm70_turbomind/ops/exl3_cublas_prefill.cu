// SPDX-License-Identifier: Apache-2.0
// Two-stream overlapped chunked EXL3 dequant + C++ cublasGemmEx (FP32 accum,
// direct FP32 output) for high-M prefill MoE on SM70 (Volta V100).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/all.h>
#include <torch/library.h>

#include <mutex>
#include <vector>

// Declared in exl3_moe_sm70.cu (linked in same or loaded library via torch.ops._C)
namespace {

struct CublasPrefillState {
  int dev = -1;
  cudaStream_t deq_stream = nullptr;
  cudaEvent_t ev_ready = nullptr;
  cudaEvent_t ev_deq[2] = {nullptr, nullptr};
  cudaEvent_t ev_gemm[2] = {nullptr, nullptr};
  torch::Tensor w_buf[2];      // [B, N, K] fp16
  torch::Tensor sel_buf[2];    // [B] int32
  int cap_b = 0;
  int cap_nk = 0;

  void ensure(int device, int B, int NK) {
    const c10::cuda::CUDAGuard guard(device);
    if (dev != device) {
      dev = device;
      cudaStreamCreateWithFlags(&deq_stream, cudaStreamNonBlocking);
      cudaEventCreateWithFlags(&ev_ready, cudaEventDisableTiming);
      for (int i = 0; i < 2; ++i) {
        cudaEventCreateWithFlags(&ev_deq[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_gemm[i], cudaEventDisableTiming);
      }
    }
    if (B > cap_b || NK > cap_nk) {
      cap_b = std::max(cap_b, B);
      cap_nk = std::max(cap_nk, NK);
      auto opts_f16 = torch::TensorOptions().dtype(torch::kHalf).device(torch::kCUDA, device);
      auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, device);
      for (int i = 0; i < 2; ++i) {
        w_buf[i] = torch::empty({cap_b, cap_nk}, opts_f16);
        sel_buf[i] = torch::empty({cap_b}, opts_i32);
      }
    }
  }
};

CublasPrefillState& get_state(int dev) {
  static CublasPrefillState states[8];
  TORCH_CHECK(dev >= 0 && dev < 8);
  return states[dev];
}

void run_single_proj_cublas(
    torch::Tensor y,         // [Sa, N] fp32
    torch::Tensor x,         // [Sa, K] fp16
    torch::Tensor trellis,   // [E, K/16, N/16, 16*bits]
    const std::vector<int>& active_e,
    const std::vector<int>& active_off,
    const std::vector<int>& active_cnt,
    int64_t codebook,
    int chunk_b) {
  const int dev = x.get_device();
  const int N = static_cast<int>(y.size(1));
  const int K = static_cast<int>(x.size(1));
  const int n_act = static_cast<int>(active_e.size());
  if (n_act == 0) return;

  auto& st = get_state(dev);
  st.ensure(dev, chunk_b, N * K);

  auto main_stream = at::cuda::getCurrentCUDAStream(dev);
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  cublasSetStream(handle, main_stream.stream());

  // Make sure trellis & x are ready before deq_stream reads trellis
  cudaEventRecord(st.ev_ready, main_stream.stream());
  cudaStreamWaitEvent(st.deq_stream, st.ev_ready, 0);

  static auto deq_op =
      c10::Dispatcher::singleton().findSchemaOrThrow("_C::exl3_moe_dequant_fp16_out", "");

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const half* x_ptr = reinterpret_cast<const half*>(x.data_ptr());
  float* y_ptr = y.data_ptr<float>();

  const int n_chunks = (n_act + chunk_b - 1) / chunk_b;
  auto launch_deq = [&](int cidx) {
    const int slot = cidx & 1;
    const int i0 = cidx * chunk_b;
    const int cnt = std::min(chunk_b, n_act - i0);
    auto sel_cpu = torch::empty({cnt}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
    int* sp = sel_cpu.data_ptr<int>();
    for (int j = 0; j < cnt; ++j) sp[j] = active_e[i0 + j];
    auto sel_gpu = st.sel_buf[slot].narrow(0, 0, cnt);
    auto w_view = st.w_buf[slot].narrow(0, 0, cnt).narrow(1, 0, N * K).view({cnt, N, K});

    if (cidx >= 2) {
      cudaStreamWaitEvent(st.deq_stream, st.ev_gemm[slot], 0);
    }
    at::cuda::CUDAStreamGuard sguard(
        c10::cuda::getStreamFromExternal(st.deq_stream, dev));
    sel_gpu.copy_(sel_cpu, /*non_blocking=*/true);
    deq_op.typed<void(torch::Tensor, torch::Tensor, torch::Tensor, int64_t)>().call(
        w_view, trellis, sel_gpu, codebook);
    cudaEventRecord(st.ev_deq[slot], st.deq_stream);
  };

  // Prefetch chunk 0
  launch_deq(0);
  for (int cidx = 0; cidx < n_chunks; ++cidx) {
    if (cidx + 1 < n_chunks) {
      launch_deq(cidx + 1);
    }
    const int slot = cidx & 1;
    const int i0 = cidx * chunk_b;
    const int cnt = std::min(chunk_b, n_act - i0);
    cudaStreamWaitEvent(main_stream.stream(), st.ev_deq[slot], 0);

    const half* w_base = reinterpret_cast<const half*>(st.w_buf[slot].data_ptr());
    const int64_t w_stride = static_cast<int64_t>(N) * K;
    for (int j = 0; j < cnt; ++j) {
      const int off = active_off[i0 + j];
      const int m = active_cnt[i0 + j];
      const half* w_j = w_base + static_cast<int64_t>(j) * w_stride;
      const half* x_j = x_ptr + static_cast<int64_t>(off) * K;
      float* y_j = y_ptr + static_cast<int64_t>(off) * N;
      // Row-major Y[m, N] = X[m, K] @ W[N, K]^T
      // Col-major Y^T[N, m] = W[K, N]^T @ X^T[K, m]
      // A = W (stored row-major [N, K] = col-major [K, N], OP_T -> [N, K], lda=K)
      // B = X (stored row-major [m, K] = col-major [K, m], OP_N -> [K, m], ldb=K)
      // C = Y (stored row-major [m, N] = col-major [N, m], ldc=N)
      cublasStatus_t stat = cublasGemmEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, N, m, K, &alpha, w_j, CUDA_R_16F, K,
          x_j, CUDA_R_16F, K, &beta, y_j, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      TORCH_CHECK(stat == CUBLAS_STATUS_SUCCESS,
                  "cublasGemmEx failed with status ", static_cast<int>(stat));
    }
    cudaEventRecord(st.ev_gemm[slot], main_stream.stream());
  }
}

}  // namespace

// Computes y[Sa, N] = sorted-by-expert X[Sa, K] @ trellis[e]^T (and optional y2)
// using 2-stream overlapped chunked dequant + C++ cublasGemmEx FP32 accum.
// counts_cpu: 1D CPU int32 tensor of length E with per-expert token counts.
void exl3_moe_cublas_grouped_out(
    torch::Tensor y, std::optional<torch::Tensor> y2,
    torch::Tensor x, std::optional<torch::Tensor> x2,
    torch::Tensor trellis, std::optional<torch::Tensor> trellis2,
    torch::Tensor counts_cpu, int64_t codebook, int64_t chunk_b) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(counts_cpu.device().is_cpu() && counts_cpu.dtype() == torch::kInt32 &&
              counts_cpu.is_contiguous());
  const int E = static_cast<int>(counts_cpu.numel());
  const int* cp = counts_cpu.data_ptr<int>();
  std::vector<int> active_e, active_off, active_cnt;
  active_e.reserve(E);
  active_off.reserve(E);
  active_cnt.reserve(E);
  int off = 0;
  for (int e = 0; e < E; ++e) {
    if (cp[e] > 0) {
      active_e.push_back(e);
      active_off.push_back(off);
      active_cnt.push_back(cp[e]);
      off += cp[e];
    }
  }
  const int B = static_cast<int>(chunk_b > 0 ? chunk_b : 16);
  run_single_proj_cublas(y, x, trellis, active_e, active_off, active_cnt, codebook, B);
  if (y2.has_value() && x2.has_value() && trellis2.has_value()) {
    run_single_proj_cublas(*y2, *x2, *trellis2, active_e, active_off, active_cnt, codebook, B);
  }
}

TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "exl3_moe_cublas_grouped_out(Tensor(a!) y, Tensor(b!)? y2, "
      "Tensor x, Tensor? x2, Tensor trellis, Tensor? trellis2, "
      "Tensor counts_cpu, int codebook=1, int chunk_b=16) -> ()");
  ops.impl("exl3_moe_cublas_grouped_out", torch::kCUDA,
           &exl3_moe_cublas_grouped_out);
}
