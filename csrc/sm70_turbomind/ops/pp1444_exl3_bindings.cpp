// SPDX-License-Identifier: Apache-2.0
// Standalone TORCH_LIBRARY_FRAGMENT bindings for modular SM70 EXL3 MoE builds.
// Full CMake builds register these same declarations via csrc/torch_bindings.cpp.
#include <torch/all.h>
#include <torch/library.h>
#include <optional>

void exl3_moe_pre_out(torch::Tensor out, std::optional<torch::Tensor> out2,
                      torch::Tensor x, torch::Tensor topk_ids,
                      torch::Tensor suh, std::optional<torch::Tensor> suh2);
void exl3_moe_gemv_out(torch::Tensor y, std::optional<torch::Tensor> y2,
                       torch::Tensor x, std::optional<torch::Tensor> x2,
                       torch::Tensor trellis, std::optional<torch::Tensor> trellis2,
                       torch::Tensor expert_ids, std::optional<torch::Tensor> group_rows,
                       bool colmajor, int64_t codebook);
void exl3_moe_gemv_mixed_out(
    torch::Tensor y, std::optional<torch::Tensor> y2, torch::Tensor x,
    std::optional<torch::Tensor> x2, torch::Tensor trellis,
    std::optional<torch::Tensor> trellis2, torch::Tensor offsets,
    torch::Tensor kbits, torch::Tensor expert_ids,
    std::optional<torch::Tensor> group_rows, bool colmajor, int64_t codebook,
    int64_t n, int64_t ksplit);
void exl3_moe_mid_out(torch::Tensor out, torch::Tensor yg, torch::Tensor yu,
                      torch::Tensor topk_ids, torch::Tensor g_svh,
                      torch::Tensor u_svh, torch::Tensor d_suh, double limit,
                      int64_t ksplit);
void exl3_moe_post_out(torch::Tensor out, torch::Tensor yd,
                       torch::Tensor topk_ids, torch::Tensor topk_weights,
                       torch::Tensor d_svh, int64_t ksplit);
void exl3_moe_group_out(torch::Tensor gexp, torch::Tensor rows,
                        torch::Tensor topk_ids, int64_t num_experts);
void exl3_moe_set_kernel_flags(int64_t smem_decode, int64_t coop_n64);
void exl3_moe_pre_compact_out(torch::Tensor out,
                              std::optional<torch::Tensor> out2,
                              torch::Tensor x, torch::Tensor active_toks,
                              torch::Tensor active_eids, torch::Tensor suh,
                              std::optional<torch::Tensor> suh2);
void exl3_moe_post_compact_out(torch::Tensor out, torch::Tensor yd,
                               torch::Tensor slot_to_compact,
                               torch::Tensor topk_ids,
                               torch::Tensor topk_weights, torch::Tensor svh);
void exl3_moe_dequant_fp16_out(torch::Tensor out_w, torch::Tensor trellis,
                               torch::Tensor sel_experts, int64_t codebook);
void exl3_moe_compact_group_out(torch::Tensor active_toks,
                                torch::Tensor active_eids,
                                torch::Tensor slot_to_compact,
                                torch::Tensor d_s_act,
                                torch::Tensor gexp, torch::Tensor rows,
                                torch::Tensor topk_ids, int64_t num_experts);
void exl3_moe_pre_compact_async_out(torch::Tensor out,
                                    std::optional<torch::Tensor> out2,
                                    torch::Tensor x, torch::Tensor active_toks,
                                    torch::Tensor active_eids,
                                    torch::Tensor d_s_act,
                                    torch::Tensor suh,
                                    std::optional<torch::Tensor> suh2);
void exl3_moe_mid_compact_async_out(torch::Tensor out, torch::Tensor yg,
                                    torch::Tensor yu, torch::Tensor active_eids,
                                    torch::Tensor d_s_act,
                                    torch::Tensor g_svh, torch::Tensor u_svh,
                                    torch::Tensor d_suh, double limit);

void exl3_moe_group_localize_out(torch::Tensor gexp, torch::Tensor rows,
                                 torch::Tensor local_ids,
                                 torch::Tensor raw_topk_ids,
                                 torch::Tensor local_map, int64_t num_experts);
void exl3_moe_prefill_compact_localize_out(
    torch::Tensor local_ids, torch::Tensor active_toks,
    torch::Tensor active_eids, torch::Tensor slot_to_compact,
    torch::Tensor d_counts, torch::Tensor gexp, torch::Tensor rows,
    torch::Tensor raw_topk_ids, torch::Tensor local_map, int64_t num_experts);

TORCH_LIBRARY_FRAGMENT(_C, ops) {
#ifndef VLLM_PP1444_EXL3_OVERLAY_ONLY
  ops.def(
      "exl3_moe_pre_out(Tensor(a!) out, Tensor(b!)? out2, Tensor x, "
      "Tensor topk_ids, Tensor suh, Tensor? suh2) -> ()");
  ops.def(
      "exl3_moe_gemv_out(Tensor(a!) y, Tensor(b!)? y2, Tensor x, Tensor? x2, "
      "Tensor trellis, Tensor? trellis2, Tensor expert_ids, "
      "Tensor? group_rows, bool colmajor, int codebook=0) -> ()");
  ops.def(
      "exl3_moe_gemv_mixed_out(Tensor(a!) y, Tensor(b!)? y2, Tensor x, "
      "Tensor? x2, Tensor trellis, Tensor? trellis2, Tensor offsets, "
      "Tensor kbits, Tensor expert_ids, Tensor? group_rows, bool colmajor, "
      "int codebook, int n, int ksplit=1) -> ()");
  ops.def(
      "exl3_moe_mid_out(Tensor(a!) out, Tensor yg, Tensor yu, "
      "Tensor topk_ids, Tensor g_svh, Tensor u_svh, Tensor d_suh, "
      "float limit=0.0, int ksplit=1) -> ()");
  ops.def(
      "exl3_moe_post_out(Tensor(a!) out, Tensor yd, "
      "Tensor topk_ids, Tensor topk_weights, Tensor d_svh, int ksplit=1) -> ()");
  ops.def(
      "exl3_moe_group_out(Tensor(a!) gexp, Tensor(b!) rows, "
      "Tensor topk_ids, int num_experts) -> ()");
#endif
  ops.impl("exl3_moe_pre_out", torch::kCUDA, &exl3_moe_pre_out);
  ops.impl("exl3_moe_gemv_out", torch::kCUDA, &exl3_moe_gemv_out);
  ops.impl("exl3_moe_gemv_mixed_out", torch::kCUDA, &exl3_moe_gemv_mixed_out);
  ops.impl("exl3_moe_mid_out", torch::kCUDA, &exl3_moe_mid_out);
  ops.impl("exl3_moe_post_out", torch::kCUDA, &exl3_moe_post_out);
  ops.impl("exl3_moe_group_out", torch::kCUDA, &exl3_moe_group_out);
  ops.def("exl3_moe_set_kernel_flags(int smem_decode, int coop_n64) -> ()",
          &exl3_moe_set_kernel_flags);
  ops.def(
      "exl3_moe_pre_compact_out(Tensor(a!) out, Tensor(b!)? out2, Tensor x, "
      "Tensor active_toks, Tensor active_eids, Tensor suh, Tensor? suh2) -> ()");
  ops.impl("exl3_moe_pre_compact_out", torch::kCUDA, &exl3_moe_pre_compact_out);
  ops.def(
      "exl3_moe_post_compact_out(Tensor(a!) out, Tensor yd, "
      "Tensor slot_to_compact, Tensor topk_ids, Tensor topk_weights, "
      "Tensor svh) -> ()");
  ops.impl("exl3_moe_post_compact_out", torch::kCUDA, &exl3_moe_post_compact_out);
  ops.def(
      "exl3_moe_dequant_fp16_out(Tensor(a!) out_w, Tensor trellis, "
      "Tensor sel_experts, int codebook=0) -> ()");
  ops.impl("exl3_moe_dequant_fp16_out", torch::kCUDA, &exl3_moe_dequant_fp16_out);
  ops.def(
      "exl3_moe_compact_group_out(Tensor(a!) active_toks, Tensor(b!) active_eids, "
      "Tensor(c!) slot_to_compact, Tensor(d!) d_s_act, Tensor(e!) gexp, "
      "Tensor(f!) rows, Tensor topk_ids, int num_experts) -> ()");
  ops.impl("exl3_moe_compact_group_out", torch::kCUDA, &exl3_moe_compact_group_out);
  ops.def(
      "exl3_moe_pre_compact_async_out(Tensor(a!) out, Tensor(b!)? out2, Tensor x, "
      "Tensor active_toks, Tensor active_eids, Tensor d_s_act, Tensor suh, "
      "Tensor? suh2) -> ()");
  ops.impl("exl3_moe_pre_compact_async_out", torch::kCUDA, &exl3_moe_pre_compact_async_out);
  ops.def(
      "exl3_moe_mid_compact_async_out(Tensor(a!) out, Tensor yg, Tensor yu, "
      "Tensor active_eids, Tensor d_s_act, Tensor g_svh, Tensor u_svh, "
      "Tensor d_suh, float limit=0.0) -> ()");
  ops.impl("exl3_moe_mid_compact_async_out", torch::kCUDA, &exl3_moe_mid_compact_async_out);
  ops.def(
      "exl3_moe_group_localize_out(Tensor(a!) gexp, Tensor(b!) rows, "
      "Tensor(c!) local_ids, Tensor raw_topk_ids, Tensor local_map, "
      "int num_experts) -> ()");
  ops.impl("exl3_moe_group_localize_out", torch::kCUDA, &exl3_moe_group_localize_out);
  ops.def(
      "exl3_moe_prefill_compact_localize_out(Tensor(a!) local_ids, "
      "Tensor(b!) active_toks, Tensor(c!) active_eids, "
      "Tensor(d!) slot_to_compact, Tensor(e!) d_counts, Tensor(f!) gexp, "
      "Tensor(g!) rows, Tensor raw_topk_ids, Tensor local_map, "
      "int num_experts) -> ()");
  ops.impl("exl3_moe_prefill_compact_localize_out", torch::kCUDA,
           &exl3_moe_prefill_compact_localize_out);
}
