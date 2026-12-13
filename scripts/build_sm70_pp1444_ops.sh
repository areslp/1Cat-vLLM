#!/usr/bin/env bash
# Reproducible in-tree SM70 (Volta V100) build for PP-1444 operators.
# Compiles directly from repo csrc/ into vllm/_sm70_pp1444/ and vllm/_sm70_qsa_indexer_C*.so
# with ZERO out-of-tree shims or sitecustomize.py dependency.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/home/l/work/1Cat-vLLM/.venv/bin/python}"
CUDA_HOME="${CUDA_HOME:-/home/l/work/qwen38-bench/cuda-home}"
export PATH="$CUDA_HOME/bin:/usr/local/bin:/usr/bin:/bin"

TORCH_DIR="$("$PYTHON" -c 'import torch, os; print(os.path.dirname(torch.__file__))')"
ABI="$("$PYTHON" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"
PY_INC="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
EXT_SUFFIX="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
PYBIND_INC="$("$PYTHON" -c 'import pybind11; print(pybind11.get_include())' 2>/dev/null || echo "$TORCH_DIR/include")"

OUT_LIB="${OUT_LIB:-$REPO/vllm/_sm70_pp1444}"
OBJ_DIR="${OBJ_DIR:-$REPO/.build_sm70_pp1444}"
mkdir -p "$OUT_LIB" "$OBJ_DIR"

COMMON=(
  -O3 -std=c++17
  -gencode arch=compute_70,code=sm_70
  -D_GLIBCXX_USE_CXX11_ABI="$ABI"
  -I"$TORCH_DIR/include"
  -I"$TORCH_DIR/include/torch/csrc/api/include"
  -I"$CUDA_HOME/include"
  -I"$REPO/csrc"
  --expt-relaxed-constexpr
  -Xptxas=-v
)
LINK_FLAGS=(
  -shared -fPIC -O3 -pthread
  -L"$TORCH_DIR/lib" -Wl,-rpath,"$TORCH_DIR/lib"
  -L"$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64"
  -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lcudart -lcublas
)

echo "[1/6] Compiling exl3_moe_sm70.cu + pp1444_exl3_bindings.cpp ..."
nvcc "${COMMON[@]}" -Xcompiler "-fPIC -O3" \
  -c "$REPO/csrc/sm70_turbomind/ops/exl3_moe_sm70.cu" -o "$OBJ_DIR/exl3_moe_sm70.o" \
  2> "$OBJ_DIR/exl3_ptxas.log"
g++ -O3 -std=c++17 -fPIC -D_GLIBCXX_USE_CXX11_ABI="$ABI" \
  -I"$TORCH_DIR/include" -I"$TORCH_DIR/include/torch/csrc/api/include" -I"$CUDA_HOME/include" \
  -c "$REPO/csrc/sm70_turbomind/ops/pp1444_exl3_bindings.cpp" -o "$OBJ_DIR/pp1444_exl3_bindings.o"
g++ "$OBJ_DIR/exl3_moe_sm70.o" "$OBJ_DIR/pp1444_exl3_bindings.o" "${LINK_FLAGS[@]}" \
  -o "$OUT_LIB/libexl3_moe_sm70.so"

echo "[2/6] Compiling host_reduce.cu ..."
nvcc "${COMMON[@]}" -DVLLM_HOST_REDUCE_SHIM_ONLY -Xcompiler "-fPIC -O3" \
  -c "$REPO/csrc/host_reduce.cu" -o "$OBJ_DIR/host_reduce.o" \
  2> "$OBJ_DIR/host_reduce_ptxas.log"
g++ "$OBJ_DIR/host_reduce.o" "${LINK_FLAGS[@]}" -o "$OUT_LIB/libhost_reduce4.so"

echo "[3/6] Compiling hc_packed_mma_sm70.cu ..."
nvcc "${COMMON[@]}" -Xcompiler "-fPIC -O3" \
  -DVLLM_PP1444_STANDALONE_SO -c "$REPO/csrc/sm70_turbomind/ops/hc_packed_mma_sm70.cu" -o "$OBJ_DIR/hc_packed_mma_sm70.o" \
  2> "$OBJ_DIR/hc_packed_mma_ptxas.log"
g++ "$OBJ_DIR/hc_packed_mma_sm70.o" "${LINK_FLAGS[@]}" -o "$OUT_LIB/libpp1444_hc_mma.so"

echo "[4/6] Compiling qwen38_gdn_input_batch_sm70.cu + gdn_verify_sm70.cu ..."
nvcc "${COMMON[@]}" -DVLLM_PP1444_DENSE_V2_OVERLAY -Xcompiler "-fPIC -O3" \
  -c "$REPO/csrc/sm70_turbomind/ops/qwen38_gdn_input_batch_sm70.cu" -o "$OBJ_DIR/qwen38_dense_v2.o" \
  2> "$OBJ_DIR/dense_v2_ptxas.log"
nvcc "${COMMON[@]}" -Xcompiler "-fPIC -O3" \
  -c "$REPO/csrc/sm70_turbomind/ops/gdn_verify_sm70.cu" -o "$OBJ_DIR/gdn_verify.o" \
  2> "$OBJ_DIR/gdn_verify_ptxas.log"
nvcc "${COMMON[@]}" -DVLLM_PP1444_PLE_V2_OVERLAY -Xcompiler "-fPIC -O3" \
  -c "$REPO/csrc/sm70_turbomind/ops/qwen38_ple_spec_sm70.cu" -o "$OBJ_DIR/qwen38_ple_v2.o" \
  2> "$OBJ_DIR/ple_v2_ptxas.log"
g++ "$OBJ_DIR/qwen38_dense_v2.o" "$OBJ_DIR/gdn_verify.o" "$OBJ_DIR/qwen38_ple_v2.o" "${LINK_FLAGS[@]}" \
  -o "$OUT_LIB/libpp1444_sm70_dense.so"

echo "[5/6] Compiling hc_fused_sm70.cu + exl3_cublas_prefill.cu + host_reduce_dma.cu ..."
nvcc "${COMMON[@]}" -Xcompiler "-fPIC -O3" \
  -DVLLM_PP1444_STANDALONE_SO -c "$REPO/csrc/sm70_turbomind/ops/hc_fused_sm70.cu" -o "$OBJ_DIR/hc_fused_sm70.o"
nvcc "${COMMON[@]}" -Xcompiler "-fPIC -O3" \
  -DVLLM_PP1444_STANDALONE_SO -c "$REPO/csrc/sm70_turbomind/ops/exl3_cublas_prefill.cu" -o "$OBJ_DIR/exl3_cublas_prefill.o"
nvcc "${COMMON[@]}" -Xcompiler "-fPIC -O3 -mavx2 -mf16c -pthread" \
  -DVLLM_PP1444_STANDALONE_SO -c "$REPO/csrc/host_reduce_dma.cu" -o "$OBJ_DIR/host_reduce_dma.o"
g++ "$OBJ_DIR/hc_fused_sm70.o" "$OBJ_DIR/exl3_cublas_prefill.o" "$OBJ_DIR/host_reduce_dma.o" \
  "${LINK_FLAGS[@]}" -o "$OUT_LIB/libpp1444_r2_ops.so"

echo "[6/6] Compiling _sm70_qsa_indexer_C (M<=256 native SM70 fused top-512) ..."
nvcc "${COMMON[@]}" -DTORCH_EXTENSION_NAME=_sm70_qsa_indexer_C \
  -I"$PY_INC" -I"$PYBIND_INC" -Xcompiler "-fPIC -O3" \
  -c "$REPO/csrc/sm70_turbomind/ops/qsa_indexer_sm70.cu" -o "$OBJ_DIR/qsa_indexer_sm70.o" \
  2> "$OBJ_DIR/qsa_indexer_ptxas.log"
g++ "$OBJ_DIR/qsa_indexer_sm70.o" "${LINK_FLAGS[@]}" -ltorch_python \
  -o "$REPO/vllm/_sm70_qsa_indexer_C${EXT_SUFFIX}"

echo "=== PTXAS REGISTER CHECK (new kernels) ==="
(grep -E "Compiling entry.*(m64n64|64reg|compact_group|hc_down_mma_fused|mqa_multiquery)|Used |spill" \
  "$OBJ_DIR/exl3_ptxas.log" "$OBJ_DIR/hc_packed_mma_ptxas.log" "$OBJ_DIR/qsa_indexer_ptxas.log" || true) | head -n 60 || true

echo "=== SHA-256 OF BUILT IN-TREE LIBRARIES ==="
sha256sum "$OUT_LIB"/*.so "$REPO/vllm/_sm70_qsa_indexer_C${EXT_SUFFIX}"
