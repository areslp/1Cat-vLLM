#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
repo=$PWD
export PYTHON=${PYTHON:-/home/l/work/1Cat-vLLM/.venv/bin/python}
export CUDA_HOME=${CUDA_HOME:-/home/l/work/qwen38-bench/cuda-home}
export PATH="$CUDA_HOME/bin:$(dirname "$PYTHON"):$PATH"
export CUDA_VISIBLE_DEVICES='' TORCH_CUDA_ARCH_LIST=7.0
base=${BASE_SITE:-/home/l/work/releases/pp1410-exl3-b-linear/site}
manifest=$repo/scripts/pp1444/base.sha256
objects=$repo/.build_sm70_pp1444
mkdir -p "$objects"
(
    cd "$base"
    sha256sum -c "$manifest"
    while read -r _ target; do
        test ! -L "$repo/$target"
        if [[ ! -e "$repo/$target" ]]; then
            cp -- "$target" "$repo/$target"
        fi
    done < "$manifest"
)
sha256sum -c "$manifest"
torch=$("$PYTHON" -c 'import torch, os; print(os.path.dirname(torch.__file__))')
abi=$("$PYTHON" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
g++ -O3 -std=c++17 -mavx2 -mf16c -fPIC -shared -pthread \
    -DEXL3_PLE_FAST_LANE_STANDALONE -D_GLIBCXX_USE_CXX11_ABI="$abi" \
    -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
    csrc/ple_fast_lane_trellis.cpp -L"$torch/lib" -Wl,-rpath,"$torch/lib" \
    -ltorch -ltorch_cpu -lc10 -o "$objects/libple_fast_lane_exl3.so"
gdn=flash_qla/ops/gated_delta_rule/chunk/sm70
"$PYTHON" - "$gdn" "$objects" <<'PY'
import sys
from pathlib import Path
from torch.utils.cpp_extension import load

directory, build = map(Path, sys.argv[1:])
module = load('flash_qla_sm70_gdn_strided',
              [str(directory / 'csrc/gdn_forward.cu')],
              extra_cuda_cflags=['-O3'], build_directory=str(build))
assert module.gdn_policy_abi_version() == 1
PY
cp "$objects/flash_qla_sm70_gdn_strided.so" "$gdn/"
sha256sum "$objects/libple_fast_lane_exl3.so" "$gdn/flash_qla_sm70_gdn_strided.so"
bash scripts/build_sm70_pp1444_ops.sh
