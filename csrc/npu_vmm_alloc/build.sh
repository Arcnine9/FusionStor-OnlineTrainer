#!/bin/bash
# Build libnpu_vmm_alloc.so (VMM pluggable allocator ported from MindSpeed SmartSwap).
# Usage: bash build.sh
set -e
cd "$(dirname "$0")"

TORCH_HOME=/usr/local/lib64/python3.9/site-packages/torch
TORCH_NPU_HOME=/home/user8/.local/lib/python3.9/site-packages/torch_npu
ASCEND_HOME=${ASCEND_TOOLKIT_HOME:-/home/user8/Ascend/ascend-toolkit/latest}

g++ -shared -fPIC -std=c++17 -O2 \
  -D_GLIBCXX_USE_CXX11_ABI=0 -D__FILENAME__='__FILE__' \
  -I"$TORCH_HOME/include" \
  -I"$TORCH_HOME/include/torch/csrc/api/include" \
  -I"$TORCH_NPU_HOME/include" \
  -I"$ASCEND_HOME/include" \
  *.cpp -o libnpu_vmm_alloc.so \
  -L"$TORCH_HOME/lib" -lc10 -ltorch \
  -L"$TORCH_NPU_HOME/lib" -ltorch_npu \
  -L"$ASCEND_HOME/lib64" -lascendcl \
  -Wl,-rpath,"$TORCH_HOME/lib" \
  -Wl,-rpath,"$TORCH_NPU_HOME/lib" \
  -Wl,-rpath,"$ASCEND_HOME/lib64"

echo "[OK] built libnpu_vmm_alloc.so"
