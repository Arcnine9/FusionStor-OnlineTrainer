#!/bin/bash
# NPU-NVMe 一键测试脚本（public 分支，非 root）
# 用法: ./run_test.sh

set -e
cd "$(dirname "$0")"

echo "============================================================"
echo "NPU-NVMe Tensor Transfer Test"
echo "============================================================"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate ms_2.5
source /home/user8/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/home/user8/npu-nvme/install/lib:$LD_LIBRARY_PATH

python tests/test_npu_nvme_tensor.py
