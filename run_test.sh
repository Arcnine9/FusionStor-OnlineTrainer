#!/bin/bash
# NPU-NVMe 一键测试脚本 (使用 /home/user8/Ascend 下的 CANN)
# 用法: ./run_test.sh

set -e
cd "$(dirname "$0")"

echo "============================================================"
echo "NPU-NVMe Tensor Transfer Test"
echo "============================================================"

exec sudo bash -c "
    source /home/user8/Ascend/ascend-toolkit/set_env.sh
    export PYTHONPATH=/home/user8/.local/lib/python3.9/site-packages:\$PYTHONPATH
    /usr/bin/python tests/test_npu_nvme_tensor.py
"
