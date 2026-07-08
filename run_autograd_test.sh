#!/bin/bash
# NPU-NVMe SwapManager 语义测试脚本（public 分支，sudo 下使用 /usr/bin/python）
# 用法: ./run_autograd_test.sh

set -e
cd "$(dirname "$0")"

sudo bash -c "
    source /home/user8/Ascend/ascend-toolkit/set_env.sh
    export LD_LIBRARY_PATH=/home/user8/npu-nvme/install/lib:\$LD_LIBRARY_PATH
    export PYTHONPATH=/home/user8/FusionStor/OnlineTrainer:\$PYTHONPATH
    cd /home/user8/FusionStor/OnlineTrainer
    /usr/bin/python tests/test_npu_nvme_autograd.py
"
