#!/bin/bash
# 真实 NVMe 上的 SSD 异步迁移测试（需要 sudo 密码）。
# Usage: ./run_ssd_async_real_test.sh

set -e
cd "$(dirname "$0")"

echo "============================================================"
echo "Real NVMe SSD Async Test (requires sudo password)"
echo "============================================================"

# 使用普通 sudo，终端会提示输入密码。
# 注意：本环境 torch / torch_npu 装在系统路径 /usr/local/lib64/python3.9/site-packages，
# 因此使用 /usr/bin/python 即可；conda 环境的 Python 反而找不到这些包。
sudo bash -c '
    source /home/user8/Ascend/ascend-toolkit/set_env.sh
    export LD_LIBRARY_PATH=/home/user8/npu-nvme/install/lib:$LD_LIBRARY_PATH
    export PYTHONPATH=/home/user8/FusionStor/OnlineTrainer:$PYTHONPATH
    cd /home/user8/FusionStor/OnlineTrainer
    /usr/bin/python tests/test_ssd_async_real.py
'
