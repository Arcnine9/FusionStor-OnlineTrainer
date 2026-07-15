#!/bin/bash
# HookManager CPU/SSD dispatch test (software backend, no root required)
# Usage: ./run_hook_dispatch_test.sh

set -e
cd "$(dirname "$0")"

echo "============================================================"
echo "HookManager Dispatch Test (CPU + fake SSD)"
echo "============================================================"

source /home/user8/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/home/user8/npu-nvme/install/lib:$LD_LIBRARY_PATH
export PYTHONPATH=/home/user8/FusionStor/OnlineTrainer:$PYTHONPATH
/usr/bin/python tests/test_hook_manager_dispatch.py
