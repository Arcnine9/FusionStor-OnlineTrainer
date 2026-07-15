#!/bin/bash
# SSD async/sync semantic test (software backend, no root required)
# Usage: ./run_ssd_async_test.sh

set -e
cd "$(dirname "$0")"

echo "============================================================"
echo "SSD Async/Sync Semantic Test"
echo "============================================================"

source /home/user8/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/home/user8/npu-nvme/install/lib:$LD_LIBRARY_PATH
export PYTHONPATH=/home/user8/FusionStor/OnlineTrainer:$PYTHONPATH
/usr/bin/python tests/test_ssd_async.py
