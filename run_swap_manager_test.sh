#!/bin/bash
# SwapManager integrated test entry point.
# Tries to run with sudo so the real NVMe path can execute; falls back to
# non-root execution (CPU + fake SSD only) if passwordless sudo is unavailable.
# Usage: ./run_swap_manager_test.sh

set -e
cd "$(dirname "$0")"

echo "============================================================"
echo "SwapManager Integrated Test (CPU + NVMe SSD)"
echo "============================================================"

if sudo -n true 2>/dev/null; then
    sudo bash -c '
        source /home/user8/Ascend/ascend-toolkit/set_env.sh
        export LD_LIBRARY_PATH=/home/user8/npu-nvme/install/lib:$LD_LIBRARY_PATH
        export PYTHONPATH=/home/user8/FusionStor/OnlineTrainer:$PYTHONPATH
        cd /home/user8/FusionStor/OnlineTrainer
        /usr/bin/python tests/test_swap_manager_integrated.py
    '
else
    echo "[WARN] Passwordless sudo not available; running CPU + fake SSD path only."
    source /home/user8/Ascend/ascend-toolkit/set_env.sh
    export LD_LIBRARY_PATH=/home/user8/npu-nvme/install/lib:$LD_LIBRARY_PATH
    export PYTHONPATH=/home/user8/FusionStor/OnlineTrainer:$PYTHONPATH
    /usr/bin/python tests/test_swap_manager_integrated.py
fi
