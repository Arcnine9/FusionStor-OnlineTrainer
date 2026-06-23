#!/bin/bash
set -e
cd "$(dirname "$0")"
exec sudo bash -c "
    source /home/user8/Ascend/ascend-toolkit/set_env.sh
    export PYTHONPATH=/home/user8/.local/lib/python3.9/site-packages:\$PYTHONPATH
    /usr/bin/python tests/test_npu_nvme_autograd.py
"
