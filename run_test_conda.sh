#!/bin/bash
# 用法：conda activate ms_2.5 后执行 ./run_test_conda.sh

set -e
cd "$(dirname "$0")"

CONDA_PYTHON=$(which python)
echo "Using conda python: $CONDA_PYTHON"

exec sudo bash -c "
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export LD_LIBRARY_PATH=$LD_LIBRARY_PATH
    export PYTHONPATH=$PYTHONPATH
    export PATH=$PATH
    $CONDA_PYTHON tests/test_npu_nvme_tensor.py
"
