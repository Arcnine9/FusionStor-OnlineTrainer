#!/bin/bash
# NPU-NVMe Tensor Transfer Test Runner
# Usage: ./tests/run_nvme_test.sh [test_args...]
#
# This wrapper ensures CANN environment variables are preserved
# when running under sudo, which is required for SPDK/NVMe access.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
TEST_SCRIPT="$SCRIPT_DIR/test_npu_nvme_tensor.py"

# ---------------------------------------------------------------------------
# 1. Detect if we already have a usable environment
# ---------------------------------------------------------------------------
check_env() {
    local ok=1
    if [ -z "${LD_LIBRARY_PATH:-}" ]; then
        echo "[WARN] LD_LIBRARY_PATH is empty"
        ok=0
    fi
    if [ -z "${PYTHONPATH:-}" ]; then
        echo "[WARN] PYTHONPATH is empty"
        ok=0
    fi
    if [ -z "${ASCEND_HOME_PATH:-}" ]; then
        echo "[WARN] ASCEND_HOME_PATH is not set"
        ok=0
    fi
    return $ok
}

# ---------------------------------------------------------------------------
# 2. Try to source CANN setenv if available
# ---------------------------------------------------------------------------
source_cann_env() {
    local setenv_paths=(
        "${ASCEND_INSTALL_PATH:-}/bin/setenv.bash"
        "${ASCEND_HOME_PATH:-}/bin/setenv.bash"
        "/usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash"
        "$HOME/Ascend/ascend-toolkit/latest/bin/setenv.bash"
    )
    for p in "${setenv_paths[@]}"; do
        if [ -f "$p" ]; then
            echo "[INFO] Sourcing CANN env: $p"
            # shellcheck source=/dev/null
            source "$p"
            return 0
        fi
    done
    echo "[WARN] No CANN setenv.bash found. Trying to continue with current env..."
    return 1
}

# ---------------------------------------------------------------------------
# 3. Check if we need sudo (SPDK/NVMe device access)
# ---------------------------------------------------------------------------
need_sudo() {
    # If we can read /dev/uio0, we probably don't need sudo
    if [ -r "/dev/uio0" ]; then
        return 1
    fi
    return 0
}

# ---------------------------------------------------------------------------
# 4. Build the python command with env preserved
# ---------------------------------------------------------------------------
run_python() {
    local python_cmd="python"
    if [ -n "${CONDA_DEFAULT_ENV:-}" ]; then
        # If inside a conda env, try to use the conda python
        if command -v conda &>/dev/null; then
            python_cmd="$(conda run -n "$CONDA_DEFAULT_ENV" which python 2>/dev/null || echo python)"
        fi
    fi

    local env_exports=""
    env_exports="export LD_LIBRARY_PATH='$LD_LIBRARY_PATH';"
    env_exports="${env_exports} export PYTHONPATH='$PYTHONPATH';"
    if [ -n "${ASCEND_HOME_PATH:-}" ]; then
        env_exports="${env_exports} export ASCEND_HOME_PATH='$ASCEND_HOME_PATH';"
    fi
    if [ -n "${ASCEND_INSTALL_PATH:-}" ]; then
        env_exports="${env_exports} export ASCEND_INSTALL_PATH='$ASCEND_INSTALL_PATH';"
    fi
    if [ -n "${ASCEND_AICPU_PATH:-}" ]; then
        env_exports="${env_exports} export ASCEND_AICPU_PATH='$ASCEND_AICPU_PATH';"
    fi
    if [ -n "${TBE_IMPL_PATH:-}" ]; then
        env_exports="${env_exports} export TBE_IMPL_PATH='$TBE_IMPL_PATH';"
    fi
    if [ -n "${GE_AICPU_PATH:-}" ]; then
        env_exports="${env_exports} export GE_AICPU_PATH='$GE_AICPU_PATH';"
    fi

    if need_sudo; then
        echo "[INFO] SPDK/NVMe requires root access. Running with sudo..."
        sudo bash -c "
            $env_exports
            cd '$PROJECT_ROOT'
            $python_cmd '$TEST_SCRIPT' \$@
        " bash "$@"
    else
        echo "[INFO] Running without sudo (NVMe device already accessible)."
        cd "$PROJECT_ROOT"
        $python_cmd "$TEST_SCRIPT" "$@"
    fi
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
echo "============================================================"
echo "NPU-NVMe Tensor Transfer Test Runner"
echo "============================================================"

if ! check_env; then
    source_cann_env
fi

# Print env summary for debugging
echo "[INFO] LD_LIBRARY_PATH entries: $(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | wc -l)"
echo "[INFO] PYTHONPATH entries: $(echo "$PYTHONPATH" | tr ':' '\n' | wc -l)"
echo "[INFO] ASCEND_HOME_PATH: ${ASCEND_HOME_PATH:-<not set>}"
echo "[INFO] CONDA_DEFAULT_ENV: ${CONDA_DEFAULT_ENV:-<not set>}"
echo ""

run_python "$@"
