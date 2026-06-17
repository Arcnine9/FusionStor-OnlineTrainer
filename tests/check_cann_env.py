#!/usr/bin/env python
"""
最小化 CANN / torch_npu 环境诊断脚本
用法: python tests/check_cann_env.py
       sudo python tests/check_cann_env.py
"""
import os
import sys

def banner(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

def check_env():
    banner("1. CANN Environment Variables")
    keys = [
        "ASCEND_HOME_PATH", "ASCEND_INSTALL_PATH", "ASCEND_OPP_PATH",
        "ASCEND_AICPU_PATH", "ASCEND_TOOLKIT_HOME", "TOOLCHAIN_HOME",
        "LD_LIBRARY_PATH", "PYTHONPATH", "PATH"
    ]
    for k in keys:
        v = os.environ.get(k, "<NOT SET>")
        if k in ("LD_LIBRARY_PATH", "PYTHONPATH", "PATH"):
            # 只打印前几项，避免刷屏
            parts = v.split(":") if v != "<NOT SET>" else []
            preview = ":".join(parts[:3]) + ("..." if len(parts) > 3 else "")
            print(f"  {k}: {preview}")
        else:
            print(f"  {k}: {v}")

def check_python_path():
    banner("2. Python sys.path")
    for i, p in enumerate(sys.path[:8]):
        print(f"  [{i}] {p}")
    if len(sys.path) > 8:
        print(f"  ... and {len(sys.path)-8} more")

def check_torch_npu():
    banner("3. torch_npu Import Test")
    try:
        import torch
        print(f"  [OK] torch imported, version={torch.__version__}")
    except Exception as e:
        print(f"  [FAIL] torch import failed: {e}")
        return

    try:
        import torch_npu
        print(f"  [OK] torch_npu imported, version={torch_npu.__version__}")
    except Exception as e:
        print(f"  [FAIL] torch_npu import failed: {e}")
        return

    try:
        avail = torch.npu.is_available()
        count = torch.npu.device_count()
        print(f"  [OK] torch.npu.is_available() = {avail}")
        print(f"  [OK] torch.npu.device_count()  = {count}")
    except Exception as e:
        print(f"  [FAIL] torch.npu.is_available() failed: {e}")
        return

    if not torch.npu.is_available():
        print("  [SKIP] NPU not available, skipping set_device test.")
        return

    try:
        torch.npu.set_device(0)
        print("  [OK] torch.npu.set_device(0) succeeded")
        x = torch.randn(4, device="npu")
        print(f"  [OK] Created tensor on NPU: {x}")
    except Exception as e:
        print(f"  [FAIL] torch.npu.set_device() or tensor creation failed: {e}")

if __name__ == "__main__":
    print("CANN / torch_npu Environment Check")
    print(f"Python: {sys.executable}")
    print(f"UID: {os.getuid()}")
    check_env()
    check_python_path()
    check_torch_npu()
    print("\n" + "=" * 60)
    print("Check complete.")
    print("=" * 60)
