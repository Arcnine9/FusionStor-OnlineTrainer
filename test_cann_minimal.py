#!/usr/bin/env python
"""
Minimal CANN initialization test.

This script bypasses all application logic and directly calls:
1. torch.npu.is_available() — checks NPU hardware visibility
2. torch.npu.set_device(0)   — triggers CANN runtime init (AclGetCannAttribute)

If this fails with "initialize CannInfoUtils failed, ret = 500000",
the issue is definitively in the CANN runtime/driver, NOT in train.py.
"""
import sys

print("=" * 60)
print("CANN Minimal Reproduction Test")
print("=" * 60)

# Step 1: Import torch and torch_npu
try:
    import torch
    print(f"[OK] torch imported, version = {torch.__version__}")
except Exception as e:
    print(f"[FAIL] torch import failed: {e}")
    sys.exit(1)

try:
    import torch_npu
    print(f"[OK] torch_npu imported")
except Exception as e:
    print(f"[FAIL] torch_npu import failed: {e}")
    sys.exit(1)

# Step 2: Check NPU availability (this does NOT init CANN runtime deeply)
try:
    available = torch.npu.is_available()
    count = torch.npu.device_count()
    print(f"[OK] torch.npu.is_available() = {available}")
    print(f"[OK] torch.npu.device_count()  = {count}")
except Exception as e:
    print(f"[FAIL] torch.npu.is_available() failed: {e}")
    sys.exit(1)

# Step 3: Set device — this triggers AclGetCannAttribute internally
try:
    torch.npu.set_device(0)
    print("[OK] torch.npu.set_device(0) succeeded")
    print("=" * 60)
    print("RESULT: CANN runtime is HEALTHY. Issue is in train.py/application layer.")
    print("=" * 60)
except RuntimeError as e:
    print(f"[FAIL] torch.npu.set_device(0) raised RuntimeError:")
    print(f"       {e}")
    print("=" * 60)
    print("RESULT: CANN runtime is BROKEN. This is a CANN/driver issue.")
    print("        Recommended fix: reboot server or reload Ascend driver modules.")
    print("=" * 60)
    sys.exit(1)
except Exception as e:
    print(f"[FAIL] torch.npu.set_device(0) raised unexpected error: {e}")
    sys.exit(1)
