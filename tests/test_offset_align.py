#!/usr/bin/env python
"""
诊断：4MiB I/O 是否对 offset 对齐敏感。
"""
import sys
import time
import threading

sys.path.insert(0, "/home/user8/FusionStor/OnlineTrainer")

import torch
import torch_npu

import importlib.util
_spec = importlib.util.spec_from_file_location(
    "npu_nvme_backend",
    "/home/user8/FusionStor/OnlineTrainer/swap_manager/npu_nvme_backend.py"
)
_npu_nvme_backend = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_npu_nvme_backend)
NPUNVMEBackend = _npu_nvme_backend.NPUNVMEBackend

PCI_ADDR = "0000:83:00.0"
NPU_ID = 0


def _call_with_timeout(desc: str, fn, timeout_sec: int = 30):
    result = {"done": False, "exc": None}

    def target():
        try:
            fn()
            result["done"] = True
        except Exception as e:
            result["exc"] = e

    t = threading.Thread(target=target)
    t.daemon = True
    t.start()

    start = time.time()
    while t.is_alive():
        t.join(timeout=2.0)
        elapsed = time.time() - start
        if not result["done"] and not result["exc"]:
            print(f"     ... {desc} running, elapsed {elapsed:.1f}s", flush=True)
        if elapsed > timeout_sec:
            print(f"[FAIL] {desc} timed out after {timeout_sec}s")
            return False

    if result["exc"]:
        raise result["exc"]
    return True


def test_write_read(backend, label, offset):
    print(f"\n[{label}] 4MiB write/read at offset={offset}")
    shape = (1024 * 1024,)
    src = torch.randn(shape, dtype=torch.float32, device="npu")
    original = src.cpu().clone()
    torch.npu.synchronize()

    backend.write_tensor(src, offset)
    torch.npu.synchronize()
    print(f"[OK] write done")

    dst = torch.empty(shape, dtype=torch.float32, device="npu")
    if not _call_with_timeout(f"read offset={offset}", lambda: backend.read_tensor(dst, offset)):
        print(f"[RESULT] read at offset={offset} hung")
        return False
    torch.npu.synchronize()
    assert torch.allclose(dst.cpu(), original, atol=1e-6)
    print(f"[OK] read verified")
    return True


def main():
    torch.npu.set_device(NPU_ID)
    backend = NPUNVMEBackend(PCI_ADDR, NPU_ID, chunk_size=4 * 1024 * 1024)

    # EXP-1: offset 0 (4MiB aligned)
    if not test_write_read(backend, "EXP-1", 0):
        backend.cleanup()
        return

    # EXP-2: offset 4MiB (4MiB aligned)
    if not test_write_read(backend, "EXP-2", 4 * 1024 * 1024):
        backend.cleanup()
        return

    # EXP-3: offset 4KiB (not 4MiB aligned)
    if not test_write_read(backend, "EXP-3", 4096):
        backend.cleanup()
        return

    # EXP-4: offset 8KiB (not 4MiB aligned)
    if not test_write_read(backend, "EXP-4", 8192):
        backend.cleanup()
        return

    backend.cleanup()
    print("\n[RESULT] all passed")


if __name__ == "__main__":
    main()
