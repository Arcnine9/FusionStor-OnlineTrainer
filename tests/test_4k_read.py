#!/usr/bin/env python
"""
诊断：4 KiB NPU tensor 的 write + read 是否单独通过。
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


def main():
    torch.npu.set_device(NPU_ID)
    backend = NPUNVMEBackend(PCI_ADDR, NPU_ID, chunk_size=4 * 1024 * 1024)

    shape = (1024,)  # 4 KiB
    src = torch.randn(shape, dtype=torch.float32, device="npu")
    original = src.cpu().clone()
    torch.npu.synchronize()

    print("[EXP-A] write 4KiB NPU -> NVMe, then read back")
    offset = backend.write_tensor(src)
    torch.npu.synchronize()
    print(f"[OK] write offset={offset}")

    dst = torch.empty(shape, dtype=torch.float32, device="npu")
    if not _call_with_timeout("read 4KiB", lambda: backend.read_tensor(dst, offset)):
        print("[RESULT] 4KiB read hung")
        backend.cleanup()
        return
    torch.npu.synchronize()
    assert torch.allclose(dst.cpu(), original, atol=1e-6)
    print("[OK] 4KiB data verified")

    print("\n[EXP-B] write 4MiB NPU -> NVMe, then read back")
    shape_big = (1024 * 1024,)
    src_big = torch.randn(shape_big, dtype=torch.float32, device="npu")
    original_big = src_big.cpu().clone()
    torch.npu.synchronize()

    offset_big = backend.write_tensor(src_big)
    torch.npu.synchronize()
    print(f"[OK] write offset={offset_big}")

    dst_big = torch.empty(shape_big, dtype=torch.float32, device="npu")
    if not _call_with_timeout("read 4MiB", lambda: backend.read_tensor(dst_big, offset_big)):
        print("[RESULT] 4MiB read hung")
        backend.cleanup()
        return
    torch.npu.synchronize()
    assert torch.allclose(dst_big.cpu(), original_big, atol=1e-6)
    print("[OK] 4MiB data verified")

    print("\n[EXP-C] host write 4KiB -> NVMe, then NPU write 4KiB -> NVMe, then read NPU tensor")
    cpu_tensor = torch.randn(1024, dtype=torch.float32, device="cpu")
    off_host = backend.write_host_tensor(cpu_tensor)
    print(f"[OK] host write offset={off_host}")

    src2 = torch.randn(shape, dtype=torch.float32, device="npu")
    original2 = src2.cpu().clone()
    torch.npu.synchronize()
    off_npu = backend.write_tensor(src2)
    print(f"[OK] npu write offset={off_npu}")

    dst2 = torch.empty(shape, dtype=torch.float32, device="npu")
    if not _call_with_timeout("read after host write", lambda: backend.read_tensor(dst2, off_npu)):
        print("[RESULT] read after host write hung")
        backend.cleanup()
        return
    torch.npu.synchronize()
    assert torch.allclose(dst2.cpu(), original2, atol=1e-6)
    print("[OK] read after host write verified")

    backend.cleanup()
    print("\n[RESULT] all passed")


if __name__ == "__main__":
    main()
