#!/usr/bin/env python
"""
最小复现：连续 read 两个 tensor 是否卡住。
不改 npu-nvme，只做 Python 侧实验。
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

    # Two small tensors, both single-chunk.
    shape = (1024 * 1024,)  # 4 MiB
    src_a = torch.randn(shape, dtype=torch.float32, device="npu")
    src_b = torch.randn(shape, dtype=torch.float32, device="npu")
    orig_a = src_a.cpu().clone()
    orig_b = src_b.cpu().clone()
    torch.npu.synchronize()

    print("[INFO] writing tensor A...")
    off_a = backend.write_tensor(src_a)
    torch.npu.synchronize()
    print(f"[OK] A offset={off_a}")

    print("[INFO] writing tensor B...")
    off_b = backend.write_tensor(src_b)
    torch.npu.synchronize()
    print(f"[OK] B offset={off_b}")

    # Experiment 1: read A then B without any extra sync/flush.
    print("\n[EXP-1] read A then B, plain")
    dst_a = torch.empty(shape, dtype=torch.float32, device="npu")
    if not _call_with_timeout("read A", lambda: backend.read_tensor(dst_a, off_a)):
        print("[RESULT] read A hung")
        return
    torch.npu.synchronize()
    assert torch.allclose(dst_a.cpu(), orig_a, atol=1e-6)
    print("[OK] A verified")

    dst_b = torch.empty(shape, dtype=torch.float32, device="npu")
    if not _call_with_timeout("read B", lambda: backend.read_tensor(dst_b, off_b)):
        print("[RESULT] read B hung (plain)")
        return
    torch.npu.synchronize()
    assert torch.allclose(dst_b.cpu(), orig_b, atol=1e-6)
    print("[OK] B verified")

    # Experiment 2: if EXP-1 passed, try with a sync_meta_io flush between reads.
    print("\n[EXP-2] read A, sync_meta_io flush, read B")
    dst_a2 = torch.empty(shape, dtype=torch.float32, device="npu")
    if not _call_with_timeout("read A2", lambda: backend.read_tensor(dst_a2, off_a)):
        print("[RESULT] read A2 hung")
        return
    torch.npu.synchronize()

    print("[INFO] sync_meta_io flush...")
    backend.sync_meta_io(1024 * 1024, b"flush" + b"\x00" * (512 - 5), is_read=False)
    backend.sync_meta_io(1024 * 1024, b"flush" + b"\x00" * (512 - 5), is_read=True)

    dst_b2 = torch.empty(shape, dtype=torch.float32, device="npu")
    if not _call_with_timeout("read B2", lambda: backend.read_tensor(dst_b2, off_b)):
        print("[RESULT] read B2 hung (after sync_meta_io flush)")
        return
    torch.npu.synchronize()
    assert torch.allclose(dst_b2.cpu(), orig_b, atol=1e-6)
    print("[OK] B2 verified")

    backend.cleanup()
    print("\n[RESULT] all reads passed")


if __name__ == "__main__":
    main()
