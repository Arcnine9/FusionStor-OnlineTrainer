#!/usr/bin/env python
"""精简版 NPU-NVMe 基础 API + 带宽测试（public 分支）。"""

import sys
import time

sys.path.insert(0, "/home/user8/FusionStor/OnlineTrainer")

import torch
import torch_npu

from swap_manager.npu_nvme_backend import NPUNVMEBackend

PCI_ADDR = "0000:83:00.0"
NPU_ID = 0
CHUNK_SIZE = 4 * 1024 * 1024


def bw_str(nbytes, dt):
    return f"{nbytes / dt / 1e9:.3f} GB/s"


def test_basic_api(backend):
    print("=" * 60)
    print("Basic API tests")
    print("=" * 60)

    # Host -> NVMe
    cpu_tensor = torch.randn(1024, dtype=torch.float32, device="cpu")
    offset = backend.write_host_tensor(cpu_tensor)
    print(f"[PASS] Host write: offset={offset}")

    # NPU -> NVMe -> NPU (4 KiB)
    src = torch.randn(1024, dtype=torch.float32, device="npu")
    dst = torch.empty_like(src)
    original = src.cpu().clone()
    off = backend.write_tensor(src)
    backend.read_tensor(dst, off)
    torch.npu.synchronize()
    assert torch.allclose(dst.cpu(), original, atol=1e-6)
    print(f"[PASS] NPU roundtrip 4 KiB")

    # sync_meta_io
    meta = b"PublicBranch" + b"\x00" * (512 - 12)
    backend.sync_meta_io(1024 * 1024, meta, is_read=False)
    read_back = backend.sync_meta_io(1024 * 1024, meta, is_read=True)
    assert read_back.startswith(b"PublicBranch")
    print("[PASS] sync_meta_io")


def test_bandwidth(backend):
    print("\n" + "=" * 60)
    print("Bandwidth tests")
    print("=" * 60)
    print(f"{'Size':>10} {'Write BW':>12} {'Read BW':>12}")
    print("-" * 38)

    for size_mb in [1, 4, 16, 64]:
        numel = size_mb * 1024 * 1024 // 4  # float32
        src = torch.randn(numel, dtype=torch.float32, device="npu")
        dst = torch.empty_like(src)
        original = src.cpu().clone()

        torch.npu.synchronize()
        t0 = time.time()
        off = backend.write_tensor(src)
        torch.npu.synchronize()
        write_dt = time.time() - t0

        t0 = time.time()
        backend.read_tensor(dst, off)
        torch.npu.synchronize()
        read_dt = time.time() - t0

        assert torch.allclose(dst.cpu(), original, atol=1e-6)
        print(f"{size_mb:>8}MB {bw_str(src.nbytes, write_dt):>12} {bw_str(dst.nbytes, read_dt):>12}")


def main():
    torch.npu.set_device(NPU_ID)
    backend = NPUNVMEBackend(PCI_ADDR, NPU_ID, chunk_size=CHUNK_SIZE)
    print(f"[INIT] total_bytes={backend.total_bytes}")

    try:
        test_basic_api(backend)
        test_bandwidth(backend)
    finally:
        backend.cleanup()

    print("\n[DONE] ALL PASSED")


if __name__ == "__main__":
    main()
