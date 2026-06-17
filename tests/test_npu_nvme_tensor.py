#!/usr/bin/env python
"""
NPU-NVMe Tensor Transfer Test (diagnostic version)
===================================================

Do NOT modify npu-nvme C code. Use this script to narrow down whether
the hang is caused by:
  (A) multi-chunk read inside a single tensor, or
  (B) multiple tensors read one after another.

All tests share one backend instance to keep SPDK state stable.
"""

import sys
import time
import threading

sys.path.insert(0, "/home/user8/FusionStor/OnlineTrainer")

import torch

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

NPU_AVAILABLE = False
try:
    import torch_npu
    if torch.npu.is_available():
        torch.npu.set_device(NPU_ID)
        NPU_AVAILABLE = True
        print("[OK] NPU device initialized successfully.")
    else:
        print("[WARN] torch_npu imported but NPU not available.")
except Exception as e:
    print(f"[WARN] NPU initialization failed: {e}")
    print("[WARN] Will skip NPU device tests, running Host-only tests.")


def skip_if_no_npu(fn):
    def wrapper(*args, **kwargs):
        if not NPU_AVAILABLE:
            print(f"[SKIP] {fn.__name__} — NPU not available.\n")
            return
        return fn(*args, **kwargs)
    wrapper.__name__ = fn.__name__
    return wrapper


def _bandwidth_str(nbytes: int, dt: float) -> str:
    mb = nbytes / dt / 1e6
    if mb > 1000:
        return f"{mb / 1e3:.2f} GB/s"
    return f"{mb:.2f} MB/s"


def _call_with_timeout(desc: str, fn, timeout_sec: int = 60):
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
            sys.exit(1)

    if result["exc"]:
        raise result["exc"]


def _npu_sync(label: str = ""):
    if not NPU_AVAILABLE:
        return
    torch.npu.synchronize()
    if label:
        print(f"[SYNC] {label}")


def test_host_write_only(backend):
    print("=" * 60)
    print("Test 1: Host(CPU) -> NVMe")
    print("=" * 60)
    cpu_tensor = torch.randn(1024, dtype=torch.float32, device="cpu")
    offset = backend.write_host_tensor(cpu_tensor)
    print(f"[OK] write_host_tensor offset={offset}, nbytes={cpu_tensor.nbytes}")
    print("[PASS] Smoke test passed.\n")


@skip_if_no_npu
def test_npu_roundtrip(backend):
    print("=" * 60)
    print("Test 2: NPU -> NVMe -> NPU  (4 KiB single chunk)")
    print("=" * 60)
    torch.npu.set_device(NPU_ID)

    src = torch.randn(1024, dtype=torch.float32, device="npu")
    dst = torch.empty_like(src)
    original = src.cpu().clone()

    offset = backend.write_tensor(src)
    _npu_sync("after write")
    print(f"[OK] write_tensor offset={offset}")

    _call_with_timeout("read_tensor", lambda: backend.read_tensor(dst, offset), timeout_sec=30)
    _npu_sync("after read")

    read_back = dst.cpu()
    assert torch.allclose(read_back, original, atol=1e-6)
    print(f"[PASS] Data integrity OK.\n")


@skip_if_no_npu
def test_multi_chunk_single_tensor(backend):
    """Test 3: one big tensor split into multiple chunks."""
    print("=" * 60)
    print("Test 3: Multi-chunk single tensor  (16 MiB / 4 chunks)")
    print("=" * 60)
    torch.npu.set_device(NPU_ID)

    numel = 4 * 1024 * 1024  # 16 MiB
    src = torch.randn(numel, dtype=torch.float32, device="npu")
    dst = torch.empty_like(src)
    original = src.cpu().clone()

    t0 = time.time()
    offset = backend.write_tensor(src)
    _npu_sync("after multi-chunk write")
    t1 = time.time()
    print(f"[OK] write_tensor offset={offset} time={t1-t0:.3f}s {_bandwidth_str(src.nbytes, t1-t0)}")

    t2 = time.time()
    _call_with_timeout("multi-chunk read_tensor", lambda: backend.read_tensor(dst, offset), timeout_sec=60)
    _npu_sync("after multi-chunk read")
    t3 = time.time()
    print(f"[OK] read_tensor  time={t3-t2:.3f}s {_bandwidth_str(dst.nbytes, t3-t2)}")

    read_back = dst.cpu()
    assert torch.allclose(read_back, original, atol=1e-6)
    print("[PASS] Multi-chunk single tensor OK.\n")


@skip_if_no_npu
def test_multiple_tensors_single_chunk(backend):
    """Test 4: many small tensors, each fits in one chunk."""
    print("=" * 60)
    print("Test 4: Multiple tensors, each single chunk")
    print("=" * 60)
    torch.npu.set_device(NPU_ID)

    # Use several small tensors to stress sequential read-after-write.
    shapes = [
        (256,),       # 1 KiB
        (1024,),      # 4 KiB
        (4096,),      # 16 KiB
        (16384,),     # 64 KiB
        (65536,),     # 256 KiB
        (262144,),    # 1 MiB
    ]

    # Phase 1: write all
    srcs = [torch.randn(s, dtype=torch.float32, device="npu") for s in shapes]
    originals = [x.cpu().clone() for x in srcs]
    _npu_sync("after pre-clone")

    offsets = []
    for i, x in enumerate(srcs):
        off = backend.write_tensor(x)
        _npu_sync(f"after write tensor {i} ({x.nbytes} bytes)")
        offsets.append(off)
        print(f"[OK] wrote tensor {i}: shape={x.shape} offset={off}")

    print("[INFO] short drain sleep before reads...")
    time.sleep(0.2)
    _npu_sync("before read loop")

    # Phase 2: read all back
    dsts = [torch.empty(s, dtype=torch.float32, device="npu") for s in shapes]
    _npu_sync("after pre-alloc dsts")

    for i in reversed(range(len(shapes))):
        print(f"[INFO] reading tensor {i} from offset {offsets[i]}...")
        _call_with_timeout(
            f"read tensor {i}",
            lambda idx=i: backend.read_tensor(dsts[idx], offsets[idx]),
            timeout_sec=30
        )
        _npu_sync(f"after read tensor {i}")
        read_back = dsts[i].cpu()
        assert torch.allclose(read_back, originals[i], atol=1e-6)
        print(f"[OK] tensor {i} read-back verified.")

    print("[PASS] Multiple single-chunk tensors OK.\n")


@skip_if_no_npu
def test_mixed_sizes(backend):
    """Test 5: mix of small and large tensors (some chunked, some not)."""
    print("=" * 60)
    print("Test 5: Mixed sizes (small + 4 MiB + 8 MiB)")
    print("=" * 60)
    torch.npu.set_device(NPU_ID)

    specs = [
        ((1024,),         "small"),
        ((1024 * 1024,),  "4MiB"),
        ((2 * 1024 * 1024,), "8MiB"),
    ]

    srcs = [torch.randn(s, dtype=torch.float32, device="npu") for s, _ in specs]
    originals = [x.cpu().clone() for x in srcs]
    _npu_sync("after pre-clone")

    offsets = []
    for i, (x, label) in enumerate(zip(srcs, [l for _, l in specs])):
        off = backend.write_tensor(x)
        _npu_sync(f"after write {label}")
        offsets.append(off)
        print(f"[OK] wrote {label}: offset={off}")

    time.sleep(0.2)
    _npu_sync("before mixed reads")

    dsts = [torch.empty(s, dtype=torch.float32, device="npu") for s, _ in specs]
    for i in reversed(range(len(specs))):
        label = specs[i][1]
        print(f"[INFO] reading {label} from offset {offsets[i]}...")
        _call_with_timeout(
            f"read {label}",
            lambda idx=i: backend.read_tensor(dsts[idx], offsets[idx]),
            timeout_sec=60
        )
        _npu_sync(f"after read {label}")
        read_back = dsts[i].cpu()
        assert torch.allclose(read_back, originals[i], atol=1e-6)
        print(f"[OK] {label} read-back verified.")

    print("[PASS] Mixed sizes OK.\n")


def test_sync_meta_io(backend):
    print("=" * 60)
    print("Test 6: sync_meta_io")
    print("=" * 60)
    meta = b"HelloFusionStor" + b"\x00" * (512 - 17)
    offset = 1024 * 1024
    backend.sync_meta_io(offset, meta, is_read=False)
    read_back = backend.sync_meta_io(offset, meta, is_read=True)
    assert read_back.startswith(b"HelloFusionStor")
    print("[PASS] sync_meta_io OK.\n")


def main():
    print("NPU-NVMe Tensor Transfer Test (diagnostic)")
    print(f"Device: {PCI_ADDR}  |  NPU: {NPU_ID}")
    print(f"torch version: {torch.__version__}")
    print(f"NPU available: {NPU_AVAILABLE}")
    print()

    backend = NPUNVMEBackend(PCI_ADDR, NPU_ID, chunk_size=4 * 1024 * 1024)
    print("[OK] Shared NPUNVMEBackend initialized.\n")

    try:
        test_host_write_only(backend)
        test_npu_roundtrip(backend)
        test_multi_chunk_single_tensor(backend)      # Test 3
        test_multiple_tensors_single_chunk(backend)  # Test 4
        test_mixed_sizes(backend)                    # Test 5
        test_sync_meta_io(backend)                   # Test 6
    finally:
        backend.cleanup()
        print("[OK] Shared NPUNVMEBackend cleaned up.")

    print("=" * 60)
    if NPU_AVAILABLE:
        print("ALL TESTS PASSED")
    else:
        print("HOST TESTS PASSED (NPU tests skipped)")
    print("=" * 60)


if __name__ == "__main__":
    main()
