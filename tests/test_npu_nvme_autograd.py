#!/usr/bin/env python
"""调试版：精确定位 migrate/resize/restore 前后 tensor 地址、version、数据变化。"""

import sys
import time

sys.path.insert(0, "/home/user8/FusionStor/OnlineTrainer")

import torch
import torch.nn as nn
import torch_npu

from swap_manager.npu_nvme_backend import NPUNVMEBackend

PCI_ADDR = "0000:83:00.0"
NPU_ID = 0
CHUNK_SIZE = 4 * 1024 * 1024


def make_model_and_input():
    # nn.Linear 的 weight 初始化用 CPU RNG，torch.randn 也用 CPU RNG
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 8),
        nn.ReLU(),
        nn.Linear(8, 1),
    ).npu()

    torch.manual_seed(43)
    x = torch.randn(8, 16, device="npu", requires_grad=True)
    return model, x


def collect_results(model, x, loss):
    return {
        "loss": loss.item(),
        "w0": model[0].weight.grad.detach().cpu().clone(),
        "b0": model[0].bias.grad.detach().cpu().clone(),
        "w2": model[2].weight.grad.detach().cpu().clone(),
        "b2": model[2].bias.grad.detach().cpu().clone(),
        "w4": model[4].weight.grad.detach().cpu().clone(),
        "b4": model[4].bias.grad.detach().cpu().clone(),
        "x": x.grad.detach().cpu().clone(),
    }


def tensor_info(label, t):
    print(f"  [{label}] shape={tuple(t.shape)} data_ptr={t.data_ptr()} "
          f"storage_ptr={t.untyped_storage().data_ptr()} "
          f"storage_size={t.untyped_storage().size()} "
          f"version={t._version} grad_fn={t.grad_fn}")


def run_baseline():
    model, x = make_model_and_input()
    out = model(x)
    loss = out.sum()
    loss.backward()
    return collect_results(model, x, loss)


def migrate_cpu_debug(tensor, label):
    """CPU 迁移，带详细地址打印。"""
    print(f"\n[{label} CPU migrate]")
    tensor_info("before", tensor)
    cpu_ref = tensor.detach().cpu().clone()

    storage_size = tensor.untyped_storage().size()
    cpu_buf = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
    cpu_buf.copy_(tensor)
    torch.npu.synchronize()

    with torch.no_grad():
        tensor.data.untyped_storage().resize_(0)
    tensor_info("after resize(0)", tensor)

    with torch.no_grad():
        tensor.data.untyped_storage().resize_(storage_size)
    tensor_info("after resize back", tensor)

    tensor.data.copy_(cpu_buf)
    torch.npu.synchronize()
    tensor_info("after read back", tensor)

    match = torch.allclose(tensor.detach().cpu(), cpu_ref, atol=1e-6)
    print(f"  data_match_after_restore={match}")


def migrate_nvme_debug(tensor, backend, label):
    """NVMe 迁移，带详细地址打印。"""
    print(f"\n[{label} NVMe migrate]")
    tensor_info("before", tensor)
    cpu_ref = tensor.detach().cpu().clone()

    storage_size = tensor.untyped_storage().size()
    offset = backend.write_tensor(tensor)
    torch.npu.synchronize()
    print(f"  NVMe offset={offset}")

    with torch.no_grad():
        tensor.data.untyped_storage().resize_(0)
    tensor_info("after resize(0)", tensor)

    with torch.no_grad():
        tensor.data.untyped_storage().resize_(storage_size)
    tensor_info("after resize back", tensor)

    backend.read_tensor(tensor, offset)
    torch.npu.synchronize()
    tensor_info("after read back", tensor)

    match = torch.allclose(tensor.detach().cpu(), cpu_ref, atol=1e-6)
    print(f"  data_match_after_restore={match}")


def run_cpu_migration():
    model, x = make_model_and_input()
    h1 = model[0](x)
    h = model[1](h1)
    h2 = model[2](h)
    migrate_cpu_debug(h, "h")
    h2_relu = model[3](h2)
    out = model[4](h2_relu)
    loss = out.sum()
    loss.backward()
    return collect_results(model, x, loss)


def run_nvme_migration(backend):
    model, x = make_model_and_input()
    h1 = model[0](x)
    h = model[1](h1)
    h2 = model[2](h)
    migrate_nvme_debug(h, backend, "h")
    h2_relu = model[3](h2)
    out = model[4](h2_relu)
    loss = out.sum()
    loss.backward()
    return collect_results(model, x, loss)


def compare(base, other, label):
    ok = True
    print(f"\n[COMPARE] baseline vs {label}")
    for name in base:
        if isinstance(base[name], float):
            diff = abs(base[name] - other[name])
            close = diff < 1e-6
            print(f"  {name}: {'OK' if close else 'MISMATCH'} (diff={diff:.6e})")
        else:
            close = torch.allclose(base[name], other[name], atol=1e-6)
            print(f"  {name}: {'OK' if close else 'MISMATCH'}")
            if not close:
                diff = (base[name] - other[name]).abs().max()
                print(f"    max diff = {diff:.6e}")
        if not close:
            ok = False
    return ok


def main():
    torch.npu.set_device(NPU_ID)
    backend = NPUNVMEBackend(PCI_ADDR, NPU_ID, chunk_size=CHUNK_SIZE)

    try:
        print("[1/3] Baseline forward/backward")
        base = run_baseline()
        print("[OK] baseline done")

        print("\n[2/3] CPU explicit migration")
        cpu = run_cpu_migration()

        print("\n[3/3] NVMe explicit migration")
        nvme = run_nvme_migration(backend)

        cpu_ok = compare(base, cpu, "CPU migration")
        nvme_ok = compare(base, nvme, "NVMe migration")

        print("")
        if cpu_ok and nvme_ok:
            print("[RESULT] PASS — migrate/resize/restore 操作本身不破坏计算图")
        else:
            print("[RESULT] FAIL — migrate/resize/restore 操作破坏计算图")
            if not cpu_ok:
                print("  -> CPU migration 不一致")
            if not nvme_ok:
                print("  -> NVMe migration 不一致")
            sys.exit(1)

    finally:
        backend.cleanup()


if __name__ == "__main__":
    main()
