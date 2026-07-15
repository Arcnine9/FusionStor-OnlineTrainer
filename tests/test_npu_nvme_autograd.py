#!/usr/bin/env python
"""迁移语义测试：验证 NPU tensor -> 外部介质 -> resize(0) -> resize back -> 迁回 NPU
是否破坏 PyTorch autograd 计算图。

关键控制点：
  1. 必须在 tensor 被前向消费完后才 resize(0)。
  2. 必须在反向需要该 tensor 之前完成 restore。
  3. 使用 torch.manual_seed（非 torch.npu.manual_seed）固定 CPU RNG，保证对比公平。
"""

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
    # nn.Linear 初始化与 torch.randn 均使用 CPU RNG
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


def run_baseline():
    model, x = make_model_and_input()
    out = model(x)
    loss = out.sum()
    loss.backward()
    return collect_results(model, x, loss)


def migrate_cpu(tensor):
    """在正确时间点对 tensor 做 CPU 迁移：write -> resize(0) -> resize back -> read。"""
    storage_size = tensor.untyped_storage().size()
    cpu_buf = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
    cpu_buf.copy_(tensor)
    torch.npu.synchronize()

    with torch.no_grad():
        tensor.data.untyped_storage().resize_(0)
    with torch.no_grad():
        tensor.data.untyped_storage().resize_(storage_size)
    tensor.data.copy_(cpu_buf)
    torch.npu.synchronize()


def migrate_nvme(tensor, backend):
    """在正确时间点对 tensor 做 NVMe 迁移：write -> resize(0) -> resize back -> read。"""
    storage_size = tensor.untyped_storage().size()
    offset = backend.write_tensor(tensor)
    torch.npu.synchronize()

    with torch.no_grad():
        tensor.data.untyped_storage().resize_(0)
    with torch.no_grad():
        tensor.data.untyped_storage().resize_(storage_size)
    backend.read_tensor(tensor, offset)
    torch.npu.synchronize()


def run_cpu_migration():
    model, x = make_model_and_input()

    h1 = model[0](x)
    h = model[1](h1)
    h2 = model[2](h)      # h 已被 forward 消费完毕

    migrate_cpu(h)        # 此时迁移 h：forward 不再需要，backward 尚未开始

    h2_relu = model[3](h2)
    out = model[4](h2_relu)
    loss = out.sum()
    loss.backward()
    return collect_results(model, x, loss)


def run_nvme_migration(backend):
    model, x = make_model_and_input()

    h1 = model[0](x)
    h = model[1](h1)
    h2 = model[2](h)      # h 已被 forward 消费完毕

    migrate_nvme(h, backend)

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
        print("[OK] CPU migration done")

        print("\n[3/3] NVMe explicit migration")
        nvme = run_nvme_migration(backend)
        print("[OK] NVMe migration done")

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
