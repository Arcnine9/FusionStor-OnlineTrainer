#!/usr/bin/env python
"""精简版 SwapManager 语义测试：NPU tensor -> SSD -> resize(0) -> 重新分配 -> 读回 -> 继续训练。

验证：该迁移流程是否会破坏 PyTorch autograd 计算图，以及梯度/激活值是否与 baseline 一致。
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


class Swapper:
    """模拟 SwapManager 的核心语义：只换 storage，不换 tensor 句柄。"""

    def __init__(self, backend: NPUNVMEBackend):
        self.backend = backend
        self._offsets = {}
        self._storage_sizes = {}

    def offload(self, tensor: torch.Tensor, tid: str):
        if tensor.device.type != "npu":
            raise ValueError("offload expects NPU tensor")

        self._offsets[tid] = self.backend.write_tensor(tensor)
        self._storage_sizes[tid] = tensor.storage().size()
        torch.npu.synchronize()

        # 释放 NPU 地址，但不破坏 tensor 对象/计算图
        with torch.no_grad():
            tensor.data.storage().resize_(0)

    def prefetch(self, tensor: torch.Tensor, tid: str):
        if tid not in self._offsets:
            raise KeyError(f"tid {tid} not offloaded")

        # 重新从 NPU 申请同样大小地址
        with torch.no_grad():
            tensor.data.storage().resize_(self._storage_sizes[tid])

        self.backend.read_tensor(tensor, self._offsets[tid])
        torch.npu.synchronize()


def build_model():
    return nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 8),
        nn.ReLU(),
        nn.Linear(8, 1),
    ).npu()


def run_baseline():
    torch.npu.manual_seed(42)
    model = build_model()
    x = torch.randn(8, 16, device="npu", requires_grad=True)

    h1 = model[0](x)
    h1_relu = model[1](h1)
    h2 = model[2](h1_relu)
    h2_relu = model[3](h2)
    out = model[4](h2_relu)

    loss = out.sum()
    loss.backward()

    return {
        "h1_relu": h1_relu.detach().cpu().clone(),
        "loss": loss.item(),
        "w0": model[0].weight.grad.detach().cpu().clone(),
        "w2": model[2].weight.grad.detach().cpu().clone(),
        "w4": model[4].weight.grad.detach().cpu().clone(),
        "x": x.grad.detach().cpu().clone(),
    }


def run_with_swap(backend):
    torch.npu.manual_seed(42)
    model = build_model()
    x = torch.randn(8, 16, device="npu", requires_grad=True)
    swapper = Swapper(backend)

    h1 = model[0](x)
    h1_relu = model[1](h1)

    # 迁移中间激活到 SSD 并释放 NPU 地址
    print("[SWAP] offloading h1_relu...")
    swapper.offload(h1_relu, "h1_relu")
    print(f"[SWAP] h1_relu storage size after offload: {h1_relu.storage().size()}")

    time.sleep(0.05)

    # 重新申请 NPU 地址并读回
    print("[SWAP] prefetching h1_relu...")
    swapper.prefetch(h1_relu, "h1_relu")
    print(f"[SWAP] h1_relu storage size after prefetch: {h1_relu.storage().size()}")

    # 继续前向
    h2 = model[2](h1_relu)
    h2_relu = model[3](h2)
    out = model[4](h2_relu)

    loss = out.sum()
    loss.backward()

    return {
        "h1_relu": h1_relu.detach().cpu().clone(),
        "loss": loss.item(),
        "w0": model[0].weight.grad.detach().cpu().clone(),
        "w2": model[2].weight.grad.detach().cpu().clone(),
        "w4": model[4].weight.grad.detach().cpu().clone(),
        "x": x.grad.detach().cpu().clone(),
    }


def main():
    torch.npu.set_device(NPU_ID)
    backend = NPUNVMEBackend(PCI_ADDR, NPU_ID, chunk_size=CHUNK_SIZE)

    try:
        print("[1/2] Baseline forward/backward")
        base = run_baseline()
        print("[OK] baseline done")

        print("\n[2/2] Forward with NVMe swap, then backward")
        swap = run_with_swap(backend)
        print("[OK] swap done")

        print("\n[COMPARE] loss / activations / gradients")
        ok = True
        for name in base:
            close = torch.allclose(base[name], swap[name], atol=1e-6)
            print(f"  {name}: {'OK' if close else 'MISMATCH'}")
            if not close:
                diff = (base[name] - swap[name]).abs().max()
                print(f"    max diff = {diff:.6e}")
                ok = False

        if ok:
            print("\n[RESULT] PASS — SwapManager 语义不破坏计算图")
        else:
            print("\n[RESULT] FAIL — 迁移后结果不一致")
            sys.exit(1)

    finally:
        backend.cleanup()


if __name__ == "__main__":
    main()
