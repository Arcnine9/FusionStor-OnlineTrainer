#!/usr/bin/env python
"""
验证：在模型训练中使用 npu-nvme 进行 tensor 卸载/预取是否会破坏 autograd。

不依赖 train.py，自定义一个带前向反向的小模型。
流程：
  1. baseline：正常前向反向，保存梯度
  2. swap：前向中把中间 output 写入 NVMe 并释放显存，再读回继续前向，然后反向
  3. 比较两种情况的梯度是否一致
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


class NVMETensorSwapper:
    """极简版 NVMe tensor swapper，模拟 SwapManager 的核心语义。"""

    def __init__(self, backend: NPUNVMEBackend):
        self.backend = backend
        self._offsets = {}
        self._storage_sizes = {}

    def offload(self, tensor: torch.Tensor, tid: str):
        """把 NPU tensor 写入 NVMe，然后释放其显存。"""
        if tensor.device.type != "npu":
            raise ValueError("offload expects NPU tensor")

        offset = self.backend.write_tensor(tensor)
        self._offsets[tid] = offset
        # 记录 storage 元素个数，后续恢复用
        self._storage_sizes[tid] = tensor.storage().size()

        # 通过 .data 释放 storage，不破坏 autograd graph
        with torch.no_grad():
            try:
                if tensor.data.storage().size() > 0:
                    tensor.data.storage().resize_(0)
            except RuntimeError as e:
                print(f"[WARN] offload resize failed for {tid}: {e}")

    def prefetch(self, tensor: torch.Tensor, tid: str):
        """恢复显存，并从 NVMe 读回数据。"""
        if tid not in self._offsets:
            raise KeyError(f"tid {tid} not offloaded")

        size = self._storage_sizes[tid]
        with torch.no_grad():
            tensor.data.storage().resize_(size)

        self.backend.read_tensor(tensor, self._offsets[tid])


def run_baseline():
    """不走 NVMe，正常前向反向，返回梯度。"""
    torch.npu.set_device(NPU_ID)
    torch.npu.manual_seed(42)

    model = nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 8),
        nn.ReLU(),
        nn.Linear(8, 1),
    ).npu()

    x = torch.randn(8, 16, device="npu", requires_grad=True)
    out = model(x)
    loss = out.sum()
    loss.backward()

    # 保存中间激活值用于数据一致性检查
    activations = {
        "h1_relu": h1_relu.detach().cpu().clone(),
    }

    grads = {
        "w0": model[0].weight.grad.detach().cpu().clone(),
        "b0": model[0].bias.grad.detach().cpu().clone(),
        "w2": model[2].weight.grad.detach().cpu().clone(),
        "b2": model[2].bias.grad.detach().cpu().clone(),
        "w4": model[4].weight.grad.detach().cpu().clone(),
        "b4": model[4].bias.grad.detach().cpu().clone(),
        "x": x.grad.detach().cpu().clone(),
    }
    return grads


def run_with_swap(backend: NPUNVMEBackend):
    """前向中把中间 output 卸载到 NVMe 再读回，然后反向。"""
    torch.npu.set_device(NPU_ID)
    torch.npu.manual_seed(42)

    model = nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 8),
        nn.ReLU(),
        nn.Linear(8, 1),
    ).npu()

    swapper = NVMETensorSwapper(backend)

    x = torch.randn(8, 16, device="npu", requires_grad=True)

    # 前向到中间层
    h1 = model[0](x)          # Linear(16,32)
    h1_relu = model[1](h1)    # ReLU

    # 卸载中间 output
    print("[SWAP] offloading h1_relu...")
    swapper.offload(h1_relu, "h1_relu")
    print("[SWAP] h1_relu offloaded, storage size:", h1_relu.storage().size())

    # 模拟经过一段时间后预取回来
    time.sleep(0.1)
    print("[SWAP] prefetching h1_relu...")
    swapper.prefetch(h1_relu, "h1_relu")
    print("[SWAP] h1_relu prefetched, storage size:", h1_relu.storage().size())

    # 继续前向
    h2 = model[2](h1_relu)    # Linear(32,8)
    h2_relu = model[3](h2)    # ReLU
    out = model[4](h2_relu)   # Linear(8,1)

    loss = out.sum()
    loss.backward()

    grads = {
        "w0": model[0].weight.grad.detach().cpu().clone(),
        "b0": model[0].bias.grad.detach().cpu().clone(),
        "w2": model[2].weight.grad.detach().cpu().clone(),
        "b2": model[2].bias.grad.detach().cpu().clone(),
        "w4": model[4].weight.grad.detach().cpu().clone(),
        "b4": model[4].bias.grad.detach().cpu().clone(),
        "x": x.grad.detach().cpu().clone(),
    }
    return grads, activations


def main():
    torch.npu.set_device(NPU_ID)
    backend = NPUNVMEBackend(PCI_ADDR, NPU_ID, chunk_size=4 * 1024 * 1024)

    try:
        print("=" * 60)
        print("[1/3] Baseline forward/backward")
        print("=" * 60)
        grads_base, acts_base = run_baseline()
        print("[OK] baseline done")

        print("\n" + "=" * 60)
        print("[2/3] Forward with NVMe swap, then backward")
        print("=" * 60)
        grads_swap, acts_swap = run_with_swap(backend)
        print("[OK] swap done")

        print("\n" + "=" * 60)
        print("[3/3] Compare gradients")
        print("=" * 60)
        all_close = True
        for name in grads_base:
            close = torch.allclose(grads_base[name], grads_swap[name], atol=1e-6)
            status = "OK" if close else "MISMATCH"
            print(f"  {name}: {status}")
            if not close:
                diff = (grads_base[name] - grads_swap[name]).abs().max()
                print(f"    max diff = {diff:.6e}")
                all_close = False

        # 同时检查中间激活值是否一致
        print("\n  Checking intermediate activations:")
        act_close = torch.allclose(acts_base["h1_relu"], acts_swap["h1_relu"], atol=1e-6)
        print(f"    h1_relu data match: {'OK' if act_close else 'MISMATCH'}")
        if not act_close:
            diff = (acts_base["h1_relu"] - acts_swap["h1_relu"]).abs().max()
            print(f"    max activation diff = {diff:.6e}")

        if all_close and act_close:
            print("\n[RESULT] PASS — NVMe swap does NOT break autograd")
        else:
            print("\n[RESULT] FAIL — gradients or activations differ after NVMe swap")
            sys.exit(1)

    finally:
        backend.cleanup()


if __name__ == "__main__":
    main()
