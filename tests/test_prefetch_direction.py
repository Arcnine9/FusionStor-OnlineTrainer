#!/usr/bin/env python3
"""Verify forward-reuse H2D is launched and waited, not silently skipped."""

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch_npu

from swap_manager.hook import HookManager
from swap_manager.swapManager import SwapManager


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 4)
        self.fc2 = nn.Linear(4, 4)

    def forward(self, x):
        return self.fc2(self.fc1(x))


class ProbeFreeHookManager(HookManager):
    def _probe_modules(self):
        return {1: "fc1", 2: "fc2", 3: "fc2"}, 2


class PrefetchDirectionTest(unittest.TestCase):
    def test_forward_h2d_completes_before_consumer(self):
        torch.npu.set_device(0)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            events = Path(tmp) / "prefetch.config"
            events.write_text(
                "Issued Time: 1 Tensor: 1 From: Not_Known, To: In_gpu tag: output\n"
                "Issued Time: 1 Tensor: 1 From: In_gpu, To: In_cpu tag: output\n"
                "Issued Time: 2 Tensor: 1 From: In_cpu, To: In_cpu tag: output\n"
                "Issued Time: 2 Tensor: 1 From: In_cpu, To: In_gpu tag: output\n"
                "Issued Time: 2 Tensor: 1 From: In_gpu, To: In_gpu tag: output\n",
                encoding="utf-8",
            )
            manager = SwapManager(device=0)
            model = TinyModel().npu()
            hooks = ProbeFreeHookManager(manager, str(events), model)
            hooks.setup()
            x = torch.randn(2, 4, device="npu:0", requires_grad=True)
            loss = model(x).sum()
            loss.backward()
            self.assertTrue(torch.isfinite(loss).item())
            stats = manager.get_stats()
            self.assertEqual(stats["d2h_launched"], 1)
            self.assertEqual(stats["h2d_launched"], 1)
            self.assertEqual(stats["h2d_waited"], 1)
            hooks.remove_hooks()
            manager.clear()

    def test_last_backward_consumer_releases_storage(self):
        torch.npu.set_device(0)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            events = Path(tmp) / "prefetch.config"
            events.write_text(
                "Issued Time: 1 Tensor: 1 From: Not_Known, To: In_gpu tag: output\n"
                "Issued Time: 1 Tensor: 1 From: In_gpu, To: In_cpu tag: output\n"
                "Issued Time: 2 Tensor: 1 From: In_cpu, To: In_cpu tag: output\n"
                "Issued Time: 3 Tensor: 1 From: In_cpu, To: In_gpu tag: output\n"
                "Issued Time: 3 Tensor: 1 From: In_gpu, To: In_gpu tag: output\n"
                "Issued Time: 3 Tensor: 1 From: In_gpu, To: Not_present tag: output\n",
                encoding="utf-8",
            )
            manager = SwapManager(device=0)
            model = TinyModel().npu()
            hooks = ProbeFreeHookManager(manager, str(events), model, verbose=True)
            hooks.setup()
            loss = model(torch.randn(2, 4, device="npu:0", requires_grad=True)).sum()
            loss.backward()
            swap_tensor = manager.get_swap_tensor(1)
            self.assertEqual(swap_tensor.stat, "released")
            self.assertEqual(swap_tensor.tensor.data.untyped_storage().size(), 0)
            self.assertEqual(manager.get_stats()["device_released"], 1)
            hooks.remove_hooks()
            manager.clear()


if __name__ == "__main__":
    unittest.main()
