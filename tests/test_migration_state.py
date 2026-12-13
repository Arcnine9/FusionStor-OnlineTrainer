#!/usr/bin/env python3
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn as nn
import torch_npu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swap_manager.hook import HookManager
from swap_manager.migration_state import InMigrationInfo
from swap_manager.swapManager import SwapManager


class MigrationStateTest(unittest.TestCase):
    def test_duplicate_merge_deadline_and_future_wait(self):
        info = InMigrationInfo()
        info.reserve([7])
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(lambda: 42)
            self.assertTrue(info.begin(7, "device", deadline=12, priority=3, future=future))
            self.assertFalse(info.begin(7, "device", deadline=12))
            with self.assertRaises(RuntimeError):
                info.begin(7, "host")
            self.assertTrue(info.is_in_migration(7))
            info.wait(7)
            self.assertFalse(info.is_in_migration(7))
            self.assertEqual(info.snapshot(7)["deadline"], 12)
            self.assertEqual(info.snapshot(7)["priority"], 3)
        info.clear()

    def test_barrier_plan_parser_and_invalid_plan(self):
        manager = HookManager.__new__(HookManager)
        plan = """# register 1 8
1 8 0:0 2
4 8 1:0 5
# release 6 8
# register 1 9
1 9 21:0 2
4 9 1:0 5
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "migration_plan.txt"
            path.write_text(plan, encoding="utf-8")
            events = manager._load_events(str(path))
        by_type = {}
        for event in events:
            by_type.setdefault(event.tensor_id, []).append(event)
        self.assertEqual(
            [event.event_type for event in by_type[8]],
            ["extract", "d2h", "wait_d2h", "h2d", "wait_h2d", "release"],
        )
        self.assertEqual(by_type[8][1].barrier_end_time, 2)
        self.assertEqual(by_type[8][3].issued_time, 4)
        self.assertEqual(by_type[8][4].issued_time, 5)
        self.assertIn("s2d", [event.event_type for event in by_type[9]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_plan.txt"
            path.write_text("5 8 1:0 4\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Barrier precedes launch"):
                manager._load_events(str(path))

    @unittest.skipUnless(torch.npu.is_available(), "NPU unavailable")
    def test_on_demand_fallback_restores_without_scheduled_launch(self):
        torch.npu.set_device(0)
        manager = SwapManager(device=0, cache_host_buffers=False)
        x = torch.randn(64, 64, device="npu:0")
        expected = x.cpu()
        swap = manager.create_swap_tensor(x, 33, "test", "output")
        self.assertTrue(manager.launch_d2h(33, deadline=2))
        self.assertFalse(manager.launch_d2h(33, deadline=2))
        manager.wait_d2h_and_release(33, need_wait=True, do_resize=True)
        manager._finish_release(swap)
        self.assertEqual(swap.stat, "host")
        # No launch_h2d call: the consumer barrier performs the fallback.
        self.assertTrue(manager.ensure_on_device(33))
        torch.npu.synchronize()
        self.assertTrue(torch.allclose(x.cpu(), expected))
        self.assertEqual(manager.get_stats()["on_demand_restore"], 1)
        manager.clear()

    @unittest.skipUnless(torch.npu.is_available(), "NPU unavailable")
    def test_generic_barrier_plan_executes_end_to_end(self):
        torch.npu.set_device(0)
        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 4)).npu()
        x = torch.randn(2, 8, device="npu:0", requires_grad=True)
        plan_text = """# register 1 1
1 1 0:0 2
4 1 1:0 5
# release 6 1
"""
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "migration_plan.txt"
            plan.write_text(plan_text, encoding="utf-8")
            manager = SwapManager(device=0, cache_host_buffers=False)
            hooks = HookManager(
                manager, str(plan), model, sync_mode=True,
                probe_input_shape=(2, 8), verbose=False,
            )
            hooks.setup()
            loss = model(x).sum()
            loss.backward()
            torch.npu.synchronize()
            self.assertTrue(torch.isfinite(loss).item())
            self.assertTrue(torch.isfinite(x.grad).all().item())
            stats = manager.get_stats()
            self.assertEqual(stats["d2h_launched"], 1)
            self.assertEqual(stats["h2d_launched"], 1)
            hooks.remove_hooks()
            manager.clear()


if __name__ == "__main__":
    unittest.main()
