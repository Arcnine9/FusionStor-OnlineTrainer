#!/usr/bin/env python3
import json
import tempfile
import unittest
from pathlib import Path

from bert_migration_benchmark import harden_bert_migration_plan


class BertPlanHardeningTest(unittest.TestCase):
    def test_qkv_eviction_and_restore_are_outside_sdpa(self):
        metadata = {
            "producers": {"1": [5, 0]},
            "kernels": [
                {"kernel_id": 5, "module_name": "bert.encoder.layer.0.attention.self.query", "phase": "forward"},
                {"kernel_id": 6, "module_name": "bert.encoder.layer.0.attention.output.dense", "phase": "forward"},
                {"kernel_id": 7, "module_name": "bert.encoder.layer.0.attention.output.dropout", "phase": "forward"},
                {"kernel_id": 50, "module_name": "bert.encoder.layer.0.attention.output.dense", "phase": "backward"},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = root / "semantics.meta.json"
            meta.write_text(json.dumps(metadata), encoding="utf-8")
            plan = root / "migration_plan.txt"
            plan.write_text("# register 5 1\n5 1 0:0 8\n50 1 1:0 51\n", encoding="utf-8")
            harden_bert_migration_plan(plan, meta)
            numeric = [line.split() for line in plan.read_text().splitlines() if not line.startswith("#")]
        self.assertEqual(numeric[0], ["7", "1", "0:0", "8"])
        self.assertEqual(numeric[1], ["49", "1", "1:0", "50"])


if __name__ == "__main__":
    unittest.main()
