#!/usr/bin/env python3
import copy
import gc
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pre_profiling.semantic_export import profile_and_export, ExecutionSemanticRecorder


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 8)
        self.attention = nn.MultiheadAttention(8, 2, batch_first=True)
        self.norm = nn.LayerNorm(8)
        self.activation = nn.GELU()
        self.output = nn.Linear(8, 4)

    def forward(self, tokens):
        x = self.embedding(tokens)
        attended, _ = self.attention(x, x, x)
        x = self.norm(x + attended)
        return self.output(self.activation(x))


def read_semantics(path):
    tokens = path.read_text(encoding="utf-8").split()
    tensor_count = int(tokens[2])
    cursor = 3
    tensors = {}
    for _ in range(tensor_count):
        tensor_id, size, uses = tokens[cursor].split("|")
        tensors[int(tensor_id)] = {
            "size": int(size),
            "uses": [int(item.split(":")[0]) for item in uses.split(",") if item.split(":")[1] == "1"],
        }
        cursor += 1
    kernel_count = int(tokens[cursor])
    cursor += 1 + kernel_count * 3
    return tensors, kernel_count, int(tokens[cursor])


class SemanticsExportTest(unittest.TestCase):
    def test_transformer_backward_lifetime_and_rank_local_export(self):
        model = TinyTransformer()
        tokens = torch.randint(0, 16, (2, 3), dtype=torch.long)
        with tempfile.TemporaryDirectory() as tmp:
            for rank in (0, 1):
                rank_model = copy.deepcopy(model) if rank else model
                loss, (semantic_path, meta_path) = profile_and_export(
                    rank_model, tokens, tmp, rank=rank, world_size=2,
                    iteration=4, microbatch=1,
                )
                self.assertTrue(torch.isfinite(loss))
                tensors, kernel_count, loss_id = read_semantics(semantic_path)
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                self.assertEqual(metadata["rank"], rank)
                self.assertEqual(metadata["world_size"], 2)
                self.assertEqual(metadata["iteration"], 4)
                self.assertEqual(metadata["microbatch"], 1)
                self.assertEqual(metadata["loss_kernel_id"], loss_id)
                self.assertGreater(kernel_count, loss_id + 1)
                self.assertGreater(len(metadata["global_tensor_ids"]), 0)
                self.assertTrue(metadata["producers"])
                self.assertTrue(all(value[0] < loss_id for value in metadata["producers"].values()))
                self.assertIn("# producer ", semantic_path.read_text(encoding="utf-8"))
                self.assertTrue(any(
                    any(kid < loss_id for kid in value["uses"]) and
                    any(kid > loss_id for kid in value["uses"])
                    for value in tensors.values()
                ))
                self.assertEqual(semantic_path.parent.name, str(rank))

    def test_view_sharing_storage_keeps_same_tensor_id(self):
        recorder = ExecutionSemanticRecorder(nn.Linear(4, 4))
        try:
            base = torch.randn(2, 4)
            view = base.transpose(0, 1)
            tensor_id = recorder._tensor_id(base)
            del base
            gc.collect()
            self.assertEqual(recorder._tensor_id(view), tensor_id)
        finally:
            recorder.close()


if __name__ == "__main__":
    unittest.main()
