#!/usr/bin/env python3
"""Profile BERT and benchmark migration_plan.txt on synthetic token batches."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class BertClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()
        from transformers import BertModel
        self.bert = BertModel(config)
        self.classifier = nn.Linear(config.hidden_size, 2)

    def forward(self, input_ids):
        hidden = self.bert(input_ids=input_ids).last_hidden_state
        return self.classifier(hidden[:, 0])


def bert_migratable_module(name):
    # Restrict migration to FFN outputs proven safe under module-only liveness.
    # Attention/SDPA and residual-add paths contain functional consumers that
    # cannot be ordered reliably by leaf-module hooks alone.
    if name.endswith("attention.output.dense"):
        return False
    return name.endswith((
        "intermediate.dense", "intermediate.intermediate_act_fn", "output.dense",
    ))


def build_model(args):
    torch.manual_seed(20261214)
    from transformers import BertConfig
    config = BertConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.layers,
        num_attention_heads=args.heads,
        intermediate_size=args.intermediate_size,
        max_position_embeddings=max(512, args.seq_len),
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    return BertClassifier(config)


def synthetic_batch(args, device):
    generator = torch.Generator(device="cpu").manual_seed(20261214)
    tokens = torch.randint(0, args.vocab_size, (args.batch_size, args.seq_len), generator=generator)
    labels = torch.randint(0, 2, (args.batch_size,), generator=generator)
    return tokens.to(device), labels.to(device)


def configure_device(args):
    if args.vmm:
        from swap_manager.vmm_allocator import install_vmm_allocator
        install_vmm_allocator()
    torch.npu.set_device(args.device)
    if args.memory_fraction is not None:
        torch_npu.npu.set_per_process_memory_fraction(args.memory_fraction, device=args.device)
    return torch.device(f"npu:{args.device}")


def profile(args):
    from pre_profiling.semantic_export import profile_and_export
    device = configure_device(args)
    model = build_model(args).to(device)
    tokens, labels = synthetic_batch(args, device)
    output = Path(args.output)
    loss, paths = profile_and_export(
        model, tokens, output, rank=0, world_size=1,
        persistent_tensors=tuple(model.buffers()),
        migratable_module=bert_migratable_module,
        loss_fn=lambda logits: F.cross_entropy(logits, labels),
        metadata={
            "model": "BERT",
            "hidden_size": args.hidden_size,
            "layers": args.layers,
            "heads": args.heads,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
        },
    )
    print(f"[BERT-PROFILE] loss={loss.item():.6f} semantics={paths[0]} metadata={paths[1]}")


def offline(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = output.parent / "offline_event.config"
    config.write_text(f"""output_folder {output}
output_override 1
is_simulation 1
is_transformer 1
semantics_input_file {Path(args.semantics).resolve()}
stat_output_file sim_result
is_UVM 1
use_prefetch 1
enable_ssd_path 0
eviction_policy LRU
migration_policy {args.policy}
can_offload_global_weight 0
can_get_unknown_tensor 0
system_latency_us 45
CPU_PCIe_bandwidth_GBps 17.5
CPU_memory_line_GB 128
GPU_memory_size_GB {args.target_gb}
GPU_frequency_GHz 1.0
GPU_PCIe_bandwidth_GBps 17.5
GPU_malloc_uspB 0.0000005
GPU_free_uspB 0
SSD_PCIe_bandwidth_GBps 3.2
SSD_read_latency_us 12
SSD_write_latency_us 16
SSD_latency_us 20
PCIe_latency_us 3
PCIe_batch_size_page 64
delta_parameter 1
extra_wait_budget_ratio {args.wait_ratio}
pure_analysis_mode 0
""", encoding="utf-8")
    import subprocess
    gpg = ROOT.parent / "OfflineReducer/src/gpg"
    subprocess.run([str(gpg), str(config)], cwd=gpg.parent, check=True)
    print(f"[BERT-OFFLINE] plan={output / 'statistics/migration_plan.txt'}")


def run(args):
    from swap_manager import HookManager, SwapManager
    metrics_path = Path(args.output)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        device = configure_device(args)
        model = build_model(args).to(device)
        tokens, labels = synthetic_batch(args, device)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        manager = hooks = None
        if args.plan:
            manager = SwapManager(
                device=args.device, parallel_streams=False,
                cache_host_buffers=True, async_release=not args.sync_release,
                empty_cache_on_clear=args.empty_cache_per_batch,
                drain_d2h_before_h2d=args.drain_d2h_before_h2d,
                max_h2d_inflight=args.max_h2d_inflight,
            )
            hooks = HookManager(
                manager, args.plan, model, verbose=False,
                sync_mode=args.sync_mode, sync_prefetch=args.sync_prefetch,
                sync_offload=args.sync_offload, probe_input=tokens[:2],
            )
            hooks.setup()
            torch_npu.npu.empty_cache()

        with metrics_path.open("w", encoding="utf-8") as stream:
            for iteration in range(args.batches):
                torch.npu.reset_peak_memory_stats(device)
                events = [torch.npu.Event(enable_timing=True) for _ in range(4)]
                events[0].record()
                optimizer.zero_grad(set_to_none=True)
                logits = model(tokens)
                loss = F.cross_entropy(logits, labels)
                events[1].record()
                loss.backward()
                events[2].record()
                optimizer.step()
                events[3].record()
                torch_npu.npu.synchronize()
                if manager is not None:
                    manager.clear()
                    if (args.reserved_cache_target_gb is not None and
                            torch.npu.memory_reserved(device) / 2**30 > args.reserved_cache_target_gb):
                        torch_npu.npu.empty_cache()
                row = {
                    "iteration": iteration,
                    "sync_mode": bool(args.sync_mode),
                    "sync_release": bool(args.sync_release),
                    "sync_prefetch": bool(args.sync_prefetch),
                    "sync_offload": bool(args.sync_offload),
                    "drain_d2h_before_h2d": bool(args.drain_d2h_before_h2d),
                    "max_h2d_inflight": args.max_h2d_inflight,
                    "reserved_cache_target_gb": args.reserved_cache_target_gb,
                    "empty_cache_per_batch": bool(args.empty_cache_per_batch),
                    "loss": float(loss.detach().cpu()),
                    "step_time_ms": events[0].elapsed_time(events[3]),
                    "forward_time_ms": events[0].elapsed_time(events[1]),
                    "backward_time_ms": events[1].elapsed_time(events[2]),
                    "peak_allocated_mb": torch.npu.max_memory_allocated(device) / 2**20,
                    "peak_reserved_mb": torch.npu.max_memory_reserved(device) / 2**20,
                    "swap_stats": manager.get_stats() if manager is not None else {},
                }
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print(f"[BERT] iter={iteration + 1}/{args.batches} loss={row['loss']:.5f} "
                      f"step={row['step_time_ms']:.2f}ms reserved={row['peak_reserved_mb']:.0f}MiB", flush=True)
                if not math.isfinite(row["loss"]):
                    raise RuntimeError("Non-finite BERT loss")
        if hooks is not None:
            hooks.remove_hooks()
        print(f"[BERT-RUN] metrics={metrics_path}")
    except Exception as error:
        metrics_path.with_suffix(".error").write_text(
            f"{type(error).__name__}: {error}\n", encoding="utf-8")
        raise


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("mode", choices=["profile", "offline", "run"])
    result.add_argument("--device", type=int, default=2)
    result.add_argument("--vmm", action="store_true")
    result.add_argument("--sync-mode", action="store_true")
    result.add_argument("--sync-release", action="store_true")
    result.add_argument("--sync-prefetch", action="store_true")
    result.add_argument("--sync-offload", action="store_true")
    result.add_argument("--drain-d2h-before-h2d", action="store_true")
    result.add_argument("--max-h2d-inflight", type=int)
    result.add_argument("--reserved-cache-target-gb", type=float)
    result.add_argument("--empty-cache-per-batch", action="store_true")
    result.add_argument("--memory-fraction", type=float)
    result.add_argument("--batch-size", type=int, default=256)
    result.add_argument("--seq-len", type=int, default=512)
    result.add_argument("--vocab-size", type=int, default=30522)
    result.add_argument("--hidden-size", type=int, default=768)
    result.add_argument("--layers", type=int, default=12)
    result.add_argument("--heads", type=int, default=12)
    result.add_argument("--intermediate-size", type=int, default=3072)
    result.add_argument("--batches", type=int, default=20)
    result.add_argument("--output", required=True)
    result.add_argument("--semantics")
    result.add_argument("--plan")
    result.add_argument("--policy", default="L2")
    result.add_argument("--target-gb", type=float, default=56)
    result.add_argument("--wait-ratio", type=float, default=0.2)
    return result


def main():
    args = parser().parse_args()
    if args.mode == "profile":
        profile(args)
    elif args.mode == "offline":
        offline(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
