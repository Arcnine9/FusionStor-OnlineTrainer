#!/usr/bin/env python3
"""Export one training iteration to TeraIO-compatible ``semantics.in``.

The recorder works at module-hook granularity and does not depend on CNN layer
configuration files. Every rank/iteration/microbatch is exported separately;
persistent tensors (parameters and explicitly registered state) use the global
ID list so OfflineReducer can form cross-iteration intervals.
"""

import json
import time
import weakref
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass
class KernelRecord:
    kernel_id: int
    module_name: str
    phase: str
    time_us: float = 0.0


class _Timer:
    """NPU Event timer when available, host wall clock for CPU unit tests."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.start_event = None
        self.end_event = None
        self.started = None
        self.elapsed_us = None
        if self.device.type == "npu":
            self.start_event = torch.npu.Event(enable_timing=True)

    def start(self):
        if self.start_event is not None:
            self.start_event.record()
        else:
            self.started = time.perf_counter()

    def stop(self):
        if self.start_event is not None:
            self.end_event = torch.npu.Event(enable_timing=True)
            self.end_event.record()
        else:
            self.elapsed_us = (time.perf_counter() - self.started) * 1e6

    def resolve(self):
        if self.elapsed_us is None:
            # Delay all synchronization until the complete step has been recorded.
            self.end_event.synchronize()
            self.elapsed_us = self.start_event.elapsed_time(self.end_event) * 1000.0
        return self.elapsed_us


class ExecutionSemanticRecorder:
    """Record tensor uses and module execution order for one training step.

    Backward hooks conservatively include the corresponding forward inputs and
    outputs. Module hooks do not expose autograd's saved-tensor list; including
    both avoids ending an activation's life at its last forward use when
    backward still needs it.
    """

    def __init__(self, model, device="cpu", persistent_tensors=(), migratable_module=None):
        self.model = model
        self.device = torch.device(device)
        self.migratable_module = migratable_module or (lambda name: True)
        self.kernels = []
        self._handles = []
        self._pending = {}
        self._timers = {}
        self._forward_history = defaultdict(list)
        self._uses = defaultdict(set)
        self._kernel_uses = defaultdict(set)
        self._tensor_ids = {}
        self._tensor_refs = {}
        self._tensor_sizes = {}
        self._producers = {}
        self._global_ids = set()
        self._loss_kernel_id = None
        self._closed = False

        # Stable registration order makes parameter IDs repeatable across ranks
        # and iterations. Storage identity avoids counting views independently.
        for parameter in self.model.parameters():
            self._tensor_id(parameter, global_tensor=True)
        for tensor in persistent_tensors:
            self._tensor_id(tensor, global_tensor=True)

        self._handles.append(self.model.register_forward_pre_hook(self._root_forward_pre))
        self._handles.append(self.model.register_forward_hook(self._root_forward_post))
        for name, module in self.model.named_modules():
            if not name or any(module.children()):
                continue
            self._handles.append(module.register_forward_pre_hook(self._make_forward_pre(name)))
            self._handles.append(module.register_forward_hook(self._make_forward_post(name)))
            self._handles.append(module.register_full_backward_pre_hook(self._make_backward_pre(name)))
            self._handles.append(module.register_full_backward_hook(self._make_backward_post(name)))

    @staticmethod
    def _tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, (tuple, list)):
            for item in value:
                yield from ExecutionSemanticRecorder._tensors(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from ExecutionSemanticRecorder._tensors(item)

    @staticmethod
    def _storage_key(tensor):
        storage = tensor.untyped_storage()
        return (storage._cdata, storage.data_ptr(), storage.size())

    def _tensor_id(self, tensor, global_tensor=False):
        if tensor.device.type == "meta" or tensor.untyped_storage().size() == 0:
            return None
        key = self._storage_key(tensor)
        tensor_id = self._tensor_ids.get(key)
        if tensor_id is not None and any(ref() is not None for ref in self._tensor_refs[tensor_id]):
            # Preserve identity across transpose/view objects sharing one storage.
            self._tensor_refs[tensor_id].append(weakref.ref(tensor))
        else:
            # Do not keep activations/gradients alive just for profiling. A dead
            # weakref also detects allocator address reuse for a new tensor.
            tensor_id = len(self._tensor_refs)
            self._tensor_ids[key] = tensor_id
            self._tensor_refs[tensor_id] = [weakref.ref(tensor)]
            self._tensor_sizes[tensor_id] = tensor.untyped_storage().size()
        if global_tensor:
            self._global_ids.add(tensor_id)
        return tensor_id

    def _add_use(self, tensor_id, kernel_id):
        self._uses[tensor_id].add(kernel_id)
        self._kernel_uses[kernel_id].add(tensor_id)

    def _record_use(self, kernel_id, values, global_tensor=False):
        if isinstance(values, (torch.Tensor, dict)):
            values = (values,)
        for value in values:
            for tensor in self._tensors(value):
                tensor_id = self._tensor_id(tensor, global_tensor=global_tensor)
                if tensor_id is not None:
                    self._add_use(tensor_id, kernel_id)

    def _record_output(self, kernel_id, output, allow_producer=True):
        self._record_use(kernel_id, output)
        if not allow_producer:
            return
        for output_index, tensor in enumerate(self._tensors(output)):
            tensor_id = self._tensor_id(tensor)
            if tensor_id is not None:
                self._producers.setdefault(tensor_id, (kernel_id, output_index))

    def _new_kernel(self, name, phase):
        if self._closed:
            raise RuntimeError("Cannot record into a closed semantic recorder")
        record = KernelRecord(len(self.kernels), name, phase)
        self.kernels.append(record)
        return record

    def _root_forward_pre(self, module, inputs):
        self._root_inputs = inputs

    def _root_forward_post(self, module, inputs, output):
        if not self.kernels:
            self._record_use(0, inputs)
        self._record_output(max(0, len(self.kernels) - 1), output)

    def _make_forward_pre(self, name):
        def hook(module, inputs):
            record = self._new_kernel(name, "forward")
            timer = _Timer(self.device)
            timer.start()
            self._pending[(name, "forward")] = (record, timer)
            self._forward_history[name].append(record.kernel_id)
            if len(self.kernels) == 1 and hasattr(self, "_root_inputs"):
                self._record_use(record.kernel_id, self._root_inputs)
            self._record_use(record.kernel_id, inputs)
            self._record_use(record.kernel_id, tuple(module.parameters(recurse=False)), global_tensor=True)
        return hook

    def _finish_kernel(self, name, phase):
        record, timer = self._pending.pop((name, phase))
        timer.stop()
        self._timers[record.kernel_id] = timer
        return record

    def _make_forward_post(self, name):
        def hook(module, inputs, output):
            record = self._finish_kernel(name, "forward")
            self._record_output(record.kernel_id, output, self.migratable_module(name))
        return hook

    def _make_backward_pre(self, name):
        def hook(module, grad_output):
            record = self._new_kernel(name, "backward")
            timer = _Timer(self.device)
            timer.start()
            self._pending[(name, "backward")] = (record, timer)
            self._record_use(record.kernel_id, grad_output)
            history = self._forward_history.get(name, [])
            if history:
                forward_id = history.pop()
                for tensor_id in self._kernel_uses[forward_id]:
                    self._add_use(tensor_id, record.kernel_id)
        return hook

    def _make_backward_post(self, name):
        def hook(module, grad_input, grad_output):
            record = self._finish_kernel(name, "backward")
            self._record_use(record.kernel_id, grad_input)
        return hook

    def mark_loss(self, loss=None):
        """Insert the zero-duration boundary between forward and backward."""
        if self._loss_kernel_id is not None:
            return self._loss_kernel_id
        record = self._new_kernel("<loss>", "loss")
        if loss is not None:
            self._record_use(record.kernel_id, loss)
        self._loss_kernel_id = record.kernel_id
        return record.kernel_id

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._closed = True

    def export(self, output_path, metadata=None):
        if self._handles:
            raise RuntimeError("Call close() before exporting semantics")
        if self._loss_kernel_id is None:
            raise RuntimeError("Call mark_loss(loss) before backward/export")
        for kernel_id, timer in self._timers.items():
            self.kernels[kernel_id].time_us = timer.resolve()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tensor_ids = sorted(self._uses)
        global_ids = sorted(self._global_ids.intersection(tensor_ids))
        with output_path.open("w", encoding="utf-8") as stream:
            stream.write("0:CPU,1:NPU,21:STORAGE\n")
            stream.write((",".join(map(str, global_ids)) or "-") + "\n")
            stream.write(f"{len(tensor_ids)}\n")
            for tensor_id in tensor_ids:
                uses = ",".join(f"{kid}:1:0" for kid in sorted(self._uses[tensor_id]))
                stream.write(f"{tensor_id}|{self._tensor_sizes[tensor_id]}|{uses}\n")
            stream.write(f"{len(self.kernels)}\n")
            for record in self.kernels:
                stream.write(f"{record.kernel_id} {record.time_us:.6f} 0\n")
            stream.write(f"{self._loss_kernel_id}\n")
            # Optional producer metadata: legacy parsers stop at loss_kernel_id.
            for tensor_id, (kernel_id, output_index) in sorted(self._producers.items()):
                stream.write(f"# producer {tensor_id} {kernel_id} {output_index}\n")

        meta = dict(metadata or {})
        meta.update({
            "format": "fusionstor.semantics.v1",
            "tensor_count": len(tensor_ids),
            "kernel_count": len(self.kernels),
            "loss_kernel_id": self._loss_kernel_id,
            "global_tensor_ids": global_ids,
            "producers": {str(key): list(value) for key, value in self._producers.items()},
            "kernels": [asdict(record) for record in self.kernels],
        })
        meta_path = output_path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return output_path, meta_path


def profile_and_export(model, inputs, output_dir, rank=0, world_size=1,
                       iteration=0, microbatch=0, loss_fn=None,
                       persistent_tensors=(), metadata=None, migratable_module=None):
    """Run one synthetic or real training step and export rank-local semantics."""
    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    recorder = ExecutionSemanticRecorder(
        model, device=device, persistent_tensors=persistent_tensors,
        migratable_module=migratable_module)
    try:
        model.train()
        model.zero_grad(set_to_none=True)
        output = model(inputs)
        loss = loss_fn(output) if loss_fn is not None else output.sum()
        recorder.mark_loss(loss)
        loss.backward()
        if device.type == "npu":
            torch.npu.synchronize(device)
    finally:
        recorder.close()
        model.zero_grad(set_to_none=True)

    rank_dir = Path(output_dir) / str(rank)
    details = dict(metadata or {})
    details.update({
        "rank": rank,
        "world_size": world_size,
        "iteration": iteration,
        "microbatch": microbatch,
        "model_class": type(model).__name__,
    })
    paths = recorder.export(rank_dir / "semantics.in", metadata=details)
    return loss.detach(), paths
