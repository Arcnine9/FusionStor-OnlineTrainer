"""Per-tensor migration synchronization, independent of the copy backend."""

import threading
from dataclasses import dataclass, field


@dataclass
class MigrationEntry:
    mapped_tensor_id: int
    active: bool = False
    target: str = ""
    deadline: int = -1
    priority: int = 0
    event: object = None
    future: object = None
    condition: threading.Condition = field(init=False, repr=False)

    def __post_init__(self):
        self.condition = threading.Condition()


class InMigrationInfo:
    """Merge duplicate requests and synchronize consumers per mapped tensor ID."""

    def __init__(self):
        self._entries = {}
        self._lock = threading.Lock()

    def reserve(self, tensor_ids):
        with self._lock:
            for tensor_id in tensor_ids:
                self._entries.setdefault(int(tensor_id), MigrationEntry(int(tensor_id)))

    def _entry(self, tensor_id):
        try:
            return self._entries[int(tensor_id)]
        except KeyError as error:
            raise KeyError(f"Unregistered migration tensor ID: {tensor_id}") from error

    def begin(self, tensor_id, target, deadline=-1, priority=0, event=None, future=None):
        """Return False for an identical in-flight request; reject direction conflicts."""
        entry = self._entry(tensor_id)
        with entry.condition:
            if entry.active:
                if entry.target == target:
                    return False
                raise RuntimeError(
                    f"Tensor {tensor_id} is migrating to {entry.target}, cannot retarget to {target}")
            entry.active = True
            entry.target = target
            entry.deadline = int(deadline)
            entry.priority = int(priority)
            entry.event = event
            entry.future = future
            return True

    def attach_completion(self, tensor_id, event=None, future=None):
        entry = self._entry(tensor_id)
        with entry.condition:
            if not entry.active:
                raise RuntimeError(f"Tensor {tensor_id} has no active migration")
            if event is not None:
                entry.event = event
            if future is not None:
                entry.future = future

    def complete(self, tensor_id):
        entry = self._entry(tensor_id)
        with entry.condition:
            entry.active = False
            entry.event = None
            entry.future = None
            entry.condition.notify_all()

    def is_in_migration(self, tensor_id):
        entry = self._entry(tensor_id)
        with entry.condition:
            return entry.active

    def wait(self, tensor_id):
        """Wait for completion without holding the registry or entry lock."""
        entry = self._entry(tensor_id)
        with entry.condition:
            if not entry.active:
                return
            event = entry.event
            future = entry.future
            if event is None and future is None:
                while entry.active:
                    entry.condition.wait()
                return
        if future is not None:
            future.result()
        if event is not None:
            event.synchronize()
        self.complete(tensor_id)

    def snapshot(self, tensor_id):
        entry = self._entry(tensor_id)
        with entry.condition:
            return {
                "mapped_tensor_id": entry.mapped_tensor_id,
                "active": entry.active,
                "target": entry.target,
                "deadline": entry.deadline,
                "priority": entry.priority,
            }

    def clear(self):
        with self._lock:
            for entry in self._entries.values():
                if entry.active:
                    raise RuntimeError(f"Tensor {entry.mapped_tensor_id} still has an active migration")
            self._entries.clear()
