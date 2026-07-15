"""
NPU-NVMe Backend — Tensor-level SPDK transfer path for FusionStor/OnlineTrainer.

This module wraps the npu-nvme C library (libnpu_nvme.so) and exposes
PyTorch-NPU tensor friendly APIs:
  - write_tensor / read_tensor  : NPU device memory <-> NVMe (DMA)
  - write_host_tensor           : CPU pinned memory -> NVMe

It is designed to be a drop-in backend for SwapManager, replacing the
traditional CPU-RAM swap path with an NPU-SSD direct path.

Usage:
    from swap_manager.npu_nvme_backend import NPUNVMEBackend
    backend = NPUNVMEBackend(pci_addr="0000:83:00.0", npu_id=0)
    offset = backend.write_tensor(npu_tensor)
    backend.read_tensor(npu_tensor, offset)
    backend.cleanup()
"""

import ctypes
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

import torch

# ---------------------------------------------------------------------------
# Default library path (relative to npu-nvme repo)
# ---------------------------------------------------------------------------
_LIB_PATH_DEFAULT = "/home/user8/npu-nvme/build_out/lib/libnpu_nvme.so"


class _NPUNVMEContext(ctypes.Structure):
    """Opaque C context handle."""
    pass


class NPUNVMEBackend:
    """
    Tensor-level NPU-NVMe transfer backend.

    Args:
        pci_addr: NVMe PCI address, e.g. "0000:83:00.0"
        npu_id:   Ascend NPU device ID (default 0)
        pipe_depth: SPDK pipeline depth / ring buffer slots (default 8)
        chunk_size: Max bytes per SPDK I/O chunk (default 4 MiB).
                    Tensors larger than this are split automatically.
        lib_path:   Path to libnpu_nvme.so
    """

    def __init__(
        self,
        pci_addr: str,
        npu_id: int = 0,
        pipe_depth: int = 8,
        chunk_size: int = 4 * 1024 * 1024,
        lib_path: str = _LIB_PATH_DEFAULT,
    ):
        if not os.path.isfile(lib_path):
            raise FileNotFoundError(f"libnpu_nvme.so not found: {lib_path}")

        self._lib = ctypes.CDLL(lib_path)
        self._ctx = ctypes.POINTER(_NPUNVMEContext)()
        self.chunk_size = chunk_size
        self._next_offset = 0
        self._lock = threading.Lock()
        self._device = npu_id
        # 线程池用于把当前同步的 C API 调用包装成 Python 层异步接口。
        # 当 C 库未来提供原生 async submit/poll 后，可直接替换此处实现。
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="npu_nvme")
        # 预热线程，避免第一次 submit 时创建线程的开销被算进 launch_d2s 耗时。
        self._executor.submit(lambda: None).result()

        self._bind_symbols()

        rc = self._lib.npu_nvme_init(
            ctypes.byref(self._ctx),
            pci_addr.encode("utf-8"),
            ctypes.c_int(npu_id),
            ctypes.c_int(pipe_depth),
            ctypes.c_int(chunk_size),
            ctypes.c_bool(False),
            ctypes.c_char_p(b"."),
        )
        if rc != 0:
            raise RuntimeError(f"npu_nvme_transfer_init failed, rc={rc}")

        # public branch: npu_nvme_get_total_blocks returns total bytes, not block count
        self.total_bytes = self._lib.npu_nvme_get_total_blocks(self._ctx)
        self.block_size = 512
        self.total_blocks = self.total_bytes // self.block_size if self.block_size else 0

    # -----------------------------------------------------------------------
    # ctypes binding
    # -----------------------------------------------------------------------
    def _bind_symbols(self) -> None:
        lib = self._lib

        lib.npu_nvme_init.argtypes = [
            ctypes.POINTER(ctypes.POINTER(_NPUNVMEContext)),
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_bool,
            ctypes.c_char_p,
        ]
        lib.npu_nvme_init.restype = ctypes.c_int

        lib.npu_nvme_cleanup.argtypes = [ctypes.POINTER(_NPUNVMEContext)]
        lib.npu_nvme_cleanup.restype = None

        lib.npu_nvme_get_total_blocks.argtypes = [ctypes.POINTER(_NPUNVMEContext)]
        lib.npu_nvme_get_total_blocks.restype = ctypes.c_uint64

        lib.npu_nvme_write_batch.argtypes = [
            ctypes.POINTER(_NPUNVMEContext),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_int,
        ]
        lib.npu_nvme_write_batch.restype = ctypes.c_int

        lib.npu_nvme_read_batch.argtypes = [
            ctypes.POINTER(_NPUNVMEContext),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_int,
        ]
        lib.npu_nvme_read_batch.restype = ctypes.c_int

        lib.npu_nvme_write_batch_host.argtypes = [
            ctypes.POINTER(_NPUNVMEContext),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_int,
        ]
        lib.npu_nvme_write_batch_host.restype = ctypes.c_int

        lib.npu_nvme_sync_meta_io.argtypes = [
            ctypes.POINTER(_NPUNVMEContext),
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.npu_nvme_sync_meta_io.restype = ctypes.c_int

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------
    @staticmethod
    def _align_up(size: int, align: int = 4096) -> int:
        """Round up to the next multiple of align."""
        return ((size + align - 1) // align) * align

    def _build_chunks(self, ptr: int, size: int, base_offset: int) -> List[Tuple[int, int, int]]:
        """
        Split a contiguous buffer into chunks and align NVMe offsets.

        Returns list of (device_ptr, nvme_offset, chunk_bytes).
        """
        chunks: List[Tuple[int, int, int]] = []
        remaining = size
        inner_off = 0
        nvme_offset = base_offset
        while remaining > 0:
            take = min(remaining, self.chunk_size)
            chunks.append((ptr + inner_off, nvme_offset, take))
            remaining -= take
            inner_off += take
            # NVMe offset is padded to 4 KB boundary (DMA alignment)
            nvme_offset += self._align_up(take, 4096)
        return chunks

    def _call_batch(
        self,
        fn,
        chunks: List[Tuple[int, int, int]],
    ) -> int:
        """Marshal Python chunk list into C arrays and call the batch function."""
        if not chunks:
            return 0
        num = len(chunks)
        c_ptrs = (ctypes.c_void_p * num)()
        c_offs = (ctypes.c_uint64 * num)()
        c_sizes = (ctypes.c_size_t * num)()
        for i, (p, o, s) in enumerate(chunks):
            c_ptrs[i] = p
            c_offs[i] = ctypes.c_uint64(o)
            c_sizes[i] = ctypes.c_size_t(s)
        return fn(self._ctx, c_ptrs, c_offs, c_sizes, num)

    def _alloc_offset(self, size: int) -> int:
        """Allocate a fresh NVMe byte offset (thread-safe, simple bump allocator)."""
        with self._lock:
            offset = self._next_offset
            aligned = self._align_up(size, 4096)
            if offset + aligned > self.total_bytes:
                raise MemoryError(
                    f"NVMe space exhausted: need {aligned} bytes, "
                    f"remaining {self.total_bytes - self._next_offset}"
                )
            self._next_offset += aligned
            return offset

    # -----------------------------------------------------------------------
    # Public API — NPU device memory <-> NVMe
    # -----------------------------------------------------------------------
    def write_tensor(
        self,
        tensor: torch.Tensor,
        offset: Optional[int] = None,
    ) -> int:
        """
        Write a NPU tensor to NVMe (NPU device memory -> NVMe DMA).

        Args:
            tensor: PyTorch tensor on NPU device.
            offset: Target byte offset on NVMe. If None, auto-allocated.

        Returns:
            The NVMe byte offset where data was written.
        """
        if tensor.device.type != "npu":
            raise ValueError(f"write_tensor expects NPU tensor, got {tensor.device}")
        if offset is None:
            offset = self._alloc_offset(tensor.numel() * tensor.element_size())

        ptr = tensor.data_ptr()
        size = tensor.numel() * tensor.element_size()
        chunks = self._build_chunks(ptr, size, offset)
        rc = self._call_batch(self._lib.npu_nvme_write_batch, chunks)
        if rc != 0:
            raise RuntimeError(f"npu_nvme_transfer_write_batch failed, rc={rc}")
        return offset

    def read_tensor(
        self,
        tensor: torch.Tensor,
        offset: int,
    ) -> None:
        """
        Read data from NVMe into a NPU tensor (NVMe -> NPU device memory DMA).

        Args:
            tensor: Pre-allocated PyTorch tensor on NPU device.
            offset: Source byte offset on NVMe.
        """
        if tensor.device.type != "npu":
            raise ValueError(f"read_tensor expects NPU tensor, got {tensor.device}")

        ptr = tensor.data_ptr()
        size = tensor.numel() * tensor.element_size()
        chunks = self._build_chunks(ptr, size, offset)
        rc = self._call_batch(self._lib.npu_nvme_read_batch, chunks)
        if rc != 0:
            raise RuntimeError(f"npu_nvme_transfer_read_batch failed, rc={rc}")

    # -----------------------------------------------------------------------
    # Async wrappers (Python-level non-blocking).
    #
    # The underlying C API (npu_nvme_write_batch / npu_nvme_read_batch) is
    # currently blocking.  These methods offload the blocking call to a thread
    # pool so that the caller can return immediately and synchronize later via
    # the returned Future.  This makes the SwapTensorSSD lifecycle async-style
    # and ready for a future native async C API.
    # -----------------------------------------------------------------------
    def write_tensor_async(
        self,
        tensor: torch.Tensor,
        offset: Optional[int] = None,
        wait_event: Optional[torch.npu.Event] = None,
    ):
        """
        Asynchronously write a NPU tensor to NVMe.

        Args:
            tensor: source NPU tensor.
            offset: target NVMe byte offset (auto-allocated if None).
            wait_event: if provided, the worker thread will wait on this event
                before starting the DMA, ensuring all prior NPU kernels that
                produce ``tensor`` have completed.

        Returns a ``concurrent.futures.Future`` that resolves to the NVMe byte
        offset where data was written.
        """
        return self._executor.submit(self._sync_write_tensor, tensor, offset, wait_event)

    def _sync_write_tensor(self, tensor: torch.Tensor, offset: Optional[int],
                           wait_event: Optional[torch.npu.Event]):
        """Worker thread entry for write_tensor_async."""
        with torch.npu.device(self._device):
            if wait_event is not None:
                wait_event.wait()
            return self.write_tensor(tensor, offset)

    def read_tensor_async(
        self,
        tensor: torch.Tensor,
        offset: int,
        wait_event: Optional[torch.npu.Event] = None,
    ):
        """
        Asynchronously read data from NVMe into a NPU tensor.

        Args:
            tensor: destination NPU tensor.
            offset: source NVMe byte offset.
            wait_event: if provided, the worker thread will wait on this event
                before starting the DMA.

        Returns a ``concurrent.futures.Future`` that resolves to ``None`` on
        success or raises on failure.
        """
        return self._executor.submit(self._sync_read_tensor, tensor, offset, wait_event)

    def _sync_read_tensor(self, tensor: torch.Tensor, offset: int,
                          wait_event: Optional[torch.npu.Event]):
        """Worker thread entry for read_tensor_async."""
        with torch.npu.device(self._device):
            if wait_event is not None:
                wait_event.wait()
            self.read_tensor(tensor, offset)

    # -----------------------------------------------------------------------
    # Public API — CPU host memory -> NVMe
    # -----------------------------------------------------------------------
    def write_host_tensor(
        self,
        tensor: torch.Tensor,
        offset: Optional[int] = None,
    ) -> int:
        """
        Write a CPU tensor to NVMe (Host memory -> NVMe).

        Note:
            read_host_tensor is not available in current libnpu_nvme.so,
            so this is mainly useful for one-way host dumps (e.g. metadata).

        Args:
            tensor: PyTorch tensor on CPU.
            offset: Target byte offset on NVMe. If None, auto-allocated.

        Returns:
            The NVMe byte offset where data was written.
        """
        if tensor.device.type != "cpu":
            raise ValueError(f"write_host_tensor expects CPU tensor, got {tensor.device}")
        if offset is None:
            offset = self._alloc_offset(tensor.numel() * tensor.element_size())

        ptr = tensor.data_ptr()
        size = tensor.numel() * tensor.element_size()
        chunks = self._build_chunks(ptr, size, offset)
        rc = self._call_batch(self._lib.npu_nvme_write_batch_host, chunks)
        if rc != 0:
            raise RuntimeError(f"npu_nvme_transfer_write_batch_host failed, rc={rc}")
        return offset

    # -----------------------------------------------------------------------
    # Metadata helper (sync small IO)
    # -----------------------------------------------------------------------
    def sync_meta_io(
        self,
        offset: int,
        buf: bytes,
        is_read: bool = False,
    ) -> bytes:
        """
        Synchronous metadata read/write (small, <= 1 MiB).

        Args:
            offset:  NVMe byte offset.
            buf:     For write: bytes to store. For read: ignored (use returned bytes).
            is_read: True for read, False for write.

        Returns:
            For read: the bytes read from NVMe.
            For write: empty bytes.
        """
        import ctypes
        arr = bytearray(buf) if not is_read else bytearray(len(buf))
        c_buf = (ctypes.c_char * len(arr)).from_buffer(arr)
        rc = self._lib.npu_nvme_sync_meta_io(
            self._ctx,
            ctypes.c_uint64(offset),
            ctypes.c_uint32(len(arr)),
            ctypes.c_int(1 if is_read else 0),
            ctypes.cast(c_buf, ctypes.c_void_p),
        )
        if rc != 0:
            raise RuntimeError(f"sync_meta_io failed, rc={rc}")
        return bytes(arr) if is_read else b""

    # -----------------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------------
    def cleanup(self) -> None:
        """Release C context and SPDK resources."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        if self._ctx:
            self._lib.npu_nvme_cleanup(self._ctx)
            self._ctx = ctypes.POINTER(_NPUNVMEContext)()

    def __del__(self):
        self.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
