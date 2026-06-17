# NPU-NVMe Tensor Transfer 测试文档

> 目标：在 FusionStor/OnlineTrainer 迁移系统中，验证 NPU-SSD 直通路径（npu-nvme transfer API）的可用性，并实现 tensor 粒度的 d2h / h2d 传输测试。
>
> 状态：独立测试阶段（尚未集成到 SwapManager/HookManager）。

---

## 1. 背景与架构

### 1.1 现有迁移系统（FusionStor/OnlineTrainer）

```
┌─────────────┐    D2H (copy_)    ┌─────────────┐    H2D (copy_)    ┌─────────────┐
│  NPU 显存   │ ───────────────> │  CPU 内存   │ ───────────────> │  NPU 显存   │
│  (tensor)   │   async event    │  (pinned)   │   async event    │  (tensor)   │
└─────────────┘                  └─────────────┘                  └─────────────┘
         ^                                                         ^
         │                                                         │
    HookManager (fwd/bwd)                                    HookManager (bwd)
    SwapManager.create_swap_tensor()                         SwapManager.wait_h2d()
```

- **SwapManager** 管理 `SwapTensor` 生命周期（init → d2h → host → h2d → device）。
- **HookManager** 在 Forward/Backward 的精确时机触发 D2H/H2D。
- 数据中转站是 **CPU pinned memory**（`cpu_buffer`）。

### 1.2 新增的 NPU-SSD 直通路径

```
┌─────────────┐    write_batch    ┌─────────────┐    read_batch     ┌─────────────┐
│  NPU 显存   │ ───────────────> │  NVMe SSD   │ ───────────────> │  NPU 显存   │
│  (tensor)   │      DMA          │  (SPDK)     │      DMA          │  (tensor)   │
└─────────────┘                   └─────────────┘                   └─────────────┘
         ^                                                              ^
         │                                                              │
    NPUNVMEBackend.write_tensor()                               NPUNVMEBackend.read_tensor()
```

- 绕过 CPU 内存中转，NPU 显存与 NVMe SSD 之间通过 SPDK 用户态驱动直接 DMA。
- **速度优势**：避免了 `NPU → DRAM → NVMe` 的双跳，实测带宽更高（SPDK 用户态零拷贝）。
- **限制**：
  - 需要 root/sudo 访问 SPDK hugepage 和 uio_pci_generic 设备。
  - 当前 `libnpu_nvme.so` **仅有 `write_batch_host`，无 `read_batch_host`**，所以 Host → NVMe 是单向的。
  - NVMe 偏移需要 **4 KB 对齐**。

### 1.3 模块位置

```
FusionStor/OnlineTrainer/
├── swap_manager/
│   ├── __init__.py
│   ├── swapManager.py           # 现有：CPU swap
│   ├── hook.py                  # 现有：HookManager
│   └── npu_nvme_backend.py      # 新增：NPU-NVMe backend
├── tests/
│   └── test_npu_nvme_tensor.py  # 新增：tensor 粒度测试脚本
└── docs/
    └── NPU_NVMe_Tensor_Transfer_Test.md   # 本文档
```

---

## 2. 接口说明

### 2.1 `NPUNVMEBackend` 类

**初始化**
```python
backend = NPUNVMEBackend(
    pci_addr="0000:83:00.0",   # NVMe PCI 地址
    npu_id=0,                   # Ascend NPU 设备 ID
    pipe_depth=8,               # SPDK 流水线深度
    chunk_size=4*1024*1024,     # 单次最大 I/O 块大小（超过则自动分片）
)
```

**D2H（NPU → NVMe）**
```python
offset = backend.write_tensor(npu_tensor)
```
- `npu_tensor` 必须位于 `npu` 设备上。
- 返回写入的 NVMe 字节偏移量（由内部 bump allocator 自动分配，4KB 对齐）。
- 底层调用 `npu_nvme_transfer_write_batch`，通过 SPDK DMA 直写。

**H2D（NVMe → NPU）**
```python
backend.read_tensor(npu_tensor, offset)
```
- `npu_tensor` 必须是预先在 NPU 上分配好的目标 tensor。
- 从指定 NVMe offset 读取数据，通过 DMA 直写到 NPU 显存。

**Host → NVMe（单向写）**
```python
offset = backend.write_host_tensor(cpu_tensor)
```
- 将 CPU tensor 写入 NVMe。
- **注意**：当前库没有 `read_host_tensor`，所以此接口主要用于元数据/日志的单向落盘。

**元数据同步**
```python
backend.sync_meta_io(offset, buf_bytes, is_read=False)
```
- 小数据块（≤ 1 MiB）的同步读写，走 `npu_nvme_transfer_sync_meta_io`。

**清理**
```python
backend.cleanup()
# 或 with 语句自动清理
with NPUNVMEBackend(...) as backend:
    ...
```

### 2.2 大 tensor 自动分片

如果 tensor 大小超过 `chunk_size`（默认 4 MiB），`_build_chunks` 会自动将其切分为多个块，每块的 NVMe 偏移按 **4 KB 向上对齐**，确保 DMA 对齐要求。

示例：16 MiB tensor，chunk_size=4 MiB
```
chunk 0: ptr + 0MB     -> NVMe offset + 0MB      (size 4MB)
chunk 1: ptr + 4MB     -> NVMe offset + 4MB      (size 4MB)
chunk 2: ptr + 8MB     -> NVMe offset + 8MB      (size 4MB)
chunk 3: ptr + 12MB    -> NVMe offset + 12MB     (size 4MB)
```

### 2.3 偏移分配器

内部使用简单的 bump allocator：
- 每次 `write_tensor` / `write_host_tensor` 若未指定 offset，则自动分配。
- 分配粒度为 4 KB（`align_up(size, 4096)`）。
- 线程安全（有 `threading.Lock` 保护）。

---

## 3. 测试方法

### 3.1 环境准备

1. **确认 SPDK 环境**
   ```bash
   ls /dev/hugepages/          # 应存在 hugepage 文件
   ls /dev/uio0                # 应存在 uio 设备（83:00.0 绑定后生成）
   lspci | grep nvme           # 确认 83:00.0 存在
   ```

2. **确认 libnpu_nvme.so 已编译**
   ```bash
   ls /home/user8/npu-nvme/build_out/lib/libnpu_nvme.so
   ```

3. **确认 torch + torch_npu**
   ```bash
   python -c "import torch, torch_npu; print(torch_npu.__version__)"
   ```

### 3.2 运行测试

```bash
cd /home/user8/FusionStor/OnlineTrainer

# 方式 A：直接 sudo（保留当前环境变量）
sudo -E LD_LIBRARY_PATH=$PWD/build_out/lib:$LD_LIBRARY_PATH \
     python tests/test_npu_nvme_tensor.py

# 方式 B：如果已配置 sudo 免密，可简化
sudo python tests/test_npu_nvme_tensor.py
```

### 3.3 预期输出

```
NPU-NVMe Tensor Transfer Test
Device: 0000:83:00.0  |  NPU: 0
torch version: 2.1.0
torch_npu version: 2.1.0.post8
NPU available: True
[OK] NPU device set.

============================================================
Test 1: Host(CPU) -> NVMe  (write_host_tensor smoke)
============================================================
[OK] write_host_tensor succeeded
     tensor shape=torch.Size([1024]), nbytes=4096
     NVMe offset=0, time=0.0012s
     Note: read_host_tensor is not available in current lib,
           so we only verify the write path does not crash.
[PASS] Smoke test passed.

============================================================
Test 2: NPU -> NVMe -> NPU  (round-trip data integrity)
============================================================
[OK] write_tensor  offset=4096  time=0.0015s  2.73 MB/s
[OK] zero_ tensor, sum=0.0000
[OK] read_tensor   from offset=4096  time=0.0012s  3.41 MB/s
[PASS] Data integrity verified (sum orig=12.3456, read=12.3456)

============================================================
Test 3: Large Tensor Chunking  (16 MiB, 4-MiB chunks)
============================================================
[OK] write_tensor  offset=8192  time=0.0083s  1927.71 MB/s
[OK] read_tensor   from offset=8192  time=0.0071s  2253.52 MB/s
[PASS] Large tensor chunking OK.

============================================================
Test 4: Multi-Tensor Sequential Offsets
============================================================
[OK] Tensor 0 shape=(256,) -> offset=16842752
[OK] Tensor 1 shape=(1024,) -> offset=16846848
...
[PASS] Multi-tensor offset allocator OK.

============================================================
Test 5: sync_meta_io  (512-byte metadata block)
============================================================
[OK] sync_meta_io write at offset=0
[PASS] sync_meta_io read-back OK.

============================================================
ALL TESTS PASSED
============================================================
```

### 3.4 测试项说明

| 测试项 | 目的 | 关键验证点 |
|--------|------|-----------|
| Test 1: Host write | 验证 `write_host_tensor` 不崩溃 | CPU tensor 指针获取、ctypes 调用 |
| Test 2: NPU round-trip | 核心功能验证 | write_batch + read_batch 数据一致性 |
| Test 3: Large chunking | 大 tensor 分片 | 4-MiB chunk split、4KB align、带宽 |
| Test 4: Multi-tensor | 偏移分配器 | 多 tensor 顺序分配、随机读回验证 |
| Test 5: sync_meta_io | 元数据通路 | 512B 同步读写、NVMe LBA 0 访问 |

---

## 4. 与现有 SwapManager 的集成思路（待后续实现）

当前 `npu_nvme_backend.py` 是独立模块，尚未接入 `SwapManager`。未来集成方案：

### 4.1 方案 A：替换 cpu_buffer 为 NVMe backend

在 `SwapTensor` 中增加 `nvme_offset` 字段：

```python
@dataclass
class SwapTensor:
    tensor: torch.Tensor
    cpu_buffer: torch.Tensor          # 保留，fallback 用
    nvme_offset: Optional[int] = None # 新增
    ...
```

修改 `launch_d2h`：
```python
def launch_d2h(self, prefetch_stream, event_pool, backend: NPUNVMEBackend):
    # 原有 CPU copy 保留为 fallback
    self.cpu_buffer.copy_(self.tensor.data, non_blocking=True)
    # 新增 NVMe 直写
    self.nvme_offset = backend.write_tensor(self.tensor.data)
    self.d2h_event.record(prefetch_stream)
```

修改 `launch_h2d`：
```python
def launch_h2d(self, prefetch_stream, event_pool, backend: NPUNVMEBackend):
    self.tensor.data.storage().resize_(self.storage_size)
    backend.read_tensor(self.tensor.data, self.nvme_offset)
    self.h2d_event.record(prefetch_stream)
```

### 4.2 方案 B：双层 swap（CPU + NVMe）

- 热数据 -> CPU pinned memory（快速回传）
- 冷数据 -> NVMe SSD（容量大、成本低）
- 在 `SwapManager` 中增加策略判断（tensor size、访问频率）。

### 4.3 当前限制（集成前需解决）

1. **sudo 权限**：SPDK 需要 root，而训练进程通常以普通用户运行。
   - 解决：配置 sudo 免密 + 脚本包装，或把 SPDK 初始化为独立 root 守护进程。
2. **无 read_host_tensor**：如果训练框架需要先把数据落到 CPU 再处理，当前库不支持从 NVMe 读回 Host。
   - 解决：使用 `read_tensor` 到 NPU，再 `npu_tensor.cpu()` 拷贝回 Host（多一步）。
3. **偏移管理**：当前 bump allocator 没有 free/reuse，长期运行会耗尽 NVMe 空间。
   - 解决：接入 `DirectCheckpoint` 的 slot 管理或实现 free list。

---

## 5. 故障排查

### 5.1 `Permission denied` on hugepage

**现象**：
```
EAL: get_seg_fd(): open '/dev/hugepages/spdk_pid...' failed: Permission denied
```

**解决**：必须以 root/sudo 运行：
```bash
sudo -E python tests/test_npu_nvme_tensor.py
```

### 5.2 `Controller not found`

**现象**：
```
[Fatal] Controller not found at 0000:83:00.0.
```

**解决**：
1. 确认 PCI 地址正确：`lspci | grep nvme`
2. 确认 SPDK setup.sh 已执行：`sudo /home/user8/npu-nvme/third_party/spdk/scripts/setup.sh`
3. 确认设备已绑定 uio/vfio：`readlink -f /sys/bus/pci/devices/0000:83:00.0/driver`

### 5.3 `Failed to initialize SPDK env`

**现象**：
```
[Fatal] Unable to initialize SPDK env.
```

**解决**：
1. 检查 hugepage 是否足够：`grep HugePages /proc/meminfo`
2. 检查 `/dev/hugepages` 是否可写。
3. 检查是否有其他 SPDK 进程占用了同一设备的 shm（设置 `SPDK_SHM_ID` 环境变量）。

### 5.4 数据 mismatch

**现象**：read back 的 tensor 与 original 不相等。

**排查**：
1. 确认 tensor 是 contiguous：`tensor.is_contiguous()`
2. 确认 tensor 的 storage size 与 numel * element_size 一致。
3. 确认 NVMe offset 没有被后续写入覆盖（allocator 问题）。

---

## 6. 附录：关键常量

| 常量 | 值 | 说明 |
|------|-----|------|
| NVMe Block Size | 512 bytes | Huawei ES3000 V6 |
| NVMe Total Blocks | 7,501,476,528 | 对应 ~3.84 TB |
| Chunk Size (default) | 4 MiB | 单块最大 I/O |
| Alignment | 4 KiB | NVMe 偏移对齐粒度 |
| HugePage Size | 2 MiB | SPDK 内存分配粒度 |
| HugePage Total | 1024 | 系统配置（共 2 GB） |

---

*文档版本: v1.0*
*对应代码: swap_manager/npu_nvme_backend.py, tests/test_npu_nvme_tensor.py*
